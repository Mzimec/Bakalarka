"""Export authored features for the pooled v1 encoder. Run from Cards with PYTHONPATH=."""

from argparse import ArgumentParser
from pathlib import Path
from typing import NamedTuple

from native.checks.differential import UNSUPPORTED_ACTION_TEMPLATES, CATALOG, COLORS, KIND, POLICY, python_position
from game.ai.decisions.search_actions import PlayerActionBuilder
from game.ai.evaluation.search_encoding import ZONES, _card, _effect, _features
from game.ai.information.observation import observation
from game.cards.starter_cards import RED_GOBLIN, WHITE_CAT, WHITE_SPIRIT
from game.enums import TurnPhase, ZoneType
from game.game_actions.data_structs.game_action import AbilityAction
from game.game_actions.generation.decision_abstraction.requests import PriorityDecisionRequest
from game.game_state import Card, Player, State


TOKENS = {card.name: card for card in (RED_GOBLIN, WHITE_CAT, WHITE_SPIRIT)}


class Template(NamedTuple):
    bindings: tuple
    effects: tuple


def add(state, name, zone, owner=0):
    definition = TOKENS.get(name) or CATALOG[name]
    player = state.players[owner]
    card = Card(definition, player, is_token=name in TOKENS)
    player.add_card(card, zone)
    card.controlled_since = -1
    return card


def fixture(phase, *, active=0):
    state = State([Player([], None, idx=i) for i in range(2)], active)
    state.turn.number = 5
    state.turn.phase = phase
    player = state.players[0]
    state.priority.current_player = player
    return state, player


def card_features(name):
    forms = []
    zones = (ZoneType.HAND, ZoneType.BATTLEFIELD, ZoneType.STACK, ZoneType.GRAVEYARD, ZoneType.EXILE)
    for zone, label in zip(zones, ZONES, strict=True):
        state, player = fixture(TurnPhase.PRECOMBAT_MAIN)
        add(state, name, zone)
        view = observation(state, player)
        card, = view[label]
        fields = _card(card, label, player.idx)
        effects = tuple(map(sum, zip(*(_effect(f) for f in _features(card['abilities'])))))
        forms.append((fields[:20] + (0,) * len(ZONES) + fields[25:], effects or (0,) * 18,
                      len(view['continuous_effects']), len(view['replacement_effects'])))
    return forms


def template(action):
    def targets_in(value):
        if isinstance(value, dict):
            if 'card' in value or 'player' in value:
                yield value
            elif 'mapping' in value:
                for key, child in value['mapping']:
                    yield from targets_in(key)
                    yield from targets_in(child)
        elif isinstance(value, list):
            for child in value:
                yield from targets_in(child)

    bindings, effects = [0]*3, [[0]*18 for _ in range(5)]
    for role, part in enumerate((action['cost'], action['effect'])):
        slots = {}
        for key, targets in part['targets']['mapping']:
            (target,) = targets_in(targets)
            if not isinstance(target.get('card', target.get('player')), (str, int)):
                raise ValueError(f'Invalid unary target for slot {key}')
            if role == 0:
                reference = 2  # cost_card
            elif key == 'other':
                reference = 1  # second_target
            else:
                reference = 0  # target
            assert not bindings[reference], action
            bindings[reference] = role + 1
            slots[key] = reference
        for item in part['effects']:
            row = _effect(item['features'], cost=role == 0)
            effects[role] = [x+y for x, y in zip(effects[role], row)]
            for ref in {slots[slot] for slot, _ in item['slots'] if slot in slots}:
                effects[ref+2] = [x+y for x, y in zip(effects[ref+2], row)]
    assert all(not number for part in ('cost', 'effect')
               for _, number in action[part]['parameters']['x_variables']['mapping'])
    return Template(tuple(bindings), tuple(map(tuple, effects)))


def probe(name, zone, *, project=None):
    state, player = fixture(TurnPhase.PRECOMBAT_MAIN, active=int(name == 'Confront the Assault'))
    source = add(state, name, zone)
    attacker = add(state, 'Nest Robber', ZoneType.BATTLEFIELD)
    blocker = add(state, 'Sworn Guardian', ZoneType.BATTLEFIELD, 1)
    add(state, 'Shock', ZoneType.HAND)
    player.mana_pool.add({color: 12 for color in COLORS})
    request = PriorityDecisionRequest(state, player)

    def options():
        return tuple(option for option in request.option_space(POLICY)
                     if type(option) is AbilityAction and option.source is source)

    offered = options()
    if not offered and name == 'Confront the Assault':
        attacker = add(state, 'Nest Robber', ZoneType.BATTLEFIELD, 1)
        state.turn.phase = TurnPhase.DECLARE_ATTACKERS
        state.combat.begin()
        state.combat.declare_attackers(state.players[1], {attacker: player})
        state.turn.phase = TurnPhase.AFTER_ATTACKERS
        offered = options()
    if not offered and name == 'Tactical Advantage':
        state.turn.phase = TurnPhase.DECLARE_ATTACKERS
        state.combat.begin()
        state.combat.declare_attackers(player, {attacker: state.players[1]})
        state.turn.phase = TurnPhase.DECLARE_BLOCKERS
        state.combat.declare_blockers(state.players[1], {blocker: attacker})
        state.turn.phase = TurnPhase.AFTER_BLOCKERS
        offered = options()
    builder = PlayerActionBuilder(request)
    if not offered:
        return None
    keys = {option.ability.key for option in offered}
    if len(keys) != 1:
        raise ValueError((name, zone, keys))
    if project is not None:
        return project(request, offered[0])
    recipes = {template(builder.action(option).describe()) for option in offered}
    if len(recipes) != 1:
        raise ValueError(f'Template depends on selected targets: {name}')
    return recipes.pop()


def counterspell(*, project=None):
    found = []
    def capture(request, options):
        option, = (o for o in options.values() if type(o) is AbilityAction)
        found.append(project(request, option) if project is not None
                     else template(PlayerActionBuilder(request).action(option).describe()))
    python_position('answered_shock', ((1, 1, 257), (0, -1, -1)), observe=capture)
    return found[0]


def row(values):
    if any(value != int(value) or not -128 <= value < 128 for value in values):
        raise ValueError(f'Feature row does not fit the native catalogue: {values}')
    return '{' + ', '.join(str(int(value)) for value in values) + '}'


def catalog():
    yield '// Generated by generate_encoder_catalog.py from the Python v1 feature contract.'
    yield 'constexpr std::string_view template_names[] = {'
    for name in KIND:
        yield f'    "{name}",'
    yield '};'
    yield 'constexpr CardTemplate card_templates[] = {'
    yield '    {}, // absent'
    for name in KIND:
        forms = card_features(name)
        fields, effects, _, _ = forms[0]
        if any((effects, fields[16:20]) != (zone_effects, zone_fields[16:20])
               for zone_fields, zone_effects, _, _ in forms):
            raise ValueError(f'Zone-dependent abilities require a separate template: {name}')
        continuous, replacements = zip(*(form[2:] for form in forms))
        yield f'    {{{row(fields)}, {row(effects)}, {row(continuous)}, {row(replacements)}}}, // {name}'
    yield '};'
    for category, zones in (('spell', (ZoneType.HAND,)), ('activation', (ZoneType.BATTLEFIELD, ZoneType.GRAVEYARD))):
        yield f'constexpr ActionTemplate {category}_templates[] = {{'
        yield '    {}, // absent'
        for name in KIND:
            if name in UNSUPPORTED_ACTION_TEMPLATES:
                yield f'    {{}}, // {name}'
                continue
            value = counterspell() if name == 'Counterspell' and category == 'spell' else None
            if value is None:
                value = next((candidate for zone in zones if (candidate := probe(name, zone)) is not None), None)
            if value is None:
                if category == 'spell' and name not in {*TOKENS, 'Mountain', 'Island', 'Plains', 'Swamp', 'Forest'}:
                    raise ValueError(f'No sample cast found for {name}')
                yield f'    {{}}, // {name}'
                continue
            vectors = ', '.join(row(v) if any(v) else '{}' for v in value.effects)
            yield f'    {{true, {row(value.bindings)}, {{{vectors}}}}}, // {name}'
        yield '};'


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Check generated data without writing files')
    args = parser.parse_args()
    output = Path(__file__).resolve().parents[2] / 'generated' / 'encoder_catalog.inc'
    expected = '\n'.join(catalog()) + '\n'
    if args.check:
        if output.read_text(encoding='utf-8') != expected:
            parser.error('Run generate_encoder_catalog.py after changing the Python card definitions')
    else:
        output.write_text(expected, encoding='utf-8')
