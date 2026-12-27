"""Compile authored semantic features into an immutable, sparse C++ catalogue."""

from argparse import ArgumentParser
from math import expm1

from native import generated_catalog_dir
from native.tools.catalog.generate_encoder_catalog import KIND, add, counterspell, fixture, probe
from native.checks.differential import ABILITY_INDEX
from game.cards.rule_catalog import RULE_CARDS
from game.ai.decisions.search_decision import DecisionProjector
from game.ai.information.observation import observation
from game.ai.information.search_recall import PlayerRecall
from game.ai.evaluation.semantic_encoding import CardSemanticEncoder, DeckSemanticEncoder, TacticalSemanticEncoder
from game.ai.training.entity_features import EntityFeatureEncoder, collect_semantics, semantic_rows
from game.ai.training.subtype_features import neural_subtype_mask
from game.ai.training.entity_features import ACTION_SIZE, ENTITY_SIZE, GLOBAL_SIZE, SEMANTIC_SIZE, RELATION_SIZE, ARGUMENT_SIZE
from game.ai.training.deck_features import DeckEntityState
from game.ai.training.tactical_features import TacticalEntityState, TACTICAL_ARGUMENT_SIZE
from game.enums import TurnPhase, ZoneType
from game.game_actions.data_structs.game_action import ManaAbilityAction
from game.game_actions.generation.decision_abstraction.policies import PriorityGenerationPolicy
from game.game_actions.generation.decision_abstraction.requests import PriorityDecisionRequest
from native.tools.catalog.compile_tactical_catalog import TacticalCatalogue
from native.tools.catalog.generate_encoder_catalog import CATALOG, UNSUPPORTED_ACTION_TEMPLATES, TOKENS


def cpp(values):
    return '{' + ', '.join(str(x) for x in values) + '}'


class SparseSemantics:
    def __init__(self):
        self.rows = {}
        self.bundles = {(): 0}

    def bundle(self, rows):
        key = tuple(self.rows.setdefault(row, len(self.rows)) for row in rows)
        return self.bundles.setdefault(key, len(self.bundles))

    def export(self):
        rows, entries = [], []
        for row in self.rows:
            start = len(entries)
            entries.extend((i, value) for i, value in enumerate(row) if value)
            rows.append((start, len(entries)))
        span, members = [], []
        for bundle in self.bundles:
            span.append((len(members), len(members) + len(bundle)))
            members.extend(bundle)
        for name, type_name, data in (('semantic_entries', 'SparseFeature', entries),
                                       ('semantic_rows', 'Range', rows), ('semantic_bundles', 'Range', span)):
            yield f'constexpr {type_name} {name}[] = {{'
            yield from (f'    {cpp(row)},' for row in data)
            yield '};'
        yield 'constexpr int semantic_members[] = {'
        yield from ('    ' + ', '.join(map(str, members[i:i+24])) + ',' for i in range(0, len(members), 24))
        yield '};'


def card_descriptor(name, zone, grant):
    state, player = fixture(TurnPhase.PRECOMBAT_MAIN)
    source = add(state, name, zone)
    if grant:
        add(state, 'Eternal Thirst', ZoneType.BATTLEFIELD).attach(source, state)
    view = observation(state, player)
    label = {ZoneType.HAND: 'hand', ZoneType.BATTLEFIELD: 'battlefield', ZoneType.STACK: 'stack',
             ZoneType.GRAVEYARD: 'graveyard', ZoneType.EXILE: 'exile'}[zone]
    card = next(card for card in view[label] if card['id'] == source.command_id)
    # Runtime collections can start as frozensets. The model pools these
    # descriptions, so give the generated catalogue a stable iteration order.
    for field in ('abilities', 'triggers'):
        card[field] = sorted(card[field], key=lambda ability: ability['key'])
    return card


def card_rows(card):
    return (collect_semantics(card['abilities']) + collect_semantics(card['triggers'])
            or (semantic_rows(None) if card['abilities'] or card['triggers'] else ()))


def action_recipe(request, option):
    info = DecisionProjector(request, (option,), PlayerRecall()).build().information
    _, (encoded,) = EntityFeatureEncoder().encode(info)
    action = info.actions[0].describe()
    slots = {}
    for role, section in enumerate(('cost', 'effect')):
        for ordinal, (key, _) in enumerate(action[section]['targets']['mapping']):
            slots[role, ordinal] = 2 if role == 0 else 1 if key == 'other' else 0
    arguments, parameters = [], []
    for arg in encoded.arguments:
        kind = next(i for i, value in enumerate(arg.features[:4]) if value)
        role = next(i for i, value in enumerate(arg.features[4:7]) if value)
        group, order = map(lambda n: round(expm1(n)), arg.features[7:9])
        if kind == 0:
            assert arg.source == -1
            arguments.append((role, group, order, slots[role, group], arg.semantics))
        elif kind == 2:
            assert not arg.features[-1]
            parameters.append(role)
        elif kind != 1:
            raise ValueError('Unexpected selection in catalogue action')
    stack = collect_semantics(action['effect']['effects']) or semantic_rows(None)
    target_order = tuple(slots[1, i] for i in range(len(action['effect']['targets']['mapping'])))
    slot_names = {(role, key): slots[role, ordinal] for role, section in enumerate(('cost', 'effect'))
                  for ordinal, (key, _) in enumerate(action[section]['targets']['mapping'])}
    return encoded.semantics, arguments, parameters, stack, target_order, action, slot_names


def compile_cards(schema, semantics, tactics):
    declared_trigger_order = {rule.name: {trigger.program.key: i for i, trigger in enumerate(rule.triggers)}
                              for rule in RULE_CARDS if rule.triggers}
    yield f'constexpr CardEntityTemplate cards_v{schema}[] = {{'
    yield '    {}, // absent'
    for name in KIND:
        zones = (ZoneType.HAND, ZoneType.BATTLEFIELD, ZoneType.STACK, ZoneType.GRAVEYARD, ZoneType.EXILE)
        cards = [card_descriptor(name, zone, False) for zone in zones]
        subtypes = tuple(cards[0]['subtypes'])
        assert all(tuple(card['subtypes']) == subtypes for card in cards)
        mask = neural_subtype_mask(subtypes)
        bundles = [semantics.bundle(card_rows(card)) for card in cards]
        granted = card_descriptor(name, ZoneType.BATTLEFIELD, True) if 'CREATURE' in cards[1]['types'] else None
        grant = semantics.bundle(card_rows(granted)) if granted else 0
        declared = declared_trigger_order.get(name)
        if declared is not None:
            assert {t["key"] for t in cards[1]["triggers"]} == set(declared), name
            native_order = sorted(cards[1]["triggers"], key=lambda t: declared[t["key"]])
        else:
            native_order = sorted(cards[1]["triggers"], key=lambda t: ABILITY_INDEX.get(t["key"], 0))
            assert [ABILITY_INDEX.get(t["key"], 0) for t in native_order] == list(range(len(native_order))), name
        trigger_bundles = tuple(semantics.bundle(collect_semantics(t['effects']) or semantic_rows(None))
                                for t in native_order)
        assert len(trigger_bundles) <= 4
        new_trigger = next((t for t in granted['triggers'] if t['key'] == 'thirst_death'), None) if granted else None
        granted_stack = semantics.bundle(collect_semantics(new_trigger['effects']) or semantic_rows(None)) if new_trigger else 0
        if schema >= 3:
            tactics.card(schema, TOKENS.get(name) or CATALOG[name], cards[1], granted)
        yield f'    {{{mask}ULL, {cpp(bundles)}, {grant}, {cpp(trigger_bundles)}, {granted_stack}}}, // {name}'
    yield '};'


def action_row(schema, result, semantics, bindings, tactics):
    if result is None:
        return '{}'
    rows, args, parameters, stack, target_order, action, slot_names = result
    start = len(bindings)
    bindings.extend((*arg[:-1], semantics.bundle(arg[-1])) for arg in args)
    counts = tuple(parameters.count(role) for role in range(2))
    targets = cpp((*target_order, *([-1] * (2 - len(target_order)))))
    effects, has_mana = tactics.action(action, slot_names) if schema == 4 else ((0, 0), False)
    return (f'{{true, {semantics.bundle(rows)}, {cpp((start, len(bindings)))}, {cpp(counts)}, '
            f'{semantics.bundle(stack)}, {targets}, {cpp(effects)}, {int(has_mana)}}}')


def compile_actions(schema, semantics, bindings, tactics):
    for category, zones in (('spell', (ZoneType.HAND,)), ('activation', (ZoneType.BATTLEFIELD, ZoneType.GRAVEYARD))):
        yield f'constexpr EntityActionTemplate {category}_v{schema}[] = {{'
        yield '    {}, // absent'
        for name in KIND:
            if name in UNSUPPORTED_ACTION_TEMPLATES:
                yield f'    {{}}, // {name}'
                continue
            result = counterspell(project=action_recipe) if name == 'Counterspell' and category == 'spell' else None
            if result is None:
                result = next((found for zone in zones if (found := probe(name, zone, project=action_recipe)) is not None), None)
            yield f'    {action_row(schema, result, semantics, bindings, tactics)}, // {name}'
        yield '};'
    yield f'constexpr EntityActionTemplate mana_v{schema}[][color_count] = {{'
    yield '    {}, // absent'
    basic_lands = ('Mountain', 'Island', 'Plains', 'Swamp', 'Forest')
    policy = PriorityGenerationPolicy(include_mana=True, include_concede=False, equivalence=None)
    authored_mana = {rule.name: rule.mana_abilities for rule in RULE_CARDS if rule.mana_abilities}
    for name in KIND:
        if name not in (*basic_lands, 'Woodland Mystic', 'Ilysian Caryatid') and name not in authored_mana:
            yield f'    {{}}, // {name}'
            continue
        state, player = fixture(TurnPhase.PRECOMBAT_MAIN)
        source = add(state, name, ZoneType.BATTLEFIELD)
        # Witness the printed mana ability after an ordinary untap, not the entry state.
        source.is_tapped = False
        request = PriorityDecisionRequest(state, player)
        by_color = {action.ability.key: action for action in request.option_space(policy)
                    if type(action) is ManaAbilityAction and action.source is source}
        order = ('white','blue','black','red','green')
        if name in authored_mana:
            keys = [f"mana_{production.color.name.lower()}" for production in authored_mana[name]]
            if set(by_color) != set(keys):
                raise ValueError(f"{name}: incomplete mana-ability witnesses: {sorted(by_color)} vs {keys}")
            # Native indexes by activation ordinal, NOT by color number.
            options = [by_color[key] for key in keys]
        else:
            options = [by_color[f'mana_{color}'] for color in order] if name == 'Ilysian Caryatid' else list(by_color.values())
            assert len(options) == (5 if name == 'Ilysian Caryatid' else 1)
        recipes = [action_row(schema, action_recipe(request, option), semantics, bindings, tactics) for option in options]
        yield f'    {cpp(recipes)}, // {name}'
    yield '};'


def catalogue():
    semantics = SparseSemantics()
    tactics = TacticalCatalogue(semantics)
    unknown = semantics.bundle(semantic_rows(None))
    yield '// Generated by generate_entity_catalog.py from the Python feature contract.'
    yield f'constexpr int unknown_semantics = {unknown};'
    yield f'constexpr int entity_base_width = {ENTITY_SIZE}, entity_semantic_width = {SEMANTIC_SIZE};'
    yield f'constexpr EntityWidths entity_widths[] = {{{{}} , {cpp((GLOBAL_SIZE, ENTITY_SIZE, RELATION_SIZE, ARGUMENT_SIZE))},'
    yield f'    {cpp((DeckEntityState.global_width, DeckEntityState.entity_width, DeckEntityState.relation_width, ARGUMENT_SIZE))},'
    yield f'    {cpp((TacticalEntityState.global_width, TacticalEntityState.entity_width, TacticalEntityState.relation_width, TACTICAL_ARGUMENT_SIZE))}}};'
    bindings = []
    for schema, encoder in enumerate((CardSemanticEncoder(), DeckSemanticEncoder(), TacticalSemanticEncoder()), 2):
        with encoder.projecting():
            yield from compile_cards(schema, semantics, tactics)
            yield from compile_actions(schema, semantics, bindings, tactics)
    yield 'constexpr const CardEntityTemplate* card_entities[] = {cards_v2, cards_v3, cards_v4};'
    yield 'constexpr const EntityActionTemplate* spell_entities[] = {spell_v2, spell_v3, spell_v4};'
    yield 'constexpr const EntityActionTemplate* activation_entities[] = {activation_v2, activation_v3, activation_v4};'
    yield 'constexpr const EntityActionTemplate (*mana_entities[])[color_count] = {mana_v2, mana_v3, mana_v4};'
    yield 'constexpr ArgumentTemplate argument_templates[] = {'
    yield from (f'    {cpp(arg)},' for arg in bindings)
    yield '};'
    yield from tactics.export(cpp)
    yield from semantics.export()


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    path = generated_catalog_dir() / 'entity_catalog.inc'
    expected = '\n'.join(catalogue()) + '\n'
    if args.check:
        if path.read_text(encoding='utf8') != expected:
            parser.error('Regenerate entity_catalog.inc')
    else:
        path.write_text(expected, encoding='utf8')
