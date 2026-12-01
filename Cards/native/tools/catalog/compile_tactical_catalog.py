"""Compile the authored ability facts used by native deck and tactical encoders."""

from game.ai.evaluation.action_tactics import tactical_visible_profile, tactical_card_profile, _rule
from game.ai.evaluation.card_mechanics import card_profile, from_data, _signal, walk, MechanicSignal
from game.ai.evaluation.deck_profile import basic_roles
from game.ai.evaluation.semantic_encoding import DeckSemanticEncoder, TacticalSemanticEncoder
from game.ai.evaluation.tactical_context import visible_profile
from game.ai.training.deck_features import ROLES, role_counts
from game.ai.training.entity_features import semantic_rows
from game.ai.evaluation.tactical_requirements import event_guard, requirement, RequirementAssessment, _parse
from game.ai.evaluation.semantic_encoding import node
from game.ai.training.tactical_features import (EVENTS, REQUIREMENT_KINDS, REQUIREMENT_SIZE, requirement_row,
    PHASES, SUBJECTS as REQUIREMENT_SUBJECTS, ASSESSMENTS, CONTEXT_KINDS)
from game.enums import CardType, CounterType

ZONES = ('ABSENT', 'DECK', 'HAND', 'BATTLEFIELD', 'STACK', 'GRAVEYARD', 'EXILE')
SUBJECTS = ('any', 'source', 'another', 'controlled', 'another_controlled', 'created', 'controller',
            'target', 'unspecified', 'player', 'creature', 'spell')
TYPES = tuple(t.name for t in CardType)
COUNTERS = tuple(c.name for c in CounterType)
COLORS = ('WHITE', 'BLUE', 'BLACK', 'RED', 'GREEN')
EFFECTS = ('unknown', 'move_zone', 'tap', 'sacrifice', 'damage', 'destroy', 'counter', 'modify_stat', 'spell_cast')


def index(vocabulary, key):
    return vocabulary.index(key) if key in vocabulary else -1


class Requirements:
    def __init__(self, semantics):
        self.semantics = semantics
        self.ids, self.nodes, self.children, self.features = {}, [], [], []

    def compile(self, req):
        if req in self.ids:
            return self.ids[req]
        parts = [self.compile(child) for child in req.children]
        attrs = dict(req.facts)
        encoded = requirement_row(RequirementAssessment(req))
        offset = 2 * (len(REQUIREMENT_KINDS) + 1) + len(PHASES) + len(REQUIREMENT_SUBJECTS)
        # Kind, facts and static qualifiers are immutable. All assessment
        # fields, parent, depth and child count are emitted from the live tree.
        mutable = {*range(len(REQUIREMENT_KINDS)+1, 2*(len(REQUIREMENT_KINDS)+1)),
                   *range(offset, offset+len(ASSESSMENTS)), *range(REQUIREMENT_SIZE-5, REQUIREMENT_SIZE)}
        start = len(self.features)
        self.features.extend((i, value) for i, value in enumerate(encoded) if value and i not in mutable)
        child_begin = len(self.children)
        self.children.extend(parts)
        literal_color = [dict(child.facts).get('value') for child in req.children if child.kind == 'color']
        color = attrs.get('color', literal_color[0] if len(literal_color) == 1 else None)
        record = (index(REQUIREMENT_KINDS, req.kind), PHASES.index(req.phase), REQUIREMENT_SUBJECTS.index(req.subject),
            self.semantics.bundle(semantic_rows(req.semantic.to_dict())) if req.semantic else 0,
            (start, len(self.features)), (child_begin, len(self.children)),
            index(ZONES, attrs.get('zone')), index(COLORS, color),
            attrs.get('amount', 0) if isinstance(attrs.get('amount'), (int,float)) else 0,
            int(isinstance(attrs.get('amount'), (int,float))), int(bool(attrs.get('committed'))),
            {'generic_mana': 1, 'colored_mana': 2}.get(attrs.get('resource'), 0))
        self.ids[req] = len(self.nodes)
        self.nodes.append(record)
        return self.ids[req]

    def export(self, cpp):
        yield f'constexpr int req_kind_width = {len(REQUIREMENT_KINDS)+1};'
        status = 2 * (len(REQUIREMENT_KINDS)+1) + len(PHASES) + len(REQUIREMENT_SUBJECTS)
        yield f'constexpr int req_status_index = {status}, req_fact_index = {status+len(ASSESSMENTS)};'
        prefix = len(CONTEXT_KINDS) + len(EVENTS) + 3
        yield f'constexpr int tactical_prefix = {prefix}, requirement_width = {REQUIREMENT_SIZE};'
        yield f'constexpr int context_kind_width = {len(CONTEXT_KINDS)};'
        for name in REQUIREMENT_KINDS:
            yield f'constexpr int req_{name} = {REQUIREMENT_KINDS.index(name)};'
        for name in CONTEXT_KINDS:
            yield f'constexpr int context_{name} = {CONTEXT_KINDS.index(name)};'
        yield 'constexpr int req_children[] = ' + cpp(self.children) + ';'
        yield 'constexpr SparseFeature req_features[] = {'
        yield from (f'    {cpp(row)},' for row in self.features)
        yield '};'
        yield 'constexpr RequirementTemplate req_templates[] = {'
        for kind, phase, subject, semantics, features, children, *tail in self.nodes:
            yield '    ' + cpp((kind, phase, subject, semantics, cpp(features), cpp(children), *tail)) + ','
        yield '};'


class TacticalCatalogue:
    def __init__(self, semantics):
        self.semantics = semantics
        self.encoders = (DeckSemanticEncoder(), TacticalSemanticEncoder())
        self.events = dict(zip(EVENTS, range(len(EVENTS))))
        self.signals, self.abilities, self.printed = [], [], [[0], [0]]
        self.profiles = [[None], [None]]
        self.requirements = Requirements(semantics)
        self.guards, self.effects = [], []
        self.base_requirements = None

    def event(self, name):
        return self.events.setdefault(name, len(self.events))

    def signal(self, signal):
        return (self.event(signal.event), SUBJECTS.index(signal.subject),
                ZONES.index(signal.origin) if signal.origin in ZONES else -1,
                ZONES.index(signal.destination) if signal.destination in ZONES else -1,
                TYPES.index(signal.card_type) if signal.card_type in TYPES else -1,
                COUNTERS.index(signal.counter_type) if signal.counter_type in COUNTERS else -1)

    @staticmethod
    def zone_mask(zones):
        return sum(1 << ZONES.index(zone) for zone in zones)

    def card(self, schema, definition, live, granted):
        schema_index = schema - 3
        analyze = card_profile if schema == 3 else tactical_card_profile
        project = visible_profile if schema == 3 else tactical_visible_profile
        printed = analyze(self.encoders[schema_index].encode(definition))
        self.printed[schema_index].append(self.semantics.bundle(semantic_rows(printed.semantic.to_dict())))
        variants = []
        for card in (live, granted or live):
            profile = project(card)
            first = len(self.abilities)
            matching = {i: j for i, a in enumerate(printed.abilities) for j, b in enumerate(profile.abilities)
                        if a.semantic == b.semantic and (a.path == b.path or
                        a.path[0] == b.path[0] and a.path[0] in ('abilities', 'triggers'))}
            assert len(printed.abilities) < 64
            for j, ability in enumerate(profile.abilities):
                begin = len(self.signals)
                self.signals.extend(self.signal(s) for s in ability.produces)
                split = len(self.signals)
                self.signals.extend(self.signal(s) for s in ability.reacts_to)
                start_guard = len(self.guards)
                base = -1
                if schema == 4:
                    base = self.requirements.compile(_rule(ability))
                    for event in sorted({signal.event for signal in ability.produces}):
                        tree = requirement('all_of', (_rule(ability, event), event_guard(ability, event)))
                        self.guards.append((self.event(event), self.requirements.compile(tree)))
                trigger = next((dict(n.attributes) for n in ability.semantic.children if n.kind == 'trigger'), {})
                flags = sum(1 << k for k, key in enumerate(('source_only', 'another', 'controlled_only',
                                                           'combat_only', 'to_player_only')) if trigger.get(key))
                self.abilities.append((begin, split, len(self.signals), self.zone_mask(ability.active_zones),
                                       sum(1 << i for i, other in matching.items() if other == j), ability.requirements,
                                       base, (start_guard, len(self.guards)),
                                       ('tap' in ability.consumes or ability.path == ('native','combat')),
                                       (flags, index(ZONES,trigger.get('origin')), index(ZONES,trigger.get('destination')),
                                        index(TYPES,trigger.get('card_type')), index(COUNTERS,trigger.get('counter_type')),
                                        trigger['power_at_most'] if trigger.get('power_at_most') is not None else -1)))
            assert len(self.abilities) - first < 64
            roles = role_counts(tuple(r for r in basic_roles(profile) if r.ability))
            variants.append(((first, len(self.abilities)), roles, sum(n for _, n in profile.unknowns),
                             sum(1 << TYPES.index(t) for t in profile.types)))
        self.profiles[schema_index].append(tuple(variants))

    def effect(self, semantic, role, bindings=()):
        attrs = dict(semantic.attributes)
        recipient = index(SUBJECTS, attrs.get('recipient'))
        first = len(self.signals)
        signals = (MechanicSignal('spell_cast','source'),) if semantic.kind == 'spell_cast' else _signal(semantic)
        self.signals.extend(self.signal(s) for s in signals)
        parsed = self.requirements.compile(_parse(semantic, 'cost')) if role == 0 else -1
        kind = EFFECTS.index(semantic.kind) if semantic.kind in EFFECTS else 0
        protect = any(n.kind == 'keywords' and dict(n.attributes).get('value') in ('hexproof','indestructible') for n in walk(semantic))
        return (kind, role, recipient, index(ZONES, attrs.get('destination')), parsed,
                (first,len(self.signals)), sum(1 << selector for selector in set(bindings)), int(protect))

    def action(self, action, slots):
        start = len(self.effects)
        for role, section in enumerate(('cost','effect')):
            for effect in action[section]['effects']:
                bindings = [slots[role, key] for key, _ in effect['slots'] if (role,key) in slots]
                self.effects.append(self.effect(from_data(effect.get('semantic')), role, bindings))
        if dict((action.get('ability_semantic') or {}).get('attributes', ())).get('spell'):
            self.effects.append(self.effect(node('spell_cast',recipient='source'), 2))
        return (start,len(self.effects)), action['cost']['mana'] is not None

    def export(self, cpp):
        payment_tap = self.effect(node('tap',recipient='source'), 0)
        # Each pair of abilities compares the cardinality of the union of
        # their prerequisite labels. Intern those labels into bit sets.
        vocabulary = sorted({label for a in self.abilities for label in a[5]} | {'event_conditions_must_hold'})
        assert len(vocabulary) <= 64
        yield f'constexpr std::uint64_t must_match_event = {1 << vocabulary.index("event_conditions_must_hold")}ULL;'
        for tag, number in self.events.items():
            yield f'constexpr int event_{tag} = {number};'
        yield f'constexpr int live_event_count = {len(self.events)};'
        yield f'constexpr int live_creature_type = {TYPES.index("CREATURE")};'
        mask = sum(1 << TYPES.index(t) for t in ('CREATURE','ARTIFACT','ENCHANTMENT','LAND','PLANESWALKER'))
        yield f'constexpr unsigned live_permanent_types = {mask}U;'
        yield f'constexpr int role_threat = {tuple(r.value for r in ROLES).index("threat")};'
        yield f'constexpr int role_enabler = {tuple(r.value for r in ROLES).index("enabler")};'
        yield f'constexpr int role_payoff = {tuple(r.value for r in ROLES).index("payoff")};'
        yield f'constexpr int mechanic_width = {7}, tactical_event_width = {len(EVENTS)};'
        yield 'constexpr int printed_semantics[][static_cast<int>(CardKind::count)] = ' + cpp(map(cpp, self.printed)) + ';'
        for version, profiles in enumerate(self.profiles, 3):
            yield f'constexpr LiveProfile profiles_{version}[][2] = {{'
            yield '    {},'
            for variants in profiles[1:]:
                rows = ', '.join(f'{{{cpp(abilities)}, {cpp(roles)}, {unknown}, {types}U}}'
                                 for abilities, roles, unknown, types in variants)
                yield f'    {{{rows}}},'
            yield '};'
        yield 'constexpr LiveAbility live_abilities[] = {'
        for first, split, end, zones, matching, requirements, base, guards, tap, trigger in self.abilities:
            bits = sum(1 << vocabulary.index(req) for req in requirements)
            yield f'    {{{{{first}, {split}}}, {{{split}, {end}}}, {zones}, {matching}ULL, {bits}ULL, {base}, {cpp(guards)}, {int(tap)}, {cpp(trigger)}}},'
        yield '};'
        yield 'constexpr MechanicSignal mechanic_signals[] = {'
        yield from (f'    {cpp(signal)},' for signal in self.signals)
        yield '};'
        yield 'constexpr EventGuard event_guards[] = {'
        yield from (f'    {cpp(guard)},' for guard in self.guards)
        yield '};'
        yield f'constexpr TacticalEffect mana_tap = {cpp((*payment_tap[:5],cpp(payment_tap[5]),*payment_tap[6:]))};'
        yield 'constexpr TacticalEffect tactical_effects[] = {'
        yield from (f'    {cpp((*e[:5],cpp(e[5]),*e[6:]))},' for e in self.effects)
        yield '};'
        yield f'constexpr int combined_requirement = {self.requirements.compile(requirement("all_of"))};'
        yield f'constexpr int sequence_requirement = {self.requirements.compile(requirement("sequence",phase="cost"))};'
        yield f'constexpr int paid_requirement = {self.requirements.compile(requirement("mana",phase="cost",committed=True))};'
        units = [self.requirements.compile(requirement('mana_unit', phase='cost',subject='controller', amount=0,
                 color=color, resource='colored_mana', committed=True)) for color in COLORS]
        yield 'constexpr int paid_units[] = ' + cpp(units) + ';'
        yield from self.requirements.export(cpp)
