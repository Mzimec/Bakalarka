"""Frozen numerical semantic feature contract, extracted from the reference.

This is a data encoder, not a gameplay engine. Keep column order and
normalization unchanged when migrating additional rule families.
"""
from dataclasses import dataclass
from math import copysign, log1p
from build_catalogs import NEURAL_SUBTYPE_COLUMNS

TYPES = ("ARTIFACT", "CREATURE", "ENCHANTMENT", "LAND", "INSTANT", "SORCERY", "PLANESWALKER")
COLORS = ("COLORLESS", "WHITE", "BLUE", "BLACK", "RED", "GREEN")
ZONES = ("HAND", "BATTLEFIELD", "GRAVEYARD", "EXILE", "DECK", "STACK")
COUNTERS = ("PLUS_ONE", "MINUS_ONE", "LOYALTY")
KEYWORDS = ("flying", "reach", "first strike", "double strike", "deathtouch", "lifelink",
            "trample", "vigilance", "haste", "defender", "indestructible", "hexproof",
            "can't attack", "can't block")
KINDS = ('unknown', 'card', 'ability', 'cost', 'resolution', 'subability', 'all_of', 'one_of', 'sequence',
         'binding', 'empty', 'slot', 'slot_reference', 'distinct', 'target', 'card_target', 'player_target',
         'self_target', 'spell_target', 'and_query', 'or_query', 'equals', 'in_query', 'query_value',
         'trigger', 'variable', 'allowed_zone', 'types', 'subtypes', 'colors', 'color_identity', 'keywords',
         'abilities', 'triggers', 'mana', 'mana_requirement', 'color', 'generic_mana', 'colored_mana',
         'phyrexian_mana', 'hybrid_generic_mana', 'variable_mana', 'damage', 'draw', 'gain_life', 'move_zone',
         'tap', 'destroy', 'counter', 'sacrifice', 'modify_stat', 'add_mana', 'attach', 'create_token',
         'modifier','counter_type','put_counter','any_damage_target')
NUMBERS = ('amount', 'power', 'toughness', 'loyalty', 'minimum', 'maximum', 'index', 'source', 'target',
           'loyalty_cost', 'available', 'enters_tapped', 'legendary', 'spell', 'uses_stack', 'sorcery_speed',
           'mana_ability', 'triggered', 'repeatable', 'excludes_source', 'source_only', 'another',
           'controlled_only', 'simultaneous', 'attacking','entering','includes_players','fallback_source')
ENUM_VALUES = tuple(dict.fromkeys((*TYPES, *NEURAL_SUBTYPE_COLUMNS, *COLORS, *ZONES, *COUNTERS)))
CATEGORIES = {
    'value': (*ENUM_VALUES, *KEYWORDS),
    'destination': ZONES, 'origin': ZONES,
    'recipient': ('player', 'creature', 'target', 'controller', 'source', 'spell','unspecified'),
    'operation': ('set','add'),
    'color': COLORS, 'duration': ('cleanup',), 'scope': ('all_creatures','query_at_resolution'),
    'field': ('zone', 'type', 'subtype', 'cmc', 'power', 'toughness', 'keywords','tapped', 'is_token', 'has_damage', 'has_triggers', 'legendary'),
    'event': ('card_moved', 'card_tapped', 'card_untapped', 'spell_cast', 'card_drawn', 'life_gained', 'life_lost',
              'damage_dealt', 'begin_step', 'attacker_declared'),
    'role': ('X', 'Y'), 'resolution_speed': ('STACK', 'IMMEDIATE'),
    'card_type': TYPES,
}
WIDTH = 2*len(KINDS) + 3 + 2*len(NUMBERS) + sum(len(v)+1 for v in CATEGORIES.values()) + 1
DEPTH = 2 * len(KINDS)
POSITION = DEPTH + 1


@dataclass(frozen=True)
class SemanticNode:
    kind: str
    attributes: tuple = ()
    children: tuple = ()
    schema_version: int = 1


def node(kind, children=(), **attrs):
    return SemanticNode(kind, tuple(sorted(attrs.items())), tuple(children))


def rows(tree):
    result = []
    def visit(tree, parent='empty', depth=0, position=0, phase=0):
        kind = tree.kind
        attrs = dict(tree.attributes)
        phase = 1 if kind == 'cost' else 2 if kind == 'resolution' else phase
        values = [*(kind == k for k in KINDS), *(parent == k for k in KINDS), depth, position, phase]
        for key in NUMBERS:
            value = attrs.get(key)
            values.extend((float(value) if type(value) in (int,float,bool) else 0., value is not None))
        for key, vocabulary in CATEGORIES.items():
            value = attrs.get(key)
            values.extend((*(value == v for v in vocabulary), value is not None and value not in vocabulary))
        values.append(kind == 'unknown')
        row = tuple(0. if v == 0 else copysign(log1p(abs(v)), v) for v in values)
        if len(row) != 336:
            raise ValueError("semantic feature ABI drift")
        result.append(row)
        for i, child in enumerate(tree.children):
            visit(child, kind, depth + 1, i, phase)
    visit(tree)
    return tuple(result)


def intrinsic_rule_nodes(card):
    from .program_projection import predicate_node
    result=[]
    for rule in card.cast_discounts:
        children=[predicate_node(rule.condition)] if rule.condition else []
        for q in rule.selectors:
            operands=[node('types',value=k.name) for k in q.kinds]
            if q.subtype:operands.append(node('subtypes',value=q.subtype.name))
            if q.minimum_power is not None:operands.append(node('unknown',field='power',minimum=q.minimum_power))
            children.append(node('unknown',operands,value=q.zone.name,controlled_only=q.relation.name=='OWN'))
        result.append(node('unknown',children,value='MANA_COST_SUM_POWER' if rule.sum_power else 'MANA_COST_DISCOUNT',amount=rule.amount,field='cmc'))
    for rule in card.entry_rules:
        children=[predicate_node(rule.condition)] if rule.condition else []
        result.append(node('unknown',children,value='ENTRY_TAPPED' if rule.tapped else 'ENTRY_COUNTERS',amount=rule.plus_counters or None,entering=True))
    return result


def printed_facts(card, form):
    """Card facts evaluated from the authored IR, never from a witness name."""
    if card.kind.name == "LAND":
        return land_facts(card)
    if card.token:
        children=[node('mana',available=False),node('types',value=card.kind.name)]
        children.extend(node('subtypes',value=s.name) for s in sorted(card.subtypes,key=lambda s:s.name))
        children.extend(node('colors',value=c.name) for c in card.printed_colors)
        children.extend(node('keywords',value=k) for k in sorted(card.keywords))
        children.extend(intrinsic_rule_nodes(card))
        return node('card',children,power=card.power if card.kind.name=='CREATURE' else None,toughness=card.toughness if card.kind.name=='CREATURE' else None,
                    enters_tapped=card.enters_tapped,legendary=card.legendary)
    children = [node('colored_mana', (node('color', value=c),), amount=n)
                for c, n in zip(("WHITE","BLUE","BLACK","RED","GREEN"), form.colored) if n]
    if form.generic:
        children.append(node('generic_mana', amount=form.generic))
    if "/" in card.mana:
        from .lower import mana_forms
        alternatives=[]
        for f in mana_forms(card.mana,card.color):
            operands=[node('colored_mana',(node('color',value=c),),amount=n)
                      for c,n in zip(("WHITE","BLUE","BLACK","RED","GREEN"),f.colored) if n]
            if f.generic:operands.append(node('generic_mana',amount=f.generic))
            alternatives.append(node('mana_requirement',operands))
        children=[node('one_of',alternatives)]
    mana = node('mana', sorted(children, key=repr), available=True)
    types = ("ARTIFACT", "CREATURE") if card.artifact else (card.kind.name,)
    groups = (('types', types), ('subtypes', tuple(s.name for s in card.subtypes)),
              ('colors', tuple(c.name for c in card.printed_colors)),
              ('color_identity', tuple({c.name for c in card.printed_colors} | {m.color.name for m in card.mana_abilities})),
              ('keywords', (*card.keywords, *(('flash',) if card.flash else ()))))
    children = [mana]
    for field, values in groups:
        children.extend(node(field, value=v) for v in sorted(values))
    children.extend(intrinsic_rule_nodes(card))
    return node('card', children, power=card.power if card.kind.name == 'CREATURE' else None, toughness=card.toughness if card.kind.name == 'CREATURE' else None,
                enters_tapped=card.enters_tapped, legendary=card.legendary, loyalty=None)

def land_facts(card):
    children = [node('mana', available=False), node('types', value='LAND')]
    children.extend(node('subtypes', value=s.name) for s in sorted(card.subtypes,key=lambda s:s.name))
    children.extend(node('color_identity',value=c) for c in sorted({m.color.name for m in card.mana_abilities}))
    children.extend(intrinsic_rule_nodes(card))
    return node('card',children,enters_tapped=card.enters_tapped,legendary=card.legendary)
