"""Frozen subtype feature vocabulary, independent of rules enum capacity.

Append rule-only subtype identities without shifting existing model columns.
Unrepresented subtype memberships are not encoded as another known subtype.
The native catalog stage must still report projection loss explicitly.
"""
from game.enums import CardSubtype


NEURAL_SUBTYPE_COLUMNS = (
    'ARCHER', 'BIRD', 'CENTAUR', 'DEMON', 'DJINN', 'DRAKE',
    'DRUID', 'HORSE', 'MERFOLK', 'NIGHTMARE', 'OCTOPUS', 'ORC',
    'PLANT', 'RAT', 'SCOUT', 'SERPENT', 'SHAMAN', 'SKELETON',
    'SPHINX', 'SPIDER', 'UNICORN', 'VAMPIRE', 'HUMAN', 'ELF',
    'WIZARD', 'SOLDIER', 'BEAST', 'CAT', 'ANGEL', 'DINOSAUR',
    'SPIRIT', 'CLERIC', 'GOBLIN', 'WARRIOR', 'ROGUE', 'PHOENIX',
    'ELEMENTAL', 'DRAGON', 'WALL', 'PLAINS', 'ISLAND', 'SWAMP',
    'MOUNTAIN', 'FOREST', 'AURA', 'EQUIPMENT', 'THOPTER', 'GRIFFIN',
)
_NEURAL_BITS = {name: 1 << index for index, name in enumerate(NEURAL_SUBTYPE_COLUMNS)}


def neural_subtype_members(enum_type):
    names = tuple(member.name for member in enum_type)
    if names[:len(NEURAL_SUBTYPE_COLUMNS)] != NEURAL_SUBTYPE_COLUMNS:
        raise ValueError("rule subtype enum changed the frozen neural prefix")
    return tuple(enum_type[name] for name in NEURAL_SUBTYPE_COLUMNS)


NEURAL_SUBTYPE_MEMBERS = neural_subtype_members(CardSubtype)


def neural_subtype_mask(subtypes, *, enum_type=CardSubtype):
    """Project declared rule subtypes onto the frozen membership columns."""
    names = set(subtypes)
    if not names.issubset(enum_type.__members__):
        raise ValueError("subtype membership contains an undeclared rule subtype")
    return sum(_NEURAL_BITS.get(name, 0) for name in names)
