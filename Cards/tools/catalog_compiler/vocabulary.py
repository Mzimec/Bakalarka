"""Compiler vocabulary, independent of the legacy gameplay enums."""
from enum import Enum, auto
from types import SimpleNamespace

from build_catalogs import native_subtype_identifier, native_subtype_names


class CardType(Enum):
    ARTIFACT = auto()
    CREATURE = auto()
    ENCHANTMENT = auto()
    LAND = auto()
    INSTANT = auto()
    SORCERY = auto()
    PLANESWALKER = auto()


class ManaType(Enum):
    COLORLESS = auto()
    WHITE = auto()
    BLUE = auto()
    BLACK = auto()
    RED = auto()
    GREEN = auto()


class ZoneType(Enum):
    HAND = auto()
    BATTLEFIELD = auto()
    GRAVEYARD = auto()
    EXILE = auto()
    DECK = auto()
    STACK = auto()


class CardSubtype(Enum):
    """Empty base; actual subtype members come from the native header."""


def native_enums(native):
    names = native_subtype_names(native)
    # Runtime bindings are not static subtypes, even if an old draft allocated
    # a native enum member for such a placeholder.
    subtype = CardSubtype("NativeCardSubtype", [
        name.upper() for name in names if not name.startswith("chosen_")
    ])
    return SimpleNamespace(CardType=CardType, ManaType=ManaType,
                           ZoneType=ZoneType, CardSubtype=subtype)


def subtype_identifier(subtype):
    if not isinstance(subtype, CardSubtype) or subtype.name.startswith("CHOSEN_"):
        raise ValueError("expected a literal installed native subtype")
    return native_subtype_identifier(subtype.name)
