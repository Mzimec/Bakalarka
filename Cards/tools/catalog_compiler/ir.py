"""Data-only rule IR extracted from the C34 reference compiler. No gameplay imports."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from itertools import product

from .vocabulary import CardSubtype, CardType, ManaType, ZoneType


class Target(Enum):
    ANY_DAMAGEABLE = auto()
    CREATURE = auto()
    SPELL = auto()
    ARTIFACT = auto()
    ENCHANTMENT = auto()
    GRAVEYARD_CARD = auto()
    BATTLEFIELD_PERMANENT = auto()
    PLAYER = auto()


class Op(Enum):
    DAMAGE = auto()
    ADJUST_STATS = auto()
    DESTROY = auto()
    EXILE = auto()
    SCRY = auto()
    DRAW = auto()
    COUNTER = auto()
    DESTROY_ALL_CREATURES = auto()
    APPLY_LAYERS = auto()
    GAIN_LIFE = auto()
    PLUS_COUNTER = auto()
    CREATE_TOKENS = auto()
    MODIFY_GROUP = auto()
    DESTROY_GROUP = auto()
    RETURN_TO_HAND = auto()
    MILL = auto()
    DRAIN_LIFE = auto()
    RETURN_LANDS = auto()
    RETURN_DEAD_SOURCE = auto()
    RETURN_SELF = auto()
    FORCE_DISCARD = auto()
    BOTH_LOSE_LIFE = auto()
    COUNTER_AND_UNTAP = auto()
    DAMAGE_BY_LAND_COUNT = auto()
    FIGHT_TARGET = auto()
    CREATE_TOKENS_FROM_GRAVEYARD_COUNT = auto()
    COUNTER_GROUP = auto()
    TAP_GROUP = auto()
    MODIFY_TARGET_BY_GRAVEYARD_COUNT = auto()
    MODIFY_SELF_BY_LAND_COUNT = auto()
    CREATE_ATTACKING_TOKENS = auto()
    DAMAGE_EVENT_SUBJECT = auto()
    MODIFY_EVENT_CREATURE = auto()
    DAMAGE_GROUP = auto()
    FORCE_SACRIFICE = auto()
    CREATURE_DEALS_DAMAGE = auto()
    TAP_ATTACHED = auto()


class TokenKind(Enum):
    GOBLIN = auto()
    SPIRIT = auto()
    CAT = auto()


class Event(Enum):
    SELF_ENTERS = auto()
    SELF_DIES = auto()
    OTHER_CREATURE_ENTERS = auto()
    LIFE_GAINED = auto()
    ATTACKS = auto()
    OWN_CREATURE_ATTACKS = auto()
    OWN_ATTACK_GROUP = auto()
    UPKEEP = auto()
    END_STEP = auto()
    BECOMES_BLOCKED = auto()
    ANY_CREATURE_ATTACKS = auto()
    OTHER_OWN_CREATURE_DIES = auto()
    OTHER_CREATURE_DIES = auto()
    OPPOSING_CREATURE_DIES = auto()
    NONCREATURE_CAST = auto()
    DAMAGED_CREATURE_DIES = auto()
    COMBAT_DAMAGE_PLAYER = auto()


class Duration(Enum):
    UNTIL_CLEANUP = auto()


class CharacteristicLayer(Enum):
    KEYWORD = auto()
    SET_PT = auto()
    ADD_PT = auto()
    MULTIPLY_PT = auto()
    SWITCH_PT = auto()
    CONTROL = auto()
    SUPPRESS_ABILITIES = auto()
    TYPE = auto()


@dataclass(frozen=True, slots=True)
class LayerChange:
    layer: CharacteristicLayer
    power: int = 0
    toughness: int = 0
    grant: tuple[str, ...] = ()
    remove: tuple[str, ...] = ()
    tag: int = 0
    depends_on: tuple[int, ...] = ()
    add_types: tuple[CardType, ...] = ()
    remove_types: tuple[CardType, ...] = ()


class PredicateOp(Enum):
    COMPARE = auto()
    ALL = auto()
    ANY = auto()
    NEGATE = auto()


class PredicateField(Enum):
    CONTROLLER_LIFE = auto()
    OPPONENT_LIFE = auto()
    TURN = auto()
    PHASE = auto()
    TARGET_POWER = auto()
    TARGET_TOUGHNESS = auto()
    TARGET_DAMAGE = auto()
    TARGET_COUNTERS = auto()
    TARGET_CONTROLLER = auto()
    TARGET_TAPPED = auto()

    @property
    def needs_target(self):
        return self.name.startswith("TARGET_")


class SourceCharacteristic(Enum):
    POWER = auto()
    TOUGHNESS = auto()
    COUNTERS = auto()


class Comparison(Enum):
    EQUAL = auto()
    AT_LEAST = auto()
    AT_MOST = auto()


@dataclass(frozen=True, slots=True)
class Predicate:
    op: PredicateOp
    children: tuple[Predicate, ...] = ()
    field: PredicateField = PredicateField.CONTROLLER_LIFE
    comparison: Comparison = Comparison.EQUAL
    value: int = 0

    def __post_init__(self):
        if self.op is PredicateOp.COMPARE and self.children:
            raise ValueError("a comparison cannot have children")
        if self.op is PredicateOp.NEGATE and len(self.children) != 1:
            raise ValueError("negation requires one operand")

    @classmethod
    def compare(cls, field, comparison, value):
        return cls(PredicateOp.COMPARE, field=field, comparison=comparison, value=value)


@dataclass(frozen=True, slots=True)
class Choice:
    children: tuple[int | Choice, ...]
    choose_one: bool = False

    def combinations(self):
        if not self.children:
            raise ValueError("a choice must contain at least one branch")
        members = [child.combinations() if isinstance(child, Choice) else ((child,),)
                   for child in self.children]
        if self.choose_one:
            return tuple(dict.fromkeys(branch for group in members for branch in group))
        result = []
        for branches in product(*members):
            selected = tuple(sorted(index for branch in branches for index in branch))
            if len(set(selected)) != len(selected):
                raise ValueError("a combined branch must select each mode at most once")
            result.append(selected)
        return tuple(dict.fromkeys(result))


class RecipientController(Enum):
    ANY = auto()
    OWN = auto()
    OPPOSING = auto()


@dataclass(frozen=True, slots=True)
class TypeSelector:
    required: tuple[CardType, ...] = ()
    excluded: tuple[CardType, ...] = ()
    controller: RecipientController = RecipientController.ANY


@dataclass(frozen=True, slots=True)
class CreatureGroup:
    controller: RecipientController = RecipientController.ANY
    subtype: CardSubtype | None = None
    excluded_keywords: tuple[str, ...] = ()
    exclude_source: bool = False
    required_keywords: tuple[str, ...] = ()
    minimum_power: int | None = None
    maximum_power: int | None = None
    minimum_toughness: int | None = None
    maximum_toughness: int | None = None
    same_definition: bool = False
    declared_attackers_only: bool = False
    skip_next_untap: bool = False
    bound_player: bool = False
    unless_controls: CardSubtype | None = None

    def __post_init__(self):
        _validate_creature_characteristics(self)


@dataclass(frozen=True, slots=True)
class CreatureTargetFilter:
    subtype: CardSubtype | None = None
    excluded_keywords: tuple[str, ...] = ()
    required_keywords: tuple[str, ...] = ()
    minimum_power: int | None = None
    maximum_power: int | None = None
    minimum_toughness: int | None = None
    maximum_toughness: int | None = None

    def __post_init__(self):
        _validate_creature_characteristics(self)
        if not (self.subtype or self.excluded_keywords or self.required_keywords or any(
                n is not None for n in (self.minimum_power, self.maximum_power,
                                        self.minimum_toughness, self.maximum_toughness))):
            raise ValueError("empty creature target filter")


def _validate_creature_characteristics(spec):
    if spec.subtype is not None and spec.subtype.name.startswith("CHOSEN_"):
        raise ValueError("dynamic subtype requires a binding, not a literal creature filter")
    for minimum, maximum in ((spec.minimum_power, spec.maximum_power),
                             (spec.minimum_toughness, spec.maximum_toughness)):
        if any(value is not None and (type(value) is not int or not -32768 <= value <= 32767)
               for value in (minimum, maximum)):
            raise ValueError("creature characteristic bound outside signed 16-bit range")
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError("creature characteristic bounds are reversed")
    if (len(set(spec.required_keywords)) != len(spec.required_keywords)
            or len(set(spec.excluded_keywords)) != len(spec.excluded_keywords)
            or set(spec.required_keywords).intersection(spec.excluded_keywords)):
        raise ValueError("creature keyword requirements are duplicate or contradictory")


class StaticRecipient(Enum):
    SELF = auto()
    OTHER_OWN_CREATURES = auto()
    OWN_CREATURE_SPELLS = auto()
    OWN_ARTIFACT_SPELLS = auto()
    OWN_INSTANT_SORCERY_SPELLS = auto()
    OWN_SPELLS = auto()


@dataclass(frozen=True, slots=True)
class StaticModifier:
    recipient: StaticRecipient
    power: int = 0
    toughness: int = 0
    minimum_life: int = 0
    subtype: CardSubtype | None = None
    required_keywords: tuple[str, ...] = ()
    generic_discount: int = 0
    per_basic_land: ManaType | None = None
    characteristic_defining: bool = False


@dataclass(frozen=True, slots=True)
class ManaProduction:
    color: ManaType
    amount: int = 1
    power_threshold: int = 0
    enhanced_amount: int = 0


@dataclass(frozen=True, slots=True)
class Command:
    op: Op
    amount: int = 0
    toughness: int = 0
    adds_x: bool = False
    duration: Duration | None = None
    layers: tuple[LayerChange, ...] = ()
    condition: Predicate | None = None
    source_amount: SourceCharacteristic | None = None
    type_selector: TypeSelector | None = None
    token: TokenKind | None = None
    group: CreatureGroup | None = None
    grant_keywords: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Program:
    key: str
    commands: tuple[Command, ...]
    target: Target | None = None
    slot: str = "target"
    description: str = ""
    target_range: tuple[int, int] | None = None
    target_maximum_is_x: bool = False
    target_relation: RecipientController = RecipientController.ANY
    target_filter: CreatureTargetFilter | None = None
    blocking_or_blocked: bool = False
    second_target: Target | None = None
    second_target_relation: RecipientController = RecipientController.ANY

    def __post_init__(self):
        if self.target_filter is not None and (
                not isinstance(self.target_filter, CreatureTargetFilter)
                or self.target is not Target.CREATURE or self.target_range is not None
                or any(command.adds_x for command in self.commands)):
            raise ValueError("target filter requires a fixed single battlefield creature target")


@dataclass(frozen=True, slots=True)
class Mode:
    label: str
    program: Program
    condition: Predicate | None = None


class SacrificeKind(Enum):
    CREATURE = auto()
    OTHER_CREATURE = auto()
    SELF = auto()


@dataclass(frozen=True, slots=True)
class PaymentOption:
    mana: str
    life: int = 0
    effect_bonus: int = 0


@dataclass(frozen=True, slots=True)
class Aura:
    power: int = 0
    toughness: int = 0
    grant_keywords: tuple[str, ...] = ()
    restrict_combat: bool = False
    skip_untap: bool = False
    granted_trigger: str | None = None


@dataclass(frozen=True, slots=True)
class Activation:
    mana: str
    program: Program
    tap: bool = False
    sacrifice_subtype: CardSubtype | None = None
    sacrifice_kind: SacrificeKind | None = None
    active_zones: tuple[ZoneType, ...] = (ZoneType.BATTLEFIELD,)
    payment_options: tuple[PaymentOption, ...] = ()


class EventBinding(Enum):
    NONE = auto()
    PLAYER = auto()
    CREATURE = auto()


@dataclass(frozen=True, slots=True)
class Trigger:
    event: Event
    program: Program
    maximum_event_power: int = -1
    required_event_keywords: tuple[str, ...] = ()
    allow_own_entry: bool = False
    own_creature_minimum_power: int = 0
    requires_opponent_life_loss: bool = False
    optional: bool = False
    binding: EventBinding = EventBinding.NONE


@dataclass(frozen=True, slots=True)
class Kicker:
    mana: str
    amount_bonus: int


@dataclass(frozen=True, slots=True)
class RuleCard:
    id: str
    name: str
    mana: str | None
    kind: CardType
    color: ManaType
    oracle: str
    colors: tuple[ManaType, ...] | None = None
    subtypes: tuple[CardSubtype, ...] = ()
    power: int = 0
    toughness: int = 0
    keywords: tuple[str, ...] = ()
    artifact: bool = False
    cast_zones: tuple[ZoneType, ...] = (ZoneType.HAND,)
    program: Program | None = None
    modes: tuple[Mode, ...] = ()
    kicker: Kicker | None = None
    activations: tuple[Activation, ...] = ()
    triggers: tuple[Trigger, ...] = ()
    choice: Choice | None = None
    continuous: tuple[StaticModifier, ...] = ()
    mana_abilities: tuple[ManaProduction, ...] = ()
    enters_tapped: bool = False
    basic_land: bool = False
    token: bool = False
    payment_options: tuple[PaymentOption, ...] = ()
    aura: Aura | None = None
    flash: bool = False
    gain_replacement_bonus: int = 0
    requires_attacker: bool = False
    own_flying_discount: int = 0
    discard_cost: bool = False

    def mode_combinations(self):
        combinations = self.choice.combinations() if self.choice else tuple((i,) for i in range(len(self.modes)))
        if any(not 0 <= mode < len(self.modes) for selected in combinations for mode in selected):
            raise ValueError("unknown mode in composite choice")
        return combinations

    @property
    def printed_colors(self):
        return (self.color,) if self.colors is None else self.colors


# The shared decoder reserves these plus the caller-supplied installed identities.
RULE_CARDS = ()
