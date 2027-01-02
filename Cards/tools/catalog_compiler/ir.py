"""Data-only rule IR extracted from the C34 reference compiler. No gameplay imports."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from itertools import product

from .vocabulary import CardSubtype, CardType, ManaType, ZoneType

# Native lowering does not yet retain damage-source LKI after source-removal
# costs. Apply that runtime gate even to older authored schema versions.
REQUIRE_DAMAGE_SOURCE_LKI = True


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
    RETURN_CREATURE_TO_BATTLEFIELD = auto()
    MILL = auto()
    DRAIN_LIFE = auto()
    RETURN_LANDS = auto()
    RETURN_DEAD_SOURCE = auto()
    RETURN_SELF = auto()
    RETURN_BATTLEFIELD_SOURCE = auto()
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
    FIGHT_BETWEEN_TARGETS = auto()
    TAP_ATTACHED = auto()
    LOSE_LIFE = auto()
    TAP = auto()
    UNTAP = auto()
    UNTAP_GROUP = auto()
    SURVEIL = auto()
    DISCARD = auto()
    SHUFFLE_LIBRARY = auto()
    SACRIFICE_SOURCE = auto()
    STORE_SCALAR = auto()
    SEARCH_LIBRARY = auto()
    COUNTER_OR_TOKEN = auto()


class PlayerRecipient(Enum):
    CONTROLLER = auto()
    OPPONENT = auto()
    BOUND_PLAYER = auto()
    BOTH = auto()
    ACTIVE_PLAYER = auto()


PLAYER_OPS = frozenset((Op.DRAW, Op.GAIN_LIFE, Op.LOSE_LIFE, Op.MILL))


def is_player_command(command):
    return command.op in PLAYER_OPS or (command.op is Op.DAMAGE and command.player is not None)


def player_recipient(command, target):
    """Effective receiver; the old DRAW with a player slot remains targeted."""
    return command.player or (PlayerRecipient.BOUND_PLAYER
        if command.op is Op.DRAW and target is Target.PLAYER else PlayerRecipient.CONTROLLER)


class TokenKind(Enum):
    GOBLIN = auto()
    SPIRIT = auto()
    CAT = auto()


@dataclass(frozen=True, slots=True)
class TokenReference:
    """A stable authored token identity; its definition is bound by the catalog linker."""
    id: str
    definition: RuleCard | None = None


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
    SPELL_CAST = auto()
    LAND_ENTERS = auto()
    BEGIN_COMBAT = auto()
    CARD_DRAWN = auto()
    LIFE_CHANGED = auto()
    SELF_TARGETED = auto()
    GRAVEYARD_LEAVES = auto()
    SELF_COUNTERS_ADDED = auto()
    SELF_TAPPED = auto()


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
    CONTROLLER_TURN = auto()
    OPPONENT_LOST_LIFE = auto()
    CARD_COUNT = auto()
    SOURCE_COUNTERS = auto()
    SOURCE_ATTACKING = auto()
    CONTROLLER_ATTACKED = auto()
    CREATURE_DIED = auto()
    CONTROLLER_LIFE_CHANGED = auto()
    CONTROLLER_CAST_SPELL = auto()
    TARGET_LIFE = auto()
    CONTROLLER_LIFE_GAINED_AMOUNT = auto()
    CONTROLLER_LIFE_LOST_AMOUNT = auto()
    OPPONENT_LIFE_GAINED_AMOUNT = auto()
    OPPONENT_LIFE_LOST_AMOUNT = auto()
    CARD_POWER_SUM = auto()
    SCALAR_RESULT = auto()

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


class RecipientController(Enum):
    ANY = auto()
    OWN = auto()
    OPPOSING = auto()


@dataclass(frozen=True, slots=True)
class CountSelector:
    zone: ZoneType = ZoneType.BATTLEFIELD
    relation: RecipientController = RecipientController.OWN
    kinds: tuple[CardType, ...] = ()
    subtype: CardSubtype | None = None
    minimum_power: int | None = None
    has_counter: bool = False
    exclude_source: bool = False
    colors: tuple[ManaType, ...] = ()
    token: bool | None = None
    excluded_kinds: tuple[CardType, ...] = ()
    attacking: bool = False
    any_subtypes: tuple[CardSubtype, ...] = ()


@dataclass(frozen=True, slots=True)
class Predicate:
    op: PredicateOp
    children: tuple[Predicate, ...] = ()
    field: PredicateField = PredicateField.CONTROLLER_LIFE
    comparison: Comparison = Comparison.EQUAL
    value: int = 0
    count: CountSelector | None = None
    result_slot: int = -1

    def __post_init__(self):
        if self.op is PredicateOp.COMPARE and self.children:
            raise ValueError("a comparison cannot have children")
        if self.op is PredicateOp.NEGATE and len(self.children) != 1:
            raise ValueError("negation requires one operand")

    @classmethod
    def compare(cls, field, comparison, value, *, count=None, result_slot=-1):
        return cls(PredicateOp.COMPARE, field=field, comparison=comparison, value=value, count=count, result_slot=result_slot)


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
    attacking: bool = False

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
    OWN_CREATURES = auto()
    OPPOSING_CREATURES = auto()
    ALL_CREATURES = auto()
    ALL_OTHER_CREATURES = auto()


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
    condition: Predicate | None = None
    any_subtypes: tuple[CardSubtype, ...] = ()
    grant_keywords: tuple[str, ...] = ()
    any_colors: tuple[ManaType, ...] = ()


@dataclass(frozen=True, slots=True)
class ManaProduction:
    color: ManaType
    amount: int = 1
    power_threshold: int = 0
    enhanced_amount: int = 0
    sacrifice_self: bool = False


@dataclass(frozen=True, slots=True)
class ScalarExpr:
    kind: str
    count: CountSelector | None = None
    multiplier: int = 1
    condition: Predicate | None = None
    when_true: int = 0
    when_false: int = 0
    minimum_zero: bool = False
    slot: int = -1


@dataclass(frozen=True, slots=True)
class LibrarySearch:
    kinds: tuple[CardType, ...] = ()
    subtypes: tuple[CardSubtype, ...] = ()
    basic: bool = False
    basic_or_subtype: bool = False
    minimum_mana_value: int = -1
    maximum_mana_value: int = -1
    minimum: int = 0
    maximum: int = 1
    destination: str = "HAND"
    reveal: bool = False
    tapped: bool = False
    optional: bool = False
    look_count: int = 0
    remaining_destination: str = "ABSENT"
    remaining_bottom_random: bool = False
    types_or_subtypes: bool = False
    post_untap_minimum_lands: int = 0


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
    token: TokenKind | TokenReference | None = None
    group: CreatureGroup | None = None
    grant_keywords: tuple[str, ...] = ()
    player: PlayerRecipient | None = None
    amount_expr: ScalarExpr | None = None
    toughness_expr: ScalarExpr | None = None
    result_slot: int = -1
    search: LibrarySearch | None = None
    delay: str | None = None
    use_second_target: bool = False


@dataclass(frozen=True, slots=True)
class TargetAlternative:
    """One conjunction of type and live creature characteristics."""
    kinds: tuple[CardType, ...]
    creature_filter: CreatureTargetFilter | None = None

    def __post_init__(self):
        if not self.kinds or len(set(self.kinds)) != len(self.kinds) or not set(self.kinds) <= {
                CardType.CREATURE, CardType.ARTIFACT, CardType.ENCHANTMENT, CardType.LAND}:
            raise ValueError("invalid battlefield target alternative")
        if self.creature_filter is not None and (self.kinds != (CardType.CREATURE,)
                or not isinstance(self.creature_filter, CreatureTargetFilter)):
            raise ValueError("alternative creature characteristics require creature kind")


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
    target_kinds: tuple[CardType, ...] = ()
    target_excluded_kinds: tuple[CardType, ...] = ()
    target_exclude_source: bool = False
    target_minimum_mana_value: int | None = None
    target_maximum_mana_value: int | None = None
    target_any_subtypes: tuple[CardSubtype, ...] = ()
    target_excluded_subtypes: tuple[CardSubtype, ...] = ()
    target_attacking_or_blocking: bool = False
    target_optional: bool = False
    target_alternatives: tuple[TargetAlternative, ...] = ()
    target_any_colors: tuple[ManaType, ...] = ()
    second_target_optional: bool = False
    distinct_targets: bool = False

    def __post_init__(self):
        if self.target_alternatives and (self.target is not Target.BATTLEFIELD_PERMANENT
                or self.target_range is not None or not all(isinstance(a, TargetAlternative) for a in self.target_alternatives)):
            raise ValueError("target alternatives require a single battlefield permanent binding")
        if self.target_any_colors and (self.target is not Target.SPELL
                or len(set(self.target_any_colors)) != len(self.target_any_colors)
                or not set(self.target_any_colors) <= {ManaType.WHITE, ManaType.BLUE, ManaType.BLACK, ManaType.RED, ManaType.GREEN}):
            raise ValueError("color predicate requires a spell and explicit colored values")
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
    sorcery: bool = False
    exile_self: bool = False
    life_cost: int = 0


class EventBinding(Enum):
    NONE = auto()
    PLAYER = auto()
    CREATURE = auto()


@dataclass(frozen=True, slots=True)
class TriggerFilter:
    controller: RecipientController = RecipientController.OWN
    active_player: RecipientController = RecipientController.ANY
    kinds: tuple[CardType, ...] = ()
    excluded_kinds: tuple[CardType, ...] = ()
    subtype: CardSubtype | None = None
    excluded_subtype: CardSubtype | None = None
    minimum_power: int = -1
    nontoken: bool = False
    occurrence: int = 0
    any_colors: tuple[ManaType, ...] = ()
    minimum_count: int = 0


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
    filter: TriggerFilter | None = None
    condition: Predicate | None = None
    once_per_turn: bool = False


@dataclass(frozen=True, slots=True)
class Kicker:
    mana: str
    amount_bonus: int


@dataclass(frozen=True, slots=True)
class CastDiscount:
    amount: int
    condition: Predicate | None = None
    selectors: tuple[CountSelector, ...] = ()
    sum_power: bool = False


@dataclass(frozen=True, slots=True)
class EntryRule:
    tapped: bool = False
    plus_counters: int = 0
    condition: Predicate | None = None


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
    cast_discounts: tuple[CastDiscount, ...] = ()
    entry_rules: tuple[EntryRule, ...] = ()
    legendary: bool = False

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


SCALAR_FRAME_CAPACITY = 8
# Only operations which cannot suspend a resolution are admitted. A local
# frame is recreated on replacement replay and never needs position storage.
SCALAR_FRAME_OPS = frozenset({
    Op.STORE_SCALAR, Op.DRAW, Op.GAIN_LIFE, Op.MILL, Op.LOSE_LIFE, Op.DAMAGE,
    Op.PLUS_COUNTER, Op.CREATE_TOKENS, Op.COUNTER_GROUP, Op.DAMAGE_GROUP,
    Op.ADJUST_STATS, Op.MODIFY_GROUP, Op.DESTROY_GROUP, Op.DESTROY_ALL_CREATURES,
    Op.TAP, Op.UNTAP, Op.TAP_GROUP, Op.UNTAP_GROUP, Op.SHUFFLE_LIBRARY,
})


# Shape rules are independent of the runtime's local storage. Both backends
# must reject irrelevant operands rather than silently dropping their metadata.
SCALAR_KINDS = frozenset({
    "count", "distinct_mana_values", "source_power", "target_power", "target_toughness",
    "source_counters", "conditional", "result", "payment_x",
})
SCALAR_OPERAND_OPS = frozenset({
    Op.STORE_SCALAR, Op.DRAW, Op.GAIN_LIFE, Op.MILL, Op.LOSE_LIFE, Op.DAMAGE,
    Op.PLUS_COUNTER, Op.CREATE_TOKENS, Op.COUNTER_GROUP, Op.DAMAGE_GROUP,
    Op.ADJUST_STATS, Op.MODIFY_GROUP,
})
SCALAR_STAT_OPS = frozenset({Op.ADJUST_STATS, Op.MODIFY_GROUP})
# Only effects with a precisely defined observed scalar result are admitted.
SCALAR_RESULT_OPS = frozenset({Op.DRAW, Op.LOSE_LIFE})


def predicate_result_slots(predicate):
    if predicate is None:
        return ()
    own = ()
    if predicate.field is PredicateField.SCALAR_RESULT:
        if predicate.op is not PredicateOp.COMPARE or type(predicate.result_slot) is not int or not 0 <= predicate.result_slot < SCALAR_FRAME_CAPACITY:
            raise ValueError("invalid predicate result slot")
        own=(predicate.result_slot,)
    elif predicate.result_slot != -1:
        raise ValueError("unexpected predicate result slot")
    return own + tuple(slot for child in predicate.children for slot in predicate_result_slots(child))


def command_result_reads(c):
    for slot in predicate_result_slots(c.condition):
        yield slot, "condition"
    for operand in ("amount_expr", "toughness_expr"):
        expr=getattr(c,operand)
        if expr is not None:
            if expr.kind=="result":
                yield expr.slot,operand
            for slot in predicate_result_slots(expr.condition):
                yield slot,operand+".condition"


@dataclass(frozen=True, slots=True)
class ScalarUse:
    command_index: int
    operand: str


@dataclass(frozen=True, slots=True)
class ScalarBinding:
    slot: int
    producer_index: int
    readers: tuple[ScalarUse, ...]


def validate_scalar_expr(expr):
    """Validate the tagged scalar union before either code generator uses it."""
    if not isinstance(expr, ScalarExpr) or type(expr.kind) is not str or expr.kind not in SCALAR_KINDS:
        raise ValueError("unsupported scalar kind")
    if type(expr.multiplier) is not int or not 1 <= expr.multiplier <= 16:
        raise ValueError("scalar multiplier must be an integer in [1, 16]")
    if type(expr.minimum_zero) is not bool:
        raise ValueError("scalar minimum_zero must be boolean")
    if expr.kind in ("count", "distinct_mana_values"):
        if not isinstance(expr.count, CountSelector):
            raise ValueError("scalar count selector is required")
    elif expr.count is not None:
        raise ValueError("unexpected scalar count selector")
    if expr.kind == "conditional":
        if not isinstance(expr.condition, Predicate):
            raise ValueError("scalar condition is required")
        if any(type(v) is not int or not -127 <= v <= 127 for v in (expr.when_true, expr.when_false)):
            raise ValueError("conditional payload must contain bounded integers")
    elif (expr.condition is not None or any(type(v) is not int or v != 0
                                            for v in (expr.when_true, expr.when_false))):
        raise ValueError("unexpected conditional scalar condition or branch payload")
    if type(expr.slot) is not int:
        raise ValueError("invalid scalar result slot type")
    if expr.kind == "result":
        if not 0 <= expr.slot < SCALAR_FRAME_CAPACITY:
            raise ValueError("invalid scalar result slot")
    elif expr.slot != -1:
        raise ValueError("unexpected scalar result slot")


def validate_scalar_frame(commands, target, role):
    """Validate scalar operands and return an immutable dependency plan.

    Every local has exactly one unconditional producer, at least one later read,
    and a synchronous lifetime. Even a program WITHOUT locals has its operand
    shapes checked; malformed direct IR must not go unnoticed by either backend.
    """
    commands = tuple(commands)
    has_frame = False
    for index, c in enumerate(commands):
        at = f"command[{index}]"
        if type(c.result_slot) is not int:
            raise ValueError(f"{at}: invalid result slot type")
        if c.result_slot != -1 and c.op not in SCALAR_RESULT_OPS | {Op.STORE_SCALAR}:
            raise ValueError(f"{at}: result slot requires a supported producer")
        has_frame |= c.result_slot != -1 or c.op is Op.STORE_SCALAR
        has_frame |= bool(predicate_result_slots(c.condition))
        for operand, constant in (("amount_expr", c.amount), ("toughness_expr", c.toughness)):
            expr = getattr(c, operand)
            if expr is None:
                continue
            try:
                validate_scalar_expr(expr)
            except ValueError as exc:
                raise ValueError(f"{at}.{operand}: {exc}") from exc
            has_frame |= expr.kind == "result" or bool(predicate_result_slots(expr.condition))
            if c.op not in SCALAR_OPERAND_OPS or (operand == "toughness_expr" and c.op not in SCALAR_STAT_OPS):
                raise ValueError(f"{at}.{operand}: dynamic scalar unsupported for operation")
            if constant != 0 or c.adds_x or c.source_amount is not None:
                raise ValueError(f"{at}.{operand}: conflicting constant or other amount source")
            if expr.kind in ("target_power","target_toughness") and getattr(target, "name", target) != "CREATURE":
                raise ValueError(f"{at}.{operand}: target stat requires creature binding")
            if (expr.kind == "conditional" and c.op not in SCALAR_STAT_OPS
                    and min(expr.when_true, expr.when_false) < 0):
                raise ValueError(f"{at}.{operand}: negative nonstat scalar")
    if any(e and e.kind=="payment_x" for c in commands for e in (c.amount_expr,c.toughness_expr)):
        safe=SCALAR_OPERAND_OPS | {Op.FIGHT_BETWEEN_TARGETS,Op.CREATURE_DEALS_DAMAGE,Op.TAP,Op.UNTAP,Op.DESTROY,Op.EXILE}
        if role!="spell" or any(c.op not in safe or c.adds_x or (c.group and c.group.bound_player) for c in commands):
            raise ValueError("payment scalar requires synchronous spell execution")
    if not has_frame:
        return ()
    if role not in ("spell", "trigger", "activation"):
        raise ValueError("stored scalars require a synchronous nonmodal program")

    producers = {}
    readers = {}
    for index, c in enumerate(commands):
        at = f"command[{index}]"
        if c.op not in SCALAR_FRAME_OPS or c.adds_x or c.source_amount or (c.group and c.group.bound_player):
            raise ValueError(f"{at}: stored scalars cannot cross a choice or use a dynamic binding")
        for slot, operand in command_result_reads(c):
            if slot not in producers:
                raise ValueError(f"{at}.{operand}: scalar result read before store (slot {slot})")
            readers[slot].append(ScalarUse(index, operand))
        if c.op is Op.STORE_SCALAR:
            if (not 0 <= c.result_slot < SCALAR_FRAME_CAPACITY
                    or c.result_slot in producers or c.condition or not c.amount_expr
                    or c.amount_expr.kind not in ("count", "distinct_mana_values", "conditional")
                    or c.toughness_expr or c.amount or c.toughness or c.player or c.group or c.token
                    or c.duration or c.layers or c.type_selector or c.grant_keywords or c.search is not None
                    or c.delay is not None):
                raise ValueError(f"{at}: invalid or duplicate scalar store (slot {c.result_slot})")
            producers[c.result_slot] = index
            readers[c.result_slot] = []
        elif c.result_slot != -1:
            if (not 0 <= c.result_slot < SCALAR_FRAME_CAPACITY or c.result_slot in producers
                    or c.player is PlayerRecipient.BOTH or c.source_amount or c.adds_x or c.toughness_expr
                    or c.group or c.token or c.duration or c.layers or c.type_selector or c.grant_keywords or c.search or c.delay
                    or c.amount < 0):
                raise ValueError(f"{at}: invalid or duplicate effect result slot")
            producers[c.result_slot]=index
            readers[c.result_slot]=[]

    for slot, i in producers.items():
        if not readers[slot]:
            raise ValueError(f"command[{i}]: unused stored scalar (slot {slot})")
    return tuple(ScalarBinding(slot, producers[slot], tuple(readers[slot])) for slot in sorted(producers))


def validate_scalar_program(program, role):
    """Match the decoder's fixed-binding contract for directly supplied IR."""
    bindings = validate_scalar_frame(program.commands, program.target, role)
    if bindings or any(c.amount_expr is not None or c.toughness_expr is not None for c in program.commands):
        if (role == "mode" or program.target_optional or (program.second_target is not None and (bindings or any(e.kind not in ("target_power","target_toughness","payment_x") for c in program.commands for e in (c.amount_expr,c.toughness_expr) if e)))
                or program.target_range is not None or program.target_maximum_is_x):
            raise ValueError("scalar program requires ordinary fixed bindings")
    if program.second_target is not None:
        dual={Op.FIGHT_BETWEEN_TARGETS,Op.CREATURE_DEALS_DAMAGE}
        bound={Op.ADJUST_STATS,Op.PLUS_COUNTER,Op.TAP,Op.UNTAP,Op.DESTROY,Op.EXILE}
        if (role!="spell" or program.target is not Target.CREATURE or program.second_target is not Target.CREATURE or program.target_optional or program.target_range is not None
                or any(c.op not in dual|bound or c.condition or c.adds_x or c.source_amount or c.result_slot!=-1 or c.player or (c.op in dual and c.use_second_target) for c in program.commands)
                or not any(c.op in dual or not c.use_second_target for c in program.commands)
                or not any(c.op in dual or c.use_second_target for c in program.commands)):
            raise ValueError("fixed pair requires synchronous operations with explicit binding usage")
    elif program.second_target_optional or program.distinct_targets or any(c.use_second_target or c.op in (Op.FIGHT_BETWEEN_TARGETS,Op.CREATURE_DEALS_DAMAGE) for c in program.commands):
        raise ValueError("two creature bindings required")
    return bindings
