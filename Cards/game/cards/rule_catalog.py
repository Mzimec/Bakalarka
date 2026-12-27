"""Immutable card rules consumed by the Python and native catalog adapters."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from itertools import product

from game.enums import CardSubtype, CardType, ManaType, ZoneType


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
class Activation:
    mana: str
    program: Program
    tap: bool = False
    sacrifice_subtype: CardSubtype | None = None
    sacrifice_kind: SacrificeKind | None = None


@dataclass(frozen=True, slots=True)
class Trigger:
    event: Event
    program: Program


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

    def mode_combinations(self):
        combinations = self.choice.combinations() if self.choice else tuple((i,) for i in range(len(self.modes)))
        if any(not 0 <= mode < len(self.modes) for selected in combinations for mode in selected):
            raise ValueError("unknown mode in composite choice")
        return combinations

    @property
    def printed_colors(self):
        return (self.color,) if self.colors is None else self.colors


COUNTERSPELL = RuleCard(
    "counterspell", "Counterspell", "{U}{U}", CardType.INSTANT, ManaType.BLUE,
    "Counter target spell.", program=Program("counterspell", (Command(Op.COUNTER),), Target.SPELL),
)
OPT = RuleCard(
    "opt", "Opt", "{U}", CardType.INSTANT, ManaType.BLUE, "Scry 1.\nDraw a card.",
    program=Program("opt", (Command(Op.SCRY, 1), Command(Op.DRAW, 1)), description="Scry 1, then draw a card."),
)
SUPREME_VERDICT = RuleCard(
    "supreme_verdict", "Supreme Verdict", "{1}{W}{W}{U}", CardType.SORCERY, ManaType.WHITE,
    "This spell can't be countered.\nDestroy all creatures.",
    colors=(ManaType.WHITE, ManaType.BLUE), keywords=("can't be countered",),
    program=Program("supreme_verdict", (Command(Op.DESTROY_ALL_CREATURES),)),
)


# Append to this tuple to keep existing native card IDs stable.
APPENDED_RULE_CARDS = (
    RuleCard(
        "mutagenic_growth", "Mutagenic Growth", "{G/P}", CardType.INSTANT, ManaType.GREEN,
        "Target creature gets +2/+2 until end of turn.",
        program=Program("mutagenic_growth", (Command(Op.ADJUST_STATS, 2, 2, duration=Duration.UNTIL_CLEANUP),),
                        Target.CREATURE),
    ),
    RuleCard(
        "boros_recruit", "Boros Recruit", "{R/W}", CardType.CREATURE, ManaType.RED, "First strike.",
        colors=(ManaType.RED, ManaType.WHITE), subtypes=(CardSubtype.GOBLIN, CardSubtype.SOLDIER),
        power=1, toughness=1, keywords=("first strike",),
    ),
    RuleCard(
        "blaze", "Blaze", "{X}{R}", CardType.SORCERY, ManaType.RED, "Blaze deals X damage to any target.",
        program=Program("blaze_damage", (Command(Op.DAMAGE, adds_x=True),), Target.ANY_DAMAGEABLE),
    ),
    RuleCard(
        "burst_lightning", "Burst Lightning", "{R}", CardType.INSTANT, ManaType.RED,
        "Kicker {4}\nBurst Lightning deals 2 damage to any target. If this spell was kicked, it deals 4 damage instead.",
        program=Program("burst_lightning", (Command(Op.DAMAGE, 2),), Target.ANY_DAMAGEABLE),
        kicker=Kicker("{4}", 2),
    ),
    RuleCard(
        "return_to_nature", "Return to Nature", "{1}{G}", CardType.INSTANT, ManaType.GREEN,
        "Choose one - Destroy target artifact. Destroy target enchantment. Exile target card from a graveyard.",
        modes=(
            Mode("destroy artifact", Program("destroy_artifact", (Command(Op.DESTROY),), Target.ARTIFACT, "artifact")),
            Mode("destroy enchantment", Program("destroy_enchantment", (Command(Op.DESTROY),),
                                               Target.ENCHANTMENT, "enchantment")),
            Mode("exile card from a graveyard", Program("exile_graveyard_card", (Command(Op.EXILE),),
                                                        Target.GRAVEYARD_CARD, "graveyard_card")),
        ),
    ),
    RuleCard(
        "ornithopter", "Ornithopter", "{0}", CardType.CREATURE, ManaType.COLORLESS, "Flying.",
        colors=(), subtypes=(CardSubtype.THOPTER,), toughness=2, keywords=("flying",), artifact=True,
    ),
    RuleCard(
        "moltensteel_dragon", "Moltensteel Dragon", "{4}{R/P}{R/P}", CardType.CREATURE, ManaType.RED,
        "Flying. {R/P}: Moltensteel Dragon gets +1/+0 until end of turn.",
        subtypes=(CardSubtype.DRAGON,), power=4, toughness=4, keywords=("flying",), artifact=True,
        activations=(Activation("{R/P}", Program("moltensteel_pump",
                     (Command(Op.ADJUST_STATS, 1, duration=Duration.UNTIL_CLEANUP),))),),
    ),
    RuleCard(
        "misthollow_griffin", "Misthollow Griffin", "{2}{U}{U}", CardType.CREATURE, ManaType.BLUE,
        "Flying. You may cast Misthollow Griffin from exile.",
        subtypes=(CardSubtype.GRIFFIN,), power=3, toughness=3, keywords=("flying",),
        cast_zones=(ZoneType.HAND, ZoneType.EXILE),
    ),
    RuleCard(
        "elvish_visionary", "Elvish Visionary", "{1}{G}", CardType.CREATURE, ManaType.GREEN,
        "When Elvish Visionary enters, draw a card.",
        subtypes=(CardSubtype.ELF, CardSubtype.SHAMAN), power=1, toughness=1,
        triggers=(Trigger(Event.SELF_ENTERS, Program("visionary_draw", (Command(Op.DRAW, 1),))),),
    ),
    RuleCard(
        "layer_ritual", "Layer Ritual", "{1}{B}", CardType.INSTANT, ManaType.BLACK,
        "Change a creature's characteristics. Then choose a conditional strike or a recovery.",
        modes=(
            Mode("reshape", Program("ritual_reshape", (Command(Op.APPLY_LAYERS, duration=Duration.UNTIL_CLEANUP,
                layers=(
                    LayerChange(CharacteristicLayer.KEYWORD, grant=("lifelink",), remove=("flying",)),
                    LayerChange(CharacteristicLayer.SET_PT, 2, 4),
                    LayerChange(CharacteristicLayer.ADD_PT, 1, 0, depends_on=(1,)),
                    LayerChange(CharacteristicLayer.MULTIPLY_PT, 2, 1, tag=1),
                    LayerChange(CharacteristicLayer.SWITCH_PT),
                )),), Target.CREATURE, "reshaped")),
            Mode("strike", Program("ritual_strike", (Command(Op.DAMAGE, 1,
                condition=Predicate(PredicateOp.ANY, (
                    Predicate.compare(PredicateField.TARGET_POWER, Comparison.AT_LEAST, 4),
                    Predicate(PredicateOp.NEGATE, (
                        Predicate.compare(PredicateField.OPPONENT_LIFE, Comparison.AT_LEAST, 15),
                    )),
                ))),), Target.CREATURE, "struck")),
            Mode("recover", Program("ritual_recover", (Command(Op.GAIN_LIFE, 2),)),
                Predicate(PredicateOp.ALL, (
                    Predicate.compare(PredicateField.CONTROLLER_LIFE, Comparison.AT_MOST, 12),
                    Predicate.compare(PredicateField.TURN, Comparison.AT_LEAST, 2),
                ))),
        ),
        choice=Choice((0, Choice((1, 2), choose_one=True))),
    ),
    RuleCard(
        "echo_warden", "Echo Warden", "{2}{B}", CardType.CREATURE, ManaType.BLACK,
        "Flying. When this creature dies, gain life equal to its power.",
        power=2, toughness=2, keywords=("flying",),
        triggers=(Trigger(Event.SELF_DIES, Program("echo_warden_dies", (Command(Op.GAIN_LIFE, source_amount=SourceCharacteristic.POWER),))),),
    ),
    RuleCard(
        "echo_keeper", "Echo Keeper", "{2}{B}", CardType.CREATURE, ManaType.BLACK,
        "When this creature dies, gain life equal to its toughness and the number of its +1/+1 counters.",
        power=1, toughness=3,
        triggers=(Trigger(Event.SELF_DIES, Program("echo_keeper_dies", (
            Command(Op.GAIN_LIFE, source_amount=SourceCharacteristic.TOUGHNESS),
            Command(Op.GAIN_LIFE, source_amount=SourceCharacteristic.COUNTERS),
        ))),),
    ),
    RuleCard(
        "borrowed_silence", "Borrowed Silence", "{B}", CardType.INSTANT, ManaType.BLACK,
        "Gain control of target creature and it loses all abilities until end of turn.",
        program=Program("borrowed_silence", (Command(Op.APPLY_LAYERS, duration=Duration.UNTIL_CLEANUP,
            layers=(LayerChange(CharacteristicLayer.CONTROL), LayerChange(CharacteristicLayer.SUPPRESS_ABILITIES))),
        ), Target.CREATURE),
    ),
    RuleCard(
        "second_shape", "Second Shape", "{G}", CardType.INSTANT, ManaType.GREEN,
        "Target permanent becomes a 3/3 artifact creature in addition to its other types until end of turn.",
        program=Program("second_shape", (Command(Op.APPLY_LAYERS, duration=Duration.UNTIL_CLEANUP,
            layers=(
                LayerChange(CharacteristicLayer.TYPE, add_types=(CardType.CREATURE, CardType.ARTIFACT)),
                LayerChange(CharacteristicLayer.SET_PT, 3, 3),
            )),), Target.BATTLEFIELD_PERMANENT),
    ),
    RuleCard(
        "quiet_form", "Quiet Form", "{U}", CardType.INSTANT, ManaType.BLUE,
        "Target permanent loses the creature type and becomes an enchantment until end of turn.",
        program=Program("quiet_form", (Command(Op.APPLY_LAYERS, duration=Duration.UNTIL_CLEANUP,
            layers=(LayerChange(CharacteristicLayer.TYPE, add_types=(CardType.ENCHANTMENT,),
                                remove_types=(CardType.CREATURE,)),)),), Target.BATTLEFIELD_PERMANENT),
    ),
    RuleCard(
        "ground_charter", "Ground Charter", "{G}", CardType.INSTANT, ManaType.GREEN,
        "Artifacts you control are also lands until end of turn.",
        program=Program("ground_charter", (Command(Op.APPLY_LAYERS, duration=Duration.UNTIL_CLEANUP,
            layers=(LayerChange(CharacteristicLayer.TYPE, add_types=(CardType.LAND,)),),
            type_selector=TypeSelector((CardType.ARTIFACT,), controller=RecipientController.OWN)),)),
    ),
    RuleCard(
        "forge_charter", "Forge Charter", "{G}", CardType.INSTANT, ManaType.GREEN,
        "Creatures are also artifacts until end of turn.",
        program=Program("forge_charter", (Command(Op.APPLY_LAYERS, duration=Duration.UNTIL_CLEANUP,
            layers=(LayerChange(CharacteristicLayer.TYPE, add_types=(CardType.ARTIFACT,)),),
            type_selector=TypeSelector((CardType.CREATURE,))),)),
    ),
    RuleCard(
        "fourfold_signal", "Fourfold Signal", "{R}", CardType.INSTANT, ManaType.RED,
        "Deal 1 damage to each of four independently chosen targets.",
        modes=tuple(
            Mode(f"Signal {index}", Program(f"signal_{index}", (Command(Op.DAMAGE, 1),),
                                           Target.ANY_DAMAGEABLE, f"signal_{index}"))
            for index in range(4)
        ),
        choice=Choice((0, 1, 2, 3)),
    ),
    RuleCard(
        "rally_the_line", "Rally the Line", "{X}{G}", CardType.INSTANT, ManaType.GREEN,
        "Up to X target creatures each get +1/+1 until end of turn.",
        program=Program("rally_the_line", (
            Command(Op.ADJUST_STATS, 1, toughness=1, duration=Duration.UNTIL_CLEANUP),
        ), Target.CREATURE, target_range=(0, 256), target_maximum_is_x=True),
    ),
)

RULE_CARDS = (COUNTERSPELL, OPT, SUPREME_VERDICT, *APPENDED_RULE_CARDS)
