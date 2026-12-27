"""Lower shared card rules to static native card data."""

from argparse import ArgumentParser
from dataclasses import dataclass, replace
from json import dumps
import re

from native import generated_catalog_dir
from game.cards.rule_catalog import (
    APPENDED_RULE_CARDS, RULE_CARDS, CharacteristicLayer, Duration, Event, Op, PredicateOp, Target, TokenKind, RecipientController, SacrificeKind, CreatureGroup, StaticModifier, StaticRecipient, ManaProduction,
)
from game.enums import CardSubtype, CardType, ManaType, ZoneType
from game.mana.mana_value import ALL_MANA, ImmutableManaValue, VariableSymbol


COLORS = (ManaType.WHITE, ManaType.BLUE, ManaType.BLACK, ManaType.RED, ManaType.GREEN)
CAST_ZONES = {ZoneType.HAND: "hand", ZoneType.GRAVEYARD: "graveyard", ZoneType.EXILE: "exile"}
TARGETS = {
    None: "Target::none",
    Target.ANY_DAMAGEABLE: "Target::player_or_creature",
    Target.CREATURE: "Target::creature",
    Target.SPELL: "Target::spell",
    Target.ARTIFACT: "Target::artifact",
    Target.ENCHANTMENT: "Target::enchantment",
    Target.GRAVEYARD_CARD: "TargetSpec{Target::card, Relation::any, -1, false, Zone::graveyard}",
    Target.BATTLEFIELD_PERMANENT: "Target::card",
    Target.PLAYER: "Target::player",
}
KEYWORDS = {name.replace("_", " "): name for name in (
    "flying", "reach", "vigilance", "haste", "first_strike", "double_strike", "deathtouch",
    "trample", "lifelink", "defender", "unblockable", "indestructible", "hexproof",
)}
KEYWORDS.update({"can't be blocked": "unblockable", "can't block": "cant_block", "must be blocked by all": "forced_block"})
SUBTYPES = {subtype: subtype.name.lower() for subtype in (
    CardSubtype.GOBLIN, CardSubtype.SOLDIER, CardSubtype.THOPTER, CardSubtype.DRAGON, CardSubtype.GRIFFIN,
    CardSubtype.ELF, CardSubtype.SHAMAN,
)}


@dataclass(frozen=True)
class ManaForm:
    colored: tuple[int, ...]
    generic: int
    life: int
    per_x: int

    def initializer(self, color):
        main = COLORS.index(color)
        extras = list(self.colored)
        extras[main] = 0
        fields = [f"Color::{color.name.lower()}", self.colored[main], self.generic]
        if any(extras):
            fields.append(braces(extras))
        return braces(fields)


def braces(values):
    return "{" + ", ".join(map(str, values)) + "}"


def mana_forms(text, preferred):
    cost = ImmutableManaValue(text)
    per_x = sum(count for symbol, count in cost.items() if isinstance(symbol, VariableSymbol))
    forms = set()
    for requirements, life in cost.payment_options():
        generic = requirements.get(ALL_MANA, 0)
        payments_for_requirement = {(0,) * len(COLORS)}
        for allowed, count in requirements.items():
            if allowed == ALL_MANA:
                continue
            if not allowed or not allowed.issubset(COLORS):
                kinds = ", ".join(sorted(color.name for color in allowed))
                raise ValueError(f"unsupported mana requirement in {text!r}: {kinds}")
            indices = tuple(i for i, color in enumerate(COLORS) if color in allowed)
            for _ in range(count):
                payments_for_requirement = {
                    row[:i] + (row[i] + 1,) + row[i + 1:]
                    for row in payments_for_requirement for i in indices
                }
                if len(payments_for_requirement) > 32:
                    raise ValueError(f"more than 32 native payment forms for {text!r}")
        for counts in payments_for_requirement:
            if max(counts) > 255 or generic > 255 or life > 255 or generic + 2047 * per_x > 65535:
                raise ValueError(f"mana requirement outside native limits: {text!r}")
            forms.add(ManaForm(counts, generic, life, per_x))
            if len(forms) > 32:
                raise ValueError(f"more than 32 native payment forms for {text!r}")
    # Preserve the preferred color as the first choice for a simple hybrid price.
    main = COLORS.index(preferred)
    return sorted(forms, key=lambda form: (form.life, -form.colored[main], form.generic, form.colored))


def payments(name, forms, color):
    rows = (braces((form.initializer(color), form.life, form.per_x, bonus)) for form, bonus in forms)
    return f"inline constexpr PaymentForm {name}[]{braces(rows)};"


def predicate_literal(rule, name, output, *, allow_target):
    if not rule:
        return "nullptr"
    if rule.op is PredicateOp.COMPARE:
        if rule.field.needs_target and not allow_target:
            raise ValueError("a mode condition cannot read an unbound target")
        if not -2**31 <= rule.value < 2**31:
            raise ValueError("comparison outside native integer range")
        value = (f"PredicateOp::compare, PredicateField::{rule.field.name.lower()}, "
                 f"Comparison::{rule.comparison.name.lower()}, {rule.value}")
    else:
        children = [predicate_literal(child, f"{name}_{i}", output, allow_target=allow_target)[1:]
                    for i, child in enumerate(rule.children)]
        if children:
            output.append(f"inline constexpr RulePredicate {name}_children[]{braces(children)};")
        value = f".op = PredicateOp::{rule.op.name.lower()}"
        if children:
            value += f", .children = {name}_children"
    output.append(f"inline constexpr RulePredicate {name}{{{value}}};")
    return "&" + name


PERMANENT_TYPES = {kind: kind.name.lower() + "_type" for kind in (
    CardType.CREATURE, CardType.LAND, CardType.ARTIFACT, CardType.ENCHANTMENT,
)}


def layer_literal(step, name, output):
    if step.duration is not Duration.UNTIL_CLEANUP or not 0 < len(step.layers) <= 16:
        raise ValueError("expected 1–16 layer changes until cleanup")
    rows = []
    tags = {change.tag for change in step.layers if change.tag}
    if len(tags) != sum(bool(change.tag) for change in step.layers) or any(not 1 <= tag <= 32 for tag in tags):
        raise ValueError("layer tags must be unique and in the range 1–32")
    if any(not set(change.depends_on) <= tags for change in step.layers):
        raise ValueError("a layer dependency must name a change in the same instruction")
    if sum(change.layer is CharacteristicLayer.CONTROL for change in step.layers) > 1:
        raise ValueError("apply separate instructions for multiple changes of control")
    for change in step.layers:
        numeric = change.power or change.toughness
        if change.layer is CharacteristicLayer.KEYWORD:
            if numeric or set(change.grant) & set(change.remove):
                raise ValueError("invalid keyword layer")
        elif change.grant or change.remove:
            raise ValueError("keyword changes belong in the keyword layer")
        if change.layer is CharacteristicLayer.TYPE:
            if numeric or set(change.add_types) & set(change.remove_types):
                raise ValueError("invalid type-layer operation")
        elif change.add_types or change.remove_types:
            raise ValueError("card types belong in the type layer")
        if change.layer in (CharacteristicLayer.SWITCH_PT, CharacteristicLayer.SUPPRESS_ABILITIES) and numeric:
            raise ValueError("this layer operation does not take numeric values")
        if change.layer is CharacteristicLayer.CONTROL and (change.power not in (0, 1) or change.toughness):
            raise ValueError("a control change takes the caster or their opponent")
        if change.layer is CharacteristicLayer.MULTIPLY_PT:
            if not all(0 <= v <= 16 for v in (change.power, change.toughness)):
                raise ValueError("native P/T factors must be between 0 and 16")
        if not all(-32768 <= v <= 32767 for v in (change.power, change.toughness)):
            raise ValueError("layer value outside native range")
        if change.layer is CharacteristicLayer.TYPE:
            flags = [" | ".join(PERMANENT_TYPES[k] for k in group) or "0"
                     for group in (change.add_types, change.remove_types)]
        else:
            flags = [" | ".join(KEYWORDS[k] for k in group) or "0" for group in (change.grant, change.remove)]
        label = 1 << (change.tag - 1) if change.tag else 0
        dependencies = sum(1 << (tag - 1) for tag in set(change.depends_on))
        row = (f"CharacteristicLayer::{change.layer.name.lower()}", change.power, change.toughness, *flags)
        if label or dependencies:
            row += (f"{label}U", f"{dependencies}U")
        rows.append(braces(row))
    output.append(f"inline constexpr LayerChange {name}_changes[]{braces(rows)};")
    selector = step.type_selector
    if selector:
        if (any(change.layer is not CharacteristicLayer.TYPE for change in step.layers)
                or set(selector.required) & set(selector.excluded)):
            raise ValueError("a dynamic type selector requires type-only instructions and disjoint filters")
        flags = [" | ".join(PERMANENT_TYPES[k] for k in group) or "0" for group in (selector.required, selector.excluded)]
        output.append(f"inline constexpr TypeSelector {name}_selector{{{flags[0]}, {flags[1]}, "
                      f"Relation::{selector.controller.name.lower()}}};")
        output.append(f"inline constexpr LayerProgram {name}{{{name}_changes, true, &{name}_selector}};")
    else:
        output.append(f"inline constexpr LayerProgram {name}{{{name}_changes}};")
    return f"{{.op = Op::apply_layers, .layers = &{name}}}"


def target_literal(program, name=None, output=None):
    target = program.target
    if target not in TARGETS:
        raise ValueError(f"unsupported target {target!r}")
    if program.target_filter is not None:
        if target is not Target.CREATURE or not name:
            raise ValueError("creature target filter requires a named battlefield creature program")
        filter_name = f"{name}_target_filter"
        if output is not None:
            output.append(f"inline constexpr CreatureFilter {filter_name}{braces(creature_filter_fields(program.target_filter))};")
        return (f"TargetSpec{{Target::creature, Relation::{program.target_relation.name.lower()}, "
                f"-1, false, Zone::battlefield, &{filter_name}}}")
    if program.target_relation is RecipientController.ANY:
        return TARGETS[target]
    if target not in (Target.CREATURE, Target.ARTIFACT, Target.ENCHANTMENT, Target.PLAYER):
        raise ValueError("controller restriction requires a battlefield creature/artifact/enchantment or player target")
    return f"TargetSpec{{{TARGETS[target]}, Relation::{program.target_relation.name.lower()}}}"


def creature_filter_fields(group):
    filters = []
    if group.subtype is not None:
        filters.append(f".subtype = Subtype::{SUBTYPES[group.subtype]}")
    if group.excluded_keywords:
        filters.append(".excluded_keywords = " + " | ".join(KEYWORDS[k] for k in group.excluded_keywords))
    if group.required_keywords:
        filters.append(".required_keywords = " + " | ".join(KEYWORDS[k] for k in group.required_keywords))
    for field in ("minimum_power", "maximum_power", "minimum_toughness", "maximum_toughness"):
        value = getattr(group, field)
        if value is not None:
            filters.append(f".{field} = {value}")
    return filters


def group_literal(group):
    if (not isinstance(group, CreatureGroup) or not isinstance(group.controller, RecipientController)
            or type(group.exclude_source) is not bool or len(set(group.excluded_keywords)) != len(group.excluded_keywords)):
        raise ValueError("invalid creature group")
    player = {RecipientController.ANY: "both", RecipientController.OWN: "controller",
              RecipientController.OPPOSING: "opponent"}[group.controller]
    filters = creature_filter_fields(group)
    fields = [f".player = PlayerSelector::{player}"]
    if filters:
        fields.append(".members = " + braces(filters))
    if group.exclude_source:
        fields.append(".exclude_source = true")
    return braces(fields)


def static_literal(rule, modifier):
    if (not isinstance(modifier, StaticModifier) or not isinstance(modifier.recipient, StaticRecipient)
            or any(type(n) is not int or not -128 <= n <= 127 for n in (modifier.power, modifier.toughness))
            or type(modifier.generic_discount) is not int or not 0 <= modifier.generic_discount <= 8
            or type(modifier.minimum_life) is not int or not 0 <= modifier.minimum_life <= 255
            or len(set(modifier.required_keywords)) != len(modifier.required_keywords)):
        raise ValueError("invalid static modifier")
    if modifier.recipient not in (StaticRecipient.SELF, StaticRecipient.OTHER_OWN_CREATURES):
        if not modifier.generic_discount or modifier.power or modifier.toughness or modifier.minimum_life:
            raise ValueError("spell reduction requires a positive generic discount and no stat changes")
        if modifier.recipient is not StaticRecipient.OWN_CREATURE_SPELLS and (modifier.subtype or modifier.required_keywords):
            raise ValueError("recipient filters are supported only for creature spells")
    elif not (modifier.power or modifier.toughness) or modifier.generic_discount:
        raise ValueError("stat modifier requires nonzero stat deltas and no discount")
    if modifier.recipient is StaticRecipient.SELF:
        if rule.kind is not CardType.CREATURE or modifier.subtype is not None or modifier.required_keywords:
            raise ValueError("self static modifier requires a creature and no recipient filter")
    elif modifier.minimum_life:
        raise ValueError("minimum_life is supported only for self static modifiers")
    fields = [f".recipient = StaticRecipient::{modifier.recipient.name.lower()}"]
    if modifier.minimum_life:
        fields.append(f".minimum_life = {modifier.minimum_life}")
    if modifier.required_keywords:
        fields.append(".required_keywords = " + " | ".join(KEYWORDS[k] for k in modifier.required_keywords))
    if modifier.power:
        fields.append(f".power_delta = {modifier.power}")
    if modifier.toughness:
        fields.append(f".toughness_delta = {modifier.toughness}")
    if modifier.generic_discount:
        fields.append(f".generic_discount = {modifier.generic_discount}")
    if modifier.subtype is not None:
        fields.append(f".required_subtype = Subtype::{SUBTYPES[modifier.subtype]}")
    return braces(fields)


def mana_ability_literal(production):
    if (not isinstance(production, ManaProduction) or production.color not in COLORS
            or type(production.amount) is not int or not 1 <= production.amount <= 8
            or type(production.power_threshold) is not int or not 0 <= production.power_threshold <= 255
            or type(production.enhanced_amount) is not int or not 0 <= production.enhanced_amount <= 8
            or bool(production.power_threshold) != bool(production.enhanced_amount)
            or (production.enhanced_amount and production.enhanced_amount <= production.amount)):
        raise ValueError("invalid bounded mana production")
    fields = [f"Color::{production.color.name.lower()}", production.amount]
    if production.power_threshold:
        fields.extend((production.power_threshold, production.enhanced_amount))
    return "{.tap = true, .mana = " + braces(fields) + "}"


def command_literal(step, target):
    grant = ""
    if step.grant_keywords:
        allowed = {"flying", "reach", "vigilance", "haste", "first strike", "double strike",
                   "deathtouch", "trample", "lifelink", "defender", "indestructible", "hexproof", "can't block"}
        if (step.op not in (Op.ADJUST_STATS, Op.MODIFY_GROUP)
                or len(set(step.grant_keywords)) != len(step.grant_keywords)
                or not set(step.grant_keywords).issubset(allowed)):
            raise ValueError("unsupported temporary keyword grant")
        grant = ", .granted_keywords = " + " | ".join(KEYWORDS[k] for k in step.grant_keywords)
    if step.op in (Op.MODIFY_GROUP, Op.DESTROY_GROUP):
        if target is not None or step.group is None or step.adds_x or step.source_amount or step.token:
            raise ValueError("creature group requires an untargeted fixed command")
        group = group_literal(step.group)
        if step.op is Op.MODIFY_GROUP:
            if (step.duration is not Duration.UNTIL_CLEANUP or not (step.amount or step.toughness or grant)
                    or not -128 <= step.amount <= 127 or not -128 <= step.toughness <= 127):
                raise ValueError("group adjustment requires bounded stats until cleanup")
            return f"{{.op = Op::modify_group, .amount = {step.amount}, .group = {group}{grant}, .toughness_delta = {step.toughness}}}"
        if step.amount or step.toughness or step.duration is not None:
            raise ValueError("group destruction takes no amount or duration")
        return f"{{.op = Op::destroy_group, .group = {group}}}"
    if step.group is not None:
        raise ValueError("group requires a group instruction")
    if step.adds_x and step.op is not Op.DAMAGE:
        raise ValueError("X is supported only for damage instructions")
    if step.op is not Op.ADJUST_STATS and (step.duration is not None or step.toughness):
        raise ValueError("duration and toughness require a stat instruction")
    if not -32768 <= step.amount <= 32767 or not -128 <= step.toughness <= 127:
        raise ValueError(f"instruction amount outside native limits: {step!r}")
    if step.token is not None and step.op is not Op.CREATE_TOKENS:
        raise ValueError("token identity requires CREATE_TOKENS")
    match step.op:
        case Op.DAMAGE if target in (Target.ANY_DAMAGEABLE, Target.CREATURE, Target.PLAYER) and step.amount >= 0:
            return f"{{Op::damage, {step.amount}}}"
        case Op.ADJUST_STATS if target in (None, Target.CREATURE) and step.duration is Duration.UNTIL_CLEANUP:
            name = "modify_self" if target is None else "modify_target"
            return f"{{.op = Op::{name}, .amount = {step.amount}{grant}, .toughness_delta = {step.toughness}}}"
        case Op.CREATE_TOKENS if target is None and 1 <= step.amount <= 8 and isinstance(step.token, TokenKind):
            return f"{{Op::create_tokens, {step.amount}, CardKind::{step.token.name.lower()}_token}}"
        case Op.PLUS_COUNTER if target is None and 1 <= step.amount <= 127:
            return f"{{Op::plus_counter, {step.amount}}}"
        case Op.PLUS_COUNTER if target is Target.CREATURE and 1 <= step.amount <= 127:
            return f"{{Op::plus_counter_target, {step.amount}}}"
        case Op.RETURN_TO_HAND if target in (Target.CREATURE, Target.ARTIFACT, Target.ENCHANTMENT) and not step.amount:
            return "{.op = Op::move_target, .destination = Zone::hand}"
        case Op.DESTROY if target in (Target.ARTIFACT, Target.ENCHANTMENT, Target.CREATURE):
            return "{Op::destroy_permanent}"
        case Op.EXILE if target is Target.GRAVEYARD_CARD:
            return "{.op = Op::move_target, .destination = Zone::exile}"
        case Op.SCRY | Op.DRAW if target is None and step.amount > 0 and (step.op is Op.DRAW or step.amount <= 4):
            return f"{{Op::{step.op.name.lower()}, {step.amount}}}"
        case Op.GAIN_LIFE if target is None and step.amount >= 0:
            if step.source_amount:
                return f"{{.op = Op::gain_life, .source_amount = SourceCharacteristic::{step.source_amount.name.lower()}}}"
            return f"{{Op::gain_life, {step.amount}}}"
        case Op.DESTROY_ALL_CREATURES if target is None:
            return "{.op = Op::destroy_group, .group = {.player = PlayerSelector::both}}"
        case _:
            raise ValueError(f"unsupported operation/target combination: {step!r}, {target!r}")


def program_literals(program, output, name, *, reads_source_facts=False):
    if program is None or not program.commands:
        raise ValueError("missing spell or ability program")
    if any(c.op is Op.RETURN_TO_HAND for c in program.commands) and len(program.commands) != 1:
        raise ValueError("return to hand requires a standalone instruction")
    target_literal(program, name, output)
    try:
        result = []
        for index, command in enumerate(program.commands):
            key = f"{name}_{index}"
            if command.source_amount and (not reads_source_facts or command.op is not Op.GAIN_LIFE or command.amount):
                raise ValueError("reading a source amount requires an untargeted death trigger and no constant amount")
            if command.grant_keywords and command.op not in (Op.ADJUST_STATS, Op.MODIFY_GROUP):
                raise ValueError("keyword grant requires a stat modifier")
            if command.op is Op.APPLY_LAYERS:
                valid_target = (program.target is None if command.type_selector
                                else program.target in (Target.CREATURE, Target.BATTLEFIELD_PERMANENT))
                if not valid_target or command.amount or command.toughness or command.adds_x:
                    raise ValueError("layer instruction requires a battlefield target or a dynamic type selector")
                literal = layer_literal(command, key, output)
            else:
                if command.layers or command.type_selector:
                    raise ValueError("layer changes require a layer instruction")
                literal = command_literal(command, program.target)
            if command.condition:
                condition = predicate_literal(command.condition, f"{key}_condition", output,
                                              allow_target=program.target is not None)
                literal = f"[] {{ Command step{literal}; step.condition = {condition}; return step; }}()"
            result.append(literal)
        return tuple(result)
    except ValueError as error:
        raise ValueError(f"program {program.key!r}: {error}") from error


def needs_choice_template(rule):
    """Fixed action templates cannot represent variable plans or modes."""
    if rule.kicker or rule.modes or (rule.program and rule.program.target_range is not None):
        return True
    color = ManaType.WHITE if rule.color is ManaType.COLORLESS else rule.color
    for cost in (rule.mana, *(activation.mana for activation in rule.activations)):
        forms = mana_forms(cost, color)
        if len(forms) > 1 or forms[0].life or forms[0].per_x:
            return True
    return False


def compile_card(rule):
    """Return C++ declarations, or fail with the card and unsupported rule."""
    try:
        return _compile_card(rule)
    except (ValueError, KeyError) as error:
        raise ValueError(f"{rule.name} ({rule.id}): {error}") from error


def _compile_card(rule):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", rule.id):
        raise ValueError("native ID must be a lower-case C++ identifier")
    if not rule.cast_zones or any(zone not in CAST_ZONES for zone in rule.cast_zones):
        raise ValueError(f"unsupported cast zones {rule.cast_zones!r}")
    if rule.kind is CardType.LAND:
        if (rule.mana is not None or rule.printed_colors or rule.subtypes or rule.keywords
                or rule.power or rule.toughness or rule.artifact or rule.program or rule.modes
                or rule.kicker or rule.choice or rule.activations or rule.continuous
                or rule.cast_zones != (ZoneType.HAND,) or not 1 <= len(rule.mana_abilities) <= 5):
            raise ValueError("unsupported land properties")
        productions = rule.mana_abilities
        if len({p.color for p in productions}) != len(productions) or any(
                p.color not in COLORS or p.amount != 1 or p.power_threshold or p.enhanced_amount for p in productions):
            raise ValueError("unsupported land mana production")
        output = [f"inline constexpr std::string_view rule_{rule.id}_name = {dumps(rule.name)};"]
        color = productions[0].color.name.lower()
        fields = [f".color = Color::{color}"]
        if rule.triggers:
            rows = []
            for index, trigger in enumerate(rule.triggers):
                program = trigger.program
                if trigger.event is not Event.SELF_ENTERS or program.target is not None or any(
                        c.op not in (Op.DRAW, Op.GAIN_LIFE) for c in program.commands):
                    raise ValueError("unsupported land trigger")
                key = f"{rule.id}_trigger_{index}"
                command, *continuation = program_literals(program, output, key)
                if continuation:
                    output.append(f"inline constexpr Command {key}_steps[]{braces(continuation)};")
                    rows.append(braces((".event = Event::self_enters", f".command = {command}", f".continuation = {key}_steps")))
                else:
                    rows.append(braces(("Event::self_enters", command)))
            output.append(f"inline constexpr Trigger {rule.id}_triggers[]{braces(rows)};")
            fields.append(f".triggers = {rule.id}_triggers")
        if len(productions) > 1:
            rows = [mana_ability_literal(p) for p in productions]
            output.append(f"inline constexpr Activation {rule.id}_mana[]{braces(rows)};")
            fields.append(f".activations = {rule.id}_mana")
        if rule.enters_tapped:
            fields.append(".enters_tapped = true")
        output.append(f"inline constexpr Definition rule_{rule.id}{braces(fields)};")
        return "\n".join(output)
    color = ManaType.WHITE if rule.color is ManaType.COLORLESS else rule.color
    forms = mana_forms(rule.mana, color)
    face = forms[0]
    main = COLORS.index(color)
    extras = list(face.colored)
    extras[main] = 0
    output = [f"inline constexpr std::string_view rule_{rule.id}_name = {dumps(rule.name)};"]
    fields = {"color": f"Color::{color.name.lower()}", "colored_cost": face.colored[main], "generic_cost": face.generic}
    if rule.kind is CardType.CREATURE:
        if rule.program or rule.modes or rule.kicker or not 0 <= rule.power <= 255 or not 0 < rule.toughness <= 255:
            raise ValueError("unsupported creature cast instructions or stats")
        fields.update(effect="Effect::creature", power=rule.power, toughness=rule.toughness)
    elif rule.kind in (CardType.ARTIFACT, CardType.ENCHANTMENT):
        if (rule.program or rule.modes or rule.kicker or rule.power or rule.toughness or rule.subtypes
                or rule.artifact or face.per_x or face.life or len(forms) != 1
                or any(keyword != "can't be countered" for keyword in rule.keywords)):
            raise ValueError("unsupported standalone artifact/enchantment properties")
        if any(t.event in (Event.SELF_DIES, Event.ATTACKS, Event.BECOMES_BLOCKED) for t in rule.triggers):
            raise ValueError("creature-only event on a noncreature permanent")
        programs = [a.program for a in rule.activations] + [t.program for t in rule.triggers]
        if any(p.target is None and any(c.op in (Op.ADJUST_STATS, Op.PLUS_COUNTER) for c in p.commands)
               for p in programs):
            raise ValueError("creature-only source effect on a noncreature permanent")
        fields["effect"] = "Effect::permanent"
        fields["artifact" if rule.kind is CardType.ARTIFACT else "non_aura_enchantment"] = "true"
    elif rule.kind in (CardType.INSTANT, CardType.SORCERY):
        programs = [rule.program] if rule.program is not None else []
        programs.extend(mode.program for mode in rule.modes)
        if any(command.op is Op.PLUS_COUNTER and program.target is None
               for program in programs for command in program.commands):
            raise ValueError("untargeted PLUS_COUNTER requires a permanent activation or trigger")
        if rule.activations or rule.triggers or rule.continuous or rule.artifact or rule.subtypes or rule.power or rule.toughness:
            raise ValueError("printed permanent properties on a spell")
        if rule.modes:
            if rule.program or rule.kicker or len(rule.modes) > 32767:
                raise ValueError("unsupported modal program or cost combination")
            combinations = rule.mode_combinations()
            for selected in combinations:
                slots = [rule.modes[i].program.slot for i in selected if rule.modes[i].program.target is not None]
                if len(set(slots)) != len(slots):
                    raise ValueError("combined modes require distinct target-slot names")
            if len(combinations) > 32767:
                raise ValueError("composite choices exceed the encoded action range")
            rows = []
            for index, mode in enumerate(rule.modes):
                program = mode.program
                if program.target_filter is not None or program.target_range is not None or any(c.op in (Op.SCRY, Op.MODIFY_GROUP, Op.DESTROY_GROUP) or c.adds_x or (c.op is Op.ADJUST_STATS and program.target is None)
                       for c in program.commands):
                    raise ValueError(f"unsupported continuation or parameter in {program.key!r}")
                name = f"{rule.id}_mode_{index}"
                commands = program_literals(program, output, name)
                output.append(f"inline constexpr Command {name}[]{braces(commands)};")
                condition = predicate_literal(mode.condition, f"{name}_available", output, allow_target=False)
                fields_for_mode = (dumps(mode.label), braces((target_literal(program, name),)), name)
                rows.append(braces(fields_for_mode if condition == "nullptr" else (*fields_for_mode, condition)))
            output.append(f"inline constexpr SpellMode {rule.id}_modes[]{braces(rows)};")
            fields.update(effect="Effect::modal", modes=f"{rule.id}_modes")
            if rule.choice:
                name = f"{rule.id}_combinations"
                members = []
                for index, row in enumerate(combinations):
                    member = f"{name}_{index}"
                    output.append(f"inline constexpr std::uint16_t {member}[]{braces(sorted(row))};")
                    members.append(member)
                output.append(f"inline constexpr Definition::ModeCombination {name}[]{braces(members)};")
                fields["mode_combinations"] = name
        else:
            program = rule.program
            if program.target_maximum_is_x and (program.target_range is None or not face.per_x):
                raise ValueError("an X target maximum requires a target range and an X cost")
            if program.target_range is not None:
                low, high = program.target_range
                if (not 0 <= low <= high <= 256 or not high or program.target is not Target.CREATURE
                        or tuple(c.op for c in program.commands) != (Op.ADJUST_STATS,) or rule.kicker
                        or program.commands[0].condition or program.commands[0].adds_x):
                    raise ValueError("a target range requires one unconditional creature stat adjustment")
                fields.update(minimum_targets=low, maximum_targets=high)
                if program.target_maximum_is_x:
                    fields["target_maximum_is_x"] = "true"
            if program and tuple(c.op for c in program.commands) == (Op.COUNTER,):
                if program.target is not Target.SPELL or program.slot != "target":
                    raise ValueError("counter requires one spell target")
                fields["effect"] = "Effect::counter"
            else:
                commands = program_literals(program, output, rule.id)
                if any(c.op is Op.ADJUST_STATS and program.target is None for c in program.commands):
                    raise ValueError("self adjustment requires an activated ability")
                if len(commands) == 1 and program.commands[0].op is not Op.SCRY:
                    fields.update(effect="Effect::command", immediate=commands[0])
                else:
                    if rule.kicker or len(forms) != 1 or face.life or face.per_x or any(c.adds_x for c in program.commands):
                        raise ValueError("spell programs with continuations require a fixed cost")
                    name = f"{rule.id}_commands"
                    output.append(f"inline constexpr Command {name}[]{braces(commands)};")
                    fields.update(effect="Effect::program", spell_commands=name)
            fields["target"] = target_literal(program, rule.id)
        if rule.kind is CardType.INSTANT:
            fields["instant"] = "true"
    else:
        raise ValueError(f"unsupported card type {rule.kind!r}")

    if rule.choice and not rule.modes:
        raise ValueError("composite choice requires modes")
    if rule.mana_abilities:
        if (rule.kind not in (CardType.CREATURE, CardType.ARTIFACT, CardType.ENCHANTMENT)
                or rule.activations or not 1 <= len(rule.mana_abilities) <= 5):
            raise ValueError("mana abilities require a permanent and cannot mix with ordinary activations")
        rows = [mana_ability_literal(production) for production in rule.mana_abilities]
        if len({production.color for production in rule.mana_abilities}) != len(rows):
            raise ValueError("duplicate mana output color")
        output.append(f"inline constexpr Activation {rule.id}_mana[]{braces(rows)};")
        fields["activations"] = f"{rule.id}_mana"
    if len(rule.activations) > 32:
        raise ValueError("more than 32 native activated abilities")
    if rule.activations:
        rows = []
        for index, activation in enumerate(rule.activations):
            program = activation.program
            commands = program_literals(program, output, f'{rule.id}_activation_{index}')
            if len(commands) != 1 or program.commands[0].op is Op.SCRY:
                raise ValueError(f"activation {program.key!r} requires one immediate instruction")
            options = mana_forms(activation.mana, color)
            row = [f".cost = {options[0].initializer(color)}", f".command = {commands[0]}"]
            if program.target is not None:
                row.append(f".target = {target_literal(program, f'{rule.id}_activation_{index}')}")
            if activation.tap:
                row.append(".tap = true")
            if activation.sacrifice_kind is not None and activation.sacrifice_subtype is not None:
                raise ValueError("choose a sacrifice kind or a subtype, not both")
            if activation.sacrifice_subtype is not None:
                if activation.tap or activation.sacrifice_subtype not in SUBTYPES:
                    raise ValueError("unsupported or combined sacrifice cost")
                row.append(f".sacrifice_subtype = Subtype::{SUBTYPES[activation.sacrifice_subtype]}")
            if len(options) > 1 or options[0].life or options[0].per_x:
                table = f"{rule.id}_activation_{index}_payments"
                output.append(payments(table, [(form, 0) for form in options], color))
                row.append(f".payments = {table}")
            if program.commands[0].adds_x:
                if not options[0].per_x:
                    raise ValueError(f"activation {program.key!r} uses X with a fixed cost")
                row.append(".add_x_to_command = true")
            if activation.sacrifice_kind is not None:
                if activation.tap or not isinstance(activation.sacrifice_kind, SacrificeKind):
                    raise ValueError("unsupported sacrifice kind")
                row.append(f".sacrifice_kind = SacrificeKind::{activation.sacrifice_kind.name.lower()}")
            rows.append(braces(row))
        output.append(f"inline constexpr Activation {rule.id}_abilities[]{braces(rows)};")
        fields["activations"] = f"{rule.id}_abilities"

    if rule.triggers:
        rows = []
        for index, trigger in enumerate(rule.triggers):
            program = trigger.program
            allowed = (Op.DRAW, Op.GAIN_LIFE)
            if trigger.event is not Event.OTHER_CREATURE_ENTERS:
                allowed += (Op.CREATE_TOKENS,)
            if trigger.event is not Event.SELF_DIES:
                allowed += (Op.ADJUST_STATS, Op.PLUS_COUNTER, Op.MODIFY_GROUP)
            if trigger.event is Event.LIFE_GAINED:
                allowed = tuple(op for op in allowed if op is not Op.GAIN_LIFE)
            if program.target is not None:
                # Targeted mandatory triggers use the existing native target decision.
                allowed = (Op.DAMAGE, Op.ADJUST_STATS, Op.DESTROY, Op.EXILE, Op.PLUS_COUNTER, Op.RETURN_TO_HAND)
                if (trigger.event is not Event.SELF_ENTERS or len(program.commands) != 1
                        or program.target_range is not None):
                    raise ValueError("targeted trigger requires one mandatory SELF_ENTERS instruction")
            if any(command.op not in allowed for command in program.commands):
                raise ValueError(f"unsupported trigger {trigger.event!r} / {program.key!r}")
            key = f"{rule.id}_trigger_{index}"
            command, *continuation = program_literals(program, output, key,
                                                      reads_source_facts=trigger.event is Event.SELF_DIES)
            event = f"Event::{trigger.event.name.lower()}"
            if program.target is not None:
                rows.append(braces((f".event = {event}", f".command = {command}", f".target = {target_literal(program, key)}")))
            elif continuation:
                output.append(f"inline constexpr Command {key}_steps[]{braces(continuation)};")
                rows.append(braces((f".event = {event}", f".command = {command}", f".continuation = {key}_steps")))
            else:
                rows.append(braces((event, command)))
        output.append(f"inline constexpr Trigger {rule.id}_triggers[]{braces(rows)};")
        fields["triggers"] = f"{rule.id}_triggers"

    if rule.continuous:
        if rule.kind not in (CardType.CREATURE, CardType.ARTIFACT, CardType.ENCHANTMENT) or len(rule.continuous) > 4:
            raise ValueError("continuous modifiers require a permanent and at most four rules")
        rows = [static_literal(rule, modifier) for modifier in rule.continuous]
        output.append(f"inline constexpr StaticRule {rule.id}_continuous[]{braces(rows)};")
        fields["continuous"] = f"{rule.id}_continuous"

    keywords = [KEYWORDS[keyword] for keyword in rule.keywords if keyword != "can't be countered"]
    if keywords:
        fields["keywords"] = " | ".join(keywords)
    if "can't be countered" in rule.keywords:
        fields["uncounterable"] = "true"
    if any(extras):
        fields["extra_mana"] = braces(extras)
    if rule.subtypes:
        subtypes = [f"Subtype::{SUBTYPES[subtype]}" for subtype in rule.subtypes]
        fields["subtype"] = subtypes[0]
        if len(subtypes) > 1:
            fields["additional_subtypes"] = " | ".join(f"subtype_bit({s})" for s in subtypes[1:])
    if rule.artifact:
        fields["artifact"] = "true"

    all_forms = [(form, 0) for form in forms]
    if rule.kicker:
        if len(forms) != 1 or face.per_x or face.life or not rule.program or len(rule.program.commands) != 1:
            raise ValueError("kicker requires one immediate instruction and a fixed base price")
        command = rule.program.commands[0]
        if command.op not in (Op.DAMAGE, Op.ADJUST_STATS):
            raise ValueError("this instruction cannot use the kicker amount")
        kicked = mana_forms(rule.mana + rule.kicker.mana, color)
        if len(kicked) != 1 or kicked[0].life or kicked[0].per_x:
            raise ValueError("kicker price must be fixed mana")
        command_literal(
            replace(command, amount=command.amount + rule.kicker.amount_bonus), rule.program.target,
        )
        all_forms.append((kicked[0], rule.kicker.amount_bonus))
    if len(all_forms) > 1 or face.per_x or face.life:
        table = f"{rule.id}_payments"
        output.append(payments(table, all_forms, color))
        fields["payments"] = table
    if rule.program and any(command.adds_x for command in rule.program.commands):
        if not face.per_x:
            raise ValueError("spell uses X with a fixed cost")
        fields["add_x_to_immediate"] = "true"
    if rule.cast_zones != (ZoneType.HAND,):
        fields["cast_zones"] = " | ".join(f"zone_bit(Zone::{CAST_ZONES[zone]})" for zone in rule.cast_zones)

    order = (
        "color", "colored_cost", "generic_cost", "effect", "target", "power", "toughness", "instant",
        "keywords", "triggers", "activations", "continuous", "spell_commands", "immediate", "uncounterable", "subtype", "extra_mana",
        "artifact", "payments", "add_x_to_immediate", "modes", "non_aura_enchantment", "cast_zones", "additional_subtypes", "mode_combinations",
        "minimum_targets", "maximum_targets", "target_maximum_is_x",
    )
    lines = [f"    .{key} = {fields[key]}," for key in order if key in fields and fields[key] != 0]
    output.extend((f"inline constexpr Definition rule_{rule.id}{{", *lines, "};"))
    return "\n".join(output)


def generated_files(rules=RULE_CARDS, appended=APPENDED_RULE_CARDS):
    if len({rule.id for rule in rules}) != len(rules) or len({rule.name for rule in rules}) != len(rules):
        raise ValueError("shared catalog contains a duplicate card ID or name")
    header = "// Generated by generate_rule_catalog.py from game/cards/rule_catalog.py.\n"
    definitions = header + "\n" + "\n\n".join(map(compile_card, rules)) + "\n"
    order = header + "\n".join(f"CARDS_SHARED_CARD({rule.id})" for rule in appended) + "\n"
    return {"rule_definitions.inc": definitions, "rule_card_order.inc": order}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check generated data without writing files")
    args = parser.parse_args()
    try:
        for name, content in generated_files().items():
            path = generated_catalog_dir() / name
            if not args.check:
                path.write_text(content, encoding="utf-8", newline="\n")
            elif not path.is_file() or path.read_text(encoding="utf-8") != content:
                parser.error(f"{name} is out of date. Run generate_rule_catalog.py.")
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
