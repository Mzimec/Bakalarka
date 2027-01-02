"""Lower authored rule IR to static native card data (extracted from C34)."""

from dataclasses import dataclass, replace
from json import dumps
import re

from .ir import (
    CharacteristicLayer, Duration, Event, Op, PredicateOp, PredicateField, Target, TokenKind, TokenReference, PlayerRecipient, PLAYER_OPS, player_recipient, is_player_command, TriggerFilter, RecipientController, SacrificeKind, CreatureGroup, StaticModifier, StaticRecipient, ManaProduction,
)
from .vocabulary import CardType, ManaType, ZoneType, subtype_identifier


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
from .keywords import TRIGGERED_KEYWORDS
KEYWORDS.update({name: name for name in TRIGGERED_KEYWORDS})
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
    """Expand a bounded product of fixed-price hybrid symbol alternatives.

    The first form uses the printed mana value (generic side of 2/color).
    Identical requirements are deduplicated; no life or X hybrid shortcuts.
    """
    from itertools import product
    if not isinstance(text,str):raise ValueError("mana cost must be explicit")
    tokens=re.findall(r"\{([0-9]+|[WUBRGX]|[WUBRG]/[WUBRG]|2/[WUBRG])\}",text)
    if not tokens or "".join("{"+t+"}" for t in tokens)!=text:
        raise ValueError(f"unsupported authored mana cost: {text!r}")
    hybrids=[t for t in tokens if "/" in t]
    if len(hybrids)>5 or (hybrids and "X" in tokens) or any(len(set(t.split("/")))==1 for t in hybrids):
        raise ValueError("invalid or unbounded hybrid payment alternatives")
    forms=[]
    for symbols in product(*(t.split("/") for t in tokens)):
        counts=tuple(symbols.count(c) for c in "WUBRG")
        generic=sum(int(t) for t in symbols if t.isdigit())
        per_x=symbols.count("X")
        if max(counts)>255 or generic>255 or per_x>1 or generic+2047*per_x>65535:
            raise ValueError(f"mana requirement outside native limits: {text!r}")
        form=ManaForm(counts,generic,0,per_x)
        if form not in forms:forms.append(form)
    return forms


def payments(name, forms, color):
    rows = (braces((form.initializer(color), form.life, form.per_x, bonus)) for form, bonus in forms)
    return f"inline constexpr PaymentForm {name}[]{braces(rows)};"


def payment_options(options,base,color):
    if not 2<=len(options)<=32:raise ValueError("payment option count outside native range")
    forms=[]
    for option in options:
        form,=mana_forms(option.mana,color)
        if form.per_x or not 0<=option.life<=255 or not -32768<=option.effect_bonus<=32767:
            raise ValueError("invalid fixed payment alternative")
        forms.append((replace(form,life=option.life),option.effect_bonus))
    if forms[0]!=(base,0) or len(set(forms))!=len(forms):
        raise ValueError("payment options must start with the unchanged base price and be distinct")
    return forms


def count_selector_literal(q):
    types = {k: "event_"+k.name.lower() for k in (CardType.CREATURE,CardType.LAND,CardType.ARTIFACT,CardType.ENCHANTMENT,CardType.INSTANT,CardType.SORCERY)}
    parts=[f".zone = Zone::{q.zone.name.lower()}",f".relation = Relation::{q.relation.name.lower()}"]
    if q.kinds:parts.append(".types = "+" | ".join(types[k] for k in q.kinds))
    if q.subtype:parts.append(".subtype = Subtype::"+subtype_identifier(q.subtype))
    if q.any_subtypes:
        if q.subtype or len(set(q.any_subtypes))!=len(q.any_subtypes):raise ValueError("invalid subtype disjunction")
        parts.append(".any_subtypes = "+" | ".join("subtype_bit(Subtype::"+subtype_identifier(v)+")" for v in q.any_subtypes))
    if q.minimum_power is not None:parts.append(f".minimum_power = {q.minimum_power}")
    if q.has_counter:parts.append(".has_counter = true")
    if q.exclude_source:parts.append(".exclude_source = true")
    if q.colors:parts.append(f".any_colors = {sum(1<<COLORS.index(c) for c in q.colors)}")
    if q.token is not None:
        if q.zone is not ZoneType.BATTLEFIELD:raise ValueError("token selector requires battlefield")
        parts.append(f".token = {1 if q.token else -1}")
    if q.excluded_kinds:parts.append(".excluded_types = "+" | ".join(types[k] for k in q.excluded_kinds))
    if q.attacking:parts.append(".attacking = true")
    return braces(parts)


def predicate_literal(rule, name, output, *, allow_target, allow_source=False):
    if not rule:
        return "nullptr"
    if rule.op is PredicateOp.COMPARE:
        if rule.field.name.startswith("SOURCE_") and not allow_source:
            raise ValueError("predicate reads an unbound source")
        if rule.field.needs_target and not allow_target:
            raise ValueError("a mode condition cannot read an unbound target")
        if not -2**31 <= rule.value < 2**31:
            raise ValueError("comparison outside native integer range")
        value = (f".op = PredicateOp::compare, .field = PredicateField::{rule.field.name.lower()}, "
                 f".comparison = Comparison::{rule.comparison.name.lower()}, .value = {rule.value}")
        if rule.field in (PredicateField.CARD_COUNT,PredicateField.CARD_POWER_SUM):
            q = rule.count
            if q is None or q.zone not in (ZoneType.BATTLEFIELD, ZoneType.GRAVEYARD, ZoneType.EXILE):
                raise ValueError("count query requires a supported zone")
            if rule.field is PredicateField.CARD_POWER_SUM and (q.zone is not ZoneType.BATTLEFIELD or q.kinds!=(CardType.CREATURE,)):
                raise ValueError("power sum requires battlefield creatures")
            if q.exclude_source and not allow_source:raise ValueError("count query requires a source")
            if q.zone is not ZoneType.BATTLEFIELD and (q.minimum_power is not None or q.has_counter or q.exclude_source):
                raise ValueError("live characteristic requires battlefield")
            value += ", .count = "+count_selector_literal(q)
        elif rule.count is not None:
            raise ValueError("count selector requires CARD_COUNT")
        if rule.field is PredicateField.SCALAR_RESULT:
            if not 0<=rule.result_slot<8:raise ValueError("invalid result slot")
            value += f", .result_slot = {rule.result_slot}"
        elif rule.result_slot != -1:raise ValueError("unexpected predicate result slot")
    else:
        children = [predicate_literal(child, f"{name}_{i}", output, allow_target=allow_target, allow_source=allow_source)[1:]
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
    literal = _target_literal(program,name,output)
    if program.target_optional:
        return f"[] {{ TargetSpec spec = {literal}; spec.optional = true; return spec; }}()"
    return literal


def _target_literal(program, name=None, output=None):
    target = program.target
    if target not in TARGETS:
        raise ValueError(f"unsupported target {target!r}")
    extra = (program.target_exclude_source or program.target_attacking_or_blocking
             or program.target_minimum_mana_value is not None or program.target_maximum_mana_value is not None
             or program.target_any_subtypes or program.target_excluded_subtypes
             or program.target_alternatives or program.target_any_colors)
    if program.target_kinds or program.target_excluded_kinds or extra:
        if target not in (Target.CREATURE,Target.ARTIFACT,Target.ENCHANTMENT,Target.BATTLEFIELD_PERMANENT,Target.GRAVEYARD_CARD,Target.SPELL) or program.target_range is not None:
            raise ValueError("type mask requires one supported card/spell target")
        kinds={CardType.CREATURE,CardType.ARTIFACT,CardType.LAND,CardType.ENCHANTMENT}
        if target in (Target.SPELL,Target.GRAVEYARD_CARD):kinds|={CardType.INSTANT,CardType.SORCERY}
        if not set((*program.target_kinds,*program.target_excluded_kinds))<=kinds or set(program.target_kinds)&set(program.target_excluded_kinds):
            raise ValueError("invalid or contradictory target type mask")
        def mask(kinds):return " | ".join("event_"+k.name.lower() for k in kinds) or "0"
        native="Target::card" if target is Target.GRAVEYARD_CARD else TARGETS[target]
        zone="graveyard" if target is Target.GRAVEYARD_CARD else "battlefield"
        pointer="nullptr"
        if program.target_filter:
            if target is not Target.CREATURE or not name:raise ValueError("creature characteristics require a creature target")
            filter_name=f"{name}_target_filter"
            if output is not None:output.append(f"inline constexpr CreatureFilter {filter_name}{braces(creature_filter_fields(program.target_filter))};")
            pointer="&"+filter_name
        extra_pointer = "nullptr"
        if extra:
            if not name:raise ValueError("card target filter requires a named program")
            if program.target_attacking_or_blocking and target is not Target.CREATURE:
                raise ValueError("combat restriction requires creature target")
            extra_name=name+"_card_target_filter"
            terms=[]
            for key in ("exclude_source","attacking_or_blocking"):
                if getattr(program,"target_"+key):terms.append(f".{key} = true")
            for key in ("minimum_mana_value","maximum_mana_value"):
                value=getattr(program,"target_"+key)
                if value is not None:terms.append(f".{key} = {value}")
            for key in ("any_subtypes","excluded_subtypes"):
                values=getattr(program,"target_"+key)
                if values:
                    symbol=extra_name+"_"+key
                    if output is not None:output.append(f"inline constexpr Subtype {symbol}[]{braces('Subtype::'+subtype_identifier(v) for v in values)};")
                    terms.append(f".{key} = {symbol}")
            if program.target_any_colors:
                terms.append(f".any_colors = {sum(1<<COLORS.index(c) for c in program.target_any_colors)}")
            if program.target_alternatives:
                symbol=extra_name+"_alternatives"
                alternatives=[]
                for i,clause in enumerate(program.target_alternatives):
                    child_pointer="nullptr"
                    if clause.creature_filter:
                        child=f"{symbol}_{i}"
                        if output is not None:output.append(f"inline constexpr CreatureFilter {child}{braces(creature_filter_fields(clause.creature_filter))};")
                        child_pointer="&"+child
                    alternatives.append(braces((mask(clause.kinds),child_pointer)))
                if output is not None:output.append(f"inline constexpr TargetAlternative {symbol}[]{braces(alternatives)};")
                terms.append(f".alternatives = {symbol}")
            if output is not None:output.append(f"inline constexpr CardTargetFilter {extra_name}{braces(terms)};")
            extra_pointer="&"+extra_name
        suffix="" if not extra else ", "+extra_pointer
        return f"TargetSpec{{{native}, Relation::{program.target_relation.name.lower()}, -1, {str(program.blocking_or_blocked).lower()}, Zone::{zone}, {pointer}, {mask(program.target_kinds)}, {mask(program.target_excluded_kinds)}{suffix}}}"
    if target is Target.GRAVEYARD_CARD and program.target_relation is not RecipientController.ANY:
        return f"TargetSpec{{Target::card, Relation::{program.target_relation.name.lower()}, -1, false, Zone::graveyard}}"
    if program.blocking_or_blocked:
        if target is not Target.CREATURE or program.target_range is not None:
            raise ValueError("blocking_or_blocked requires one creature target")
        relation=f"Relation::{program.target_relation.name.lower()}"
        if program.target_filter is None:
            return f"TargetSpec{{Target::creature, {relation}, -1, true}}"
    if program.target_filter is not None:
        if target is not Target.CREATURE or not name:
            raise ValueError("creature target filter requires a named battlefield creature program")
        filter_name = f"{name}_target_filter"
        if output is not None:
            output.append(f"inline constexpr CreatureFilter {filter_name}{braces(creature_filter_fields(program.target_filter))};")
        return (f"TargetSpec{{Target::creature, Relation::{program.target_relation.name.lower()}, "
                f"-1, {str(program.blocking_or_blocked).lower()}, Zone::battlefield, &{filter_name}}}")
    if program.target_relation is RecipientController.ANY:
        return TARGETS[target]
    if target not in (Target.CREATURE, Target.ARTIFACT, Target.ENCHANTMENT, Target.PLAYER, Target.BATTLEFIELD_PERMANENT):
        raise ValueError("controller restriction requires a battlefield permanent or player target")
    return f"TargetSpec{{{TARGETS[target]}, Relation::{program.target_relation.name.lower()}}}"


def creature_filter_fields(group):
    filters = []
    if group.subtype is not None:
        filters.append(f".subtype = Subtype::{subtype_identifier(group.subtype)}")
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
    if group.bound_player:
        if group.controller is not RecipientController.ANY:
            raise ValueError("bound player group requires ANY controller")
        player="bound_player"
    filters = creature_filter_fields(group)
    fields = [f".player = PlayerSelector::{player}"]
    if filters:
        fields.append(".members = " + braces(filters))
    if group.unless_controls is not None:
        fields.append(f".unless_controls = Subtype::{subtype_identifier(group.unless_controls)}")
    for flag in ("exclude_source","same_definition","skip_next_untap","declared_attackers_only","attacking"):
        if getattr(group,flag):
            fields.append(f".{flag} = true")
    return braces(fields)


def static_literal(rule, modifier, name=None, output=None):
    if (not isinstance(modifier, StaticModifier) or not isinstance(modifier.recipient, StaticRecipient)
            or any(type(n) is not int or not -128 <= n <= 127 for n in (modifier.power, modifier.toughness))
            or type(modifier.generic_discount) is not int or not 0 <= modifier.generic_discount <= 8
            or type(modifier.minimum_life) is not int or not 0 <= modifier.minimum_life <= 255
            or len(set(modifier.required_keywords)) != len(modifier.required_keywords)):
        raise ValueError("invalid static modifier")
    if modifier.recipient not in (StaticRecipient.SELF, StaticRecipient.OTHER_OWN_CREATURES, StaticRecipient.OWN_CREATURES, StaticRecipient.OPPOSING_CREATURES, StaticRecipient.ALL_CREATURES, StaticRecipient.ALL_OTHER_CREATURES):
        if not modifier.generic_discount or modifier.power or modifier.toughness or modifier.minimum_life or modifier.grant_keywords:
            raise ValueError("spell reduction requires a positive generic discount and no stat changes")
        if modifier.condition or modifier.any_subtypes or modifier.any_colors or (modifier.recipient is not StaticRecipient.OWN_CREATURE_SPELLS and (modifier.required_keywords or (modifier.subtype and modifier.recipient is not StaticRecipient.OWN_SPELLS))):
            raise ValueError("recipient filters are supported only for creature spells")
    elif not (modifier.power or modifier.toughness or modifier.grant_keywords) or modifier.generic_discount:
        raise ValueError("stat modifier requires nonzero stat deltas and no discount")
    if modifier.grant_keywords and (modifier.required_keywords or modifier.per_basic_land or modifier.characteristic_defining or any(k not in KEYWORDS or k in TRIGGERED_KEYWORDS for k in modifier.grant_keywords)):
        raise ValueError("invalid or dependent static keyword grant")
    if modifier.recipient is StaticRecipient.SELF:
        if rule.kind is not CardType.CREATURE or modifier.subtype is not None or modifier.required_keywords or modifier.any_subtypes or modifier.any_colors:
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
    if modifier.per_basic_land is not None:
        if modifier.recipient is not StaticRecipient.SELF or modifier.per_basic_land not in COLORS or modifier.minimum_life:
            raise ValueError("scaled land count requires a self static modifier")
        fields.append(f".per_basic_land = Color::{modifier.per_basic_land.name.lower()}")
    elif modifier.characteristic_defining:raise ValueError("characteristic_defining requires land count")
    if modifier.subtype is not None:
        fields.append(f".required_subtype = Subtype::{subtype_identifier(modifier.subtype)}")
    if modifier.characteristic_defining:fields.append(".characteristic_defining = true")
    if modifier.any_subtypes:
        if modifier.subtype or len(set(modifier.any_subtypes))!=len(modifier.any_subtypes):
            raise ValueError("invalid static subtype union")
        output.append(f"inline constexpr Subtype {name}_subtypes[]"+braces([f"Subtype::{subtype_identifier(s)}" for s in modifier.any_subtypes])+";")
        fields.append(f".any_subtypes = {name}_subtypes")
    if modifier.grant_keywords:
        fields.append(".granted_keywords = "+" | ".join(KEYWORDS[k] for k in modifier.grant_keywords))
    if modifier.condition:
        def stable(p):
            return all(stable(ch) for ch in p.children) and not p.field.needs_target and p.field is not PredicateField.CARD_POWER_SUM and not (p.count and p.count.minimum_power is not None)
        if not stable(modifier.condition) or modifier.characteristic_defining or modifier.per_basic_land:
            raise ValueError("static condition cannot read derived stats or an unbound target")
        fields.append(".condition = "+predicate_literal(modifier.condition,name+"_if",output,allow_target=False,allow_source=True))
    if modifier.any_colors:
        fields.append(f".any_colors = {sum(1<<COLORS.index(c) for c in modifier.any_colors)}")
    return braces(fields)


def mana_ability_literal(production):
    if (not isinstance(production, ManaProduction) or production.color not in COLORS
            or type(production.amount) is not int or not 1 <= production.amount <= 8
            or type(production.power_threshold) is not int or not 0 <= production.power_threshold <= 255
            or type(production.enhanced_amount) is not int or not 0 <= production.enhanced_amount <= 8
            or bool(production.power_threshold) != bool(production.enhanced_amount)
            or (production.enhanced_amount and production.enhanced_amount <= production.amount)
            or type(production.sacrifice_self) is not bool
            or production.sacrifice_self and (production.power_threshold or production.enhanced_amount)):
        raise ValueError("invalid bounded mana production")
    fields = [f"Color::{production.color.name.lower()}", production.amount]
    if production.power_threshold:
        fields.extend((production.power_threshold, production.enhanced_amount))
    return "{.tap = true, .mana = " + braces(fields) + (", .sacrifice_kind = SacrificeKind::self" if production.sacrifice_self else "") + "}"


def token_literal(token):
    if isinstance(token,TokenKind):
        return f"CardKind::{token.name.lower()}_token"
    if (isinstance(token,TokenReference) and token.definition is not None
            and token.definition.token and token.definition.id==token.id):
        return f"CardKind::{token.id}"
    raise ValueError(f"unresolved token reference: {getattr(token,'id',token)}")


def scalar_literal(expr,name,output,*,allow_target):
    if not expr:return "nullptr"
    parts=[".kind = ScalarKind::"+expr.kind]
    if expr.count:parts.append(".count = "+count_selector_literal(expr.count))
    if expr.multiplier!=1:parts.append(f".multiplier = {expr.multiplier}")
    if expr.condition:
        condition=predicate_literal(expr.condition,name+"_condition",output,allow_target=allow_target)
        parts.extend([f".condition = {condition}",f".when_true = {expr.when_true}",f".when_false = {expr.when_false}"])
    if expr.minimum_zero:parts.append(".minimum_zero = true")
    if expr.kind=="result":parts.append(f".slot = {expr.slot}")
    output.append(f"inline constexpr ScalarExpr {name}"+braces(parts)+";")
    return "&"+name


def command_literal(step, target):
    if step.op is Op.DISCARD:
        if target is not None or step.player not in (PlayerRecipient.CONTROLLER,PlayerRecipient.OPPONENT) or not 1<=step.amount<=127:
            raise ValueError("discard requires fixed untargeted controller/opponent")
        return f"{{.op = Op::discard_cards, .amount = {step.amount}, .player = PlayerSelector::{step.player.name.lower()}}}"
    if step.player is not None:
        if (not is_player_command(step) or not isinstance(step.player, PlayerRecipient)
                or (step.op is Op.DAMAGE and step.player is PlayerRecipient.BOTH)
                or step.source_amount or step.adds_x or step.token or step.group
                or step.duration or step.toughness or step.grant_keywords or step.layers or step.type_selector
                or (step.player is PlayerRecipient.BOUND_PLAYER and target is not Target.PLAYER)
                or not (0 if step.op in (Op.GAIN_LIFE,Op.DAMAGE) else 1)<=step.amount<=(127 if step.op in (Op.MILL,Op.LOSE_LIFE) else 32767)):
            raise ValueError("invalid explicit player command")
        return f"{{.op = Op::{step.op.name.lower()}, .amount = {step.amount}, .player = PlayerSelector::{step.player.name.lower()}}}"
    grant = ""
    if step.grant_keywords:
        allowed = {"flying", "reach", "vigilance", "haste", "first strike", "double strike",
                   "deathtouch", "trample", "lifelink", "defender", "indestructible", "hexproof", "can't block","unblockable"}
        if (step.op not in (Op.ADJUST_STATS, Op.MODIFY_GROUP,Op.MODIFY_EVENT_CREATURE)
                or len(set(step.grant_keywords)) != len(step.grant_keywords)
                or not set(step.grant_keywords).issubset(allowed)):
            raise ValueError("unsupported temporary keyword grant")
        grant = ", .granted_keywords = " + " | ".join(KEYWORDS[k] for k in step.grant_keywords)
    if step.op in (Op.TAP_GROUP,Op.UNTAP_GROUP,Op.COUNTER_GROUP,Op.DAMAGE_GROUP):
        if step.group is None or (step.op is not Op.DAMAGE_GROUP and step.group.bound_player != (target is Target.PLAYER)) or target not in (None,Target.PLAYER):
            raise ValueError("native group recipient/target mismatch")
        if step.group.skip_next_untap and step.op is not Op.TAP_GROUP:
            raise ValueError("skip_next_untap requires tap")
        if step.op in (Op.COUNTER_GROUP,Op.DAMAGE_GROUP) and (target is not None or not 1<=step.amount<=127):
            raise ValueError("counter group requires fixed positive amount and no target")
        if step.op in (Op.TAP_GROUP,Op.UNTAP_GROUP) and step.amount:
            raise ValueError("tap group has no amount")
        return f"{{.op = Op::{step.op.name.lower()}, .amount = {step.amount}, .group = {group_literal(step.group)}}}"
    if step.op in (Op.MODIFY_TARGET_BY_GRAVEYARD_COUNT,Op.MODIFY_SELF_BY_LAND_COUNT,Op.MODIFY_EVENT_CREATURE):
        expected=Target.CREATURE if step.op is Op.MODIFY_TARGET_BY_GRAVEYARD_COUNT else None
        if target is not expected or step.duration is not Duration.UNTIL_CLEANUP or not -127<=step.amount<=127 or not -127<=step.toughness<=127:
            raise ValueError("invalid scaled stat adjustment")
        return f"{{.op = Op::{step.op.name.lower()}, .amount = {step.amount}{grant}, .toughness_delta = {step.toughness}}}"
    if step.op in (Op.MODIFY_GROUP, Op.DESTROY_GROUP):
        if target is not None or step.group is None or step.group.bound_player or step.group.skip_next_untap or step.adds_x or step.source_amount or step.token:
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
    if step.token is not None and step.op not in (Op.CREATE_TOKENS,Op.CREATE_TOKENS_FROM_GRAVEYARD_COUNT,Op.CREATE_ATTACKING_TOKENS,Op.COUNTER_OR_TOKEN):
        raise ValueError("token identity requires CREATE_TOKENS")
    match step.op:
        case Op.DAMAGE if target in (Target.ANY_DAMAGEABLE, Target.CREATURE, Target.PLAYER) and step.amount >= 0:
            return f"{{Op::damage, {step.amount}}}"
        case Op.ADJUST_STATS if target in (None, Target.CREATURE) and step.duration is Duration.UNTIL_CLEANUP:
            name = "modify_self" if target is None else "modify_target"
            return f"{{.op = Op::{name}, .amount = {step.amount}{grant}, .toughness_delta = {step.toughness}}}"
        case Op.CREATE_TOKENS if 1 <= step.amount <= 8 and step.token is not None:
            return f"{{Op::create_tokens, {step.amount}, {token_literal(step.token)}}}"
        case Op.PLUS_COUNTER if target is None and 1 <= step.amount <= 127:
            return f"{{Op::plus_counter, {step.amount}}}"
        case Op.PLUS_COUNTER if target is Target.CREATURE and 1 <= step.amount <= 127:
            return f"{{Op::plus_counter_target, {step.amount}}}"
        case Op.RETURN_CREATURE_TO_BATTLEFIELD if target is Target.GRAVEYARD_CARD:
            return "{.op = Op::move_target, .destination = Zone::battlefield}"
        case Op.RETURN_TO_HAND if target in (Target.CREATURE, Target.ARTIFACT, Target.ENCHANTMENT, Target.BATTLEFIELD_PERMANENT,Target.GRAVEYARD_CARD) and not step.amount:
            return "{.op = Op::move_target, .destination = Zone::hand}"
        case Op.TAP | Op.UNTAP if target in (None,Target.CREATURE,Target.ARTIFACT,Target.ENCHANTMENT,Target.BATTLEFIELD_PERMANENT) and not step.amount:
            return f"{{Op::{step.op.name.lower()}}}"
        case Op.DESTROY if target is Target.CREATURE:
            return "{Op::destroy}"
        case Op.DESTROY if target in (Target.ARTIFACT, Target.ENCHANTMENT, Target.BATTLEFIELD_PERMANENT):
            return "{Op::destroy_permanent}"
        case Op.EXILE if target in (Target.GRAVEYARD_CARD, Target.CREATURE, Target.ARTIFACT, Target.ENCHANTMENT, Target.BATTLEFIELD_PERMANENT):
            return "{.op = Op::move_target, .destination = Zone::exile}"
        case Op.SURVEIL if target in (None,Target.CREATURE,Target.ARTIFACT,Target.ENCHANTMENT,Target.BATTLEFIELD_PERMANENT) and 1<=step.amount<=4:
            return f"{{Op::surveil, {step.amount}}}"
        case Op.SHUFFLE_LIBRARY if target is None and not step.amount:
            return "{Op::shuffle_library}"
        case Op.SCRY | Op.DRAW if (target in (None, Target.CREATURE, Target.ARTIFACT, Target.ENCHANTMENT, Target.BATTLEFIELD_PERMANENT) or (target is Target.PLAYER and step.op is Op.DRAW)) and step.amount > 0 and (step.op is Op.DRAW or step.amount <= 4):
            return f"{{Op::{step.op.name.lower()}, {step.amount}}}"
        case Op.GAIN_LIFE if target in (None, Target.CREATURE, Target.ARTIFACT, Target.ENCHANTMENT, Target.BATTLEFIELD_PERMANENT) and step.amount >= 0:
            if step.source_amount:
                return f"{{.op = Op::gain_life, .source_amount = SourceCharacteristic::{step.source_amount.name.lower()}}}"
            return f"{{Op::gain_life, {step.amount}}}"
        case Op.MILL | Op.LOSE_LIFE if 1<=step.amount<=127:
            return f"{{Op::{step.op.name.lower()}, {step.amount}}}"
        case Op.DRAIN_LIFE | Op.FORCE_DISCARD | Op.BOTH_LOSE_LIFE | Op.DAMAGE_EVENT_SUBJECT | Op.FORCE_SACRIFICE if target is None and 1<=step.amount<=127:
            return f"{{Op::{step.op.name.lower()}, {step.amount}}}"
        case Op.COUNTER_AND_UNTAP if target is Target.CREATURE and 1<=step.amount<=127:
            return f"{{Op::counter_and_untap, {step.amount}}}"
        case Op.RETURN_LANDS | Op.RETURN_DEAD_SOURCE | Op.RETURN_SELF | Op.RETURN_BATTLEFIELD_SOURCE | Op.SACRIFICE_SOURCE | Op.TAP_ATTACHED if target is None and not step.amount:
            return f"{{Op::{step.op.name.lower()}}}"
        case Op.DAMAGE_BY_LAND_COUNT if target is Target.PLAYER and not step.amount:
            return "{Op::damage_by_land_count}"
        case Op.FIGHT_TARGET if target is Target.CREATURE and not step.amount:
            return "{Op::fight_target}"
        case Op.FIGHT_BETWEEN_TARGETS if target is Target.CREATURE and not step.amount:
            return "{Op::fight_between_targets}"
        case Op.CREATURE_DEALS_DAMAGE if target is Target.CREATURE and 0<=step.amount<=16:
            return "{Op::creature_deals_damage}" if not step.amount else f"{{Op::creature_deals_damage, {step.amount}}}"
        case Op.COUNTER_OR_TOKEN if target is None and 1<=step.amount<=127 and isinstance(step.token,TokenReference) and step.token.definition is not None:
            return f"{{Op::counter_or_token, {step.amount}, {token_literal(step.token)}}}"
        case Op.CREATE_TOKENS_FROM_GRAVEYARD_COUNT | Op.CREATE_ATTACKING_TOKENS if target is None and 1<=step.amount<=8 and step.token is not None:
            return f"{{Op::{step.op.name.lower()}, {step.amount}, {token_literal(step.token)}}}"
        case Op.DESTROY_ALL_CREATURES if target is None:
            return "{.op = Op::destroy_group, .group = {.player = PlayerSelector::both}}"
        case _:
            raise ValueError(f"unsupported operation/target combination: {step!r}, {target!r}")


NATIVE_ROLE_OPS = {
    "spell": {Op.RETURN_CREATURE_TO_BATTLEFIELD,Op.MILL,Op.LOSE_LIFE,Op.FORCE_DISCARD,Op.BOTH_LOSE_LIFE,Op.COUNTER_AND_UNTAP,Op.CREATE_TOKENS_FROM_GRAVEYARD_COUNT,
              Op.TAP_GROUP,Op.UNTAP_GROUP,Op.COUNTER_GROUP,Op.DAMAGE_GROUP,Op.TAP,Op.UNTAP,Op.MODIFY_TARGET_BY_GRAVEYARD_COUNT,Op.CREATURE_DEALS_DAMAGE,Op.FIGHT_BETWEEN_TARGETS,Op.SURVEIL,Op.DISCARD,Op.SHUFFLE_LIBRARY,Op.STORE_SCALAR,Op.SEARCH_LIBRARY},
    "trigger": {Op.RETURN_CREATURE_TO_BATTLEFIELD,Op.MILL,Op.LOSE_LIFE,Op.RETURN_LANDS,Op.RETURN_DEAD_SOURCE,Op.DAMAGE_BY_LAND_COUNT,Op.FIGHT_TARGET,
                Op.COUNTER_GROUP,Op.MODIFY_SELF_BY_LAND_COUNT,Op.CREATE_ATTACKING_TOKENS,Op.DAMAGE_EVENT_SUBJECT,Op.MODIFY_EVENT_CREATURE,Op.DAMAGE_GROUP,Op.FORCE_SACRIFICE,Op.TAP_ATTACHED,Op.TAP,Op.UNTAP,Op.TAP_GROUP,Op.UNTAP_GROUP,Op.SURVEIL,Op.SHUFFLE_LIBRARY,Op.DISCARD,Op.RETURN_BATTLEFIELD_SOURCE,Op.SACRIFICE_SOURCE,Op.STORE_SCALAR,Op.SEARCH_LIBRARY,Op.COUNTER_OR_TOKEN},
    "activation": {Op.MILL,Op.LOSE_LIFE,Op.DRAIN_LIFE,Op.RETURN_SELF,Op.RETURN_BATTLEFIELD_SOURCE,Op.SACRIFICE_SOURCE,Op.TAP,Op.UNTAP,Op.COUNTER_GROUP,Op.TAP_GROUP,Op.UNTAP_GROUP,Op.SURVEIL,Op.DISCARD,Op.STORE_SCALAR,Op.SEARCH_LIBRARY},
    "mode": {Op.MILL,Op.LOSE_LIFE},
}
NATIVE_EXTENSION_OPS=set().union(*NATIVE_ROLE_OPS.values())

def program_literals(program, output, name, *, reads_source_facts=False, role="spell"):
    if program is None or not program.commands:
        raise ValueError("missing spell or ability program")
    from .ir import validate_scalar_program
    validate_scalar_program(program, role)
    if role!="spell" and (program.second_target is not None or program.second_target_optional or program.distinct_targets or any(c.use_second_target for c in program.commands)):
        raise ValueError("fixed target pairs require spell execution")
    if any(c.op is Op.SEARCH_LIBRARY for c in program.commands):
        if (role=="mode" or program.target is not None or len(program.commands)!=1 or program.commands[0].search is None
                or program.second_target or program.target_range is not None):
            raise ValueError("library search requires standalone untargeted fixed selection")
    if program.target_optional:
        from .program_projection import consumes_target
        bound={Op.DAMAGE,Op.DESTROY,Op.EXILE,Op.RETURN_TO_HAND,Op.RETURN_CREATURE_TO_BATTLEFIELD,Op.PLUS_COUNTER,Op.ADJUST_STATS,Op.TAP,Op.UNTAP,Op.DRAW,Op.GAIN_LIFE,Op.MILL,Op.LOSE_LIFE}
        independent={Op.DRAW,Op.GAIN_LIFE,Op.MILL,Op.LOSE_LIFE,Op.DAMAGE,Op.CREATE_TOKENS}
        if (role not in ("spell","trigger","activation") or program.target is None or program.second_target or program.target_range is not None
                or not any(consumes_target(c,program.target) for c in program.commands)
                or any(c.condition or c.adds_x or c.source_amount or c.op not in (bound if consumes_target(c,program.target) else independent) for c in program.commands)):
            raise ValueError("optional target requires ordinary synchronous single binding")

    if program.target is None and role=="spell" and any(c.op in (Op.TAP,Op.UNTAP) for c in program.commands):
        raise ValueError("self tap/untap requires a permanent ability")
    if program.target is not None and not any(
            player_recipient(c,program.target) is PlayerRecipient.BOUND_PLAYER
            if is_player_command(c) else bool(c.group and c.group.bound_player) if c.op in (Op.COUNTER_GROUP,Op.TAP_GROUP,Op.UNTAP_GROUP,Op.DAMAGE_GROUP) else c.op not in (Op.SCRY,Op.SURVEIL,Op.DISCARD,Op.SHUFFLE_LIBRARY,Op.CREATE_TOKENS,Op.STORE_SCALAR)
            for c in program.commands):
        raise ValueError("target is not consumed by any operation")
    if any(c.op in NATIVE_EXTENSION_OPS and c.op not in NATIVE_ROLE_OPS[role] for c in program.commands):
        raise ValueError("native extension op unsupported in "+role)
    if role!="trigger" and program.target is not Target.PLAYER and any(c.group and c.group.bound_player for c in program.commands):
        raise ValueError("bound group requires a selected player")
    if any(c.op is Op.FORCE_DISCARD for c in program.commands) and len(program.commands)<2:
        raise ValueError("force discard requires spell program continuation")
    if any(c.op is Op.RETURN_TO_HAND for c in program.commands) and len(program.commands) != 1 and not (role=="trigger" and program.target is not None):
        raise ValueError("return to hand requires a standalone instruction")
    if any(c.op is Op.RETURN_CREATURE_TO_BATTLEFIELD for c in program.commands):
        if (program.target is not Target.GRAVEYARD_CARD or program.target_relation is not RecipientController.OWN
                or program.target_kinds!=(CardType.CREATURE,) or len(program.commands)!=1):
            raise ValueError("creature return requires one creature card in your graveyard")
    target_literal(program, name, output)
    try:
        result = []
        for index, command in enumerate(program.commands):
            key = f"{name}_{index}"
            # Collect annotations before rendering the initializer. Wrapping a
            # previously rendered lambda as if it were aggregate braces would
            # produce invalid C++ when two independent annotations compose.
            assignments = []
            if command.source_amount and (not reads_source_facts or command.op is not Op.GAIN_LIFE or command.amount):
                raise ValueError("reading a source amount requires an untargeted death trigger and no constant amount")
            if command.grant_keywords and command.op not in (Op.ADJUST_STATS, Op.MODIFY_GROUP,Op.MODIFY_EVENT_CREATURE):
                raise ValueError("keyword grant requires a stat modifier")
            if command.op is Op.SEARCH_LIBRARY:
                q=command.search
                types=" | ".join("event_"+k.name.lower() for k in q.kinds) or "0"
                subtypes="{}"
                if q.subtypes:
                    sn=key+"_search_subtypes"
                    output.append(f"inline constexpr Subtype {sn}[]"+braces("Subtype::"+subtype_identifier(v) for v in q.subtypes)+";")
                    subtypes=sn
                search_name=key+"_search"
                output.append(f"inline constexpr LibrarySearch {search_name}"+braces([
                    f".any_types = {types}",f".subtypes = {subtypes}",f".basic = {str(q.basic).lower()}",
                    f".basic_or_subtype = {str(q.basic_or_subtype).lower()}",
                    f".minimum_mana_value = {q.minimum_mana_value}",f".maximum_mana_value = {q.maximum_mana_value}",
                    f".minimum = {q.minimum}",f".maximum = {q.maximum}",f".destination = Zone::{q.destination.lower()}",
                    f".reveal = {str(q.reveal).lower()}",f".tapped = {str(q.tapped).lower()}",f".optional = {str(q.optional).lower()}"]+
                    ([f".look_count = {q.look_count}",f".remaining_destination = Zone::{q.remaining_destination.lower()}",
                      f".remaining_bottom_random = {str(q.remaining_bottom_random).lower()}",f".types_or_subtypes = {str(q.types_or_subtypes).lower()}"] if q.look_count else [])+
                    ([f".post_untap_minimum_lands = {q.post_untap_minimum_lands}"] if q.post_untap_minimum_lands else []))+";")
                literal=f"{{.op = Op::search_library, .search = &{search_name}}}"
            elif command.op is Op.STORE_SCALAR:
                pointer=scalar_literal(command.amount_expr,key+"_store",output,allow_target=False)
                literal=f"{{.op = Op::store_scalar, .amount_expr = {pointer}, .result_slot = {command.result_slot}}}"
            elif command.op is Op.APPLY_LAYERS:
                valid_target = (program.target is None if command.type_selector
                                else program.target in (Target.CREATURE, Target.BATTLEFIELD_PERMANENT))
                if not valid_target or command.amount or command.toughness or command.adds_x:
                    raise ValueError("layer instruction requires a battlefield target or a dynamic type selector")
                literal = layer_literal(command, key, output)
            else:
                if command.layers or command.type_selector:
                    raise ValueError("layer changes require a layer instruction")
                # Validate ordinary operation using a positive placeholder, then
                # bind the immutable expression; the actual value is evaluated at resolution.
                literal = command_literal(replace(command,amount=1 if command.amount_expr else command.amount,
                    toughness=1 if command.toughness_expr else command.toughness), program.target)
                for field,native_field in (("amount","amount"),("toughness","toughness_delta")):
                    expr=getattr(command,field+"_expr")
                    if expr:
                        pointer=scalar_literal(expr,key+"_"+field,output,allow_target=program.target is not None)
                        assignments.append(f"step.{native_field} = 0; step.{field}_expr = {pointer};")
            if command.delay:
                if (role!="trigger" or program.target is not None or command.op not in (Op.CREATE_TOKENS,Op.CREATE_ATTACKING_TOKENS)
                        or command.delay not in ("SACRIFICE","EXILE") or not 1<=command.amount<=8
                        or command.amount_expr or command.condition or command.adds_x or not command.token):
                    raise ValueError("invalid bounded delayed token batch")
                assignments.append(f"step.delay = DelayedAction::{command.delay.lower()};")
            if command.use_second_target:
                if program.second_target is None:raise ValueError("unbound second target")
                assignments.append("step.use_second_target = true;")
            if command.result_slot!=-1 and command.op is not Op.STORE_SCALAR:
                assignments.append(f"step.result_slot = {command.result_slot};")
            if command.condition:
                condition = predicate_literal(command.condition, f"{key}_condition", output,
                                              allow_target=program.target is not None,allow_source=role in ("trigger","activation"))
                assignments.append(f"step.condition = {condition};")
            if assignments:
                literal = f"[] {{ Command step = {literal}; {' '.join(assignments)} return step; }}()"
            result.append(literal)
        return tuple(result)
    except ValueError as error:
        raise ValueError(f"program {program.key!r}: {error}") from error


def needs_choice_template(rule):
    """Fixed action templates cannot represent variable plans or modes."""
    if rule.kind is CardType.LAND:
        return False
    if rule.kicker or rule.payment_options or any(a.payment_options for a in rule.activations) or rule.modes or (rule.program and rule.program.target_range is not None):
        return True
    color = ManaType.WHITE if rule.color is ManaType.COLORLESS else rule.color
    for cost in (rule.mana, *(activation.mana for activation in rule.activations)):
        forms = mana_forms(cost, color)
        if any(f.life or f.per_x for f in forms):
            return True
    return False


def trigger_filter_literal(f, event):
    if event in (Event.UPKEEP,Event.END_STEP,Event.BEGIN_COMBAT):
        if not isinstance(f,TriggerFilter) or f != TriggerFilter(controller=f.controller) or not isinstance(f.controller,RecipientController):
            raise ValueError("phase event filter supports the active player's relation only")
        return "{}" if f.controller is RecipientController.OWN else braces([f".controller = Relation::{f.controller.name.lower()}"])
    if event is Event.OWN_ATTACK_GROUP:
        if not isinstance(f,TriggerFilter) or f != TriggerFilter(minimum_count=f.minimum_count) or not 1<=f.minimum_count<=65535:
            raise ValueError("attack group requires a positive declared count")
        return braces([f".minimum_count = {f.minimum_count}"])
    observed={Event.SELF_DIES,Event.OTHER_OWN_CREATURE_DIES,Event.OTHER_CREATURE_DIES,Event.OPPOSING_CREATURE_DIES,
              Event.DAMAGED_CREATURE_DIES,Event.ATTACKS,Event.OWN_CREATURE_ATTACKS,Event.ANY_CREATURE_ATTACKS}
    if not isinstance(f,TriggerFilter) or (event not in (Event.SPELL_CAST,Event.LAND_ENTERS,Event.OTHER_CREATURE_ENTERS,Event.CARD_DRAWN,Event.SELF_TARGETED) and event not in observed):
        raise ValueError("object filter requires a captured object event")
    if f.minimum_count or event in observed and (f.controller is not RecipientController.OWN or f.active_player is not RecipientController.ANY):
        raise ValueError("invalid event scope or count")
    if not isinstance(f.controller,RecipientController) or not isinstance(f.active_player,RecipientController):
        raise ValueError("invalid event actor filter")
    parts=[]
    if f.controller is not RecipientController.OWN:parts.append(f".controller = Relation::{f.controller.name.lower()}")
    if f.active_player is not RecipientController.ANY:parts.append(f".active_player = Relation::{f.active_player.name.lower()}")
    if event in (Event.CARD_DRAWN,Event.SELF_TARGETED):
        if event is Event.SELF_TARGETED and f.occurrence:raise ValueError("targeting occurrence requires ability frequency")
        if f.kinds or f.excluded_kinds or f.subtype or f.excluded_subtype or f.minimum_power!=-1 or f.nontoken or f.any_colors or not 0<=f.occurrence<=1022:
            raise ValueError("invalid draw event filter")
        if f.occurrence:parts.append(f".occurrence = {f.occurrence}")
        return braces(parts)
    if f.occurrence and (event is not Event.SPELL_CAST or not 1<=f.occurrence<=2):raise ValueError("cast occurrence supports first or second spell only")
    allowed={CardType.CREATURE,CardType.LAND,CardType.ARTIFACT,CardType.ENCHANTMENT}
    if event is Event.SPELL_CAST:allowed|={CardType.INSTANT,CardType.SORCERY}
    for key,types in (("any_types",f.kinds),("excluded_types",f.excluded_kinds)):
        if not set(types)<=allowed or len(types)!=len(set(types)):raise ValueError("invalid event kind filter")
        if types:parts.append(f".{key} = "+" | ".join("event_"+t.name.lower() for t in types))
    for key,value in (("subtype",f.subtype),("excluded_subtype",f.excluded_subtype)):
        if value is not None:parts.append(f".{key} = Subtype::{subtype_identifier(value)}")
    if f.minimum_power!=-1:
        if (event is not Event.OTHER_CREATURE_ENTERS and event not in observed) or not 0<=f.minimum_power<=32767:
            raise ValueError("event power filter requires creature entry")
        parts.append(f".minimum_power = {f.minimum_power}")
    if f.nontoken:
        if event is Event.SPELL_CAST:raise ValueError("nontoken filter requires entry")
        parts.append(".nontoken = true")
    if f.occurrence:parts.append(f".occurrence = {f.occurrence}")
    if f.any_colors:
        if not set(f.any_colors)<=set(COLORS) or len(set(f.any_colors))!=len(f.any_colors):
            raise ValueError("invalid observed color filter")
        parts.append(f".any_colors = {sum(1<<COLORS.index(c) for c in f.any_colors)}")
    return braces(parts)


def compile_card(rule):
    """Return C++ declarations, or fail with the card and unsupported rule."""
    try:
        return _compile_card(rule)
    except (ValueError, KeyError) as error:
        raise ValueError(f"{rule.name} ({rule.id}): {error}") from error


def _compile_card(rule):
    if rule.token and any(c.op is Op.SEARCH_LIBRARY for ability in (*rule.triggers,*rule.activations)
                          for c in ability.program.commands):
        raise ValueError("library search requires a persistent source identity")
    if not re.fullmatch(r"[a-z][a-z0-9_]*", rule.id):
        raise ValueError("native ID must be a lower-case C++ identifier")
    if not rule.cast_zones or any(zone not in CAST_ZONES for zone in rule.cast_zones):
        raise ValueError(f"unsupported cast zones {rule.cast_zones!r}")
    color = ManaType.WHITE if rule.color is ManaType.COLORLESS else rule.color
    forms = mana_forms("{0}" if rule.kind is CardType.LAND else rule.mana, color)
    face = forms[0]
    main = COLORS.index(color)
    extras = list(face.colored)
    extras[main] = 0
    output = [f"inline constexpr std::string_view rule_{rule.id}_name = {dumps(rule.name)};"]
    fields = {"color": f"Color::{color.name.lower()}", "colored_cost": face.colored[main], "generic_cost": face.generic}
    if type(rule.enters_tapped) is not bool:
        raise ValueError("enters_tapped must be boolean")
    if rule.flash:
        if rule.token or rule.kind not in (CardType.CREATURE,CardType.ENCHANTMENT,CardType.ARTIFACT):
            raise ValueError("flash requires a nontoken permanent")
        fields["instant"] = "true"
    if rule.legendary:
        if rule.token or rule.kind not in (CardType.LAND,CardType.CREATURE,CardType.ARTIFACT,CardType.ENCHANTMENT):
            raise ValueError("legendary requires a nontoken permanent")
        fields["legendary"]="true"
    if rule.enters_tapped:
        if rule.kind not in (CardType.LAND, CardType.CREATURE, CardType.ARTIFACT, CardType.ENCHANTMENT):
            raise ValueError("entry replacement requires a permanent")
        fields["enters_tapped"] = "true"
    if rule.cast_discounts:
        if rule.token or rule.kind is CardType.LAND or len(rule.cast_discounts)>4:
            raise ValueError("cast discount requires a spell and at most four rules")
        literals=[]
        for i,d in enumerate(rule.cast_discounts):
            if not 1<=d.amount<=255 or len(d.selectors)>3:raise ValueError("bad cast discount")
            p=predicate_literal(d.condition,f"{rule.id}_discount_condition_{i}",output,allow_target=False)
            parts=[f".amount = {d.amount}",f".condition = {p}"]
            if d.selectors:
                name=f"{rule.id}_discount_query_{i}"
                for q in d.selectors:
                    if q.zone not in (ZoneType.BATTLEFIELD,ZoneType.GRAVEYARD,ZoneType.EXILE) or q.exclude_source:
                        raise ValueError("discount query requires supported zone and no source")
                    if q.zone is not ZoneType.BATTLEFIELD and (q.minimum_power is not None or q.has_counter):
                        raise ValueError("live characteristic requires battlefield")
                    if d.sum_power and (q.zone is not ZoneType.BATTLEFIELD or q.kinds!=(CardType.CREATURE,)):
                        raise ValueError("sum power requires battlefield creatures")
                output.append(f"inline constexpr CountSelector {name}[]"+braces([count_selector_literal(q) for q in d.selectors])+";")
                parts.append(".selectors = "+name)
            if d.sum_power:parts.append(".sum_power = true")
            literals.append(braces(parts))
        name=f"{rule.id}_cast_discounts"
        output.append(f"inline constexpr CastDiscount {name}[]"+braces(literals)+";")
        fields["cast_discounts"]=name
    if rule.entry_rules:
        if rule.kind not in (CardType.LAND,CardType.CREATURE,CardType.ARTIFACT,CardType.ENCHANTMENT) or len(rule.entry_rules)>4:
            raise ValueError("entry rules require a permanent and at most four rules")
        literals=[]
        for i,e in enumerate(rule.entry_rules):
            if not (e.tapped ^ bool(e.plus_counters)) or not 0<=e.plus_counters<=255:
                raise ValueError("entry rule must tap or add counters")
            p=predicate_literal(e.condition,f"{rule.id}_entry_condition_{i}",output,allow_target=False)
            literals.append(braces([f".tapped = {'true' if e.tapped else 'false'}",f".plus_counters = {e.plus_counters}",f".condition = {p}"]))
        name=f"{rule.id}_entry_rules"
        output.append(f"inline constexpr EntryRule {name}[]"+braces(literals)+";")
        fields["entry_rules"]=name
    if rule.aura:
        if (rule.kind is not CardType.ENCHANTMENT or rule.program or rule.modes
                or rule.continuous or rule.mana_abilities or rule.power or rule.toughness or rule.token
                or len(rule.subtypes)!=1 or rule.subtypes[0].name!="AURA"
                or any(a.program.target is not None or tuple(c.op for c in a.program.commands)!=(Op.RETURN_BATTLEFIELD_SOURCE,)
                       for a in rule.activations)):
            raise ValueError("aura requires a creature attachment enchantment")
        fields.update(effect="Effect::aura",target="Target::creature")
        aura=rule.aura
        parts=[]
        if aura.power or aura.toughness or aura.grant_keywords:
            modifier=[]
            if aura.power:modifier.append(f".amount = {aura.power}")
            if aura.grant_keywords:modifier.append(".granted_keywords = "+" | ".join(KEYWORDS[k] for k in aura.grant_keywords))
            if aura.toughness:modifier.append(f".toughness_delta = {aura.toughness}")
            parts.append(".modifier = "+braces(modifier))
        if aura.restrict_combat:parts.append(".restrict_combat = true")
        if aura.skip_untap:parts.append(".skip_untap = true")
        if aura.granted_trigger:
            if aura.granted_trigger!="OPPOSING_DEATH_COUNTER":raise ValueError("unsupported granted trigger")
            parts.append(".grant = GrantedTrigger::opposing_death_counter")
        if parts:fields["aura"]=braces(parts)
        if rule.flash:fields["instant"]="true"
    elif rule.basic_land:
        if (rule.kind is not CardType.LAND or rule.mana is not None or rule.printed_colors or rule.color not in COLORS
                or len(rule.subtypes)!=1 or rule.subtypes[0].name != dict(zip(COLORS,("PLAINS","ISLAND","SWAMP","MOUNTAIN","FOREST")))[rule.color]
                or rule.triggers or rule.activations or rule.mana_abilities or rule.continuous or rule.enters_tapped
                or rule.program or rule.modes or rule.keywords or rule.power or rule.toughness or rule.token or rule.artifact):
            raise ValueError("invalid implicit basic land definition")
        fields["effect"]="Effect::none"
    elif rule.kind is CardType.LAND:
        if (rule.mana is not None or rule.printed_colors or any(s.name != "GATE" for s in rule.subtypes) or rule.keywords or rule.artifact
                or rule.power or rule.toughness or rule.program or rule.modes or rule.kicker or rule.choice
                or rule.continuous or not (rule.mana_abilities or rule.activations) or rule.cast_zones != (ZoneType.HAND,)
                or any(p.amount != 1 or p.power_threshold or p.enhanced_amount or p.sacrifice_self for p in rule.mana_abilities)):
            raise ValueError("land requires supported explicit abilities and literal subtypes")
        if any(a.active_zones!=(ZoneType.BATTLEFIELD,) or (a.program.target is None and any(c.op in (Op.ADJUST_STATS,Op.PLUS_COUNTER,Op.MODIFY_SELF_BY_LAND_COUNT) for c in a.program.commands)) for a in rule.activations):
            raise ValueError("land activation requires battlefield and no creature-only source effects")
        if not rule.mana_abilities:fields["no_intrinsic_land_mana"]="true"
        if len(rule.triggers) > 4 or any(t.event is not Event.SELF_ENTERS or t.program.target is not None
                or any(c.op not in (Op.DRAW, Op.GAIN_LIFE, Op.SCRY) for c in t.program.commands) for t in rule.triggers):
            raise ValueError("land triggers must be untargeted SELF_ENTERS draw/life/scry effects")
        fields["effect"] = "Effect::none"
    elif rule.kind is CardType.CREATURE:
        if rule.program or rule.modes or rule.kicker or not 0 <= rule.power <= 255 or not 0 <= rule.toughness <= 255 or (rule.toughness==0 and not any(m.characteristic_defining for m in rule.continuous) and not any(e.plus_counters and e.condition is None for e in rule.entry_rules)):
            raise ValueError("unsupported creature cast instructions or stats")
        fields.update(effect="Effect::creature", power=rule.power, toughness=rule.toughness)
    elif rule.kind in (CardType.ARTIFACT, CardType.ENCHANTMENT):
        if (rule.program or rule.modes or rule.kicker or rule.power or rule.toughness or (rule.subtypes and not (rule.token and rule.kind is CardType.ARTIFACT))
                or rule.artifact or face.per_x or face.life
                or any(keyword != "can't be countered" for keyword in rule.keywords)):
            raise ValueError("unsupported standalone artifact/enchantment properties")
        if any(t.event in (Event.SELF_DIES, Event.ATTACKS, Event.BECOMES_BLOCKED) for t in rule.triggers):
            raise ValueError("creature-only event on a noncreature permanent")
        programs = [a.program for a in rule.activations] + [t.program for t in rule.triggers]
        if any(p.target is None and any(c.op in (Op.ADJUST_STATS, Op.PLUS_COUNTER, Op.MODIFY_SELF_BY_LAND_COUNT) for c in p.commands)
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
                if program.target_range is not None or any(c.op in (Op.SCRY, Op.MODIFY_GROUP, Op.DESTROY_GROUP) or c.adds_x or (c.op is Op.ADJUST_STATS and program.target is None)
                       for c in program.commands):
                    raise ValueError(f"unsupported continuation or parameter in {program.key!r}")
                name = f"{rule.id}_mode_{index}"
                commands = program_literals(program, output, name,role="mode")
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
            scalar_x=any(e and e.kind=="payment_x" for c in program.commands for e in (c.amount_expr,c.toughness_expr))
            if scalar_x and (not face.per_x or program.target_range is not None or program.target_optional or rule.kicker or face.life or program.target_maximum_is_x):
                raise ValueError("payment scalar requires a fixed synchronous X-cost spell")
            if program.second_target is not None:
                dual={Op.CREATURE_DEALS_DAMAGE,Op.FIGHT_BETWEEN_TARGETS}
                bound={Op.ADJUST_STATS,Op.PLUS_COUNTER,Op.TAP,Op.UNTAP,Op.DESTROY,Op.EXILE}
                if (program.target is not Target.CREATURE or program.second_target is not Target.CREATURE
                        or program.target_optional or program.target_range is not None
                        or not all(c.op in dual|bound and not (c.condition or c.adds_x or c.source_amount or c.result_slot!=-1 or c.player
                            or (c.op in dual and c.use_second_target)
                            or any(e.kind not in ("target_power","target_toughness","payment_x") for e in (c.amount_expr,c.toughness_expr) if e)) for c in program.commands)
                        or not any(c.op in dual or not c.use_second_target for c in program.commands)
                        or not any(c.op in dual or c.use_second_target for c in program.commands)):
                    raise ValueError("unsupported fixed target pair")
                literal=f"TargetSpec{{Target::creature, Relation::{program.second_target_relation.name.lower()}}}"
                if program.second_target_optional:
                    literal=f"[] {{ TargetSpec spec = {literal}; spec.optional = true; return spec; }}()"
                fields["second_target"]=literal
                if program.distinct_targets:fields["distinct_fixed_targets"]="true"
            elif any(c.op in (Op.CREATURE_DEALS_DAMAGE,Op.FIGHT_BETWEEN_TARGETS) or c.use_second_target for c in program.commands) or program.distinct_targets or program.second_target_optional:
                raise ValueError("two creature bindings required")
            if program.target_maximum_is_x and (program.target_range is None or not face.per_x):
                raise ValueError("an X target maximum requires a target range and an X cost")
            if program.target_range is not None:
                low, high = program.target_range
                if (not 0 <= low <= high <= 256 or not high or program.target is not Target.CREATURE
                        or tuple(c.op for c in program.commands) != (Op.ADJUST_STATS,) or rule.kicker
                        or program.commands[0].condition or program.commands[0].adds_x or program.blocking_or_blocked or program.second_target):
                    raise ValueError("a target range requires one unconditional creature stat adjustment")
                fields.update(minimum_targets=low, maximum_targets=high)
                if program.target_maximum_is_x:
                    fields["target_maximum_is_x"] = "true"
            if program and tuple(c.op for c in program.commands) == (Op.COUNTER,):
                if program.target is not Target.SPELL or program.slot != "target" or program.commands[0].condition:
                    raise ValueError("counter requires one spell target")
                target_literal(program, rule.id, output)
                fields["effect"] = "Effect::counter"
            else:
                commands = program_literals(program, output, rule.id)
                if any(c.op is Op.ADJUST_STATS and program.target is None for c in program.commands):
                    raise ValueError("self adjustment requires an activated ability")
                if len(commands) == 1 and program.commands[0].op not in (Op.SCRY,Op.SURVEIL,Op.DISCARD,Op.SEARCH_LIBRARY):
                    fields.update(effect="Effect::command", immediate=commands[0])
                else:
                    if rule.kicker or face.life or (face.per_x and not scalar_x) or any(c.adds_x for c in program.commands):
                        raise ValueError("spell programs with continuations require a fixed cost")
                    name = f"{rule.id}_commands"
                    output.append(f"inline constexpr Command {name}[]{braces(commands)};")
                    fields.update(effect="Effect::program", spell_commands=name)
            fields["target"] = target_literal(program, rule.id)
        if rule.kind is CardType.INSTANT:
            fields["instant"] = "true"
    else:
        raise ValueError(f"unsupported card type {rule.kind!r}")

    if rule.token:
        if rule.kind not in (CardType.CREATURE,CardType.ARTIFACT) or rule.mana!="{0}" or (rule.kind is CardType.CREATURE and not rule.printed_colors) or rule.cast_zones!=(ZoneType.HAND,):
            raise ValueError("token requires zero-cost creature or artifact and no cast permission")
        # Token allocation changes the indexed definition and retains source
        # identity on the stack. For now restrict the token's own ability to
        # fixed synchronous player operations, without new layout features.
        if rule.kind is CardType.ARTIFACT and any(
                a.program.target is not None or a.payment_options or a.active_zones!=(ZoneType.BATTLEFIELD,)
                or any(c.op not in (Op.DRAW,Op.GAIN_LIFE,Op.MILL,Op.LOSE_LIFE)
                       or c.amount_expr or c.condition for c in a.program.commands)
                for a in rule.activations):
            raise ValueError("artifact token activation requires a fixed synchronous player program")
        fields["token"]="true"
    if rule.choice and not rule.modes:
        raise ValueError("composite choice requires modes")
    mana_rows=[]
    if rule.mana_abilities:
        if (rule.kind not in (CardType.LAND, CardType.CREATURE, CardType.ARTIFACT, CardType.ENCHANTMENT)
                or not 1 <= len(rule.mana_abilities) <= 5):
            raise ValueError("mana abilities require a permanent")
        if any(p.sacrifice_self for p in rule.mana_abilities) and rule.kind is CardType.LAND:
            raise ValueError("consumable mana land is not yet a supported land definition")
        mana_rows = [mana_ability_literal(production) for production in rule.mana_abilities]
        if len({production.color for production in rule.mana_abilities}) != len(mana_rows):
            raise ValueError("duplicate mana output color")
        if not rule.activations:
            output.append(f"inline constexpr Activation {rule.id}_mana[]{braces(mana_rows)};")
            fields["activations"] = f"{rule.id}_mana"
    if len(rule.activations)+len(mana_rows)>32:
        raise ValueError("more than 32 native activated abilities")
    if rule.activations:
        rows = []
        for index, activation in enumerate(rule.activations):
            program = activation.program
            if activation.active_zones!=(ZoneType.BATTLEFIELD,):
                if (activation.active_zones!=(ZoneType.GRAVEYARD,) or activation.tap or activation.sacrifice_subtype or activation.sacrifice_kind
                        or (tuple(c.op for c in program.commands)!=(Op.RETURN_SELF,) and not activation.exile_self) or (activation.exile_self and any(c.op is Op.RETURN_SELF for c in program.commands))):
                    raise ValueError("unsupported activation zone")
            elif activation.exile_self or any(c.op is Op.RETURN_SELF for c in program.commands):
                raise ValueError("RETURN_SELF requires graveyard activation")
            commands = program_literals(program, output, f'{rule.id}_activation_{index}',role='activation')
            choices={Op.SCRY,Op.SURVEIL,Op.DISCARD}
            if any(c.op in choices for c in program.commands) and (program.target is not None or any(c.op in choices for c in program.commands[:-1])):
                raise ValueError("ability choices must be untargeted and terminal")
            if len(commands)>1:
                safe={Op.DRAW,Op.GAIN_LIFE,Op.MILL,Op.LOSE_LIFE,Op.DAMAGE,Op.PLUS_COUNTER,Op.TAP,Op.UNTAP,Op.ADJUST_STATS,Op.CREATE_TOKENS,Op.COUNTER_GROUP,Op.TAP_GROUP,Op.UNTAP_GROUP,Op.DRAIN_LIFE,Op.SCRY,Op.SURVEIL,Op.DISCARD,Op.RETURN_BATTLEFIELD_SOURCE,Op.SACRIFICE_SOURCE,Op.STORE_SCALAR}
                if any(c.op not in safe or c.adds_x for c in program.commands):raise ValueError("unsupported activation continuation")
            options = mana_forms(activation.mana, color)
            if activation.life_cost:
                if activation.payment_options or any(f.life for f in options):raise ValueError("ambiguous life cost")
                options=[ManaForm(f.colored,f.generic,activation.life_cost,f.per_x) for f in options]
            row = [f".cost = {options[0].initializer(color)}", f".command = {commands[0]}"]
            if activation.active_zones!=(ZoneType.BATTLEFIELD,):
                row.append(".zones = zone_bit(Zone::graveyard)")
            if program.target is not None:
                row.append(f".target = {target_literal(program, f'{rule.id}_activation_{index}')}")
            if activation.tap:
                row.append(".tap = true")
            if activation.sacrifice_kind is not None and activation.sacrifice_subtype is not None:
                raise ValueError("choose a sacrifice kind or a subtype, not both")
            if activation.sacrifice_subtype is not None:
                if activation.tap:
                    raise ValueError("unsupported or combined sacrifice cost")
                row.append(f".sacrifice_subtype = Subtype::{subtype_identifier(activation.sacrifice_subtype)}")
            if any(option.effect_bonus for option in activation.payment_options):
                raise ValueError("activated payment bonuses are not yet authored")
            if activation.payment_options or len(options) > 1 or options[0].life or options[0].per_x:
                table = f"{rule.id}_activation_{index}_payments"
                output.append(payments(table, payment_options(activation.payment_options,options[0],color) if activation.payment_options else [(form, 0) for form in options], color))
                row.append(f".payments = {table}")
            if program.commands[0].adds_x:
                if not options[0].per_x:
                    raise ValueError(f"activation {program.key!r} uses X with a fixed cost")
                row.append(".add_x_to_command = true")
            if activation.sacrifice_kind is not None:
                if (activation.tap and activation.sacrifice_kind is not SacrificeKind.SELF) or not isinstance(activation.sacrifice_kind, SacrificeKind):
                    raise ValueError("unsupported sacrifice kind")
                row.append(f".sacrifice_kind = SacrificeKind::{activation.sacrifice_kind.name.lower()}")
            if len(commands)>1:
                table=f"{rule.id}_activation_{index}_continuation"
                output.append(f"inline constexpr Command {table}[]{braces(commands[1:])};")
                row.append(f".continuation = {table}")
            if activation.sorcery:row.append(".sorcery = true")
            if activation.exile_self:row.append(".exile_self = true")
            rows.append(braces(row))
        output.append(f"inline constexpr Activation {rule.id}_abilities[]{braces(rows+mana_rows)};")
        fields["activations"] = f"{rule.id}_abilities"

    if rule.triggers:
        rows = []
        for index, trigger in enumerate(rule.triggers):
            program = trigger.program
            allowed = (Op.DRAW, Op.GAIN_LIFE, Op.MILL, Op.LOSE_LIFE, Op.COUNTER_GROUP,Op.MODIFY_SELF_BY_LAND_COUNT,Op.CREATE_ATTACKING_TOKENS,Op.DAMAGE_EVENT_SUBJECT,Op.MODIFY_EVENT_CREATURE,Op.DAMAGE_GROUP,Op.FORCE_SACRIFICE,Op.TAP_ATTACHED,Op.DESTROY_GROUP,Op.TAP,Op.UNTAP,Op.TAP_GROUP,Op.UNTAP_GROUP,Op.SHUFFLE_LIBRARY)
            if program.target is None:allowed+=(Op.SCRY,Op.SURVEIL,Op.DISCARD,Op.RETURN_BATTLEFIELD_SOURCE,Op.SACRIFICE_SOURCE,Op.STORE_SCALAR,Op.SEARCH_LIBRARY,Op.COUNTER_OR_TOKEN)
            if any(c.op is Op.COUNTER_OR_TOKEN for c in program.commands):
                if (rule.kind is not CardType.CREATURE or trigger.optional or trigger.binding.name!="NONE" or program.target is not None
                    or program.commands[-1].op is not Op.COUNTER_OR_TOKEN
                    or any(c.op not in (Op.DRAW,Op.GAIN_LIFE,Op.LOSE_LIFE,Op.MILL) for c in program.commands[:-1])
                    or (trigger.event is Event.OTHER_CREATURE_ENTERS and not (trigger.once_per_turn or trigger.filter and trigger.filter.nontoken))):
                    raise ValueError("counter-or-token requires a mandatory terminal untargeted creature trigger")
            choices={Op.SCRY,Op.SURVEIL,Op.DISCARD}
            if any(c.op in choices for c in program.commands) and (program.target is not None or any(c.op in choices for c in program.commands[:-1])):
                raise ValueError("ability choices must be untargeted and terminal")
            if len(program.commands)>1 and any(c.op is Op.FORCE_SACRIFICE for c in program.commands):
                raise ValueError("sacrifice decision requires a standalone instruction")
            if all(c.op is not Op.DAMAGE or c.player is not None for c in program.commands):
                allowed+=(Op.DAMAGE,)
            if any(c.op is Op.CREATE_ATTACKING_TOKENS for c in program.commands) and trigger.event not in (Event.ATTACKS,Event.OWN_CREATURE_ATTACKS):
                raise ValueError("attacking tokens require an attack event")
            if trigger.event is Event.SELF_DIES:allowed+=(Op.RETURN_DEAD_SOURCE,Op.RETURN_LANDS)
            if trigger.event is not Event.OTHER_CREATURE_ENTERS or (trigger.once_per_turn or trigger.filter and trigger.filter.nontoken):
                allowed += (Op.CREATE_TOKENS,)
            if trigger.event is not Event.SELF_DIES:
                allowed += (Op.ADJUST_STATS, Op.PLUS_COUNTER, Op.MODIFY_GROUP)
            if trigger.event in (Event.LIFE_GAINED,Event.LIFE_CHANGED):
                allowed = tuple(op for op in allowed if op is not Op.GAIN_LIFE)
            if program.target is not None:
                # Targeted mandatory triggers use the existing native target decision.
                allowed = (Op.DAMAGE, Op.ADJUST_STATS, Op.DESTROY, Op.EXILE, Op.PLUS_COUNTER, Op.RETURN_TO_HAND,Op.RETURN_CREATURE_TO_BATTLEFIELD,Op.TAP,Op.UNTAP,Op.STORE_SCALAR)
                if trigger.event is Event.SELF_ENTERS: allowed += (Op.DAMAGE_BY_LAND_COUNT,Op.FIGHT_TARGET)
                if program.target is Target.PLAYER or len(program.commands)>1: allowed += tuple(PLAYER_OPS)
                if len(program.commands)>1:
                    from .program_projection import consumes_target
                    bound=[c for c in program.commands if consumes_target(c,program.target)]
                    if len(bound)!=1 or any(c.op not in (*PLAYER_OPS,Op.DAMAGE,Op.CREATE_TOKENS,Op.STORE_SCALAR) for c in program.commands if not consumes_target(c,program.target)) or any(c.op in (Op.FIGHT_TARGET,Op.DAMAGE_BY_LAND_COUNT) for c in program.commands):
                        raise ValueError("targeted sequence requires one ordinary bound operation")
                    if trigger.event is not Event.OTHER_CREATURE_ENTERS or (trigger.once_per_turn or trigger.filter and trigger.filter.nontoken):allowed+=(Op.CREATE_TOKENS,)
                if trigger.event in (Event.LIFE_GAINED,Event.LIFE_CHANGED):allowed=tuple(op for op in allowed if op is not Op.GAIN_LIFE)
                if program.target_range is not None:
                    raise ValueError("targeted trigger requires a single selected target")
            if any(command.op in (Op.FIGHT_TARGET,Op.DAMAGE_BY_LAND_COUNT) and command.condition for command in program.commands):
                raise ValueError("conditional special legacy targeted command unsupported")
            if any(command.op not in allowed for command in program.commands):
                raise ValueError(f"unsupported trigger {trigger.event!r} / {program.key!r}")
            key = f"{rule.id}_trigger_{index}"
            command, *continuation = program_literals(program, output, key,
                                                      reads_source_facts=trigger.event is Event.SELF_DIES,role="trigger")
            event = f"Event::{trigger.event.name.lower()}"
            parts=[f".event = {event}",f".command = {command}"]
            binding=trigger.binding.name
            if binding=="PLAYER" and trigger.event not in (Event.ATTACKS,Event.OWN_CREATURE_ATTACKS,Event.COMBAT_DAMAGE_PLAYER):
                raise ValueError("event has no player binding")
            if binding=="CREATURE" and trigger.event is not Event.OTHER_CREATURE_ENTERS:raise ValueError("event has no creature binding")
            if binding!="NONE":
                if program.target is not None:raise ValueError("cannot combine event and chosen targets")
                parts.append(f".binding = EventBinding::{binding.lower()}")
            for step in program.commands:
                if (step.op in (Op.CREATE_ATTACKING_TOKENS,Op.DAMAGE_EVENT_SUBJECT,Op.FORCE_SACRIFICE) or
                    (step.group and step.group.bound_player)) and binding!="PLAYER":raise ValueError("operation needs event player")
                if step.op is Op.MODIFY_EVENT_CREATURE and binding!="CREATURE":raise ValueError("operation needs event creature")
                if step.op is Op.TAP_ATTACHED and (not rule.aura or trigger.event is not Event.SELF_ENTERS):raise ValueError("tap attached requires aura entry")

            if trigger.maximum_event_power!=-1:
                if trigger.event not in (Event.OTHER_CREATURE_ENTERS,Event.OWN_CREATURE_ATTACKS,Event.ATTACKS,Event.ANY_CREATURE_ATTACKS,Event.SELF_DIES,Event.OTHER_OWN_CREATURE_DIES,Event.OTHER_CREATURE_DIES,Event.OPPOSING_CREATURE_DIES,Event.DAMAGED_CREATURE_DIES) or not 0<=trigger.maximum_event_power<=32767:
                    raise ValueError("trigger event power filter requires a captured power")
                parts.append(f".maximum_event_power = {trigger.maximum_event_power}")
            if trigger.required_event_keywords:
                if trigger.event not in (Event.OTHER_CREATURE_ENTERS,Event.ANY_CREATURE_ATTACKS,Event.OWN_CREATURE_ATTACKS,Event.ATTACKS,Event.SELF_DIES,Event.OTHER_OWN_CREATURE_DIES,Event.OTHER_CREATURE_DIES,Event.OPPOSING_CREATURE_DIES,Event.DAMAGED_CREATURE_DIES):
                    raise ValueError("event keyword filter requires captured keywords")
                parts.append(".required_event_keywords = "+" | ".join(KEYWORDS[k] for k in trigger.required_event_keywords))
            if trigger.allow_own_entry:
                if trigger.event is not Event.OTHER_CREATURE_ENTERS:raise ValueError("allow_own_entry requires entry event")
                parts.append(".allow_own_entry = true")
            if trigger.own_creature_minimum_power:
                if not 1<=trigger.own_creature_minimum_power<=255:raise ValueError("invalid own power threshold")
                parts.append(f".own_creature_minimum_power = {trigger.own_creature_minimum_power}")
            if trigger.requires_opponent_life_loss:parts.append(".requires_opponent_life_loss = true")
            if continuation:
                output.append(f"inline constexpr Command {key}_steps[]{braces(continuation)};")
                parts.append(f".continuation = {key}_steps")
            if trigger.optional:
                if binding!="NONE":raise ValueError("optional event-bound resolution is unsupported")
                parts.append(".optional = true")
            if program.target is not None:parts.append(f".target = {target_literal(program,key)}")
            if trigger.filter is not None:parts.append(f".filter = {trigger_filter_literal(trigger.filter,trigger.event)}")
            if trigger.condition is not None:
                parts.append(".condition = "+predicate_literal(trigger.condition,key+"_if",output,allow_target=False,allow_source=True))
            if trigger.once_per_turn:parts.append(".once_per_turn = true")
            if trigger.event is Event.LIFE_CHANGED and not trigger.once_per_turn and any(c.op in (Op.LOSE_LIFE,Op.DAMAGE) for c in program.commands):
                raise ValueError("unlimited life-change feedback requires a finite limit")
            if trigger.event is Event.SELF_TARGETED and program.target is not None and not trigger.once_per_turn:
                raise ValueError("targeting feedback requires a finite ability limit")
            if trigger.event is Event.SELF_COUNTERS_ADDED and not trigger.once_per_turn and any(c.op in (Op.PLUS_COUNTER,Op.COUNTER_GROUP,Op.COUNTER_OR_TOKEN) for c in program.commands):
                raise ValueError("unlimited counter feedback requires a finite limit")
            rows.append(braces(parts))
        output.append(f"inline constexpr Trigger {rule.id}_triggers[]{braces(rows)};")
        fields["triggers"] = f"{rule.id}_triggers"

    if rule.continuous:
        if rule.kind not in (CardType.CREATURE, CardType.ARTIFACT, CardType.ENCHANTMENT) or len(rule.continuous) > 4:
            raise ValueError("continuous modifiers require a permanent and at most four rules")
        rows = [static_literal(rule, modifier, f"{rule.id}_static_{i}", output) for i,modifier in enumerate(rule.continuous)]
        output.append(f"inline constexpr StaticRule {rule.id}_continuous[]{braces(rows)};")
        fields["continuous"] = f"{rule.id}_continuous"

    if set(rule.keywords) & TRIGGERED_KEYWORDS.keys() and rule.kind is not CardType.CREATURE:
        raise ValueError("triggered keyword requires a creature")
    keywords = [KEYWORDS[keyword] for keyword in rule.keywords if keyword != "can't be countered"]
    if keywords:
        fields["keywords"] = " | ".join(keywords)
    if "can't be countered" in rule.keywords:
        fields["uncounterable"] = "true"
    if any(extras):
        fields["extra_mana"] = braces(extras)
    if rule.subtypes:
        subtypes = [f"Subtype::{subtype_identifier(subtype)}" for subtype in rule.subtypes]
        fields["subtype"] = subtypes[0]
        if len(subtypes) > 1:
            fields["additional_subtypes"] = " | ".join(f"subtype_bit({s})" for s in subtypes[1:])
    if rule.artifact:
        fields["artifact"] = "true"

    if rule.gain_replacement_bonus:
        if rule.kind not in (CardType.CREATURE,CardType.ENCHANTMENT,CardType.ARTIFACT) or not 1<=rule.gain_replacement_bonus<=255:raise ValueError("invalid life replacement")
        fields["gain_replacement_bonus"]=rule.gain_replacement_bonus
    if rule.requires_attacker:
        if rule.kind is not CardType.INSTANT:raise ValueError("attacker restriction requires instant")
        fields["requires_attacker"]="true"
    if rule.own_flying_discount:
        if rule.kind not in (CardType.INSTANT,CardType.SORCERY) or not 1<=rule.own_flying_discount<=8:raise ValueError("invalid flying discount")
        fields["own_flying_discount"]=rule.own_flying_discount
    if rule.discard_cost:
        if rule.token or rule.kind is CardType.LAND:raise ValueError("invalid discard cast cost")
        fields["discard_cost"]="true"
    if rule.payment_options and (rule.kicker or rule.modes or face.per_x or rule.token or rule.kind is CardType.LAND or len(forms)>1):
        raise ValueError("unsupported explicit payment combination")
    all_forms = payment_options(rule.payment_options,face,color) if rule.payment_options else [(form,0) for form in forms]
    if rule.program and any(c.amount_expr or c.toughness_expr for c in rule.program.commands) and (rule.kicker or any(bonus for _,bonus in all_forms)):
        raise ValueError("payment effect bonus cannot combine with a scalar")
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
    if any(bonus for _,bonus in all_forms):
        if not rule.program or len(rule.program.commands)!=1 or rule.program.commands[0].op not in (Op.DAMAGE,Op.ADJUST_STATS):
            raise ValueError("payment effect bonus requires one immediate damage/stat operation")
        for _,bonus in all_forms:
            command_literal(replace(rule.program.commands[0],amount=rule.program.commands[0].amount+bonus),rule.program.target)
    if len(all_forms) > 1 or face.per_x or face.life:
        table = f"{rule.id}_payments"
        output.append(payments(table, all_forms, color))
        fields["payments"] = table
    if rule.token and not rule.printed_colors:
        fields["printed_color_mask"] = 1 << len(COLORS)  # explicit colorless token
    elif len(forms)>1 or (rule.token and len(rule.printed_colors)>1):
        fields["printed_color_mask"] = sum(1 << COLORS.index(c) for c in rule.printed_colors if c in COLORS)
    if rule.program and any(command.adds_x for command in rule.program.commands):
        if not face.per_x:
            raise ValueError("spell uses X with a fixed cost")
        fields["add_x_to_immediate"] = "true"
    if rule.cast_zones != (ZoneType.HAND,):
        fields["cast_zones"] = " | ".join(f"zone_bit(Zone::{CAST_ZONES[zone]})" for zone in rule.cast_zones)

    order = (
        "color", "colored_cost", "generic_cost", "effect", "target", "power", "toughness", "instant",
        "keywords", "triggers", "activations", "continuous", "gain_replacement_bonus","spell_commands", "immediate", "uncounterable", "requires_attacker","token","own_flying_discount", "subtype","aura", "extra_mana","second_target","discard_cost",
        "artifact", "payments", "add_x_to_immediate", "modes", "non_aura_enchantment", "cast_zones", "additional_subtypes", "mode_combinations",
        "minimum_targets", "maximum_targets", "target_maximum_is_x", "enters_tapped", "printed_color_mask", "cast_discounts", "entry_rules", "legendary", "no_intrinsic_land_mana", "distinct_fixed_targets",
    )
    lines = [f"    .{key} = {fields[key]}," for key in order if key in fields and fields[key] != 0]
    output.extend((f"inline constexpr Definition rule_{rule.id}{{", *lines, "};"))
    return "\n".join(output)
