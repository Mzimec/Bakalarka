"""Decode explicitly authored JSON definitions into the reference RuleCard IR.

Schema 1 accepts fixed-cost programs; schema 2 also supports explicit
variable-X damage and fixed-cost choose-one modal spells. Schema 3 also
accepts source-stat life gain in untargeted death triggers. Schema 4 adds
controller-scoped events and source counter/stat trigger effects. Schema 5 adds
fixed token creation, tap costs and mandatory targeted entry triggers. Schema 6
adds other-creature death events, ordered triggers and explicit subtype sacrifice costs.
Schema 7 adds standalone artifacts/enchantments, controller-restricted targets and sacrifice kinds.
Schema 8 adds static stat modifiers and explicit untargeted creature-group instructions.
Schema 9 also supports opt-in group and fixed creature-target characteristic filters. Dynamic recipes
require an explicit entity-choice or rules-only staging policy.
There is no rules-text interpretation or external import.
The reference compiler and encoder generators remain responsible for their
own capability checks.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import re
import sys
from typing import Any
from dataclasses import replace

SCHEMA_VERSION = 9
BASE_TRIGGER_EVENTS = ("SELF_ENTERS", "SELF_DIES")
EXTENDED_TRIGGER_EVENTS = (*BASE_TRIGGER_EVENTS, "OTHER_CREATURE_ENTERS",
                           "LIFE_GAINED", "ATTACKS", "OWN_CREATURE_ATTACKS",
                           "OWN_ATTACK_GROUP", "UPKEEP", "END_STEP")
TOKEN_TRIGGER_EVENTS = (*EXTENDED_TRIGGER_EVENTS, "BECOMES_BLOCKED", "ANY_CREATURE_ATTACKS")
DEATH_TRIGGER_EVENTS = (*TOKEN_TRIGGER_EVENTS, "OTHER_OWN_CREATURE_DIES",
                        "OTHER_CREATURE_DIES", "OPPOSING_CREATURE_DIES")
TOKEN_KINDS = ("GOBLIN", "SPIRIT", "CAT")
SACRIFICE_KINDS = ("CREATURE", "OTHER_CREATURE", "SELF")
SCOPED_TARGETS = ("CREATURE", "ARTIFACT", "ENCHANTMENT", "PLAYER", "BATTLEFIELD_PERMANENT", "GRAVEYARD_CARD")
PERMANENT_KINDS = ("CREATURE", "ARTIFACT", "ENCHANTMENT")
STAT_RECIPIENTS = ("SELF", "OTHER_OWN_CREATURES", "OWN_CREATURES", "OPPOSING_CREATURES", "ALL_CREATURES", "ALL_OTHER_CREATURES")
SPELL_REDUCTION_RECIPIENTS = ("OWN_CREATURE_SPELLS", "OWN_ARTIFACT_SPELLS", "OWN_INSTANT_SORCERY_SPELLS", "OWN_SPELLS")
STATIC_RECIPIENTS = STAT_RECIPIENTS + SPELL_REDUCTION_RECIPIENTS
GROUP_OPS = ("MODIFY_GROUP", "DESTROY_GROUP")
GROUP_FILTER_KEYWORDS = ("flying", "reach", "vigilance", "haste", "first strike", "double strike",
                         "deathtouch", "trample", "lifelink", "defender", "indestructible", "hexproof")
# Only keywords represented by both the native engine and neural vocabulary.
GRANT_KEYWORDS = (*GROUP_FILTER_KEYWORDS, "can't block", "unblockable")
GRANT_ALIASES = ("GRANT_KEYWORD", "GRANT_KEYWORDS", "MODIFY_STATS", "DEAL_DAMAGE", "ADD_COUNTERS")
SOURCE_AMOUNTS = ("POWER", "TOUGHNESS", "COUNTERS")
COLOR_NAMES = dict(zip("WUBRG", ("WHITE", "BLUE", "BLACK", "RED", "GREEN")))
CARD_ID = re.compile(r"[a-z][a-z0-9_]*\Z")
MANA_TOKEN = re.compile(r"\{([0-9]+|[WUBRGX]|[WUBRG]/[WUBRG]|2/[WUBRG])\}")
OPS = {
    "DAMAGE": {"ANY_DAMAGEABLE", "CREATURE", "PLAYER"},
    "ADJUST_STATS": {"CREATURE", None},
    "DESTROY": {"ARTIFACT", "ENCHANTMENT", "CREATURE", "BATTLEFIELD_PERMANENT"},
    "EXILE": {"GRAVEYARD_CARD", "CREATURE", "ARTIFACT", "ENCHANTMENT", "BATTLEFIELD_PERMANENT"},
    "SCRY": {None, "CREATURE", "ARTIFACT", "ENCHANTMENT", "BATTLEFIELD_PERMANENT"},
    "DRAW": {None, "CREATURE", "ARTIFACT", "ENCHANTMENT", "BATTLEFIELD_PERMANENT"},
    "COUNTER": {"SPELL"},
    "DESTROY_ALL_CREATURES": {None},
    "GAIN_LIFE": {None, "CREATURE", "ARTIFACT", "ENCHANTMENT", "BATTLEFIELD_PERMANENT"},
    "PLUS_COUNTER": {None, "CREATURE"},
    "RETURN_TO_HAND": {"CREATURE", "ARTIFACT", "ENCHANTMENT", "BATTLEFIELD_PERMANENT", "GRAVEYARD_CARD"},
    "CREATE_TOKENS": {None},
    "MODIFY_GROUP": {None},
    "DESTROY_GROUP": {None},
}


NATIVE_EXTENSION_OPS = {
    "RETURN_CREATURE_TO_BATTLEFIELD": {"GRAVEYARD_CARD"},
    "MILL": {None}, "LOSE_LIFE": {None}, "DRAIN_LIFE": {None}, "RETURN_LANDS": {None},
    "RETURN_DEAD_SOURCE": {None}, "RETURN_SELF": {None}, "RETURN_BATTLEFIELD_SOURCE": {None}, "SACRIFICE_SOURCE": {None}, "FORCE_DISCARD": {None},
    "BOTH_LOSE_LIFE": {None}, "COUNTER_AND_UNTAP": {"CREATURE"},
    "DAMAGE_BY_LAND_COUNT": {"PLAYER"}, "FIGHT_TARGET": {"CREATURE"},
    "CREATE_TOKENS_FROM_GRAVEYARD_COUNT": {None}, "COUNTER_GROUP": {None},
    "TAP_GROUP": {None, "PLAYER"}, "MODIFY_TARGET_BY_GRAVEYARD_COUNT": {"CREATURE"},
    "MODIFY_SELF_BY_LAND_COUNT": {None},
    "CREATE_ATTACKING_TOKENS": {None}, "DAMAGE_EVENT_SUBJECT": {None},
    "MODIFY_EVENT_CREATURE": {None}, "DAMAGE_GROUP": {None},
    "FORCE_SACRIFICE": {None}, "CREATURE_DEALS_DAMAGE": {"CREATURE"}, "FIGHT_BETWEEN_TARGETS":{"CREATURE"},
    "TAP_ATTACHED": {None},
    "TAP": {None,"CREATURE","ARTIFACT","ENCHANTMENT","BATTLEFIELD_PERMANENT"},
    "UNTAP": {None,"CREATURE","ARTIFACT","ENCHANTMENT","BATTLEFIELD_PERMANENT"},
    "UNTAP_GROUP": {None},
    "SURVEIL": {None,"CREATURE","ARTIFACT","ENCHANTMENT","BATTLEFIELD_PERMANENT"},
    "DISCARD": {None},
    "SHUFFLE_LIBRARY": {None},
    "STORE_SCALAR": {None},
    "SEARCH_LIBRARY": {None},
    "COUNTER_OR_TOKEN": {None},
}

def boolean(value, where):
    if type(value) is not bool:
        fail(where, "expected boolean")
    return value


class InputError(ValueError):
    """Invalid or unsupported authored definition."""


def fail(where: str, message: str) -> None:
    raise InputError(f"{where}: {message}")


def obj(value: Any, where: str, *, required=(), optional=()) -> dict:
    if not isinstance(value, dict):
        fail(where, "expected an object")
    missing = set(required) - value.keys()
    unknown = value.keys() - set(required) - set(optional)
    if missing:
        fail(where, "missing fields: " + ", ".join(sorted(missing)))
    if unknown:
        fail(where, "unsupported fields: " + ", ".join(sorted(unknown)))
    return value


def sequence(value: Any, where: str) -> list:
    if not isinstance(value, list):
        fail(where, "expected an array")
    return value


def string(value: Any, where: str, *, allow_empty=False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        fail(where, "expected a non-empty string" if not allow_empty else "expected a string")
    return value


def int_range(value: Any, where: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        fail(where, f"expected integer in [{low}, {high}]")
    return value


def unique_strings(value: Any, where: str, *, normalize=lambda s: s) -> tuple:
    result = tuple(normalize(string(item, f"{where}[{i}]"))
                   for i, item in enumerate(sequence(value, where)))
    if len(set(result)) != len(result):
        fail(where, "duplicate values")
    return result


def enum_value(enum: type, value: str, where: str):
    try:
        return enum[value]
    except (KeyError, TypeError):
        fail(where, f"unsupported {enum.__name__} value {value!r}")


def mana(value: Any, where: str, *, allow_x=False) -> tuple[str, tuple[str, ...]]:
    text = string(value, where)
    tokens = MANA_TOKEN.findall(text)
    if not tokens or "".join("{" + token + "}" for token in tokens) != text:
        fail(where, "only fixed, two-color hybrid, two-generic hybrid and optional X mana symbols are supported")
    if tokens.count("X") > (1 if allow_x else 0):
        fail(where, "schema 1 supports only fixed generic and single-color mana symbols; schema 2 allows one X in a spell")
    generic = [token for token in tokens if token.isdigit()]
    if len(generic) > 1 or any(len(token) > 3 or int(token) > 255 for token in generic):
        fail(where, "invalid generic mana requirement")
    if len(tokens) > 256 or any(tokens.count(symbol) > 255 for symbol in COLOR_NAMES):
        fail(where, "mana cost exceeds native limits")
    hybrid=[token for token in tokens if "/" in token]
    if len(hybrid)>5 or any(len(set(token.split("/")))==1 for token in hybrid) or (hybrid and "X" in tokens):
        fail(where,"invalid or unbounded hybrid payment alternatives")
    return text, tuple(name for symbol, name in COLOR_NAMES.items() if any(symbol in token.split("/") for token in tokens))


def filter_keywords(value, where):
    keywords = unique_strings(value, where, normalize=str.lower)
    if any(keyword not in GROUP_FILTER_KEYWORDS for keyword in keywords):
        fail(where, "unsupported creature keyword filter")
    return keywords


GROUP_BOUND_FIELDS = ("minimum_power", "maximum_power", "minimum_toughness", "maximum_toughness")
GROUP_EXTENDED_FIELDS = ("required_keywords", *GROUP_BOUND_FIELDS)


def decode_group(raw, where, rules, enums, *, version=8):
    optional = ("subtype", "excluded_keywords", "exclude_source")
    if version >= 9:
        optional += GROUP_EXTENDED_FIELDS + ("same_definition","declared_attackers_only","skip_next_untap","bound_player","unless_controls","attacking")
    if version>=9 and isinstance(raw,dict) and raw.get("kind")=="CREATURE":
        raw={k:v for k,v in raw.items() if k!="kind"}
    if version>=9 and isinstance(raw,dict) and "combat_status" in raw:
        if raw["combat_status"]!=["ATTACKING"] or "attacking" in raw:fail(where,"unsupported group combat filter")
        raw={**raw,"attacking":True};del raw["combat_status"]
    fields = obj(raw, where, required=("controller",), optional=optional)
    controller = enum_value(rules.RecipientController, string(fields["controller"], where + ".controller").upper(),
                            where + ".controller")
    subtype = (enum_value(enums.CardSubtype, string(fields["subtype"], where + ".subtype").upper(), where + ".subtype")
               if "subtype" in fields else None)
    if subtype is not None and subtype.name.startswith("CHOSEN_"):
        fail(where + ".subtype", "dynamic subtype requires a binding, not a literal group filter")
    exclude_source = fields.get("exclude_source", False)
    if type(exclude_source) is not bool:
        fail(where + ".exclude_source", "expected boolean")
    excluded = filter_keywords(fields.get("excluded_keywords", []), where + ".excluded_keywords")
    extended = {}
    if "required_keywords" in fields:
        required = filter_keywords(fields["required_keywords"], where + ".required_keywords")
        if set(required).intersection(excluded):
            fail(where + ".required_keywords", "overlaps excluded_keywords")
        extended["required_keywords"] = required
    for field in GROUP_BOUND_FIELDS:
        if field in fields:
            extended[field] = int_range(fields[field], where + "." + field, -32768, 32767)
    for stat in ("power", "toughness"):
        minimum, maximum = extended.get("minimum_" + stat), extended.get("maximum_" + stat)
        if minimum is not None and maximum is not None and minimum > maximum:
            fail(where, f"minimum_{stat} exceeds maximum_{stat}")
    flags = {key: boolean(fields[key],where + "." + key)
             for key in ("same_definition","declared_attackers_only","skip_next_untap","bound_player","attacking") if key in fields}
    if flags.get("attacking") and flags.get("declared_attackers_only"):fail(where,"choose one combat group filter")
    if flags.get("bound_player") and controller.name != "ANY":
        fail(where,"bound_player requires controller ANY")
    if "unless_controls" in fields:
        flags["unless_controls"]=enum_value(enums.CardSubtype,string(fields["unless_controls"],where).upper(),where)
    return rules.CreatureGroup(controller, subtype=subtype, excluded_keywords=excluded,
        exclude_source=exclude_source, **extended, **flags)


TARGET_FILTER_FIELDS = ("subtype", "excluded_keywords", *GROUP_EXTENDED_FIELDS)


def decode_target_filter(raw, where, rules, enums):
    if isinstance(raw,dict):
        raw=dict(raw)
        for short,long in (("min_power","minimum_power"),("max_power","maximum_power"),
                           ("min_toughness","minimum_toughness"),("max_toughness","maximum_toughness"),
                           ("power_min","minimum_power"),("power_max","maximum_power"),
                           ("toughness_min","minimum_toughness"),("toughness_max","maximum_toughness"),
                           ("keywords","required_keywords")):
            if short in raw:
                if long in raw:
                    fail(where,"duplicate filter alias "+long)
                raw[long]=raw.pop(short)
        if "subtypes" in raw and isinstance(raw["subtypes"],list) and len(raw["subtypes"])==1:
            if "subtype" in raw: fail(where,"duplicate subtype filter")
            raw["subtype"]=raw.pop("subtypes")[0]
    fields = obj(raw, where, optional=TARGET_FILTER_FIELDS)
    # Use the same literal validation as groups; controller/source restrictions
    # are not allowed inside the target_filter object.
    group = decode_group(dict(fields, controller="ANY"), where, rules, enums, version=9)
    values = {field: getattr(group, field, None) for field in TARGET_FILTER_FIELDS}
    for key in ("excluded_keywords", "required_keywords"):
        values[key] = values[key] or ()
    if not (values["subtype"] or values["excluded_keywords"] or values["required_keywords"]
            or any(values[field] is not None for field in GROUP_BOUND_FIELDS)):
        fail(where, "empty creature target filter")
    return rules.CreatureTargetFilter(**values)


def normalize_static(raw, where):
    if not isinstance(raw,dict): return raw
    raw=dict(raw)
    aliases={"FRIENDLY_CREATURES":"OWN_CREATURES","FRIENDLY_OTHER_CREATURES":"OTHER_OWN_CREATURES",
             "OTHER_FRIENDLY_CREATURES":"OTHER_OWN_CREATURES","CONTROLLER_SPELLS":"OWN_SPELLS"}
    recipient=aliases.get(raw.get("recipient"),raw.get("recipient"))
    raw["recipient"]=recipient
    if "filter" in raw:
        f=obj(raw.pop("filter"),where,optional=("subtype","subtypes","any_subtypes","exclude_self","kinds","colors"))
        if "exclude_self" in f:
            if f["exclude_self"] is not True or recipient not in ("OWN_CREATURES","ALL_CREATURES"):
                fail(where,"unsupported static source exclusion")
            recipient="OTHER_OWN_CREATURES" if recipient=="OWN_CREATURES" else "ALL_OTHER_CREATURES"
        if "kinds" in f:
            if recipient!="OWN_SPELLS":fail(where,"static kind filter only supported for spell reductions")
            kinds=set(unique_strings(f["kinds"],where,normalize=str.upper))
            mapping={frozenset(("CREATURE",)):"OWN_CREATURE_SPELLS",frozenset(("ARTIFACT",)):"OWN_ARTIFACT_SPELLS",frozenset(("INSTANT","SORCERY")):"OWN_INSTANT_SORCERY_SPELLS"}
            if frozenset(kinds) not in mapping:fail(where,"unsupported spell reduction kind filter")
            recipient=mapping[frozenset(kinds)]
        for field in ("subtype","subtypes","any_subtypes"):
            if field not in f:continue
            if any(k in raw for k in ("subtype","any_subtypes")):fail(where,"duplicate static subtype filter")
            if field=="subtype":raw["subtype"]=f[field]
            elif field=="subtypes":
                values=unique_strings(f[field],where,normalize=str.upper)
                if len(values)!=1:fail(where,"ambiguous multi-subtype conjunction")
                raw["subtype"]=values[0]
            else:raw["any_subtypes"]=f[field]
        if "colors" in f:
            if "colors" in raw:fail(where,"duplicate static color filter")
            raw["colors"]=f["colors"]
        raw["recipient"]=recipient
    if "modifiers" in raw:
        mods=sequence(raw.pop("modifiers"),where)
        if not mods:fail(where,"empty static modifier list")
        for m in mods:
            if not isinstance(m,dict):fail(where,"invalid static modifier")
            stat=m.get("stat")
            if stat in ("POWER","TOUGHNESS") and set(m)=={"stat","amount"}:
                key=stat.lower();value=m["amount"]
            elif stat=="KEYWORDS" and set(m)=={"stat","add"}:
                key="grant_keywords";value=m["add"]
            elif stat=="MANA_COST" and set(m)=={"stat","generic"} and type(m["generic"]) is int and m["generic"]<0:
                key="generic_discount";value=-m["generic"]
            else:fail(where,"unsupported static modifier operation")
            if key in raw:fail(where,"duplicate static modifier operand")
            raw[key]=value
    condition=raw.get("condition")
    if recipient=="SELF" and isinstance(condition,dict):
        if set(condition)=={"counter_type","minimum_counters"} and condition["counter_type"] in ("PLUS_ONE_PLUS_ONE","+1/+1"):
            raw["condition"]={"op":"COMPARE","field":"SOURCE_COUNTERS","comparison":"AT_LEAST","value":condition["minimum_counters"]}
        elif condition=={"combat_status":["ATTACKING"]}:
            raw["condition"]={"op":"COMPARE","field":"SOURCE_ATTACKING","comparison":"EQUAL","value":1}
        elif set(condition)=={"count","minimum"} and isinstance(condition["count"],dict):
            query=condition["count"]
            if set(query)=={"zone","owner","kinds"} and query["zone"]=="GRAVEYARD" and query["owner"]=="OWN":
                raw["condition"]={"op":"COUNT","zone":"GRAVEYARD","relation":"OWN","filter":{"kinds":query["kinds"]},"comparison":"AT_LEAST","value":condition["minimum"]}
    if isinstance(raw.get("condition"),dict) and set(raw["condition"])=={"minimum_life"}:
        raw["condition"]={"op":"COMPARE","field":"CONTROLLER_LIFE","comparison":"AT_LEAST","value":raw["condition"]["minimum_life"]}
    if isinstance(raw.get("condition"),dict) and raw["condition"].get("op")=="CONTROLLER_LAND_COUNT_GE":
        f=obj(raw["condition"],where,required=("op","value"))
        raw["condition"]={"op":"COUNT","zone":"BATTLEFIELD","relation":"OWN","filter":{"kind":"LAND"},"comparison":"AT_LEAST","value":f["value"]}
    return raw


def decode_static(raw, where, kind, rules, enums, version=8):
    extended=version>=9 and hasattr(rules.StaticRecipient,"OWN_CREATURES")
    if extended:raw=normalize_static(raw,where)
    fields = obj(raw, where, required=("recipient",),
                 optional=("power", "toughness", "minimum_life", "subtype", "required_keywords")
                 + (("generic_discount","per_basic_land","characteristic_defining") if version >= 9 else ())
                 + (("condition","any_subtypes","grant_keywords","colors") if extended else ()))
    recipient = enum_value(rules.StaticRecipient, string(fields["recipient"], where + ".recipient").upper(),
                           where + ".recipient")
    if recipient.name not in STAT_RECIPIENTS:
        if version < 9 or recipient.name not in SPELL_REDUCTION_RECIPIENTS:
            fail(where, "spell cost reductions require schema 9")
        if "generic_discount" not in fields or set(fields) & {"power", "toughness", "minimum_life","per_basic_land","characteristic_defining","condition","any_subtypes","grant_keywords","colors"}:
            fail(where, "cost reduction needs generic_discount and no stat operands")
        if recipient.name != "OWN_CREATURE_SPELLS" and set(fields) & ({"required_keywords"} if extended and recipient.name=="OWN_SPELLS" else {"subtype", "required_keywords"}):
            fail(where, "only creature spells support subtype/keyword filters")
        discount = int_range(fields["generic_discount"], where + ".generic_discount", 1, 8)
        subtype = (enum_value(enums.CardSubtype, string(fields["subtype"], where + ".subtype").upper(), where + ".subtype")
                   if "subtype" in fields else None)
        return rules.StaticModifier(recipient, generic_discount=discount, subtype=subtype,
            required_keywords=filter_keywords(fields.get("required_keywords", []), where + ".required_keywords"))
    if "generic_discount" in fields:
        fail(where, "generic_discount is only for spell reductions")
    power = int_range(fields.get("power", 0), where + ".power", -128, 127)
    toughness = int_range(fields.get("toughness", 0), where + ".toughness", -128, 127)
    minimum_life = int_range(fields.get("minimum_life", 0), where + ".minimum_life", 0, 255)
    grants=grant_keywords(fields["grant_keywords"],where+".grant_keywords") if "grant_keywords" in fields else ()
    if grants and (set(fields)&{"required_keywords","per_basic_land","characteristic_defining"}):
        fail(where,"keyword grants cannot read derived keyword filters or use scaled/CDA rules")
    if not (power or toughness or grants):
        fail(where, "empty static modifier")
    if recipient.name == "SELF":
        if kind != "CREATURE" or set(fields) & {"subtype", "required_keywords","any_subtypes","colors"}:
            fail(where, "self static modifier requires a creature and no recipient filter")
    elif "minimum_life" in fields:
        fail(where, "minimum_life is supported only for self static modifiers")
    subtype = (enum_value(enums.CardSubtype, string(fields["subtype"], where + ".subtype").upper(), where + ".subtype")
               if "subtype" in fields else None)
    extra={"grant_keywords":grants} if grants else {}
    if extended:
        if "colors" in fields:
            names=unique_strings(fields["colors"],where,normalize=str.upper)
            if not names or not set(names)<=set(COLOR_NAMES.values()):fail(where,"requires nonempty printed color filter")
            extra["any_colors"]=tuple(enum_value(enums.ManaType,c,where) for c in names)
        if "any_subtypes" in fields:
            names=unique_strings(fields["any_subtypes"],where,normalize=str.upper)
            if not names or subtype:fail(where,"choose single subtype or nonempty union")
            extra["any_subtypes"]=tuple(enum_value(enums.CardSubtype,n,where) for n in names)
            if any(n.name.startswith("CHOSEN_") for n in extra["any_subtypes"]):fail(where,"dynamic subtype requires binding")
        if "condition" in fields:
            condition=decode_predicate(fields["condition"],where+".condition",rules,enums=enums,allow_source=True)
            def stable(p):
                return all(stable(ch) for ch in p.children) and not p.field.needs_target and p.field.name!="CARD_POWER_SUM" and not (p.count and p.count.minimum_power is not None)
            if not stable(condition):fail(where,"static condition cannot read derived stats or an unbound target")
            extra["condition"]=condition
    if "per_basic_land" in fields or "characteristic_defining" in fields:
        if recipient.name!="SELF" or kind!="CREATURE" or minimum_life or "per_basic_land" not in fields or "condition" in fields:
            fail(where,"land-count modifier requires a self creature rule")
        color=enum_value(enums.ManaType,string(fields["per_basic_land"],where).upper(),where)
        if color.name not in COLOR_NAMES.values():fail(where,"basic land color required")
        extra={"per_basic_land":color,"characteristic_defining":boolean(fields.get("characteristic_defining",False),where)}
    return rules.StaticModifier(recipient, power=power, toughness=toughness, minimum_life=minimum_life,
        subtype=subtype, required_keywords=filter_keywords(fields.get("required_keywords", []), where + ".required_keywords"),**extra)


def decode_mana_abilities(raw, where, rules, enums):
    productions = sequence(raw, where)
    if not 1 <= len(productions) <= 5:
        fail(where, "expected one to five mana abilities")
    result, seen = [], set()
    for index, raw_production in enumerate(productions):
        location = f"{where}[{index}]"
        fields = obj(raw_production, location, required=("color",),
                     optional=("amount", "power_threshold", "enhanced_amount", "sacrifice_self"))
        color = string(fields["color"], location + ".color").upper()
        if color not in COLOR_NAMES.values() or color in seen:
            fail(location, "expected unique colored mana ability")
        seen.add(color)
        amount = int_range(fields.get("amount", 1), location + ".amount", 1, 8)
        threshold, enhanced = 0, 0
        if ("power_threshold" in fields) != ("enhanced_amount" in fields):
            fail(location, "power_threshold and enhanced_amount must be paired")
        if "power_threshold" in fields:
            threshold = int_range(fields["power_threshold"], location + ".power_threshold", 1, 255)
            enhanced = int_range(fields["enhanced_amount"], location + ".enhanced_amount", amount + 1, 8)
        sacrifice=boolean(fields.get("sacrifice_self",False),location+".sacrifice_self")
        if sacrifice and (threshold or enhanced or not hasattr(rules,"EntryRule")):
            fail(location,"consumable mana requires fixed output and the native compiler")
        result.append(rules.ManaProduction(enums.ManaType[color], amount=amount,
                                           power_threshold=threshold, enhanced_amount=enhanced,
                                           **({"sacrifice_self":True} if sacrifice else {})))
    return tuple(result)


def grant_keywords(value, where):
    def normalize(word):
        word = word.lower().replace("_", " ")
        return {"cant block": "can't block"}.get(word, word)
    result = unique_strings(value, where, normalize=normalize)
    if not result or any(word not in GRANT_KEYWORDS for word in result):
        fail(where, "expected nonempty supported temporary creature keywords")
    return result


def normalize_instruction(raw, where, target, version):
    """Lower only explicit, unambiguous schema-9 synonyms; never discard operands."""
    if version < 9 or not isinstance(raw, dict):
        return raw
    op = raw.get("op")
    if not isinstance(op, str):
        return raw
    op = op.upper()
    if op == "DEAL_DAMAGE":
        raw={**raw, "op": "DAMAGE"}
        op="DAMAGE"
    # Explicit redundant bindings are another spelling of the existing
    # primitive. Do not remove any non-equivalent recipient or cost.
    recipient=raw.get("recipient")
    if (op in ("PLUS_COUNTER","ADJUST_STATS") and
        ((recipient=="SELF" and target is None) or (recipient=="TARGET" and target=="CREATURE"))):
        raw={k:v for k,v in raw.items() if k!="recipient"}
    if (op=="CREATE_TOKENS" and recipient=="CONTROLLER" and target is None):
        raw={k:v for k,v in raw.items() if k!="recipient"}
    if op=="DAMAGE" and target in ("CREATURE","PLAYER","ANY_DAMAGEABLE"):
        if raw.get("source")=="SELF":
            raw={k:v for k,v in raw.items() if k!="source"}
        if recipient=="TARGET":
            raw={k:v for k,v in raw.items() if k!="recipient"}
    if op in ("DESTROY","EXILE","RETURN_TO_HAND") and target in (
            "CREATURE","ARTIFACT","ENCHANTMENT","BATTLEFIELD_PERMANENT","GRAVEYARD_CARD") and recipient=="TARGET":
        raw={k:v for k,v in raw.items() if k!="recipient"}
    if op=="MOVE_TARGET" and target in ("CREATURE","ARTIFACT","ENCHANTMENT","BATTLEFIELD_PERMANENT","GRAVEYARD_CARD"):
        if (raw.get("destination")=="HAND" and raw.get("recipient","OWNER")=="OWNER"
                and set(raw)<={"op","destination","recipient"}):
            return {"op":"RETURN_TO_HAND"}
        if raw.get("destination")=="EXILE" and set(raw)=={"op","destination"}:
            return {"op":"EXILE"}
    if target=="GRAVEYARD_CARD" and (op=="RETURN_TO_BATTLEFIELD" or op=="MOVE_TARGET" and raw.get("destination")=="BATTLEFIELD"):
        # The current primitive enters under its owner's control. Explicit
        # OWN is equivalent only for a target restricted to our graveyard;
        # that invariant is checked at the program boundary.
        if set(raw)<={"op","destination","controller"} and raw.get("controller","OWN") in ("OWN","OWNER"):
            return {"op":"RETURN_CREATURE_TO_BATTLEFIELD"}
    if op=="MOVE_SELF" and target is None and raw=={"op":"MOVE_SELF","destination":"HAND","recipient":"OWNER"}:
        return {"op":"RETURN_BATTLEFIELD_SOURCE"}
    if op=="SACRIFICE" and target is None and recipient=="SELF" and set(raw)=={"op","recipient"}:
        return {"op":"SACRIFICE_SOURCE"}
    if op=="RETURN_TO_HAND" and target is None and recipient=="SELF" and raw.get("controller","OWNER")=="OWNER" and set(raw)<={"op","recipient","controller"}:
        return {"op":"RETURN_BATTLEFIELD_SOURCE"}
    if op=="RETURN_TO_HAND" and target is not None and raw.get("controller")=="OWNER":
        raw={k:v for k,v in raw.items() if k!="controller"}
    recipients={"FRIENDLY_CREATURES":"OWN","OWN_CREATURES":"OWN","OTHER_OWN_CREATURES":"OWN",
                "OPPOSING_CREATURES":"OPPOSING","ALL_CREATURES":"ANY"}
    if op=="SHUFFLE_LIBRARY" and raw.get("recipient")=="CONTROLLER":
        raw={k:v for k,v in raw.items() if k!="recipient"}
    if op in ("TAP_TARGET","UNTAP_TARGET") and target in ("CREATURE","ARTIFACT","ENCHANTMENT","BATTLEFIELD_PERMANENT") and set(raw)=={"op"}:
        raw={"op":op.removesuffix("_TARGET")}
        op=raw["op"]
    if op in ("TAP","UNTAP"):
        if target is None and isinstance(recipient,str) and recipient in recipients and set(raw)=={"op","recipient"}:
            group={"controller":recipients[recipient]}
            if recipient=="OTHER_OWN_CREATURES":group["exclude_source"]=True
            return {"op":op+"_GROUP","group":group}
        if (recipient=="SELF" and target is None) or (recipient=="TARGET" and target in ("CREATURE","ARTIFACT","ENCHANTMENT","BATTLEFIELD_PERMANENT")):
            raw={k:v for k,v in raw.items() if k!="recipient"}
        if recipient=="ENCHANTED_CREATURE" and target is None and op=="TAP" and set(raw)=={"op","recipient"}:
            return {"op":"TAP_ATTACHED"}
    if op == "ADD_COUNTERS":
        keys = set(raw) & {"counter", "counter_type"}
        if len(keys) != 1:
            fail(where, "ADD_COUNTERS requires one counter kind")
        key, = keys
        fields = obj(raw, where, required=("op", "amount", key), optional=("recipient",))
        if string(fields[key], where + "." + key).upper() not in ("+1/+1", "PLUS_ONE_PLUS_ONE"):
            fail(where, "only positive power/toughness counters are supported")
        if target is None and isinstance(fields.get("recipient"),str) and fields["recipient"] in recipients:
            group={"controller":recipients[fields["recipient"]]}
            if fields["recipient"]=="OTHER_OWN_CREATURES":group["exclude_source"]=True
            return {"op":"COUNTER_GROUP","group":group,"amount":fields["amount"]}
        if "recipient" in fields and (not ((fields["recipient"] == "SELF" and target is None) or (fields["recipient"] == "TARGET" and target == "CREATURE"))):
            fail(where, "counter recipient must be the bound creature or untargeted SELF")
        return {"op": "PLUS_COUNTER", "amount": fields["amount"]}
    if op not in ("GRANT_KEYWORD", "GRANT_KEYWORDS", "MODIFY_STATS"):
        return raw
    payload = ("power", "toughness") if op == "MODIFY_STATS" else (
        ("keyword",) if op == "GRANT_KEYWORD" else ("keywords",))
    fields = obj(raw, where, required=("op", "duration", *payload), optional=("group", "recipient"))
    duration = string(fields["duration"], where + ".duration").upper()
    if duration not in ("UNTIL_CLEANUP", "END_OF_TURN"):
        fail(where, "only until-cleanup modifiers are supported")
    group = fields.get("group")
    recipient = fields.get("recipient")
    if "group" in fields and ("recipient" in fields or group is None):
        fail(where, "choose exactly one non-null group or recipient")
    if "recipient" in fields:
        if (recipient == "SELF" and target is None) or (recipient == "TARGET" and target == "CREATURE"):
            pass
        elif isinstance(recipient, str) and recipient in ("FRIENDLY_CREATURES", "OPPOSING_CREATURES", "ALL_CREATURES") and target is None:
            group = {"controller": {"FRIENDLY_CREATURES": "OWN", "OPPOSING_CREATURES": "OPPOSING",
                                    "ALL_CREATURES": "ANY"}[recipient]}
        else:
            fail(where, "unsupported or ambiguous modifier recipient")
    result = {"op": "MODIFY_GROUP" if group is not None else "ADJUST_STATS",
              "duration": "UNTIL_CLEANUP",
              "amount": fields["power"] if op == "MODIFY_STATS" else 0,
              "toughness": fields["toughness"] if op == "MODIFY_STATS" else 0}
    if group is not None:
        result["group"] = group
    if op != "MODIFY_STATS":
        result["grant_keywords"] = [fields["keyword"]] if op == "GRANT_KEYWORD" else fields["keywords"]
    return result


def decode_payment_options(raw,where,rules):
    rows=sequence(raw,where)
    if not 2<=len(rows)<=32:fail(where,"expected 2–32 payment alternatives")
    result=[]
    for i,raw_row in enumerate(rows):
        location=f"{where}[{i}]"
        row=obj(raw_row,location,required=("mana",),optional=("life","effect_bonus"))
        cost,_=mana(row["mana"],location)
        result.append(rules.PaymentOption(cost,int_range(row.get("life",0),location,0,255),
                                          int_range(row.get("effect_bonus",0),location,-32768,32767)))
    if len(set(result))!=len(result):fail(where,"duplicate payment option")
    return tuple(result)


def decode_count_selector(f,where,rules,enums,allow_source):
    z=string(f["zone"],where).upper()
    if z not in ("BATTLEFIELD","GRAVEYARD","EXILE"):fail(where,"count query zone is unsupported")
    rel=string(f["relation"],where).upper()
    rel={"FRIENDLY":"OWN","OPPONENT":"OPPOSING","ENEMY":"OPPOSING"}.get(rel,rel)
    query_raw=f.get("filter",{})
    if isinstance(query_raw,dict) and isinstance(query_raw.get("subtypes"),list) and len(query_raw["subtypes"])==1:
        if "subtype" in query_raw:fail(where,"duplicate subtype filter")
        query_raw={**query_raw,"subtype":query_raw["subtypes"][0]}
        del query_raw["subtypes"]
    if isinstance(query_raw,dict) and "exclude_self" in query_raw:
        if "exclude_source" in query_raw:fail(where,"duplicate source exclusion")
        query_raw={**query_raw,"exclude_source":query_raw["exclude_self"]}
        del query_raw["exclude_self"]
    query=obj(query_raw,where,optional=("kind","kinds","subtype","minimum_power","has_any_counter","exclude_source","colors","token","excluded_kinds","attacking","any_subtypes"))
    if "kind" in query and "kinds" in query:fail(where,"choose one type spelling")
    names=unique_strings([query["kind"]] if "kind" in query else query.get("kinds",[]),where,normalize=str.upper)
    allowed={"CREATURE","LAND","ARTIFACT","ENCHANTMENT"}
    if z in ("GRAVEYARD","EXILE"):allowed|={"INSTANT","SORCERY"}
    if not set(names)<=allowed or ("kinds" in query and not names):fail(where,"unsupported count query types")
    excluded=unique_strings(query.get("excluded_kinds",[]),where,normalize=str.upper)
    if not set(excluded)<=allowed or ("excluded_kinds" in query and not excluded) or set(excluded)&set(names):fail(where,"unsupported count exclusions")
    attacking=boolean(query.get("attacking",False),where)
    if attacking and z!="BATTLEFIELD":fail(where,"attacking query requires battlefield")
    minimum=int_range(query["minimum_power"],where,-32768,32767) if "minimum_power" in query else None
    counter=boolean(query.get("has_any_counter",False),where)
    exclude=boolean(query.get("exclude_source",False),where)
    if (minimum is not None or "has_any_counter" in query or exclude) and z!="BATTLEFIELD":
        fail(where,"live characteristic filter requires battlefield")
    if "has_any_counter" in query and not counter:fail(where,"only positive counter test supported")
    if exclude and not allow_source:fail(where,"source exclusion requires a trigger source")
    colors=unique_strings(query.get("colors",[]),where,normalize=str.upper)
    if "colors" in query and (not colors or not set(colors)<=set(COLOR_NAMES.values())):fail(where,"requires nonempty printed color filter")
    token=boolean(query["token"],where) if "token" in query else None
    if token is not None and z!="BATTLEFIELD":fail(where,"token query requires battlefield")
    any_subtypes=unique_strings(query.get("any_subtypes",[]),where,normalize=str.upper)
    if "any_subtypes" in query and (not any_subtypes or "subtype" in query or any(v.startswith("CHOSEN_") for v in any_subtypes)):
        fail(where,"invalid subtype disjunction")
    selector=rules.CountSelector(enum_value(enums.ZoneType,z,where),enum_value(rules.RecipientController,rel,where),
        tuple(enum_value(enums.CardType,n,where) for n in names),
        enum_value(enums.CardSubtype,query["subtype"],where) if "subtype" in query else None,minimum,counter,exclude,tuple(enum_value(enums.ManaType,c,where) for c in colors),token,tuple(enum_value(enums.CardType,n,where) for n in excluded),attacking,tuple(enum_value(enums.CardSubtype,v,where) for v in any_subtypes))
    if selector.subtype and selector.subtype.name.startswith("CHOSEN_"):fail(where,"dynamic subtype requires a binding")
    return selector


def decode_predicate(raw,where,rules,depth=0,*,enums=None,allow_source=False,allow_result=False):
    if depth>8:fail(where,"predicate nesting exceeds 8")
    if isinstance(raw,dict) and raw.get("op")=="SCALAR_RESULT_COMPARE":
        if not allow_result:fail(where,"result predicate requires a command-local binding")
        f=obj(raw,where,required=("op","slot","comparison","value"))
        return rules.Predicate.compare(rules.PredicateField.SCALAR_RESULT,enum_value(rules.Comparison,f["comparison"],where),
            int_range(f["value"],where,-2**31,2**31-1),result_slot=int_range(f["slot"],where,0,7))

    if not isinstance(raw,dict):fail(where,"expected predicate object")
    if hasattr(rules,"CountSelector"):
        # Normalize only complete, unambiguous aliases of the shared query.
        if set(raw)=={"controls"}:
            f=obj(raw["controls"],where,required=("minimum_count",),optional=("kind","subtype","minimum_power","exclude_source","has_any_counter"))
            raw={"op":"COUNT","zone":"BATTLEFIELD","relation":"OWN","filter":{k:v for k,v in f.items() if k!="minimum_count"},"comparison":"AT_LEAST","value":f["minimum_count"]}
        elif set(raw)=={"graveyard_count"}:
            f=obj(raw["graveyard_count"],where,required=("controller","minimum_count"))
            raw={"op":"COUNT","zone":"GRAVEYARD","relation":f["controller"],"comparison":"AT_LEAST","value":f["minimum_count"]}
        elif raw=={"turn":"OWN"} or raw=={"op":"IS_CONTROLLERS_TURN"}:
            raw={"op":"COMPARE","field":"CONTROLLER_TURN","comparison":"EQUAL","value":1}
        elif set(raw)=={"attacked_this_turn"} and type(raw["attacked_this_turn"]) is bool:
            raw={"op":"COMPARE","field":"CONTROLLER_ATTACKED","comparison":"EQUAL","value":int(raw["attacked_this_turn"])}
        elif raw=={"op":"CONTROLLER_ATTACKED_THIS_TURN"}:
            raw={"op":"COMPARE","field":"CONTROLLER_ATTACKED","comparison":"EQUAL","value":1}
        elif raw in ({"creature_died_this_turn":True},{"op":"CREATURE_DIED_THIS_TURN"}):
            raw={"op":"COMPARE","field":"CREATURE_DIED","comparison":"EQUAL","value":1}
        elif raw=={"op":"CONTROLLER_GAINED_OR_LOST_LIFE_THIS_TURN"}:
            raw={"op":"COMPARE","field":"CONTROLLER_LIFE_CHANGED","comparison":"EQUAL","value":1}
        elif raw in ({"op":"CONTROLLER_CAST_SPELL_THIS_TURN"},{"op":"CONTROLLER_CAST_ANOTHER_SPELL_THIS_TURN"}):
            raw={"op":"COMPARE","field":"CONTROLLER_CAST_SPELL","comparison":"EQUAL","value":1}
        elif raw=={"turn_stat":"LIFE_LOST","controller":"OPPOSING","minimum":1}:
            raw={"op":"COMPARE","field":"OPPONENT_LOST_LIFE","comparison":"EQUAL","value":1}
        elif set(raw)=={"target_stat","equals"} and raw["target_stat"]=="LIFE":
            raw={"op":"COMPARE","field":"TARGET_LIFE","comparison":"EQUAL","value":raw["equals"]}
        elif set(raw)=={"turn_stat","controller","minimum"} and raw["turn_stat"] in ("LIFE_GAINED","LIFE_LOST") and raw["controller"] in ("OWN","OPPOSING"):
            prefix="CONTROLLER" if raw["controller"]=="OWN" else "OPPONENT"
            raw={"op":"COMPARE","field":prefix+"_"+raw["turn_stat"]+"_AMOUNT","comparison":"AT_LEAST","value":raw["minimum"]}
        elif raw=={"op":"NOT_CONTROLLERS_TURN"}:
            raw={"op":"COMPARE","field":"CONTROLLER_TURN","comparison":"EQUAL","value":0}
        elif raw=={"op":"ANY_OPPONENT_LOST_LIFE_THIS_TURN"}:
            raw={"op":"COMPARE","field":"OPPONENT_LOST_LIFE","comparison":"EQUAL","value":1}
        elif raw.get("op")=="CONTROLLER_GRAVEYARD_COUNT_GE":
            obj(raw,where,required=("op","value"))
            raw={"op":"COUNT","zone":"GRAVEYARD","relation":"OWN","comparison":"AT_LEAST","value":raw["value"]}
        elif raw=={"op":"CONTROLLER_CONTROLS_TOKEN"}:
            raw={"op":"COUNT","zone":"BATTLEFIELD","relation":"OWN","filter":{"token":True},"comparison":"AT_LEAST","value":1}
        elif set(raw)=={"exists"}:
            e=obj(raw["exists"],where,required=("zone","controller","colors"))
            raw={"op":"COUNT","zone":e["zone"],"relation":e["controller"],"filter":{"colors":e["colors"]},"comparison":"AT_LEAST","value":1}
        elif raw.get("op")=="CONTROLLER_CONTROLS_SUBTYPE":
            obj(raw,where,required=("op","subtype"))
            raw={"op":"COUNT","zone":"BATTLEFIELD","relation":"OWN","filter":{"subtype":raw["subtype"]},"comparison":"AT_LEAST","value":1}
        elif raw.get("op")=="NOT":
            obj(raw,where,required=("op","condition"))
            raw={"op":"NEGATE","children":[raw["condition"]]}
        elif raw.get("op")=="CONTROLS_PERMANENT":
            obj(raw,where,required=("op","filter"))
            f=obj(raw["filter"],where,optional=("kinds","subtypes_any"))
            if not f.get("subtypes_any"):fail(where,"requires literal subtype alternatives")
            raw={"op":"ANY","children":[{"op":"COUNT","zone":"BATTLEFIELD","relation":"OWN","filter":{**({"kinds":f["kinds"]} if "kinds" in f else {}),"subtype":s},"comparison":"AT_LEAST","value":1} for s in unique_strings(f["subtypes_any"],where,normalize=str.upper)]}
        elif raw.get("op")=="EXISTS":
            obj(raw,where,required=("op","zone","relation"),optional=("filter",))
            raw={**raw,"op":"COUNT","comparison":"AT_LEAST","value":1}
        if set(raw)=={"aggregate","minimum"}:
            a=obj(raw["aggregate"],where,required=("zone","controller","kind","stat","operation"))
            if a["zone"]!="BATTLEFIELD" or a["kind"]!="CREATURE" or a["stat"]!="POWER" or a["operation"]!="SUM":
                fail(where,"only battlefield creature power sum supported")
            raw={"op":"SUM_POWER","zone":a["zone"],"relation":a["controller"],"filter":{"kind":a["kind"]},"comparison":"AT_LEAST","value":raw["minimum"]}
        if raw.get("op") in ("COUNT","SUM_POWER"):
            if enums is None:fail(where,"count query requires native vocabulary")
            f=obj(raw,where,required=("op","zone","relation","comparison","value"),optional=("filter",))
            selector=decode_count_selector(f,where,rules,enums,allow_source)
            power_sum=f["op"]=="SUM_POWER"
            if power_sum and (selector.zone.name!="BATTLEFIELD" or tuple(k.name for k in selector.kinds)!=("CREATURE",)):
                fail(where,"power sum requires battlefield creature selector")
            field=rules.PredicateField.CARD_POWER_SUM if power_sum else rules.PredicateField.CARD_COUNT
            return rules.Predicate.compare(field,enum_value(rules.Comparison,f["comparison"],where),
                int_range(f["value"],where,-2**31 if power_sum else 0,2**31-1 if power_sum else 32767),count=selector)
    fields=obj(raw,where,required=("op",),optional=("field","comparison","value","children"))
    op=enum_value(rules.PredicateOp,string(fields["op"],where).upper(),where)
    if op.name=="COMPARE":
        obj(fields,where,required=("op","field","comparison","value"))
        field=enum_value(rules.PredicateField,fields["field"],where)
        if field.name in ("CARD_COUNT","CARD_POWER_SUM","SCALAR_RESULT"):fail(where,"use a typed query or result comparison")
        if field.name.startswith("SOURCE_") and not allow_source:fail(where,"field requires a bound source")
        return rules.Predicate.compare(field,enum_value(rules.Comparison,fields["comparison"],where),int_range(fields["value"],where,-2**31,2**31-1))
    obj(fields,where,required=("op","children"))
    children=sequence(fields["children"],where)
    if (op.name=="NEGATE" and len(children)!=1) or not 1<=len(children)<=16:
        fail(where,"invalid predicate operands")
    return rules.Predicate(op,tuple(decode_predicate(c,where,rules,depth+1,enums=enums,allow_source=allow_source,allow_result=allow_result) for c in children))


def decode_layer_command(raw,where,target,rules,enums):
    fields=obj(raw,where,required=("op","layers","duration"),optional=("type_selector",))
    if fields["duration"]!="UNTIL_CLEANUP":fail(where,"layers require UNTIL_CLEANUP")
    rows=sequence(fields["layers"],where)
    if not 1<=len(rows)<=16:fail(where,"expected 1–16 layer changes")
    def types(raw_types,location):
        names=unique_strings(raw_types,location,normalize=str.upper)
        if not set(names)<={"CREATURE","LAND","ARTIFACT","ENCHANTMENT"}:
            fail(location,"invalid permanent type")
        return tuple(enum_value(enums.CardType,t,location) for t in names)
    def layer_keywords(value, location):
        def normalize(word):
            key = word.lower().replace("_", " ")
            return {"cant block": "can't block"}.get(key, key)
        names = unique_strings(value, location, normalize=normalize)
        if not names or any(k not in (*GRANT_KEYWORDS, "prowess") for k in names):
            fail(location, "unsupported keyword layer operand")
        return names
    changes=[]
    for row in rows:
        layer=obj(row,where,required=("layer",),optional=("power","toughness","grant","remove","tag","depends_on","add_types","remove_types"))
        changes.append(rules.LayerChange(enum_value(rules.CharacteristicLayer,layer["layer"],where),
            int_range(layer.get("power",0),where,-32768,32767),int_range(layer.get("toughness",0),where,-32768,32767),
            layer_keywords(layer["grant"],where) if "grant" in layer else (),
            layer_keywords(layer["remove"],where) if "remove" in layer else (),
            int_range(layer.get("tag",0),where,0,32),
            tuple(int_range(v,where,1,32) for v in sequence(layer.get("depends_on",[]),where)),
            types(layer.get("add_types",[]),where),types(layer.get("remove_types",[]),where)))
    selector=None
    if "type_selector" in fields:
        row=obj(fields["type_selector"],where,required=("controller",),optional=("required","excluded"))
        selector=rules.TypeSelector(types(row.get("required",[]),where),types(row.get("excluded",[]),where),
                                    enum_value(rules.RecipientController,row["controller"],where))
    if (selector and target is not None) or (not selector and target not in ("CREATURE","BATTLEFIELD_PERMANENT")):
        fail(where,"layer instruction requires a bound permanent or dynamic selector")
    return rules.Command(rules.Op.APPLY_LAYERS,duration=rules.Duration.UNTIL_CLEANUP,layers=tuple(changes),type_selector=selector)


def decode_scalar(raw,where,rules,enums,depth=0):
    """Pure resolution-time scalar operands: no choices or implicit bindings."""
    if depth>4 or not isinstance(raw,dict):fail(where,"invalid scalar expression")
    if raw=={"mana_variable":"X"}:
        return rules.ScalarExpr("payment_x")
    if raw.get("op")=="SCALAR_RESULT":
        f=obj(raw,where,required=("op","slot"))
        return rules.ScalarExpr("result",slot=int_range(f["slot"],where,0,7))
    if set(raw)=={"op","values"} and raw["op"]=="MULTIPLY":
        raw={"op":"MULTIPLY","factors":raw["values"]}
    if set(raw)=={"multiply"} or raw.get("op")=="MULTIPLY":
        factors=raw["multiply"] if set(raw)=={"multiply"} else obj(raw,where,required=("op","factors"))["factors"]
        factors=sequence(factors,where)
        if len(factors)!=2 or type(factors[0]) is not int:fail(where,"multiply requires integer then scalar")
        factor=int_range(factors[0],where,1,16)
        expr=decode_scalar(factors[1],where,rules,enums,depth+1)
        if expr.multiplier*factor>16:fail(where,"scalar multiplier exceeds 16")
        return replace(expr,multiplier=expr.multiplier*factor)
    if set(raw)=={"if","then","else"}:
        return rules.ScalarExpr("conditional",condition=decode_predicate(raw["if"],where,rules,enums=enums),
            when_true=int_range(raw["then"],where,-127,127),when_false=int_range(raw["else"],where,-127,127))
    if raw=={"op":"CONTROLLER_CREATURE_COUNT"}:
        raw={"count":{"zone":"BATTLEFIELD","controller":"OWN","kind":"CREATURE"}}
    if raw=={"op":"POWER","object":"SELF"}:
        raw={"source_stat":"POWER"}
    if set(raw)=={"source_stat"} or set(raw)=={"source_stat","minimum"}:
        if raw["source_stat"]!="POWER" or ("minimum" in raw and (type(raw["minimum"]) is not int or raw["minimum"]!=0)):fail(where,"unsupported source stat")
        return rules.ScalarExpr("source_power",minimum_zero=raw.get("minimum")==0)
    if raw in ({"target_stat":"POWER"},{"target_stat":"TOUGHNESS"}):
        return rules.ScalarExpr("target_"+raw["target_stat"].lower())
    if raw=={"counter_count":{"recipient":"SELF","counter_type":"PLUS_ONE_PLUS_ONE"}}:
        return rules.ScalarExpr("source_counters")
    distinct=False
    if set(raw)=={"count_distinct"}:
        d=obj(raw["count_distinct"],where,required=("property","filter"))
        if d["property"]!="MANA_VALUE":fail(where,"only distinct mana values supported")
        q=d["filter"]; distinct=True
    elif set(raw)=={"count"}:q=raw["count"]
    elif raw.get("op")=="COUNT":
        q={k:v for k,v in raw.items() if k!="op"}
    else:fail(where,"unsupported scalar expression")
    if not isinstance(q,dict):fail(where,"expected count query")
    q=dict(q)
    zone=q.pop("zone","BATTLEFIELD")
    if "controller" in q and "relation" in q:fail(where,"duplicate count relation")
    relation=q.pop("controller",q.pop("relation","ANY"))
    if zone=="CONTROLLER_GRAVEYARD":
        if relation not in ("ANY","OWN"):fail(where,"contradictory count relation")
        zone="GRAVEYARD";relation="OWN"
    if "filter" in q:
        q=obj(q,where,required=("filter",))["filter"]
    if not isinstance(q,dict):fail(where,"expected count filter")
    q=dict(q)
    if "combat_status" in q:
        if q.pop("combat_status")!=["ATTACKING"] or "attacking" in q:fail(where,"unsupported combat count")
        q["attacking"]=True
    if "min_power" in q:
        if "minimum_power" in q:fail(where,"duplicate power filter")
        q["minimum_power"]=q.pop("min_power")
    return rules.ScalarExpr("distinct_mana_values" if distinct else "count",
        count=decode_count_selector({"zone":zone,"relation":relation,"filter":q},where,rules,enums,True))


def decode_library_search(raw, where, rules, enums):
    prefix=raw.get("op")=="SELECT_LIBRARY_PREFIX"
    common=("filter","minimum_count","maximum_count","min_selected","max_selected","reveal","tapped","optional")
    f=obj(raw,where,required=("op","destination","look_count","remaining_destination") if prefix else ("op","destination","shuffle"),
          optional=common+("remaining_bottom_random",) if prefix else common+("post_untap_minimum_lands",))
    if not prefix and f["shuffle"] is not True:fail(where,"library selection requires explicit shuffle")
    look=int_range(f["look_count"],where,1,8) if prefix else 0
    remaining=f.get("remaining_destination","ABSENT")
    bottom=boolean(f.get("remaining_bottom_random",False),where)
    if prefix and (remaining not in ("GRAVEYARD","EXILE","LIBRARY") or bottom!=(remaining=="LIBRARY") or f.get("optional",False)):
        fail(where,"unsupported prefix remainder disposition")
    def bound(a,b,default):
        if a in f and b in f:fail(where,"conflicting search count aliases")
        return int_range(f.get(a,f.get(b,default)),where+"."+a,0,8)
    minimum,maximum=bound("minimum_count","min_selected",0),bound("maximum_count","max_selected",1)
    if not 1<=maximum or minimum>maximum:fail(where,"invalid search count range")
    q=dict(obj(f.get("filter",{}),where+".filter",required=(),optional=("kind","kinds","subtype","subtypes","subtypes_any","supertypes","mana_value","minimum_mana_value","maximum_mana_value","any_of")+(("any_subtypes","max_mana_value","min_mana_value","any") if prefix else ())))
    for old,new in (("any_subtypes","subtypes_any"),("max_mana_value","maximum_mana_value"),("min_mana_value","minimum_mana_value")):
        if old in q:
            if new in q:fail(where,"conflicting prefix filter aliases")
            q[new]=q.pop(old)
    either=False
    if "any" in q:
        branches=q["any"]
        if set(q)!={"any"} or not isinstance(branches,list) or len(branches)!=2 or not all(isinstance(b,dict) for b in branches):
            fail(where,"unsupported prefix disjunction")
        kinds_branch,subtypes_branch=branches
        if set(kinds_branch)!={"kinds"} or set(subtypes_branch)!={"subtypes"} or not isinstance(subtypes_branch["subtypes"],list) or len(subtypes_branch["subtypes"])!=1:
            fail(where,"unsupported prefix disjunction")
        q={**kinds_branch,**subtypes_branch};either=True
    def values(keys):
        found=[k for k in keys if k in q]
        if len(found)>1:fail(where,"conflicting library filter aliases")
        if not found:return ()
        v=q[found[0]]
        v=[v] if isinstance(v,str) else sequence(v,where)
        if not v or any(not isinstance(x,str) for x in v) or len(set(v))!=len(v):fail(where,"invalid filter values")
        return tuple(v)
    kinds=tuple(enum_value(enums.CardType,x,where) for x in values(("kind","kinds")))
    if any(k.name not in ("LAND","CREATURE","ARTIFACT","ENCHANTMENT","INSTANT","SORCERY") for k in kinds):fail(where,"unsupported library card type")
    subtypes=tuple(enum_value(enums.CardSubtype,x,where) for x in values(("subtype","subtypes","subtypes_any")))
    # A plural subtype field means conjunction in other parts of the schema.
    if "subtypes" in q and len(subtypes)>1:fail(where,"multiple conjunctive search subtypes unsupported")
    basic=False; basic_or=False
    if "supertypes" in q:
        if q["supertypes"]!=["BASIC"]:fail(where,"unsupported search supertype")
        basic=True
    if "any_of" in q:
        if set(q)!={"kind","any_of"} or q["kind"]!="LAND" or q["any_of"]!=[{"supertypes":["BASIC"]},{"subtype":"GATE"}]:
            fail(where,"unsupported library filter disjunction")
        basic=True;basic_or=True;subtypes=(enum_value(enums.CardSubtype,"GATE",where),)
    if "mana_value" in q and ("minimum_mana_value" in q or "maximum_mana_value" in q):fail(where,"conflicting mana value constraints")
    lo=int_range(q["minimum_mana_value"],where,0,255) if "minimum_mana_value" in q else -1
    hi=int_range(q["maximum_mana_value"],where,0,255) if "maximum_mana_value" in q else -1
    if "mana_value" in q:lo=hi=int_range(q["mana_value"],where,0,255)
    if lo>=0 and hi>=0 and lo>hi:fail(where,"invalid search mana value range")
    destination=string(f["destination"],where).upper()
    if destination not in ("HAND","GRAVEYARD","EXILE","BATTLEFIELD") and not (prefix and destination=="LIBRARY" and maximum==1 and not bottom):
        fail(where,"unsupported search destination")
    tapped=boolean(f.get("tapped",False),where)
    if basic and not kinds:kinds=(enums.CardType.LAND,)
    if (tapped and destination!="BATTLEFIELD") or (destination=="BATTLEFIELD" and (either or not (kinds==(enums.CardType.LAND,) or basic and not basic_or))):
        fail(where,"battlefield search currently requires land-only selection")
    if prefix and destination=="LIBRARY" and f.get("reveal",False):
        fail(where,"public reveal of retained library card unsupported")
    post=int_range(f.get("post_untap_minimum_lands",0),where,0,255)
    if post and (prefix or destination!="BATTLEFIELD" or maximum!=1 or not tapped):
        fail(where,"post-search untap requires one selected tapped battlefield land")
    return rules.Command(rules.Op.SEARCH_LIBRARY,search=rules.LibrarySearch(kinds,subtypes,basic,basic_or,lo,hi,minimum,maximum,destination,
        boolean(f.get("reveal",False),where),tapped,boolean(f.get("optional",False),where),look,remaining,bottom,either,post))


def decode_command(raw: Any, where: str, target: str | None, rules, *, enums=None, allow_x=False, allow_source_amount=False, version=1):
    condition=None
    result_slot=-1
    if version>=9 and isinstance(raw,dict) and "result_slot" in raw:
        raw=dict(raw)
        if raw.get("op") not in ("DRAW","LOSE_LIFE"):fail(where,"unsupported operation result")
        result_slot=int_range(raw.pop("result_slot"),where,0,7)
    if version>=9 and isinstance(raw,dict) and "condition" in raw:
        raw=dict(raw)
        condition=decode_predicate(raw.pop("condition"),where+".condition",rules,enums=enums,allow_source=True,allow_result=True)
    raw=normalize_instruction(raw,where,target,version)
    if version>=9 and isinstance(raw,dict) and "delay" in raw:
        f=obj(raw,where,required=("op","amount","token","delay"))
        if f["op"] not in ("CREATE_TOKENS","CREATE_ATTACKING_TOKENS") or target is not None or not hasattr(rules.Command,"delay"):
            fail(where,"delayed batch requires untargeted fixed token creation")
        d=obj(f["delay"],where+".delay",required=("event","op"))
        if d["event"]!="NEXT_END_STEP" or d["op"] not in ("SACRIFICE","EXILE") or condition is not None:
            fail(where,"unsupported delayed batch event or operation")
        return rules.Command(rules.Op[f["op"]],amount=int_range(f["amount"],where,1,8),
            token=decode_token_reference(f["token"],where,rules,version),delay=d["op"])
    # Endure is a fixed counter-or-token choice over the resolving source.
    # The token identity is a declared catalog dependency, not synthesized.
    if version>=9 and isinstance(raw,dict) and raw.get("op")=="ENDURE":
        f=obj(raw,where,required=("op","recipient","amount"))
        count=int_range(f["amount"],where,1,3)
        if f["recipient"]!="SELF" or condition is not None:fail(where,"unsupported endure binding or condition")
        raw={"op":"COUNTER_OR_TOKEN","amount":count,"token":f"token_white_spirit_{count}_{count}"}
    if version>=9 and isinstance(raw,dict) and raw.get("op")=="COUNTER_OR_TOKEN":
        f=obj(raw,where,required=("op","amount","token"))
        if target is not None or condition is not None or not hasattr(rules.Op,"COUNTER_OR_TOKEN"):
            fail(where,"counter-or-token requires an untargeted unconditional source choice")
        return rules.Command(rules.Op.COUNTER_OR_TOKEN,amount=int_range(f["amount"],where,1,127),
                             token=decode_token_reference(f["token"],where,rules,version))
    player = None
    local_target = target
    name = raw.get("op") if isinstance(raw,dict) else None
    opname = name.upper() if isinstance(name,str) else None
    if version>=9 and opname in ("SEARCH_LIBRARY","SELECT_LIBRARY_PREFIX") and hasattr(rules,"LibrarySearch"):
        if target is not None or condition is not None:fail(where,"search requires untargeted fixed selection")
        return decode_library_search(raw,where,rules,enums)
    if version>=9 and opname=="STORE_SCALAR":
        f=obj(raw,where,required=("op","amount","slot"))
        if condition is not None:fail(where,"scalar store requires unconditional binding")
        return rules.Command(rules.Op.STORE_SCALAR,amount_expr=decode_scalar(f["amount"],where,rules,enums),result_slot=int_range(f["slot"],where,0,7))
    if version>=9 and opname=="DISCARD":
        f=obj(raw,where,required=("op","amount"),optional=("recipient",))
        if target is not None:fail(where,"discard continuation currently needs an untargeted spell")
        receiver=string(f.get("recipient","CONTROLLER"),where).upper()
        receiver={"OPPONENTS":"OPPONENT","EACH_OPPONENT":"OPPONENT"}.get(receiver,receiver)
        if receiver not in ("CONTROLLER","OPPONENT"):fail(where,"unsupported discard recipient")
        return rules.Command(rules.Op.DISCARD,amount=int_range(f["amount"],where,1,127),player=enum_value(rules.PlayerRecipient,receiver,where),condition=condition)
    if version>=9 and (opname in ("DRAW","GAIN_LIFE","MILL","LOSE_LIFE") or opname=="DAMAGE" and "recipient" in raw):
        # A player receiver is independent of the program's target binding.
        # Only a bound player consumes that binding; other receivers are direct.
        if "recipient" in raw:
            aliases = {"CONTROLLER":"CONTROLLER", "OPPONENT":"OPPONENT",
                       "OPPONENTS":"OPPONENT", "EACH_OPPONENT":"OPPONENT",
                       "TARGET":"BOUND_PLAYER", "TARGET_PLAYER":"BOUND_PLAYER",
                       "ALL_PLAYERS":"BOTH", "EACH_PLAYER":"BOTH",
                       "ACTIVE_PLAYER":"ACTIVE_PLAYER"}
            recipient = raw["recipient"]
            if not isinstance(recipient,str) or recipient.upper() not in aliases:
                fail(where, "unsupported player recipient")
            name = aliases[recipient.upper()]
            if name=="BOUND_PLAYER" and target!="PLAYER":
                fail(where, "bound player recipient requires PLAYER target")
            if opname=="DAMAGE" and name=="BOTH":
                fail(where,"simultaneous multi-player damage is not supported")
            if "source_amount" in raw:
                if name!="CONTROLLER" or target is not None:
                    fail(where, "source amount requires untargeted controller recipient")
            else:
                player = enum_value(rules.PlayerRecipient,name,where+".recipient")
            raw = {k:v for k,v in raw.items() if k!="recipient"}
            if opname=="DAMAGE" and raw.get("source")=="SELF":
                raw={k:v for k,v in raw.items() if k!="source"}
            local_target = "PLAYER" if opname=="DAMAGE" else None
        elif opname in ("MILL","LOSE_LIFE"):
            # Untargeted by default; a selected player must be declared.
            local_target = None
    if version>=9 and opname=="CREATE_TOKENS":
        if raw.get("recipient")=="CONTROLLER":
            raw={k:v for k,v in raw.items() if k!="recipient"}
        local_target=None
    scalars={}
    if version>=9 and hasattr(rules,"ScalarExpr") and isinstance(raw,dict):
        for field in ("amount","toughness"):
            if isinstance(raw.get(field),dict):
                if opname not in ("DRAW","GAIN_LIFE","MILL","LOSE_LIFE","DAMAGE","PLUS_COUNTER","CREATE_TOKENS","COUNTER_GROUP","DAMAGE_GROUP","ADJUST_STATS","MODIFY_GROUP") or (field=="toughness" and opname not in ("ADJUST_STATS","MODIFY_GROUP")):
                    fail(where,"dynamic scalar unsupported for operation")
                if raw.get("adds_x") or "source_amount" in raw:fail(where,"cannot combine dynamic scalar and other amount sources")
                expr=decode_scalar(raw[field],where+"."+field,rules,enums)
                if expr.kind=="conditional" and opname not in ("ADJUST_STATS","MODIFY_GROUP") and min(expr.when_true,expr.when_false)<0:
                    fail(where,"negative nonstat scalar")
                if expr.kind in ("target_power","target_toughness") and target!="CREATURE":fail(where,"target stat requires creature binding")
                scalars[field+"_expr"]=expr
                raw={**raw,field:1}
    if version>=9 and isinstance(raw,dict) and raw.get("op")=="APPLY_LAYERS":
        command=decode_layer_command(raw,where,target,rules,enums)
    else:
        command=_decode_command(raw,where,local_target,rules,enums=enums,allow_x=allow_x,allow_source_amount=allow_source_amount,version=version)
    if scalars:
        command=replace(command,**scalars,**{field:0 for field in ("amount","toughness") if field+"_expr" in scalars})
    if player is not None:
        command=replace(command,player=player)
    if result_slot!=-1:command=replace(command,result_slot=result_slot)
    return replace(command,condition=condition) if condition is not None else command


def _decode_command(raw: Any, where: str, target: str | None, rules, *, enums=None, allow_x=False, allow_source_amount=False, version=1):
    optional = ("amount", "toughness", "duration") + (("adds_x",) if allow_x else ())
    if allow_source_amount:
        optional += ("source_amount",)
    if version >= 5:
        optional += ("token",)
    if version >= 8:
        optional += ("group",)
    if version >= 9:
        optional += ("grant_keywords",)
    fields = obj(raw, where, required=("op",), optional=optional)
    op = string(fields["op"], where + ".op").upper()
    if version >= 9 and op in NATIVE_EXTENSION_OPS:
        if target not in NATIVE_EXTENSION_OPS[op]:
            fail(where,"unsupported operation/target combination "+op)
        if op=="FIGHT_BETWEEN_TARGETS":
            obj(fields,where,required=("op",))
            return rules.Command(rules.Op.FIGHT_BETWEEN_TARGETS)
        if op=="CREATURE_DEALS_DAMAGE":
            obj(fields,where,required=("op",),optional=("amount",))
            return rules.Command(rules.Op.CREATURE_DEALS_DAMAGE,amount=int_range(fields["amount"],where,1,16) if "amount" in fields else 0)
        if op=="SURVEIL":
            obj(fields,where,required=("op","amount"))
            return rules.Command(rules.Op.SURVEIL,amount=int_range(fields["amount"],where,1,4))
        if op in ("MILL","LOSE_LIFE","DRAIN_LIFE","FORCE_DISCARD","BOTH_LOSE_LIFE","COUNTER_AND_UNTAP","DAMAGE_EVENT_SUBJECT","FORCE_SACRIFICE"):
            obj(fields,where,required=("op","amount"))
            return rules.Command(rules.Op[op],amount=int_range(fields["amount"],where+".amount",1,127))
        if op in ("CREATE_TOKENS_FROM_GRAVEYARD_COUNT","CREATE_ATTACKING_TOKENS"):
            obj(fields,where,required=("op","amount","token"))
            token=decode_token_reference(fields["token"],where+".token",rules,version)
            return rules.Command(rules.Op[op],amount=int_range(fields["amount"],where+".amount",1,8),token=token)
        if op in ("COUNTER_GROUP","TAP_GROUP","UNTAP_GROUP","DAMAGE_GROUP"):
            obj(fields,where,required=("op","group")+(("amount",) if op in ("COUNTER_GROUP","DAMAGE_GROUP") else ()))
            group=decode_group(fields["group"],where+".group",rules,enums,version=version)
            if op!="DAMAGE_GROUP" and group.bound_player != (target=="PLAYER"):
                fail(where,"bound group must consume a player target")
            if group.skip_next_untap and op!="TAP_GROUP":
                fail(where,"skip_next_untap requires TAP_GROUP")
            return rules.Command(rules.Op[op],group=group,amount=int_range(fields["amount"],where+".amount",1,127) if op in ("COUNTER_GROUP","DAMAGE_GROUP") else 0)
        if op in ("MODIFY_TARGET_BY_GRAVEYARD_COUNT","MODIFY_SELF_BY_LAND_COUNT","MODIFY_EVENT_CREATURE"):
            obj(fields,where,required=("op","amount","toughness","duration"),optional=("grant_keywords",) if op=="MODIFY_EVENT_CREATURE" else ())
            if fields["duration"]!="UNTIL_CLEANUP":fail(where,"unsupported modifier duration")
            return rules.Command(rules.Op[op],amount=int_range(fields["amount"],where+".amount",-127,127),
                                 toughness=int_range(fields["toughness"],where+".toughness",-127,127),duration=rules.Duration.UNTIL_CLEANUP,
                                 grant_keywords=grant_keywords(fields["grant_keywords"],where) if "grant_keywords" in fields else ())
        obj(fields,where,required=("op",))
        return rules.Command(rules.Op[op])
    allowed_targets=OPS.get(op,())
    if version < 9:
        allowed_targets=tuple(t for t in allowed_targets
                              if t!="BATTLEFIELD_PERMANENT" and (op!="EXILE" or t=="GRAVEYARD_CARD"))
    if version >= 9 and op=="DRAW":allowed_targets=(*allowed_targets,"PLAYER")
    if (op not in OPS or target not in allowed_targets or (target == "PLAYER" and version < 7)
            or (version < 9 and (op == "RETURN_TO_HAND" or (op == "PLUS_COUNTER" and target is not None)))):
        fail(where, f"unsupported operation/target combination {op} / {target}")
    grant = {}
    if "grant_keywords" in fields:
        if op not in ("ADJUST_STATS", "MODIFY_GROUP"):
            fail(where, "grant_keywords requires a stat modifier")
        grant["grant_keywords"] = grant_keywords(fields["grant_keywords"], where + ".grant_keywords")
    if op in GROUP_OPS:
        if version < 8:
            fail(where, "group instructions require schema 8")
        if op == "MODIFY_GROUP":
            obj(fields, where, required=("op", "group", "amount", "toughness", "duration"), optional=tuple(grant))
            if string(fields["duration"], where + ".duration").upper() != "UNTIL_CLEANUP":
                fail(where, "group adjustment requires UNTIL_CLEANUP")
            power = int_range(fields["amount"], where + ".amount", -128, 127)
            toughness = int_range(fields["toughness"], where + ".toughness", -128, 127)
            if not (power or toughness or grant):
                fail(where, "empty group stat adjustment")
            return rules.Command(rules.Op[op], amount=power, toughness=toughness,
                duration=rules.Duration.UNTIL_CLEANUP, group=decode_group(fields["group"], where + ".group", rules, enums, version=version), **grant)
        obj(fields, where, required=("op", "group"))
        return rules.Command(rules.Op[op], group=decode_group(fields["group"], where + ".group", rules, enums, version=version))
    if "group" in fields:
        fail(where, "group requires a group instruction")
    if "source_amount" in fields:
        if op != "GAIN_LIFE" or target is not None:
            fail(where, "source_amount requires untargeted GAIN_LIFE")
        obj(fields, where, required=("op", "source_amount"))
        characteristic = string(fields["source_amount"], where + ".source_amount").upper()
        if characteristic not in SOURCE_AMOUNTS or (version < 9 and characteristic == "COUNTERS"):
            fail(where + ".source_amount", "expected POWER, TOUGHNESS or COUNTERS (schema 9)")
        return rules.Command(rules.Op[op], source_amount=enum_value(
            rules.SourceCharacteristic, characteristic, where + ".source_amount"))
    if op == "CREATE_TOKENS":
        if version < 5:
            fail(where, "CREATE_TOKENS requires schema 5")
        obj(fields, where, required=("op", "amount", "token"))
        return rules.Command(rules.Op[op], amount=int_range(fields["amount"], where + ".amount", 1, 8),
                             token=decode_token_reference(fields["token"],where+".token",rules,version))
    if op == "PLUS_COUNTER":
        if version < 4:
            fail(where, "PLUS_COUNTER requires schema 4")
        obj(fields, where, required=("op", "amount"))
        return rules.Command(rules.Op[op], amount=int_range(fields["amount"], where + ".amount", 1, 127))
    if op == "ADJUST_STATS":
        obj(fields, where, required=("op", "amount", "toughness", "duration"), optional=tuple(grant))
        if string(fields["duration"], where + ".duration").upper() != "UNTIL_CLEANUP":
            fail(where + ".duration", "only UNTIL_CLEANUP is supported")
        amount = int_range(fields["amount"], where + ".amount", -32768, 32767)
        toughness = int_range(fields["toughness"], where + ".toughness", -128, 127)
        if not (amount or toughness or grant):
            fail(where, "empty stat adjustment")
        return rules.Command(rules.Op[op], amount=amount, toughness=toughness,
                             duration=rules.Duration.UNTIL_CLEANUP, **grant)
    if op in ("DAMAGE", "GAIN_LIFE", "DRAW", "SCRY"):
        obj(fields, where, required=("op", "amount"),
            optional=("adds_x",) if allow_x and op == "DAMAGE" else ())
        adds_x = fields.get("adds_x", False)
        if type(adds_x) is not bool:
            fail(where + ".adds_x", "expected boolean")
        low = 1 if op in ("DRAW", "SCRY") else 0
        high = 4 if op == "SCRY" else 32767 - (2047 if adds_x else 0)
        amount = int_range(fields["amount"], where + ".amount", low, high)
        return rules.Command(rules.Op[op], amount=amount, adds_x=True) if adds_x else rules.Command(rules.Op[op], amount=amount)
    # Commands with no operand must not accidentally discard input operands.
    obj(fields, where, required=("op",))
    return rules.Command(rules.Op[op])


def normalize_library_prefix(rows, where):
    """Fuse only complete, bounded object-result pipelines with explicit disposition."""
    if len(rows) not in (3,4,5) or not all(isinstance(r,dict) for r in rows):
        return rows
    look, select, *rest=rows
    if look.get("op") not in ("LOOK_TOP","LOOK_AT_TOP") or type(look.get("amount")) is not int:
        return rows
    if not 1<=look["amount"]<=8:return rows
    named="store_result" in look
    if named:
        if set(look)!={"op","amount","store_result"} or select.get("op")!="SELECT_CARDS" or not set(select)<={"op","source","filter","min_selected","max_selected","store_result","allow_fewer_if_unavailable"}:
            return rows
        source=look["store_result"]; chosen=select.get("store_result")
        if not isinstance(source,str) or not source or not isinstance(chosen,str) or not chosen or chosen==source or select.get("source")!=source or select.get("allow_fewer_if_unavailable",True) is not True:return rows
        reveal=False
        if len(rest)==3 and rest[0]=={"op":"REVEAL","recipient":chosen}:
            reveal=True;rest=rest[1:]
        if len(rest)!=2:return rows
        move,remainder=rest
        if move.get("recipient")!=chosen or remainder.get("recipient") not in ("UNSELECTED_"+source,{"op":"DIFFERENCE","values":[source,chosen]}):return rows
        dest={"MOVE_TO_HAND":"HAND","MOVE_TO_GRAVEYARD":"GRAVEYARD","MOVE_TO_EXILE":"EXILE","MOVE_TO_BATTLEFIELD":"BATTLEFIELD","MOVE_TO_LIBRARY":"LIBRARY"}.get(move.get("op"))
        rem={"MOVE_TO_GRAVEYARD":"GRAVEYARD","MOVE_TO_EXILE":"EXILE","MOVE_TO_LIBRARY":"LIBRARY"}.get(remainder.get("op"))
        if dest=="LIBRARY":
            if move!={"op":"MOVE_TO_LIBRARY","recipient":chosen,"position":"TOP"}:return rows
        elif not dest or not set(move)<={"op","recipient","tapped"}:return rows
        if rem=="LIBRARY":
            if remainder.get("position")!="BOTTOM" or remainder.get("order")!="RANDOM" or set(remainder)!={"op","recipient","position","order"}:return rows
        elif not rem or set(remainder)!={"op","recipient"}:return rows
        minimum,maximum=select.get("min_selected"),select.get("max_selected")
        tapped=move.get("tapped",False)
    else:
        if set(look)!={"op","amount"} or len(rest)!=1 or select.get("op") not in ("SELECT_TO_HAND","SELECT_AND_MOVE") or not set(select)<={"op","source","filter","destination","minimum_count","maximum_count","reveal","tapped"}:return rows
        if select.get("source","LOOKED_CARDS")!="LOOKED_CARDS":return rows
        dest=select.get("destination","HAND" if select["op"]=="SELECT_TO_HAND" else None)
        if select["op"]=="SELECT_TO_HAND" and dest!="HAND":return rows
        dest="LIBRARY" if dest=="LIBRARY_TOP" else dest
        remainder=rest[0]
        if remainder=={"op":"MOVE_REMAINDER","destination":"LIBRARY_BOTTOM","order":"RANDOM"}:rem="LIBRARY"
        elif remainder in ({"op":"MOVE_REMAINDER","destination":"GRAVEYARD"},{"op":"MOVE_REMAINDER","destination":"EXILE"}):rem=remainder["destination"]
        else:return rows
        minimum,maximum=select.get("minimum_count"),select.get("maximum_count")
        reveal=select.get("reveal",False);tapped=select.get("tapped",False)
    if type(minimum) is not int or type(maximum) is not int or not dest:return rows
    return [{"op":"SELECT_LIBRARY_PREFIX","look_count":look["amount"],"filter":select.get("filter",{}),
             "minimum_count":minimum,"maximum_count":maximum,"destination":dest,"remaining_destination":rem,
             "remaining_bottom_random":rem=="LIBRARY","reveal":reveal,"tapped":tapped}]


def normalize_search_result(rows,where):
    """Lower a bound search result's supported post-selection operation."""
    if len(rows)!=3 or not all(isinstance(row,dict) for row in rows):return rows
    search,shuffle,post=rows
    if (search.get("op")!="SEARCH_LIBRARY" or "store_result" not in search
            or shuffle!={"op":"SHUFFLE_LIBRARY"} or "shuffle" in search
            or search.get("optional",False) or search.get("destination")!="BATTLEFIELD"
            or search.get("tapped") is not True or search.get("max_selected",search.get("maximum_count",1))!=1):
        return rows
    name=search["store_result"]
    if not isinstance(name,str) or not name or set(post)!={"op","recipient","condition"} or post["op"]!="UNTAP" or post["recipient"]!=name:
        return rows
    cond=post["condition"]
    if not isinstance(cond,dict) or set(cond)!={"op","value"} or cond["op"]!="CONTROLLER_LAND_COUNT_GE":
        return rows
    threshold=int_range(cond["value"],where,1,255)
    return [{**{k:v for k,v in search.items() if k!="store_result"},"shuffle":True,
             "post_untap_minimum_lands":threshold}]


def normalize_scalar_results(rows, where):
    """Resolve author-defined names within one command sequence, not globally."""
    names={}
    result=[]
    def operand(value):
        if isinstance(value,str) and value in names:
            return {"op":"SCALAR_RESULT","slot":names[value]}
        if isinstance(value,dict):
            if value.get("op") in ("RESULT","COUNT_RESULT"):
                f=obj(value,where,required=("op","result"))
                name=string(f["result"],where)
                if name not in names:fail(where,"scalar result read before store")
                return {"op":"SCALAR_RESULT","slot":names[name]}
            if set(value)=={"multiply"}:return {"multiply":operand(value["multiply"])}
            if value.get("op")=="MULTIPLY" and set(value) in ({"op","factors"},{"op","values"}):
                key="factors" if "factors" in value else "values"
                return {"op":"MULTIPLY",key:operand(value[key])}
            return value
        if isinstance(value,list):return [operand(v) for v in value]
        return value
    def condition(value):
        if not isinstance(value,dict):return value
        kind=value.get("op")
        if kind in ("RESULT_EQ","RESULT_LT","RESULT_COUNT_GE","RESULT_TRUE","RESULT_FALSE","RESULT_EMPTY"):
            expected=("op","result","value") if kind in ("RESULT_EQ","RESULT_LT","RESULT_COUNT_GE") else ("op","result")
            f=obj(value,where,required=expected)
            name=string(f["result"],where)
            if name not in names:fail(where,"scalar result read before store")
            n=f.get("value",1 if kind=="RESULT_TRUE" else 0)
            if kind=="RESULT_LT":n=int_range(n,where,-2**31+1,2**31-1)-1
            cmp={"RESULT_LT":"AT_MOST","RESULT_COUNT_GE":"AT_LEAST","RESULT_TRUE":"AT_LEAST"}.get(kind,"EQUAL")
            return {"op":"SCALAR_RESULT_COMPARE","slot":names[name],"comparison":cmp,"value":n}
        if "children" in value and isinstance(value["children"],list):
            return {**value,"children":[condition(v) for v in value["children"]]}
        return value
    for row in rows:
        if not isinstance(row,dict):
            result.append(row);continue
        row=dict(row)
        if "condition" in row:row["condition"]=condition(row["condition"])
        if "store_result" in row:
            name=string(row.pop("store_result"),where)
            if name in names or len(names)>=8:fail(where,"duplicate or excessive named scalar result")
            if row.get("op")=="COUNT":
                obj(row,where,required=("op",),optional=("zone","relation","filter"))
                expr=row
            elif row.get("op")=="STORE_VALUE":
                expr=obj(row,where,required=("op","value"))["value"]
            elif row.get("op") in ("DRAW","LOSE_LIFE"):
                if "result_slot" in row:fail(where,"conflicting result declarations")
                if "amount" in row:row["amount"]=operand(row["amount"])
                slot=len(names);names[name]=slot
                row["result_slot"]=slot
                result.append(row);continue
            else:fail(where,"unsupported named result producer")
            expr=operand(expr)
            slot=len(names)
            names[name]=slot
            row={"op":"STORE_SCALAR","slot":slot,"amount":expr}
        else:
            for field in ("amount","power","toughness"):
                if field in row:row[field]=operand(row[field])
        result.append(row)
    return result


def normalize_fixed_pair(raw):
    slots=[]
    for i, original in enumerate(raw["targets"]):
        if not isinstance(original,dict):return None
        row=dict(original)
        name=row.pop("id",None)
        if not isinstance(name,str) or not name:return None
        kinds=[row.pop(k) for k in ("kind","target") if k in row]
        if kinds!=["CREATURE"]:return None
        relations=[row.pop(k) for k in ("relation","target_relation") if k in row]
        if len(relations)>1:return None
        relation={"FRIENDLY":"OWN","OPPONENT":"OPPOSING"}.get(relations[0],relations[0]) if relations else "ANY"
        if relation not in ("ANY","OWN","OPPOSING"):return None
        forms=[(a,b) for a,b in (("minimum_count","maximum_count"),("min_targets","max_targets")) if a in row or b in row]
        if len(forms)>1 or (forms and "optional" in row):return None
        optional=row.pop("optional",False)
        if type(optional) is not bool:return None
        if forms:
            a,b=forms[0];lo=row.pop(a,None);hi=row.pop(b,None)
            if type(lo) is not int or type(hi) is not int or lo not in (0,1) or hi!=1:return None
            optional=lo==0
        distinct=row.pop("distinct_from",None)
        if row or (i==0 and (optional or distinct is not None)) or (i==1 and distinct is not None and distinct!=[slots[0][0]]):return None
        slots.append((name,relation,optional,distinct is not None))
    left,right=slots
    if left[0]==right[0]:return None
    out=[]
    for authored in raw["commands"]:
        if not isinstance(authored,dict):return None
        c=dict(authored);op=c.get("op")
        if op in ("DAMAGE","DEAL_DAMAGE","FIGHT") and c.get("source")==left[0]:
            recipient_keys=[k for k in ("recipient","target") if k in c]
            if len(recipient_keys)!=1 or c.pop(recipient_keys[0])!=right[0]:return None
            c.pop("source")
            condition=c.pop("condition",None)
            if condition not in (None,{"op":"ALL_TARGETS_LEGAL"},{"all_targets_legal":[left[0],right[0]]},
                                  {"op":"BOTH_OBJECTS_LEGAL","objects":[left[0],right[0]]}):return None
            if op=="FIGHT":
                if set(c)!={"op"}:return None
                out.append({"op":"FIGHT_BETWEEN_TARGETS"});continue
            if set(c)!={"op","amount"}:return None
            amount=c["amount"];multiplier=1
            if isinstance(amount,dict) and set(amount)=={"op","values"} and amount["op"]=="MULTIPLY":
                values=amount["values"]
                if not isinstance(values,list) or len(values)!=2 or type(values[0]) is not int or not 1<=values[0]<=16:return None
                multiplier,amount=values
            if amount not in ({"op":"POWER","object":left[0]},{"target_stat":"POWER","target":left[0]}):return None
            out.append({"op":"CREATURE_DEALS_DAMAGE",**({"amount":multiplier} if multiplier!=1 else {})});continue
        if op not in ("PLUS_COUNTER","ADD_COUNTERS","MODIFY_STATS","ADJUST_STATS","GRANT_KEYWORD","GRANT_KEYWORDS","TAP","UNTAP","DESTROY","EXILE"):return None
        refs=[k for k in ("recipient","target") if k in c]
        if len(refs)!=1:return None
        target=c.pop(refs[0])
        if target not in (left[0],right[0]):return None
        for key in ("amount","power","toughness"):
            operand=c.get(key)
            if isinstance(operand,dict) and operand in ({"op":"POWER","object":target},{"op":"TOUGHNESS","object":target}):
                c[key]={"target_stat":operand["op"]}
        if target==right[0]:c["use_second_target"]=True
        out.append(c)
    result={k:v for k,v in raw.items() if k=="description"}
    result.update(target="CREATURE",target_relation=left[1],second_target={"target":"CREATURE","target_relation":right[1]},commands=out)
    if right[2]:result["second_target"]["optional"]=True
    if right[3]:result["distinct_targets"]=True
    return result


def normalize_program(raw, version):
    """Canonicalize target syntax without changing the declared predicate."""
    if version >= 9 and isinstance(raw,dict):
        raw=dict(raw)
        if isinstance(raw.get("commands"),list) and len(raw["commands"])==2 and all(isinstance(c,dict) for c in raw["commands"]):
            search,shuffle=raw["commands"]
            if search.get("op")=="SEARCH_LIBRARY" and "shuffle" not in search and (
                    shuffle=={"op":"SHUFFLE_LIBRARY"} and search.get("optional",False) is False
                    or shuffle=={"op":"SHUFFLE_LIBRARY","condition":{"search_performed":True}} and search.get("optional") is True):
                raw={**raw,"commands":[{**search,"shuffle":True}]}
        # Treat cardinality declarations as mutually exclusive. Exact integers
        # only (bools compare equal to 0/1 in Python).
        count_forms = sum(("min_targets" in raw or "max_targets" in raw,
                           "target_count" in raw, "target_optional" in raw,
                           "target_range" in raw))
        if count_forms > 1:
            fail("program","conflicting target-count declarations")
        bounds = raw.get("target_count")
        if isinstance(bounds,dict) and set(bounds)=={"min","max"} and all(type(v) is int for v in bounds.values()):
            if bounds in ({"min":1,"max":1},{"min":0,"max":1}):
                raw.pop("target_count")
                if bounds["min"]==0:raw["target_optional"]=True
        if type(raw.get("min_targets")) is int and type(raw.get("max_targets")) is int:
            if raw["min_targets"] in (0,1) and raw["max_targets"]==1:
                if raw["min_targets"]==0:raw["target_optional"]=True
                raw.pop("min_targets");raw.pop("max_targets")

        # Decode a bounded pair of named creature bindings. This is purely a
        # syntax projection; each instruction declares which binding it reads.
        # Leave every unsupported reference/constraint visible to strict decoding.
        if set(raw)<={"targets","commands","description"} and isinstance(raw.get("targets"),list) and len(raw["targets"])==2 and isinstance(raw.get("commands"),list):
            translated=normalize_fixed_pair(raw)
            if translated is not None:raw=translated

        if set(raw)<={"commands","description"} and isinstance(raw.get("commands"),list) and len(raw["commands"])==1:
            command=raw["commands"][0]
            if isinstance(command,dict) and command.get("op") in ("DEAL_DAMAGE","DAMAGE","DRAW","GAIN_LIFE","MILL","LOSE_LIFE") and command.get("recipient")=="TARGET_OPPONENT":
                raw["target"]="OPPONENT"
                raw["commands"]=[{**command,"recipient":"TARGET"}]
        filter=raw.get("target_filter")
        if isinstance(filter,dict):
            filter=dict(filter)
            consumed_kind = False
            for kind_key in ("kind","kinds","any_kinds"):
                value=filter.get(kind_key)
                if isinstance(value,list) and len(value)==1: value=value[0]
                if value in ("CREATURE","ARTIFACT","ENCHANTMENT") and (raw.get("target")==value or raw.get("target")=="PERMANENT"):
                    raw["target"]=value
                    del filter[kind_key]
                    consumed_kind = True
            if filter or not consumed_kind: raw["target_filter"]=filter
            else: raw.pop("target_filter",None)
        target=raw.get("target")
        if isinstance(target,str):
            if target.upper()=="OPPONENT":
                if raw.get("target_relation","OPPOSING") not in ("OPPOSING","OPPONENT","ENEMY"):
                    fail("program", "opponent target conflicts with declared relation")
                raw["target"]="PLAYER"
                raw["target_relation"]="OPPOSING"
            else:
                raw["target"]={"ANY_TARGET":"ANY_DAMAGEABLE","CARD_IN_GRAVEYARD":"GRAVEYARD_CARD",
                               "PERMANENT":"BATTLEFIELD_PERMANENT"}.get(target,target)
    return raw


def decode_program(raw: Any, where: str, key: str, rules, *, role: str, allow_x=False, allow_source_amount=False,
                   version=1, trigger_event=None, enums=None):
    raw = normalize_program(raw, version)
    fields = obj(raw, where, required=("commands",), optional=("target", "description")
                 + (("target_relation",) if version >= 7 else ())
                 + (("target_filter","blocking_or_blocked","second_target","target_range","target_maximum_is_x","target_optional","distinct_targets") if version >= 9 else ()))
    target = fields.get("target")
    if target is not None:
        target = string(target, where + ".target").upper()
    relation = string(fields.get("target_relation", "ANY"), where + ".target_relation").upper()
    relation = {"FRIENDLY": "OWN", "OPPONENT": "OPPOSING", "ENEMY": "OPPOSING"}.get(relation, relation) if version >= 9 else relation
    if relation not in ("ANY", "OWN", "OPPOSING"):
        fail(where, "unsupported target relation")
    if "target_relation" in fields and target not in SCOPED_TARGETS:
        fail(where, "target_relation requires a creature/artifact/enchantment or player target")
    modal_filters = version >= 9 and hasattr(rules, "TargetAlternative")
    if role == "mode" and not modal_filters and (relation != "ANY" or target == "PLAYER"):
        fail(where, "scoped/player-only targets are not supported in modal programs")
    type_filters={}
    creature_filter=fields.get("target_filter")
    if "target_filter" in fields:
        if version>=9 and isinstance(creature_filter,dict):
            creature_filter=dict(creature_filter)
            if "any_of" in creature_filter:
                if target != "BATTLEFIELD_PERMANENT" or not hasattr(rules,"TargetAlternative"):
                    fail(where,"target alternatives require a battlefield permanent")
                rows=sequence(creature_filter.pop("any_of"),where+".any_of")
                if not 1<=len(rows)<=16:fail(where,"expected one to sixteen target alternatives")
                alternatives=[]
                for index,row in enumerate(rows):
                    at=f"{where}.any_of[{index}]"
                    if not isinstance(row,dict):fail(at,"expected alternative object")
                    clause=dict(row)
                    includes=[k for k in ("kind","kinds","any_kinds") if k in clause]
                    if len(includes)!=1:fail(at,"alternative requires one kind predicate")
                    spelling=includes[0]
                    raw_kinds=clause.pop(spelling)
                    kinds=unique_strings([raw_kinds] if spelling=="kind" else raw_kinds,at,normalize=str.upper)
                    if not kinds or not set(kinds)<={"CREATURE","ARTIFACT","ENCHANTMENT","LAND"}:
                        fail(at,"unsupported alternative kind")
                    if clause and kinds!=("CREATURE",):fail(at,"live characteristics require creature kind")
                    alternatives.append(rules.TargetAlternative(tuple(enum_value(enums.CardType,k,at) for k in kinds),
                        decode_target_filter(clause,at,rules,enums) if clause else None))
                type_filters["target_alternatives"]=tuple(alternatives)
            if "any_colors" in creature_filter:
                if target!="SPELL" or not hasattr(rules,"TargetAlternative"):fail(where,"color predicate requires a spell target")
                colors=unique_strings(creature_filter.pop("any_colors"),where,normalize=str.upper)
                if not colors or not set(colors)<=set(COLOR_NAMES.values()):fail(where,"expected explicit colored values")
                type_filters["target_any_colors"]=tuple(enum_value(enums.ManaType,c,where) for c in colors)
            # Shared card-characteristic predicates are separate from live
            # creature-only power/toughness and keyword filters.
            for canonical, aliases in (
                ("minimum_mana_value", ("min_mana_value", "mana_value_min")),
                ("maximum_mana_value", ("max_mana_value", "mana_value_max")),
                ("exclude_source", ("exclude_self",)),
            ):
                keys=[k for k in (canonical,*aliases) if k in creature_filter]
                if len(keys)>1:fail(where,"duplicate target predicate alias "+canonical)
                if keys:creature_filter[canonical]=creature_filter.pop(keys[0])
            card_target=target in ("CREATURE","ARTIFACT","ENCHANTMENT","BATTLEFIELD_PERMANENT","GRAVEYARD_CARD","SPELL")
            for key in ("minimum_mana_value","maximum_mana_value"):
                if key in creature_filter:
                    if not card_target:fail(where,"mana value requires a card target")
                    type_filters["target_"+key]=int_range(creature_filter.pop(key),where+"."+key,0,32767)
            if type_filters.get("target_minimum_mana_value",0)>type_filters.get("target_maximum_mana_value",32767):
                fail(where,"contradictory mana value bounds")
            if "exclude_source" in creature_filter:
                if not card_target or role not in ("trigger","activation"):fail(where,"source exclusion requires a card-targeted ability")
                type_filters["target_exclude_source"]=boolean(creature_filter.pop("exclude_source"),where)
            for key in ("any_subtypes","excluded_subtypes"):
                if key in creature_filter:
                    if not card_target:fail(where,"subtype set requires a card target")
                    values=unique_strings(creature_filter.pop(key),where,normalize=str.upper)
                    if not values:fail(where,"empty subtype set")
                    type_filters["target_"+key]=tuple(enum_value(enums.CardSubtype,n,where) for n in values)
            if target!="CREATURE" and "subtype" in creature_filter:
                if "target_any_subtypes" in type_filters or not card_target:fail(where,"duplicate or invalid subtype predicate")
                type_filters["target_any_subtypes"]=(enum_value(enums.CardSubtype,string(creature_filter.pop("subtype"),where).upper(),where),)
            if "permanent" in creature_filter:
                if not card_target or not boolean(creature_filter.pop("permanent"),where) or any(k in creature_filter for k in ("kind","kinds","any_kinds")):
                    fail(where,"permanent predicate requires an unambiguous card target")
                excluded=creature_filter.get("excluded_kinds",[])
                if not isinstance(excluded,list):fail(where,"excluded kinds must be a list")
                creature_filter["kinds"]=[k for k in ("CREATURE","ARTIFACT","ENCHANTMENT","LAND") if k not in excluded]
            if "combat_status" in creature_filter or "attacking_or_blocking" in creature_filter:
                if target!="CREATURE" or "combat_status" in creature_filter and "attacking_or_blocking" in creature_filter:
                    fail(where,"combat status requires one creature predicate")
                if "combat_status" in creature_filter:
                    states=unique_strings(creature_filter.pop("combat_status"),where,normalize=str.upper)
                    if set(states)!={"ATTACKING","BLOCKING"}:fail(where,"expected attacking or blocking")
                    value=True
                else:value=boolean(creature_filter.pop("attacking_or_blocking"),where)
                type_filters["target_attacking_or_blocking"]=value
            includes=[k for k in ("kind","kinds","any_kinds") if k in creature_filter]
            if len(includes)>1:fail(where,"choose one target kind spelling")
            for key,source in (("target_kinds",includes[0] if includes else None),("target_excluded_kinds","excluded_kinds" if "excluded_kinds" in creature_filter else None)):
                if source is None:continue
                allowed={"CREATURE","ARTIFACT","ENCHANTMENT","LAND"}
                if target in ("GRAVEYARD_CARD","SPELL"):allowed|={"INSTANT","SORCERY"}
                values=creature_filter.pop(source)
                values=[values] if source=="kind" else values
                kinds=unique_strings(values,where,normalize=str.upper)
                if (target not in ("CREATURE","ARTIFACT","ENCHANTMENT","BATTLEFIELD_PERMANENT","GRAVEYARD_CARD","SPELL") or (role=="mode" and not modal_filters)
                    or not kinds or not set(kinds)<=allowed):fail(where,"unsupported target type filter")
                type_filters[key]=tuple(enum_value(enums.CardType,k,where) for k in kinds)
            if set(type_filters.get("target_kinds",())) & set(type_filters.get("target_excluded_kinds",())):
                fail(where,"contradictory target type filters")
        if role=="mode" and type_filters and not modal_filters:fail(where,"modal target filters require modal neural recipes")
        if (creature_filter or not type_filters) and (target!="CREATURE" or (role=="mode" and not modal_filters)):
            fail(where + ".target_filter","characteristic filter requires a supported battlefield creature target")
    rows=sequence(fields["commands"],where+".commands")
    if version>=9:rows=normalize_scalar_results(normalize_search_result(normalize_library_prefix(rows,where),where),where)
    def decode_bound(row,index):
        at=f"{where}.commands[{index}]"
        second=False
        if isinstance(row,dict) and "use_second_target" in row:
            if "second_target" not in fields or not hasattr(rules.Command,"use_second_target"):
                fail(at,"second binding requires fixed target pair")
            row=dict(row);second=boolean(row.pop("use_second_target"),at)
        command=decode_command(row,at,target,rules,allow_x=allow_x,allow_source_amount=allow_source_amount,version=version,enums=enums)
        return replace(command,use_second_target=True) if second else command
    commands=tuple(decode_bound(row,index) for index,row in enumerate(rows))
    if not commands:
        fail(where + ".commands", "at least one command is required")
    def reads_target_life(p):
        return p is not None and (p.field.name=="TARGET_LIFE" or any(reads_target_life(ch) for ch in p.children))
    for c in commands:
        if reads_target_life(getattr(c,"condition",None)) and target!="PLAYER":
            fail(where,"TARGET_LIFE requires a player target")
        expressions=[e for e in (getattr(c,"amount_expr",None),getattr(c,"toughness_expr",None)) if e]
        if target!="PLAYER" and any(reads_target_life(getattr(e,"condition",None)) for e in expressions):
            fail(where,"TARGET_LIFE requires a player target")
        if expressions:
            if role=="mode" or c.adds_x or fields.get("target_maximum_is_x") or fields.get("target_optional") or "target_range" in fields:
                fail(where,"scalar program requires ordinary fixed bindings")
            for e in expressions:
                if e.kind.startswith("source_") and (role not in ("trigger","activation") or target is not None or trigger_event=="SELF_DIES" or c.op.name not in ("PLUS_COUNTER","ADJUST_STATS")):
                    fail(where,"live source scalar requires a self-modifying battlefield ability")
    if version>=9 and hasattr(rules,"validate_scalar_frame"):
        try:rules.validate_scalar_frame(commands,target,role)
        except ValueError as exc:fail(where,str(exc))
    op_names = tuple(command.op.name for command in commands)
    if version < 9 and target is not None and any(op in ("DRAW","GAIN_LIFE","SCRY") for op in op_names):
        fail(where, "mixed targeted/controller commands require schema 9")
    def consumes_binding(c):
        receiver=getattr(c,"player",None)
        if c.op.name in ("DRAW","GAIN_LIFE","MILL","LOSE_LIFE") or c.op.name=="DAMAGE" and receiver is not None:
            return receiver.name=="BOUND_PLAYER" if receiver is not None else c.op.name=="DRAW" and target=="PLAYER"
        if c.op.name in ("COUNTER_GROUP","TAP_GROUP","UNTAP_GROUP","DAMAGE_GROUP"):
            return bool(getattr(getattr(c, "group", None), "bound_player", False))
        return c.op.name not in ("SCRY","SURVEIL","DISCARD","SHUFFLE_LIBRARY","CREATE_TOKENS","STORE_SCALAR")
    if target is not None and not any(consumes_binding(c) for c in commands):
        fail(where, "target is not consumed by any operation")
    if any(getattr(command, "adds_x", False) for command in commands) and (
            relation != "ANY" or target == "PLAYER" or "target_filter" in fields):
        fail(where, "scoped/player-only or filtered targets are not supported in X programs")
    if "RETURN_TO_HAND" in op_names and op_names != ("RETURN_TO_HAND",) and not (version>=9 and role=="trigger" and target is not None):
        fail(where, "return to hand requires a standalone instruction")
    if "COUNTER" in op_names and (role != "spell" or op_names != ("COUNTER",)):
        fail(where, "counter requires a single spell instruction")
    if role == "mode" and any(op in GROUP_OPS for op in op_names):
        fail(where, "group instructions are not supported in modal programs")
    if role == "mode" and "SCRY" in op_names:
        fail(where, "modal programs do not support SCRY continuations")
    if role != "spell" and target is not None and any(op=="SCRY" or (op in ("DRAW","GAIN_LIFE","MILL","LOSE_LIFE") and (version<9 or (role not in ("activation","trigger") and not consumes_binding(c)))) for op,c in zip(op_names,commands)):
        fail(where, "controller-only continuation with target currently requires a spell")
    if version < 9 and any(op in NATIVE_EXTENSION_OPS for op in op_names):
        fail(where,"native primitive requires schema 9")
    allowed_native = {
        "spell": {"RETURN_CREATURE_TO_BATTLEFIELD","MILL","LOSE_LIFE","FORCE_DISCARD","BOTH_LOSE_LIFE","COUNTER_AND_UNTAP","CREATE_TOKENS_FROM_GRAVEYARD_COUNT",
                  "TAP_GROUP","UNTAP_GROUP","COUNTER_GROUP","DAMAGE_GROUP","TAP","UNTAP","MODIFY_TARGET_BY_GRAVEYARD_COUNT","CREATURE_DEALS_DAMAGE","FIGHT_BETWEEN_TARGETS","SURVEIL","DISCARD","SHUFFLE_LIBRARY","STORE_SCALAR","SEARCH_LIBRARY"},
        "trigger": {"RETURN_CREATURE_TO_BATTLEFIELD","MILL","LOSE_LIFE","RETURN_LANDS","RETURN_DEAD_SOURCE","DAMAGE_BY_LAND_COUNT","FIGHT_TARGET",
                    "COUNTER_GROUP","MODIFY_SELF_BY_LAND_COUNT","CREATE_ATTACKING_TOKENS","DAMAGE_EVENT_SUBJECT","MODIFY_EVENT_CREATURE","DAMAGE_GROUP","FORCE_SACRIFICE","TAP_ATTACHED","TAP","UNTAP","TAP_GROUP","UNTAP_GROUP","SURVEIL","SHUFFLE_LIBRARY","DISCARD","RETURN_BATTLEFIELD_SOURCE","SACRIFICE_SOURCE","STORE_SCALAR","SEARCH_LIBRARY","COUNTER_OR_TOKEN"},
        "activation": {"MILL","LOSE_LIFE","DRAIN_LIFE","RETURN_SELF","RETURN_BATTLEFIELD_SOURCE","SACRIFICE_SOURCE","TAP","UNTAP","COUNTER_GROUP","TAP_GROUP","UNTAP_GROUP","SURVEIL","DISCARD","STORE_SCALAR","SEARCH_LIBRARY"},
        "mode": {"MILL","LOSE_LIFE"},
    }[role]
    if any(op in NATIVE_EXTENSION_OPS and op not in allowed_native for op in op_names):
        fail(where,"operation is not supported in this program role")
    if any(getattr(c,"delay",None) for c in commands) and (role!="trigger" or target is not None):
        fail(where,"delayed token batch requires an untargeted trigger")
    if "COUNTER_OR_TOKEN" in op_names and (role!="trigger" or target is not None or op_names[-1]!="COUNTER_OR_TOKEN"
            or any(op not in ("DRAW","GAIN_LIFE","LOSE_LIFE","MILL") for op in op_names[:-1])):
        fail(where,"counter-or-token requires a terminal untargeted trigger with synchronous player operations")
    if "SEARCH_LIBRARY" in op_names and (role=="mode" or target is not None or op_names!=("SEARCH_LIBRARY",)):
        fail(where,"search must be a standalone untargeted fixed program")
    if role!="trigger" and target!="PLAYER" and any(getattr(getattr(c, "group", None), "bound_player", False) for c in commands):
        fail(where,"bound group requires a selected player")
    if any(c.op.name=="APPLY_LAYERS" for c in commands) and role not in ("spell","mode"):
        fail(where,"layer command currently requires a spell")
    if "FORCE_DISCARD" in op_names and len(op_names)<2:
        fail(where,"FORCE_DISCARD currently requires a spell continuation")
    if "RETURN_DEAD_SOURCE" in op_names or "RETURN_LANDS" in op_names:
        if trigger_event!="SELF_DIES":fail(where,"return operation requires SELF_DIES")
    if role in ("trigger","activation") and version>=9:
        choices={"SCRY","SURVEIL","DISCARD"}
        if any(c.op.name in choices for c in commands):
            if target is not None or any(c.op.name in choices for c in commands[:-1]):
                fail(where,"ability choices must be untargeted and terminal")
    if role == "trigger":
        if "FORCE_SACRIFICE" in op_names and len(commands)!=1:
            fail(where,"sacrifice decision requires a standalone instruction")
        if "CREATE_ATTACKING_TOKENS" in op_names and trigger_event not in ("ATTACKS","OWN_CREATURE_ATTACKS"):
            fail(where,"attacking tokens require an attack event")
        permitted = ("DRAW", "GAIN_LIFE")
        if version>=9 and target is None:permitted+=("SCRY","SURVEIL","DISCARD","RETURN_BATTLEFIELD_SOURCE","SACRIFICE_SOURCE","STORE_SCALAR","SEARCH_LIBRARY","COUNTER_OR_TOKEN")
        if version>=9 and all(c.op.name!="DAMAGE" or getattr(c,"player",None) is not None for c in commands):
            permitted+=("DAMAGE",)
        if version>=9:permitted+=("MILL","LOSE_LIFE","COUNTER_GROUP","MODIFY_SELF_BY_LAND_COUNT","CREATE_ATTACKING_TOKENS","DAMAGE_EVENT_SUBJECT","MODIFY_EVENT_CREATURE","DAMAGE_GROUP","FORCE_SACRIFICE","TAP_ATTACHED","DESTROY_GROUP","TAP","UNTAP","TAP_GROUP","UNTAP_GROUP","SHUFFLE_LIBRARY")
        if version>=9 and trigger_event=="SELF_DIES":permitted+=("RETURN_DEAD_SOURCE","RETURN_LANDS")
        if version >= 4 and trigger_event not in (None, "SELF_DIES"):
            permitted += ("ADJUST_STATS", "PLUS_COUNTER")
            if version >= 8:
                permitted += ("MODIFY_GROUP",)
        if trigger_event in ("LIFE_GAINED","LIFE_CHANGED"):
            # A direct unbounded self-loop is not an authored program.
            permitted = tuple(op for op in permitted if op != "GAIN_LIFE")
        if version >= 5 and (version>=9 or trigger_event != "OTHER_CREATURE_ENTERS"):
            permitted += ("CREATE_TOKENS",)
        if target is not None:
            if version < 5 or (version < 9 and (trigger_event != "SELF_ENTERS" or len(commands)!=1)):
                fail(where, "targeted trigger requires synchronous instructions")
            if len(commands)>1:
                bound=[c for c in commands if consumes_binding(c)]
                if len(bound)!=1 or any(c.op.name not in ("DRAW","GAIN_LIFE","MILL","LOSE_LIFE","DAMAGE","CREATE_TOKENS","STORE_SCALAR") for c in commands if not consumes_binding(c)) or any(c.op.name in ("FIGHT_TARGET","DAMAGE_BY_LAND_COUNT") for c in commands):
                    fail(where,"targeted sequence requires exactly one ordinary target operation and independent synchronous commands")
            permitted = ("DAMAGE", "ADJUST_STATS", "DESTROY", "EXILE")
            if version >= 9:
                permitted += ("PLUS_COUNTER", "RETURN_TO_HAND","RETURN_CREATURE_TO_BATTLEFIELD","TAP","UNTAP","STORE_SCALAR")
                if trigger_event=="SELF_ENTERS": permitted+=("DAMAGE_BY_LAND_COUNT","FIGHT_TARGET")
                if target=="PLAYER" or len(commands)>1: permitted += ("DRAW","GAIN_LIFE","MILL","LOSE_LIFE")
                if len(commands)>1 and (trigger_event!="OTHER_CREATURE_ENTERS" or version>=9): permitted+=("CREATE_TOKENS",)
                if trigger_event in ("LIFE_GAINED","LIFE_CHANGED"):permitted=tuple(op for op in permitted if op!="GAIN_LIFE")
        if any(op not in permitted for op in op_names):
            fail(where, "unsupported trigger operation for this event/schema")
    if role == "activation":
        # Multi-step activations use the ordinary synchronous dispatcher.
        # Restrict steps that require choices or may invalidate a later target.
        safe={"DRAW","GAIN_LIFE","MILL","LOSE_LIFE","DAMAGE","PLUS_COUNTER","TAP","UNTAP","ADJUST_STATS","CREATE_TOKENS","COUNTER_GROUP","TAP_GROUP","UNTAP_GROUP","DRAIN_LIFE","MODIFY_GROUP"}
        if version>=9:safe|={"SCRY","SURVEIL","DISCARD","RETURN_BATTLEFIELD_SOURCE","SACRIFICE_SOURCE","STORE_SCALAR"}
        if (version<9 and "SCRY" in op_names) or (len(commands)!=1 and (version<9 or any(op not in safe for op in op_names))):
            fail(where, "activation requires synchronous instructions")
        if target is not None and len(commands)>1:
            bound=[c for c in commands if consumes_binding(c)]
            if any(c.op.name not in ("TAP","UNTAP","PLUS_COUNTER") for c in bound[:-1]):
                fail(where,"intermediate target mutation may invalidate subsequent binding")
    if target is None and any(op in ("TAP","UNTAP") for op in op_names) and role not in ("trigger","activation"):
        fail(where,"self tap/untap requires a permanent ability")
    if "PLUS_COUNTER" in op_names and target is None and role not in ("trigger", "activation"):
        fail(where, "PLUS_COUNTER requires a permanent activation or trigger")
    if target is None and "ADJUST_STATS" in op_names and role not in ("activation", "trigger"):
        fail(where, "self adjustment requires an activation or trigger")
    if "RETURN_CREATURE_TO_BATTLEFIELD" in op_names:
        if (role not in ("spell","trigger") or target!="GRAVEYARD_CARD" or relation!="OWN"
                or tuple(k.name for k in type_filters.get("target_kinds",()))!=("CREATURE",)
                or len(commands)!=1):
            fail(where,"creature return requires one creature card in your graveyard")
    options = {"slot": key + "_target"} if role == "mode" else {}
    options.update(type_filters)
    if "target_optional" in fields:
        optional=boolean(fields["target_optional"],where)
        if optional:
            if (role not in ("spell","trigger","activation") or target is None or
                "second_target" in fields or "target_range" in fields or any(c.condition or c.adds_x or c.source_amount for c in commands)):
                fail(where,"optional target requires a single synchronous binding without conditional or X operands")
            bound={ "DAMAGE","DESTROY","EXILE","RETURN_TO_HAND","RETURN_CREATURE_TO_BATTLEFIELD","PLUS_COUNTER","ADJUST_STATS","TAP","UNTAP","DRAW","GAIN_LIFE","MILL","LOSE_LIFE" }
            independent={"DRAW","GAIN_LIFE","MILL","LOSE_LIFE","DAMAGE","CREATE_TOKENS"}
            if any(c.op.name not in (bound if consumes_binding(c) else independent) for c in commands):
                fail(where,"optional target needs ordinary synchronous target/controller commands")
            options["target_optional"]=True
    if relation != "ANY":
        options["target_relation"] = enum_value(rules.RecipientController, relation, where + ".target_relation")
    if "second_target" in fields:
        second=obj(fields["second_target"],where,required=("target","target_relation"),optional=("optional",))
        if (role!="spell" or target!="CREATURE" or second["target"]!="CREATURE"
                or second["target_relation"] not in ("ANY","OWN","OPPOSING")
                or "target_range" in fields or fields.get("target_optional")):
            fail(where,"fixed pair requires two creature bindings on a spell")
        optional=boolean(second.get("optional",False),where)
        distinct=boolean(fields.get("distinct_targets",False),where)
        dual={"CREATURE_DEALS_DAMAGE","FIGHT_BETWEEN_TARGETS"}
        bound={"ADJUST_STATS","PLUS_COUNTER","TAP","UNTAP","DESTROY","EXILE"}
        if (not all(c.op.name in dual|bound and not (c.condition or c.adds_x or c.source_amount or c.result_slot!=-1 or c.player
                or (c.op.name in dual and c.use_second_target)
                or any(e.kind not in ("target_power","target_toughness","payment_x") for e in (c.amount_expr,c.toughness_expr) if e)) for c in commands)
                or not any(c.op.name in dual or not c.use_second_target for c in commands)
                or not any(c.op.name in dual or c.use_second_target for c in commands)):
            fail(where,"fixed pair requires synchronous operations with explicit binding usage")
        options.update(second_target=rules.Target.CREATURE,second_target_relation=enum_value(rules.RecipientController,second["target_relation"],where),
                       second_target_optional=optional,distinct_targets=distinct)
    elif any(op in ("CREATURE_DEALS_DAMAGE","FIGHT_BETWEEN_TARGETS") for op in op_names) or "distinct_targets" in fields:
        fail(where,"two creature operations require two targets")
    if "target_range" in fields:
        raw_range=sequence(fields["target_range"],where)
        if role!="spell" or target!="CREATURE" or len(raw_range)!=2 or op_names!=("ADJUST_STATS",):
            fail(where,"target range requires one creature adjustment spell")
        low,high=(int_range(n,where,0,256) for n in raw_range)
        if not 0<=low<=high or high==0:fail(where,"invalid target range")
        options["target_range"]=(low,high)
    if "target_maximum_is_x" in fields:
        if "target_range" not in fields:fail(where,"X maximum requires target range")
        options["target_maximum_is_x"]=boolean(fields["target_maximum_is_x"],where)
    if "blocking_or_blocked" in fields:
        if target!="CREATURE" or (role=="mode" and not modal_filters):fail(where,"combat filter requires a battlefield creature")
        options["blocking_or_blocked"]=boolean(fields["blocking_or_blocked"],where+".blocking_or_blocked")
    if "target_filter" in fields and (creature_filter or not type_filters):
        options["target_filter"] = decode_target_filter(creature_filter, where + ".target_filter", rules, enums)
    return rules.Program(
        key, commands, target=enum_value(rules.Target, target, where + ".target") if target else None,
        description=string(fields.get("description", ""), where + ".description", allow_empty=True),
        **options,
    )


def decode_entry_tapped(fields, where):
    if "entry_modifiers" in fields and "enters_tapped" in fields:
        fail(where, "choose entry_modifiers or enters_tapped, not both")
    if "entry_modifiers" in fields:
        rows = sequence(fields["entry_modifiers"], where + ".entry_modifiers")
        if len(rows) != 1:
            fail(where, "only one unconditional entry modifier is currently supported")
        row = obj(rows[0], where + ".entry_modifiers[0]", required=("enters_tapped",))
        if row["enters_tapped"] is not True:
            fail(where, "entry modifier must enter tapped")
        return True
    tapped = fields.get("enters_tapped", False)
    if type(tapped) is not bool:
        fail(where + ".enters_tapped", "expected boolean")
    return tapped


def decode_intrinsic_condition(raw, where, rules, enums):
    p=decode_predicate(raw,where,rules,enums=enums)
    def validate(node):
        if node.field.needs_target:fail(where,"intrinsic condition cannot require a bound target")
        for child in node.children:validate(child)
    validate(p)
    return p


def decode_entry_rules(fields, where, rules, enums):
    """Lower fixed entry replacements, not ETB triggers. Unknown operands are errors."""
    if not hasattr(rules,"EntryRule"):
        if "replacement_effects" in fields:fail(where,"requires native entry rules")
        return decode_entry_tapped(fields,where),()
    if "replacement_effects" in fields and ("entry_modifiers" in fields or "enters_tapped" in fields):
        fail(where,"choose one entry replacement spelling")
    if "entry_modifiers" in fields and "enters_tapped" in fields:
        fail(where,"choose one entry replacement spelling")
    if fields.get("entry_modifiers")==[{"enters_tapped":True}] or not ("entry_modifiers" in fields or "replacement_effects" in fields):
        return decode_entry_tapped(fields,where),()
    out=[]
    raw=sequence(fields.get("entry_modifiers",fields.get("replacement_effects")),where)
    if not 1<=len(raw)<=4:fail(where,"expected one to four entry rules")
    for row in raw:
        if "replacement_effects" in fields:
            f=obj(row,where,required=("event","commands"),optional=("condition",))
            if f["event"]!="SELF_ENTERS":fail(where,"unsupported replacement event")
            commands=sequence(f["commands"],where)
            if len(commands)!=1:fail(where,"entry replacement requires one fixed operation")
            cmd=commands[0]
            if cmd=={"op":"ENTER_TAPPED"}:m={"enters_tapped":True}
            else:
                cmd=obj(cmd,where,required=("op","counter","amount"))
                if cmd["op"]!="ENTER_WITH_COUNTERS" or cmd["counter"]!="+1/+1":fail(where,"unsupported entry operation")
                m={"counters":[{"type":"PLUS_ONE_PLUS_ONE","amount":cmd["amount"]}]}
            if "condition" in f:m["condition"]=f["condition"]
        else:m=obj(row,where,optional=("enters_tapped","counters","condition"))
        if ("enters_tapped" in m)==("counters" in m):fail(where,"choose tap or add counters entry operation")
        tapped=False;count=0
        if "enters_tapped" in m:
            if m["enters_tapped"] is not True:fail(where,"entry tap must be true")
            tapped=True
        else:
            counters=sequence(m["counters"],where)
            if len(counters)!=1:fail(where,"only one entry counter kind supported")
            c=obj(counters[0],where,required=("type","amount"))
            if c["type"]!="PLUS_ONE_PLUS_ONE":fail(where,"unsupported entry counter type")
            count=int_range(c["amount"],where,1,255)
        cond=decode_intrinsic_condition(m["condition"],where,rules,enums) if "condition" in m else None
        out.append(rules.EntryRule(tapped,count,cond))
    return False,tuple(out)


def decode_cast_discounts(fields, where, rules, enums):
    if not hasattr(rules,"CastDiscount"):fail(where,"requires native cast discounts")
    if "cost_reductions" in fields and "cost_modifiers" in fields:fail(where,"choose one cost reduction spelling")
    raw=sequence(fields.get("cost_reductions",fields.get("cost_modifiers")),where)
    if not 1<=len(raw)<=4:fail(where,"expected one to four cast discounts")
    out=[]
    def select(query, *, draft=False):
        if draft:
            if isinstance(query,dict) and set(query)=={"count"}:query=query["count"]
            f=obj(query,where,optional=("zone","controller","kind","kinds","subtype"))
            zones=[f.get("zone","BATTLEFIELD")];relation=f.get("controller","OWN")
            filt={k:v for k,v in f.items() if k not in ("zone","controller")}
        else:
            f=obj(query,where,required=("op",),optional=("zone","zones","relation","owner","filter"))
            if f["op"]!="COUNT":fail(where,"expected count query")
            if ("zone" in f)==("zones" in f):fail(where,"choose one zone or zones")
            if "owner" in f:
                if f["owner"]!="CONTROLLER" or "relation" in f:fail(where,"unsupported owner relation")
                relation="OWN"
            else:relation=f.get("relation","ANY")
            zones=[f["zone"]] if "zone" in f else unique_strings(f["zones"],where,normalize=str.upper)
            if "owner" in f and "BATTLEFIELD" in zones:fail(where,"owner query cannot read battlefield control")
            filt=dict(obj(f.get("filter",{}),where,optional=("kind","kinds","subtype","subtypes","min_power","minimum_power")))
            if "subtypes" in filt:
                vals=unique_strings(filt.pop("subtypes"),where,normalize=str.upper)
                if len(vals)!=1 or "subtype" in filt:fail(where,"one count subtype supported")
                filt["subtype"]=vals[0]
            if "min_power" in filt:
                if "minimum_power" in filt:fail(where,"choose one power spelling")
                filt["minimum_power"]=filt.pop("min_power")
        if not 1<=len(zones)<=3:fail(where,"expected one to three distinct count zones")
        return tuple(decode_predicate({"op":"COUNT","zone":z,"relation":relation,"filter":filt,"comparison":"AT_LEAST","value":1},where,rules,enums=enums).count for z in zones)
    for row in raw:
        selectors=();sum_power=False
        if "cost_reductions" in fields:
            f=obj(row,where,required=("generic_discount",),optional=("per","condition"))
            amount=f["generic_discount"]
            if isinstance(amount,dict):
                a=obj(amount,where,required=("sum",))
                a=obj(a["sum"],where,required=("property","filter"))
                if a["property"]!="POWER" or "per" in f:fail(where,"unsupported discount aggregate")
                selectors=select(a["filter"],draft=True);amount=1;sum_power=True
                if any(q.zone.name!="BATTLEFIELD" or tuple(k.name for k in q.kinds)!=("CREATURE",) for q in selectors):fail(where,"power sum requires battlefield creatures")
            elif "per" in f:selectors=select(f["per"],draft=True)
        else:
            f=obj(row,where,required=("generic",),optional=("stat","condition"))
            if f.get("stat","MANA_COST")!="MANA_COST":fail(where,"not a spell mana modifier")
            g=f["generic"]
            if isinstance(g,dict):
                g=obj(g,where,required=("op","value"))
                if g["op"]!="NEGATE":fail(where,"expected generic reduction")
                selectors=select(g["value"]);amount=1
            else:amount=-int_range(g,where,-255,-1)
        cond=decode_intrinsic_condition(f["condition"],where,rules,enums) if "condition" in f else None
        out.append(rules.CastDiscount(int_range(amount,where,1,255),cond,selectors,sum_power))
    return tuple(out)


def decode_token_reference(raw, where, rules, version):
    token = string(raw, where)
    if token.upper() in TOKEN_KINDS:
        return enum_value(rules.TokenKind,token.upper(),where)
    # The legacy gameplay compiler retains its original three-token contract.
    # Native schema 9 links additional IDs against a declared token definition.
    if version >= 9 and hasattr(rules,"TokenReference") and CARD_ID.fullmatch(token.lower()) and token.lower()!="count":
        return rules.TokenReference(token.lower())
    fail(where,"unsupported fixed token kind")


def _tap_mana_alternatives(activations, *, token=False):
    """Recognize unconditional tap, optional self-sacrifice, and one color per use."""
    if not isinstance(activations,list) or not activations:
        return None
    outputs=[]
    for ability in activations:
        if not isinstance(ability,dict):return None
        keys=set(ability)
        if not (keys=={"cost","mana_ability","program"} and ability["mana_ability"] is True
                or token and keys=={"cost","program"}):
            return None
        cost=ability["cost"]
        if not isinstance(cost,dict) or cost.get("tap") is not True:
            return None
        sacrifice=(set(cost)=={"tap","sacrifice_self"} and cost["sacrifice_self"] is True
                   or set(cost)=={"tap","sacrifice"} and (cost["sacrifice"] is True or cost["sacrifice"]=="SELF"))
        if set(cost)!={"tap"} and not sacrifice:return None
        program=ability["program"]
        if not isinstance(program,dict) or set(program)!={"commands"} or not isinstance(program["commands"],list) or len(program["commands"])!=1:
            return None
        c=program["commands"][0]
        if not isinstance(c,dict) or c.get("op")!="ADD_MANA" or type(c.get("amount")) is not int or not 1<=c["amount"]<=8:
            return None
        if set(c)=={"op","amount","color"} and isinstance(c["color"],str):
            # ANY is one of the five colors, never colorless.
            colors=list(COLOR_NAMES.values()) if c["color"]=="ANY" else [COLOR_NAMES.get(c["color"],c["color"])]
        elif (set(c)=={"op","amount","colors","choose_color"} and c["choose_color"] is True
              and isinstance(c["colors"],list) and all(isinstance(v,str) for v in c["colors"])):
            colors=[COLOR_NAMES.get(v,v) for v in c["colors"]]
        elif set(c)=={"op","amount","colors"} and isinstance(c["colors"],list) and len(c["colors"])==1 and isinstance(c["colors"][0],str):
            colors=[COLOR_NAMES.get(c["colors"][0],c["colors"][0])]
        else:
            return None
        if not colors or any(c not in COLOR_NAMES.values() or any(o["color"]==c for o in outputs) for c in colors) or len(set(colors))!=len(colors):
            return None
        outputs.extend({"color":color,"amount":c["amount"],**({"sacrifice_self":True} if sacrifice else {})} for color in colors)
    return outputs


def normalize_trigger_syntax(row):
    if not isinstance(row,dict) or not isinstance(row.get("event"),str):
        return row
    result=dict(row)
    event=row["event"].upper()
    filter=row.get("filter")
    if event=="CONTROLLER_ATTACKS" and "filter" not in row:
        result["event"]="OWN_ATTACK_GROUP"
    if event=="CONTROLLER_LAND_ENTERS" and "filter" not in row:
        result["event"]="LAND_ENTERS"
    if event=="CONTROLLER_OTHER_CREATURE_DIES":
        result["event"]="OTHER_OWN_CREATURE_DIES"
    if event=="CONTROLLER_OTHER_NONTOKEN_CREATURE_DIES" and "filter" not in row:
        result.update(event="OTHER_OWN_CREATURE_DIES",filter={"token":False})
    if event=="CREATURE_DIES" and filter=={"damaged_by_source_this_turn":True}:
        result["event"]="DAMAGED_CREATURE_DIES"
        result.pop("filter")
    if event=="CONTROLLER_OTHER_BIRD_ENTERS" and "filter" not in row:
        result.update(event="OTHER_CREATURE_ENTERS",filter={"controller":"OWN","subtype":"BIRD"})
    if event=="SELF_BECOMES_TAPPED" and "filter" not in row:
        result["event"]="SELF_TAPPED"
    # Controller-scoped subscriptions are equivalent to fixed own scopes.
    if event=="CONTROLLER_CREATURE_ATTACKS" and (filter is None or
            isinstance(filter,dict) and filter.get("controller","OWN")=="OWN"):
        result["event"]="OWN_CREATURE_ATTACKS"
    if event=="CONTROLLER_ATTACKS" and isinstance(filter,dict) and set(filter)=={"minimum_count"}:
        result["event"]="OWN_ATTACK_GROUP"
    # An event-bound receiver can be reduced to the fixed player when the
    # event itself guarantees that player in the two-player engine.
    receiver=None
    if event=="CARD_DRAWN" and isinstance(filter,dict) and filter.get("controller") in ("OWN","OPPOSING"):
        receiver=("EVENT_PLAYER","CONTROLLER" if filter["controller"]=="OWN" else "OPPONENT")
    elif event=="OPPOSING_CREATURE_DIES" and "filter" not in row:
        receiver=("EVENT_PREVIOUS_CONTROLLER","OPPONENT")
    if receiver and isinstance(row.get("program"),dict) and isinstance(row["program"].get("commands"),list):
        result["program"]={**row["program"],"commands":[
            {**c,"recipient":receiver[1]} if isinstance(c,dict) and c.get("op") in ("DRAW","GAIN_LIFE","LOSE_LIFE","MILL") and c.get("recipient")==receiver[0] else c
            for c in row["program"]["commands"]]}

    if event=="SPELL_CAST" and filter=={"controller":"OWN","excluded_kinds":["CREATURE"]}:
        result["event"]="NONCREATURE_CAST"
        result.pop("filter")
    elif event=="CONTROLLER_CASTS_NONCREATURE_SPELL" and "filter" not in row:
        result["event"]="NONCREATURE_CAST"
    elif event=="COMBAT_DAMAGE_DEALT" and filter=={"source":"SELF","recipient":"PLAYER"}:
        result["event"]="COMBAT_DAMAGE_PLAYER"
        result.pop("filter")
    elif event=="SELF_DEALS_COMBAT_DAMAGE_TO_PLAYER" and "filter" not in row:
        result["event"]="COMBAT_DAMAGE_PLAYER"
    elif event in ("UPKEEP","END_STEP","CONTROLLER_UPKEEP","CONTROLLER_END_STEP") and filter=={"active_player":"OWN"}:
        result.pop("filter")
    elif event in ("LIFE_GAINED","CONTROLLER_GAINS_LIFE") and filter=={"recipient":"CONTROLLER"}:
        result.pop("filter")
    elif event in ("CONTROLLER_CREATURE_ENTERS","OTHER_CREATURE_ENTERS","CONTROLLER_OTHER_CREATURE_ENTERS"):
        if event!="OTHER_CREATURE_ENTERS" or "filter" in row:
            f={} if "filter" not in row else filter
            if not isinstance(f,dict):
                return row
            f=dict(f)
            if event.startswith("CONTROLLER_") and f.get("controller","OWN")!="OWN":
                return row
            if "exclude_self" in f and type(f["exclude_self"]) is not bool:
                return row
            if event!="CONTROLLER_CREATURE_ENTERS" and f.get("exclude_self") is False:
                return row
            options={"allow_own_entry":True} if event=="CONTROLLER_CREATURE_ENTERS" and not f.get("exclude_self",False) else {}
            f.pop("exclude_self",None)
            for original,canonical in (("maximum_power","maximum_event_power"),("keywords","required_event_keywords")):
                if original in f:
                    options[canonical]=f.pop(original)
            if set(options)&row.keys() or "allow_own_entry" in row:
                return row
            if f.get("controller")=="OWN":
                f.pop("controller")
            result["event"]="OTHER_CREATURE_ENTERS"
            result.pop("filter",None)
            if f: result["filter"]=f
            result.update(options)
    elif event=="CONTROLLER_CASTS_SECOND_SPELL_THIS_TURN" and "filter" not in row:
        result["event"]="SPELL_CAST"
        result["filter"]={"controller":"OWN","occurrence_this_turn":2}
    elif event=="CONTROLLER_CASTS_SPELL":
        if "filter" not in row or isinstance(filter,dict) and filter.get("controller","OWN")=="OWN":
            result["event"]="SPELL_CAST"
    elif event in ("CONTROLLER_BEGIN_COMBAT","CONTROLLER_COMBAT_BEGIN") and "filter" not in row:
        result["event"]="BEGIN_COMBAT"
    elif event=="BEGIN_COMBAT" and filter=={"active_player":"OWN"}:
        result.pop("filter")
    # "First time" here means this printed ability may trigger once, not
    # the first global event of the turn (occurrence_this_turn).
    f=result.get("filter")
    if isinstance(f,dict) and f.get("first_time_each_turn") is True and "frequency" not in result:
        result["frequency"]="ONCE_PER_TURN"
        rest={k:v for k,v in f.items() if k!="first_time_each_turn"}
        if rest:result["filter"]=rest
        else:result.pop("filter")
    aliases={"CONTROLLER_GAINED_OR_LOST_LIFE":"LIFE_CHANGED",
             "SELF_BECOMES_TARGET_OF_FRIENDLY_SPELL_OR_ABILITY":"SELF_TARGETED",
             "CARD_LEAVES_CONTROLLER_GRAVEYARD":"GRAVEYARD_LEAVES"}
    if result.get("event") in aliases and "filter" not in result:
        result["event"]=aliases[result["event"]]
    if result.get("event")=="COUNTERS_ADDED" and result.get("filter")=={"recipient":"SELF","counter_type":"PLUS_ONE_PLUS_ONE"}:
        result["event"]="SELF_COUNTERS_ADDED";result.pop("filter")
    # A sole optional instruction is an optional trigger, not a new
    # operation. Multi-command partial optionality must remain explicit.
    program=result.get("program")
    if isinstance(program,dict) and isinstance(program.get("commands"),list) and len(program["commands"])==1:
        command=program["commands"][0]
        if isinstance(command,dict) and type(command.get("optional")) is bool and "optional" not in row:
            result["optional"]=command["optional"]
            result["program"]={**program,"commands":[{k:v for k,v in command.items() if k!="optional"}]}
    return result


def normalize_creature_aura(raw):
    """Reuse the existing attachment rule only when the entire dialect matches."""
    if raw.get("kind")!="ENCHANTMENT" or raw.get("subtypes")!=["AURA"] or raw.get("enchant")!={"target":"CREATURE"} or "aura" in raw:
        return None
    modifiers=raw.get("continuous")
    if not isinstance(modifiers,list) or len(modifiers)!=1 or not isinstance(modifiers[0],dict):
        return None
    row=dict(modifiers[0])
    if row.pop("recipient",None)!="ENCHANTED_CREATURE":
        return None
    if "modifiers" in row:
        mods=row.pop("modifiers")
        if not isinstance(mods,list) or not mods:return None
        for mod in mods:
            if not isinstance(mod,dict):return None
            if mod.get("stat") in ("POWER","TOUGHNESS") and set(mod)=={"stat","amount"}:
                key=mod["stat"].lower();value=mod["amount"]
            elif mod.get("stat")=="KEYWORDS" and set(mod)=={"stat","add"}:
                key="grant_keywords";value=mod["add"]
            else:return None
            if key in row:return None
            row[key]=value
    if "prohibit" in row:
        prohibit=row.pop("prohibit")
        if prohibit in (["ATTACK","BLOCK"],["BLOCK","ATTACK"]) and "restrict_combat" not in row:row["restrict_combat"]=True
        elif prohibit==["UNTAP_DURING_OWN_UNTAP_STEP"] and "skip_untap" not in row:row["skip_untap"]=True
        else:return None
    if not row or set(row)-{"power","toughness","grant_keywords","restrict_combat","skip_untap"}:
        return None
    if any(type(row[k]) is not int for k in ("power","toughness") if k in row):return None
    result={k:v for k,v in raw.items() if k not in ("enchant","continuous")}
    result["aura"]={"target":"CREATURE",**row}
    if isinstance(result.get("triggers"),list):
        result["triggers"]=[
            {**t,"program":{"commands":[{"op":"TAP_ATTACHED"}]}}
            if isinstance(t,dict) and t.get("event")=="SELF_ENTERS" and t.get("program")=={"commands":[{"op":"TAP","recipient":"ENCHANTED_CREATURE"}]}
            else t for t in result["triggers"]]
    return result


def normalize_card_syntax(raw, version=9):
    """Canonical schema-9 spellings; never strip unrelated mechanics."""
    if version<9 or not isinstance(raw,dict):
        return raw,[]
    result=dict(raw)
    changes=[]
    if (result.get("kind") in ("INSTANT","SORCERY","CREATURE","ARTIFACT","ENCHANTMENT")
            and result.get("additional_costs")==[{"op":"DISCARD","amount":1}]
            and type(result["additional_costs"][0]["amount"]) is int and "discard_cost" not in result):
        result.pop("additional_costs")
        result["discard_cost"]=True
        changes.append("discard one card additional cast cost")
    if result.get("kind")=="ARTIFACT_CREATURE" and ("artifact" not in result or result["artifact"] is True):
        result.update(kind="CREATURE",artifact=True)
        changes.append("artifact creature kind")
    if result.get("kind") in ("LAND","CREATURE","ARTIFACT","ENCHANTMENT") and "mana_abilities" not in result:
        outputs=_tap_mana_alternatives(result.get("activations"),token=result.get("token") is True)
        if outputs is not None:
            result.pop("activations")
            result["mana_abilities"]=outputs
            changes.append("unconditional tap-mana alternatives")
    if result.get("kind") in ("LAND","CREATURE","ARTIFACT","ENCHANTMENT") and "mana_abilities" not in result and isinstance(result.get("activations"),list):
        marked=[a for a in result["activations"] if isinstance(a,dict) and a.get("mana_ability") is True]
        ordinary=[a for a in result["activations"] if not (isinstance(a,dict) and a.get("mana_ability") is True)]
        outputs=_tap_mana_alternatives(marked)
        if outputs and ordinary:
            result["mana_abilities"]=outputs
            result["activations"]=ordinary
            changes.append("split ordinary and unconditional tap-mana abilities")
    if result.get("kind")=="LAND" and result.get("supertypes")==["BASIC"] and set(result)<={"id","name","kind","mana","supertypes","subtypes","mana_abilities"} and result.get("mana","")=="":
        basic={"PLAINS":"WHITE","ISLAND":"BLUE","SWAMP":"BLACK","MOUNTAIN":"RED","FOREST":"GREEN"}
        subs=result.get("subtypes")
        if isinstance(subs,list) and len(subs)==1 and isinstance(subs[0],str) and subs[0] in basic:
            color=basic[subs[0]]
            outputs=result.get("mana_abilities")
            if "mana_abilities" not in result or (isinstance(outputs,list) and len(outputs)==1 and isinstance(outputs[0],dict) and set(outputs[0])<={"color","amount"} and outputs[0].get("color")==color and type(outputs[0].get("amount",1)) is int and outputs[0].get("amount",1)==1):
                result={**{k:result[k] for k in ("id","name","kind") if k in result},"basic_land":color}
                changes.append("implicit basic land with matching mana output")
    if result.get("kind") in ("LAND","CREATURE","ARTIFACT","ENCHANTMENT") and result.get("replacement_effects")==[{"event":"SELF_ENTERS","commands":[{"op":"ENTER_TAPPED"}]}] and not ({"entry_modifiers","enters_tapped"} & result.keys()):
        result.pop("replacement_effects")
        result["enters_tapped"]=True
        changes.append("unconditional enter tapped replacement")
    if result.get("kind") in ("CREATURE","ARTIFACT","ENCHANTMENT","LAND") and result.get("supertypes")==["LEGENDARY"] and "legendary" not in result:
        result.pop("supertypes")
        result["legendary"]=True
        changes.append("legendary permanent supertype")
    # A fixed additive replacement is represented by the existing gain rule.
    replacements=result.get("replacement_effects")
    if (result.get("kind") in ("CREATURE","ARTIFACT","ENCHANTMENT")
            and isinstance(replacements,list) and len(replacements)==1
            and isinstance(replacements[0],dict) and set(replacements[0])=={"event","filter","modify"}
            and replacements[0]["event"]=="LIFE_GAIN"
            and replacements[0]["filter"]=={"recipient":"CONTROLLER"}
            and isinstance(replacements[0]["modify"],dict) and set(replacements[0]["modify"])=={"amount_add"}
            and type(replacements[0]["modify"]["amount_add"]) is int
            and 1<=replacements[0]["modify"]["amount_add"]<=255 and "gain_replacement_bonus" not in result):
        result["gain_replacement_bonus"]=result.pop("replacement_effects")[0]["modify"]["amount_add"]
        changes.append("fixed additive controller life gain replacement")
    # Optional extra payment changes a single scalar operand; do not lower
    # multi-operation/ETB/target-count kickers to a mere numeric bonus.
    kicker=result.get("kicker")
    program=result.get("program")
    if (result.get("kind") in ("INSTANT","SORCERY") and isinstance(kicker,dict)
            and set(kicker)=={"mana"} and isinstance(kicker["mana"],str)
            and isinstance(result.get("mana"),str) and isinstance(program,dict)
            and isinstance(program.get("commands"),list) and len(program["commands"])==1
            and isinstance(program["commands"][0],dict) and program["commands"][0].get("op")=="DAMAGE"
            and "payment_options" not in result and "kicked_program" not in result):
        command=program["commands"][0];amount=command.get("amount")
        if (isinstance(amount,dict) and set(amount)=={"if","then","else"} and amount["if"]=={"kicked":True}
                and type(amount["then"]) is int and type(amount["else"]) is int
                and 0<=amount["else"]<amount["then"]<=32767
                and "condition" not in command and "store_result" not in command):
            result.pop("kicker")
            result["program"]={**program,"commands":[{**command,"amount":amount["else"]}]}
            result["payment_options"]=[{"mana":result["mana"]},
                {"mana":result["mana"]+kicker["mana"],"effect_bonus":amount["then"]-amount["else"]}]
            changes.append("fixed kicker damage scalar")
    normalized_aura=normalize_creature_aura(result)
    if normalized_aura is not None:
        result=normalized_aura
        changes.append("fixed creature aura attachment and modifiers")
    if isinstance(result.get("modes"),list):
        modes=[]
        for i,row in enumerate(result["modes"]):
            if isinstance(row,dict) and "label" not in row:
                if isinstance(row.get("program"),dict):
                    row={"label":f"Mode {i+1}",**row}
                elif "commands" in row:
                    row={"label":f"Mode {i+1}","program":row}
            modes.append(row)
        if modes!=result["modes"]:
            result["modes"]=modes
            changes.append("unnamed mode program syntax")
    if (result.get("kind")=="CREATURE" and type(result.get("mobilize")) is int
            and 1<=result["mobilize"]<=8 and isinstance(result.get("triggers",[]),list)):
        count=result.pop("mobilize")
        result["triggers"]=[*result.get("triggers",[]),{"event":"ATTACKS","binding":"PLAYER",
            "program":{"commands":[{"op":"CREATE_ATTACKING_TOKENS","amount":count,
                "token":"token_red_warrior_1_1","delay":{"event":"NEXT_END_STEP","op":"SACRIFICE"}}]}}]
        changes.append("fixed mobilize as timed attacking token creation")
    if isinstance(result.get("triggers"),list):
        triggers=[]
        for r in result["triggers"]:
            if isinstance(r,dict) and r.get("event") in ("SELF_ENTERS_OR_DIES","SELF_ENTERS_OR_ATTACKS") and set(r)=={"event","program"}:
                other="SELF_DIES" if r["event"]=="SELF_ENTERS_OR_DIES" else "ATTACKS"
                triggers.extend(normalize_trigger_syntax({**r,"event":e}) for e in ("SELF_ENTERS",other))
            elif (isinstance(r,dict) and r.get("event") in ("CONTROLLER_CREATURE_DIES","OWN_CREATURE_DIES")
                  and result.get("kind")=="CREATURE" and set(r)<={"event","program","filter"}):
                # Partition friendly deaths, including the source. Never split
                # a shared once-per-turn limiter, or a separately bound event.
                triggers.extend(normalize_trigger_syntax({**r,"event":e}) for e in ("SELF_DIES","OTHER_OWN_CREATURE_DIES"))
            else:triggers.append(normalize_trigger_syntax(r))
        if triggers!=result["triggers"]:
            result["triggers"]=triggers
            changes.append("equivalent trigger event/filter syntax")
    return result,changes


def accepted_trigger_events(version):
    events = (DEATH_TRIGGER_EVENTS if version >= 6 else TOKEN_TRIGGER_EVENTS if version >= 5 else
              EXTENDED_TRIGGER_EVENTS if version >= 4 else BASE_TRIGGER_EVENTS)
    return (*events, "NONCREATURE_CAST", "DAMAGED_CREATURE_DIES", "COMBAT_DAMAGE_PLAYER", "SPELL_CAST", "LAND_ENTERS", "BEGIN_COMBAT", "CARD_DRAWN", "LIFE_CHANGED", "SELF_TARGETED", "GRAVEYARD_LEAVES", "SELF_COUNTERS_ADDED", "SELF_TAPPED") if version >= 9 else events


def trigger_fields(raw, where, version, *, land=False):
    return obj(raw, where, required=("event", "program"),
               optional=("maximum_event_power","required_event_keywords","allow_own_entry",
                         "own_creature_minimum_power","requires_opponent_life_loss","optional","binding","filter","condition","frequency")
                        if version >= 9 and not land else ())


def decode_trigger_filter(raw, where, event, rules, enums):
    if event in ("UPKEEP","END_STEP","BEGIN_COMBAT"):
        f=obj(raw,where,required=("active_player",))
        value=string(f["active_player"],where+".active_player").upper()
        value={"FRIENDLY":"OWN","OPPONENT":"OPPOSING"}.get(value,value)
        return rules.TriggerFilter(controller=enum_value(rules.RecipientController,value,where))
    if event in ("CARD_DRAWN","SELF_TARGETED"):
        f=obj(raw,where,optional=("controller","active_player","occurrence_this_turn") if event=="CARD_DRAWN" else ("controller","active_player"))
        out={}
        for key in ("controller","active_player"):
            if key in f:
                out[key]=enum_value(rules.RecipientController,{"FRIENDLY":"OWN","OPPONENT":"OPPOSING"}.get(f[key],f[key]),where)
        if "occurrence_this_turn" in f:out["occurrence"]=int_range(f["occurrence_this_turn"],where,1,1022)
        return rules.TriggerFilter(**out)
    if event=="OWN_ATTACK_GROUP":
        f=obj(raw,where,required=("minimum_count",))
        return rules.TriggerFilter(minimum_count=int_range(f["minimum_count"],where,1,65535))
    # Death/attack event scopes are fixed by the subscription. Its observed
    # permanent is distinct from a rule's resolution binding (e.g. defender).
    observed={"SELF_DIES","OTHER_OWN_CREATURE_DIES","OTHER_CREATURE_DIES","OPPOSING_CREATURE_DIES",
              "DAMAGED_CREATURE_DIES","ATTACKS","OWN_CREATURE_ATTACKS","ANY_CREATURE_ATTACKS"}
    if event not in ("SPELL_CAST","OTHER_CREATURE_ENTERS","LAND_ENTERS") and event not in observed:
        fail(where,"object filter requires a captured object event")
    f=obj(raw,where,optional=("controller","active_player","kind","kinds","excluded_kinds",
                              "subtype","subtypes","excluded_subtype","excluded_subtypes","minimum_power","token","occurrence_this_turn",
                              "colors","nontoken"))
    if event in observed and ("active_player" in f or "controller" in f and
            not (event in ("SELF_DIES","OTHER_OWN_CREATURE_DIES","ATTACKS","OWN_CREATURE_ATTACKS") and f["controller"] in ("OWN","FRIENDLY"))):
        fail(where,"death/attack subscription has fixed actor scope")
    out={}
    if "colors" in f:
        names=unique_strings(f["colors"],where+".colors",normalize=lambda c:COLOR_NAMES.get(c.upper(),c.upper()))
        if not names or not set(names)<=set(COLOR_NAMES.values()):fail(where,"requires nonempty printed color filter")
        out["any_colors"]=tuple(enum_value(enums.ManaType,n,where) for n in names)
    if "nontoken" in f:
        if "token" in f or not boolean(f["nontoken"],where):fail(where,"choose explicit nontoken filter")
        f={**f,"token":False}
    for key in ("controller","active_player"):
        if key in f:
            value=string(f[key],where+"."+key).upper()
            value={"FRIENDLY":"OWN","OPPONENT":"OPPOSING"}.get(value,value)
            out[key]=enum_value(rules.RecipientController,value,where+"."+key)
    if "occurrence_this_turn" in f:
        if event!="SPELL_CAST":fail(where,"occurrence requires draw or spell cast")
        out["occurrence"]=int_range(f["occurrence_this_turn"],where,1,2)
    if "kind" in f and "kinds" in f:fail(where,"choose one kind spelling")
    for key in ("kinds","excluded_kinds"):
        seq=[f["kind"]] if key=="kinds" and "kind" in f else f.get(key)
        if seq is None:continue
        names=unique_strings(seq,where+"."+key,normalize=str.upper)
        if not names or not set(names)<={"CREATURE","ARTIFACT","ENCHANTMENT","LAND","INSTANT","SORCERY"}:
            fail(where,"unsupported event object kinds")
        if event!="SPELL_CAST" and not set(names)<={"CREATURE","ARTIFACT","ENCHANTMENT","LAND"}:
            fail(where,"entry filter requires permanent kinds")
        out[key]=tuple(enum_value(enums.CardType,name,where) for name in names)
    if "subtype" in f and "subtypes" in f or "excluded_subtype" in f and "excluded_subtypes" in f:fail(where,"choose one subtype spelling")
    for key,alias in (("subtype","subtypes"),("excluded_subtype","excluded_subtypes")):
        seq=[f[key]] if key in f else f.get(alias)
        if seq is not None:
            names=unique_strings(seq,where+"."+alias,normalize=str.upper)
            if len(names)!=1:fail(where,"currently one event subtype per inclusion/exclusion")
            out[key]=enum_value(enums.CardSubtype,names[0],where)
    if "minimum_power" in f:
        if event!="OTHER_CREATURE_ENTERS" and event not in observed:fail(where,"power requires a creature object event")
        out["minimum_power"]=int_range(f["minimum_power"],where,0,32767)
    if "token" in f:
        if boolean(f["token"],where) or event=="SPELL_CAST":fail(where,"only nontoken permanent filter supported")
        out["nontoken"]=True
    return rules.TriggerFilter(**out)


def normalize_trigger_event(event, version):
    if version >= 9:
        return {"SELF_ATTACKS":"ATTACKS","CONTROLLER_GAINS_LIFE":"LIFE_GAINED",
                "CONTROLLER_OTHER_CREATURE_ENTERS":"OTHER_CREATURE_ENTERS",
                "CONTROLLER_UPKEEP":"UPKEEP","CONTROLLER_END_STEP":"END_STEP"}.get(event,event)
    return event


def decode_activations(activations, where, key, rules, enums, version):
    decoded_activations=[]
    for activation_index, authored_activation in enumerate(activations):
        location=f"{where}.activations[{activation_index}]"
        if version >= 9 and isinstance(authored_activation,dict):
            a=dict(authored_activation)
            if isinstance(a.get("cost"),dict) and set(a["cost"]) <= {"mana","tap","sacrifice","sacrifice_self","life","exile_self"} and not (set(a["cost"]) & set(a)):
                a.update(a.pop("cost"))
            if a.get("sacrifice") is True: a["sacrifice"]="SELF"
            if a.get("sacrifice_self") is True and "sacrifice" not in a:
                a.pop("sacrifice_self"); a["sacrifice"]="SELF"
            if "life" in a and "life_cost" not in a: a["life_cost"]=a.pop("life")
            if a.get("timing")=="SORCERY" and "sorcery" not in a: a.pop("timing");a["sorcery"]=True
            if a.get("active_zones") == ["BATTLEFIELD"]: a.pop("active_zones")
            if a.get("timing") in ("INSTANT","ANY_TIME"): a.pop("timing")
            authored_activation=a
        row = obj(authored_activation, location, required=("program",) if version >= 9 else ("mana", "program"),
                  optional=(("mana","active_zones","payment_options","sorcery","exile_self","life_cost") if version >= 9 else ()) + (("tap", "sacrifice_subtype", "sacrifice") if version >= 7 else
                            ("tap", "sacrifice_subtype") if version >= 6 else ("tap",) if version >= 5 else ()))
        tap = row.get("tap", False)
        if type(tap) is not bool:
            fail(location + ".tap", "expected boolean")
        sacrifice = None
        if "sacrifice_subtype" in row:
            if tap:
                fail(location, "combined tap and sacrifice costs are not supported")
            sacrifice = enum_value(enums.CardSubtype, string(row["sacrifice_subtype"], location + ".sacrifice_subtype").upper(),
                                   location + ".sacrifice_subtype")
        sacrifice_kind = None
        if "sacrifice" in row:
            if sacrifice is not None or (tap and (version < 9 or row["sacrifice"]!="SELF")):
                fail(location, "combined tap or subtype sacrifice costs are not supported")
            name = string(row["sacrifice"], location + ".sacrifice").upper()
            if name not in SACRIFICE_KINDS:
                fail(where, "unsupported sacrifice kind")
            sacrifice_kind = enum_value(rules.SacrificeKind, name, location + ".sacrifice")
        sorcery=boolean(row.get("sorcery",False),where+".sorcery")
        exile_self=boolean(row.get("exile_self",False),where+".exile_self")
        life_cost=int_range(row.get("life_cost",0),where+".life_cost",0,255)
        if life_cost and "payment_options" in row:fail(where,"choose explicit payment options or life cost")
        if "mana" not in row and not (tap or "sacrifice" in row or "sacrifice_subtype" in row or exile_self or life_cost):
            fail(location + ".mana", "missing mana cost; use {0} for a free activation")
        activation_cost, _ = mana("{0}" if version >= 9 and row.get("mana") == "" and (tap or sacrifice is not None or sacrifice_kind is not None) else row.get("mana", "{0}"), location + ".mana")
        program=decode_program(row["program"], location + ".program",
                           key + "_activation"+(f"_{activation_index}" if len(activations)>1 else ""), rules, role="activation", version=version, enums=enums)
        if (exile_self or sacrifice is not None or sacrifice_kind is not None or "active_zones" in row) and any(
            e and e.kind.startswith("source_") for c in program.commands
            for e in (getattr(c,"amount_expr",None),getattr(c,"toughness_expr",None))):
            fail(where,"source scalar with source-removal cost or nonbattlefield activation requires last-known information")
        zone_options={}
        if "active_zones" in row:
            zones=unique_strings(row["active_zones"],where+".active_zones",normalize=str.upper)
            if zones!=("GRAVEYARD",) or tap or sacrifice or sacrifice_kind or (tuple(c.op.name for c in program.commands)!=("RETURN_SELF",) and not exile_self) or (exile_self and any(c.op.name=="RETURN_SELF" for c in program.commands)):
                fail(where,"graveyard activation currently requires RETURN_SELF without tap/sacrifice")
            zone_options["active_zones"]=(enums.ZoneType.GRAVEYARD,)
        elif exile_self or any(c.op.name=="RETURN_SELF" for c in program.commands):
            fail(where,"RETURN_SELF requires active_zones GRAVEYARD")
        # Historical Python schemas allowed these programs. Native
        # lowering still requires LKI, irrespective of authored schema.
        if (version >= 9 or getattr(rules, "REQUIRE_DAMAGE_SOURCE_LKI", False)) and (
                sacrifice is not None or sacrifice_kind is not None or exile_self) and any(
                c.op.name == "DAMAGE" for c in program.commands):
            fail(where,"damage with a source-removal cost requires source last-known information")
        if (exile_self or getattr(sacrifice_kind,"name",None)=="SELF") and program.target is None and any(c.op.name in ("ADJUST_STATS","PLUS_COUNTER","TAP","UNTAP") for c in program.commands):
            fail(where,"self modification after source-removal cost requires a live source")
        if "payment_options" in row:
            zone_options["payment_options"]=decode_payment_options(row["payment_options"],where+".activation.payment_options",rules)
        decoded_activations.append(rules.Activation(
            activation_cost, program, **zone_options,
            **({"sorcery":True} if sorcery else {}),
            **({"exile_self":True} if exile_self else {}),
            **({"life_cost":life_cost} if life_cost else {}),
            **({"tap": tap} if tap else {}),
            **({"sacrifice_subtype": sacrifice} if sacrifice is not None else {}),
            **({"sacrifice_kind": sacrifice_kind} if sacrifice_kind is not None else {}),
        ))
    return tuple(decoded_activations)


def decode_card(raw: Any, where: str, rules, enums, *, version=1):
    raw,_ = normalize_card_syntax(raw,version)
    if version >= 9 and isinstance(raw,dict) and raw.get("kind")=="LAND" and "basic_land" in raw:
        fields=obj(raw,where,required=("id","name","kind","basic_land"))
        key=string(fields["id"],where+".id")
        name=string(fields["name"],where+".name")
        if not CARD_ID.fullmatch(key) or key=="count" or not name.isascii() or any(c in name for c in ('"','\\','//')) or name!=name.strip() or any(ord(c)<32 or ord(c)>126 for c in name):
            fail(where,"invalid basic land identity")
        color=enum_value(enums.ManaType,string(fields["basic_land"],where+".basic_land").upper(),where+".basic_land")
        basic={"WHITE":"PLAINS","BLUE":"ISLAND","BLACK":"SWAMP","RED":"MOUNTAIN","GREEN":"FOREST"}
        if color.name not in basic:fail(where,"basic land requires a colored mana type")
        return rules.RuleCard(id=key,name=name,kind=enums.CardType.LAND,mana=None,color=color,colors=(),
                              oracle="",subtypes=(enum_value(enums.CardSubtype,basic[color.name],where),),basic_land=True)
    if version >= 9 and isinstance(raw, dict) and raw.get("kind") == "LAND":
        fields = obj(raw, where, required=("id", "name", "kind"),
                     optional=("description", "enters_tapped", "entry_modifiers", "replacement_effects", "triggers", "subtypes", "legendary", "mana_abilities", "activations"))
        key = string(fields["id"], where + ".id")
        name = string(fields["name"], where + ".name")
        if not CARD_ID.fullmatch(key) or key == "count":
            fail(where, "invalid land ID")
        if name != name.strip() or not name.isascii() or any(not 32 <= ord(ch) < 127 for ch in name) or any(m in name for m in ('"', chr(92), "//")):
            fail(where, "invalid land name")
        if "legendary" in fields and not hasattr(rules.RuleCard,"legendary"):fail(where,"legendary requires native compiler")
        productions = decode_mana_abilities(fields["mana_abilities"], where + ".mana_abilities", rules, enums) if "mana_abilities" in fields else ()
        rows = sequence(fields.get("activations", []), where + ".activations")
        if len(rows)>8 or not (rows or productions):fail(where,"land requires mana or ordinary activations")
        activations = decode_activations(rows,where,key,rules,enums,version)
        if any(a.active_zones != (enums.ZoneType.BATTLEFIELD,) or (a.program.target is None and any(c.op.name in ("ADJUST_STATS","PLUS_COUNTER","MODIFY_SELF_BY_LAND_COUNT") for c in a.program.commands)) for a in activations):
            fail(where,"land activation requires battlefield and no creature-only source effects")
        if any(p.amount != 1 or p.power_threshold or p.enhanced_amount or getattr(p,"sacrifice_self",False) for p in productions):
            fail(where, "land requires unconditional single-mana alternatives")
        subtypes = sequence(fields.get("subtypes", []), where + ".subtypes")
        if subtypes not in ([], ["GATE"], (), ("GATE",)):
            fail(where, "only the literal GATE land subtype is supported")
        land_subtypes = tuple(enum_value(enums.CardSubtype, s, where + ".subtypes") for s in subtypes)
        tapped, entry_rules = decode_entry_rules(fields,where,rules,enums)
        triggers = []
        rows = sequence(fields.get("triggers", []), where + ".triggers")
        if len(rows) > 4:
            fail(where, "at most four land triggers")
        for index, raw_trigger in enumerate(rows):
            location = f"{where}.triggers[{index}]"
            row = trigger_fields(raw_trigger, location, version, land=True)
            if row["event"] != "SELF_ENTERS":
                fail(location, "only SELF_ENTERS land triggers supported")
            program = decode_program(row["program"], location + ".program", f"{key}_trigger_{index}", rules,
                                     role="trigger", version=version, trigger_event="SELF_ENTERS", enums=enums)
            if program.target is not None or any(c.op.name not in ("DRAW", "GAIN_LIFE", "SCRY") for c in program.commands):
                fail(location, "only untargeted draw, life gain and scry land triggers supported")
            triggers.append(rules.Trigger(rules.Event.SELF_ENTERS, program))
        return rules.RuleCard(id=key, name=name, kind=enums.CardType.LAND,
                              mana=None, color=enums.ManaType.COLORLESS, colors=(),
                              oracle=string(fields.get("description", ""), where + ".description", allow_empty=True),
                              mana_abilities=productions, enters_tapped=tapped, triggers=tuple(triggers), subtypes=land_subtypes, **({"activations":activations} if activations else {}), **({"entry_rules":entry_rules} if entry_rules else {}), **({"legendary":boolean(fields["legendary"],where+".legendary")} if "legendary" in fields and hasattr(rules.RuleCard,"legendary") else {}))
    fields = obj(raw, where, required=("id", "name", "kind", "mana"), optional=(
        "description", "primary_color", "power", "toughness", "subtypes",
        "keywords", "artifact", "program", "activations", "triggers",
    ) + (("modes",) if version >= 2 else ()) + (("continuous",) if version >= 8 else ()) + (("mana_abilities", "enters_tapped", "entry_modifiers","cast_zones","token","token_color","payment_options","aura","flash","gain_replacement_bonus","requires_attacker","own_flying_discount","discard_cost","mode_combinations","token_colors","replacement_effects","cost_reductions","cost_modifiers","legendary") if version >= 9 else ()))
    key = string(fields["id"], where + ".id")
    if not CARD_ID.fullmatch(key) or key == "count":
        fail(where + ".id", "expected a non-reserved lower-case C++ identifier")
    name = string(fields["name"], where + ".name")
    # The existing C++ text emitters interpolate names directly into quotes and
    # row comments. Refuse ambiguous literals until their escaping is unified.
    if name != name.strip() or not name.isascii() or any(not 32 <= ord(ch) < 127 for ch in name) or any(
        marker in name for marker in ('"', "\\", "//")
    ):
        fail(where + ".name", "name must be printable ASCII without quotes, backslashes or //")
    kind = string(fields["kind"], where + ".kind").upper()
    if kind not in (("CREATURE", "INSTANT", "SORCERY", "ARTIFACT", "ENCHANTMENT") if version >= 7 else
                    ("CREATURE", "INSTANT", "SORCERY")):
        fail(where + ".kind", f"unsupported card type {kind}")
    cost, colors = mana(fields["mana"], where + ".mana", allow_x=version >= 2 and kind in ("INSTANT", "SORCERY"))
    variable = "{X}" in cost
    primary = string(fields.get("primary_color", colors[0] if colors else "COLORLESS"),
                     where + ".primary_color").upper()
    if primary not in (colors or ("COLORLESS",)):
        fail(where + ".primary_color", "primary color must agree with the fixed mana cost")
    token=boolean(fields.get("token",False),where+".token")
    if token:
        if kind not in ("CREATURE","ARTIFACT") or cost!="{0}" or ("token_color" in fields)==("token_colors" in fields):
            fail(where,"token requires creature or artifact, {0} and an explicit color declaration")
        if "token_colors" in fields:
            if not hasattr(rules,"EntryRule"):fail(where,"multicolor token requires native compiler")
            colors=unique_strings(fields["token_colors"],where,normalize=str.upper)
            if not 2<=len(colors)<=5 or not set(colors)<=set(COLOR_NAMES.values()):fail(where,"expected two to five printed colors")
            colors=tuple(c for c in COLOR_NAMES.values() if c in colors)
            primary=colors[0]
        else:
            primary=string(fields["token_color"],where+".token_color").upper()
            if primary not in (*COLOR_NAMES.values(),"COLORLESS"):fail(where,"unsupported token color")
            colors=() if primary=="COLORLESS" else (primary,)
    elif "token_color" in fields or "token_colors" in fields:
        fail(where,"token_color requires token=true")
    keywords = unique_strings(fields.get("keywords", []), where + ".keywords", normalize=str.lower)
    keyword_flash = version >= 9 and "flash" in keywords
    if keyword_flash:
        if kind not in PERMANENT_KINDS or token:fail(where, "flash requires a nontoken permanent")
        if "flash" in fields and fields["flash"] is not True:fail(where,"inconsistent flash declaration")
        keywords = tuple(k for k in keywords if k != "flash")
    if "prowess" in keywords and (version < 9 or kind != "CREATURE"):
        fail(where, "prowess requires a schema-9 creature")
    description = string(fields.get("description", ""), where + ".description", allow_empty=True)
    artifact = fields.get("artifact", False)
    if type(artifact) is not bool:
        fail(where + ".artifact", "expected boolean")
    kwargs = {
        "id": key, "name": name, "kind": enums.CardType[kind], "mana": cost,
        "color": enums.ManaType[primary], "colors": tuple(enums.ManaType[c] for c in colors),
        "oracle": description, "keywords": keywords,
    }
    if "legendary" in fields:
        if kind not in PERMANENT_KINDS or token or not hasattr(rules.RuleCard,"legendary"):
            fail(where,"legendary requires a native nontoken permanent")
        kwargs["legendary"]=boolean(fields["legendary"],where+".legendary")
    if token:kwargs["token"]=True
    if "payment_options" in fields:
        if variable or token:fail(where,"explicit payment options require a fixed cast cost")
        kwargs["payment_options"]=decode_payment_options(fields["payment_options"],where+".payment_options",rules)
    if "gain_replacement_bonus" in fields:
        if kind not in PERMANENT_KINDS:fail(where,"life gain replacement requires a permanent")
        kwargs["gain_replacement_bonus"]=int_range(fields["gain_replacement_bonus"],where,1,255)
    if "requires_attacker" in fields:
        if kind!="INSTANT":fail(where,"attacker restriction requires instant")
        kwargs["requires_attacker"]=boolean(fields["requires_attacker"],where)
    if "own_flying_discount" in fields:
        if kind not in ("INSTANT","SORCERY"):fail(where,"flying discount requires spell")
        kwargs["own_flying_discount"]=int_range(fields["own_flying_discount"],where,1,8)
    if "discard_cost" in fields:
        if token:fail(where,"token cannot have cast discard cost")
        kwargs["discard_cost"]=boolean(fields["discard_cost"],where)
    if "aura" in fields:
        if kind!="ENCHANTMENT" or fields.get("subtypes")!=["AURA"]:fail(where,"aura requires enchantment with AURA subtype")
        row=obj(fields["aura"],where,required=("target",),optional=("power","toughness","grant_keywords","restrict_combat","skip_untap","granted_trigger"))
        if row["target"]!="CREATURE" or row.get("granted_trigger") not in (None,"OPPOSING_DEATH_COUNTER"):
            fail(where,"unsupported aura attachment or granted trigger")
        aura=rules.Aura(int_range(row.get("power",0),where,-127,127),int_range(row.get("toughness",0),where,-127,127),
                        grant_keywords(row["grant_keywords"],where) if "grant_keywords" in row else (),
                        boolean(row.get("restrict_combat",False),where),boolean(row.get("skip_untap",False),where),
                        row.get("granted_trigger"))
        kwargs.update(aura=aura,subtypes=(enum_value(enums.CardSubtype,"AURA",where),))
    if "flash" in fields or keyword_flash:
        if kind not in PERMANENT_KINDS or token:
            fail(where,"flash requires a nontoken permanent")
        kwargs["flash"]=boolean(fields.get("flash",True),where)
    if "cast_zones" in fields:
        zones=unique_strings(fields["cast_zones"],where+".cast_zones",normalize=str.upper)
        if not zones or "HAND" not in zones or not set(zones)<= {"HAND","EXILE","GRAVEYARD"} or token:
            fail(where,"cast_zones requires HAND and optional EXILE/GRAVEYARD on a nontoken")
        kwargs["cast_zones"]=tuple(enum_value(enums.ZoneType,z,where) for z in zones)
    if {"enters_tapped","entry_modifiers","replacement_effects"} & fields.keys():
        if kind not in PERMANENT_KINDS:
            fail(where, "entry modifiers require a permanent")
        kwargs["enters_tapped"], entries = decode_entry_rules(fields,where,rules,enums)
        if entries:kwargs["entry_rules"]=entries
    if {"cost_reductions","cost_modifiers"} & fields.keys():
        if token:fail(where,"token cannot have a cast discount")
        kwargs["cast_discounts"]=decode_cast_discounts(fields,where,rules,enums)
    if kind in PERMANENT_KINDS:
        if "program" in fields or "modes" in fields:
            fail(where, "permanent spell programs are not supported")
        if kind == "CREATURE":
            for stat in ("power", "toughness"):
                if stat not in fields:
                    fail(where, f"missing field: {stat}")
            kwargs.update(
                power=int_range(fields["power"], where + ".power", 0, 255),
                toughness=int_range(fields["toughness"], where + ".toughness", 0 if version>=9 else 1, 255),
                artifact=artifact,
                subtypes=tuple(enum_value(enums.CardSubtype, subtype, where + ".subtypes")
                               for subtype in unique_strings(fields.get("subtypes", []), where + ".subtypes",
                                                             normalize=str.upper)),
            )
        elif (set(fields) & ({"power", "toughness", "artifact"} if "aura" in fields or token and kind=="ARTIFACT" else {"power", "toughness", "artifact", "subtypes"})
              or any(keyword != "can't be countered" for keyword in keywords)):
            fail(where, "standalone artifacts/enchantments cannot have creature stats, subtypes or creature keywords")
        if token and kind=="ARTIFACT":
            kwargs["subtypes"]=tuple(enum_value(enums.CardSubtype,s,where+".subtypes") for s in unique_strings(fields.get("subtypes",[]),where+".subtypes",normalize=str.upper))
        continuous = sequence(fields.get("continuous", []), where + ".continuous")
        if "continuous" in fields:
            if not 1 <= len(continuous) <= 4:
                fail(where + ".continuous", "expected one to four static modifiers")
            kwargs["continuous"] = tuple(decode_static(row, f"{where}.continuous[{index}]", kind, rules, enums, version)
                                         for index, row in enumerate(continuous))
        if kind=="CREATURE" and kwargs["toughness"]==0 and not any(getattr(m,"characteristic_defining",False) for m in kwargs.get("continuous",())) and not any(e.plus_counters and e.condition is None for e in kwargs.get("entry_rules",())):
            fail(where,"zero printed toughness requires characteristic-defining static modifier")
        activations = sequence(fields.get("activations", []), where + ".activations")
        triggers = sequence(fields.get("triggers", []), where + ".triggers")
        if version < 9 and len(activations) > 1:
            fail(where, "at most one activation before schema 9")
        if len(activations) > (8 if version>=9 else 1) or len(triggers) > (4 if version >= 6 else 1):
            fail(where, "activation or trigger count exceeds schema capacity")
        if "mana_abilities" in fields:
            kwargs["mana_abilities"] = decode_mana_abilities(fields["mana_abilities"], where + ".mana_abilities", rules, enums)
        decoded_activations=decode_activations(activations,where,key,rules,enums,version)
        if decoded_activations:kwargs["activations"]=tuple(decoded_activations)
        if triggers:
            accepted = accepted_trigger_events(version)
            lowered = []
            for index, raw_trigger in enumerate(triggers):
                location = f"{where}.triggers[{index}]"
                row = trigger_fields(raw_trigger, location, version)
                event = string(row["event"], location + ".event").upper()
                if event in ("CONTROLLER_UPKEEP","CONTROLLER_END_STEP","CONTROLLER_BEGIN_COMBAT","CONTROLLER_COMBAT_BEGIN") and "filter" in row:
                    fail(location,"controller phase alias cannot override its active player")
                event = normalize_trigger_event(event, version)
                if event not in accepted:
                    fail(location + ".event", "unsupported trigger event")
                if kind != "CREATURE" and event in ("SELF_DIES", "ATTACKS", "BECOMES_BLOCKED"):
                    fail(location, "creature-only event on a noncreature permanent")
                trigger_key = key + "_trigger" + (f"_{index}" if len(triggers) > 1 else "")
                options={}
                if "frequency" in row:
                    if row["frequency"]!="ONCE_PER_TURN":
                        fail(location,"unsupported trigger frequency")
                    options["once_per_turn"]=True
                if "condition" in row:
                    options["condition"]=decode_predicate(row["condition"],location+".condition",rules,enums=enums,allow_source=True)
                if "filter" in row:
                    options["filter"]=decode_trigger_filter(row["filter"],location+".filter",event,rules,enums)
                if "maximum_event_power" in row:
                    if event not in ("OTHER_CREATURE_ENTERS","OWN_CREATURE_ATTACKS","ATTACKS","ANY_CREATURE_ATTACKS","SELF_DIES","OTHER_OWN_CREATURE_DIES","OTHER_CREATURE_DIES","OPPOSING_CREATURE_DIES","DAMAGED_CREATURE_DIES"):
                        fail(location,"event power filter requires a captured creature power")
                    options["maximum_event_power"]=int_range(row["maximum_event_power"],location,0,32767)
                if "required_event_keywords" in row:
                    if event not in ("OTHER_CREATURE_ENTERS","ANY_CREATURE_ATTACKS","ATTACKS","OWN_CREATURE_ATTACKS","SELF_DIES","OTHER_OWN_CREATURE_DIES","OTHER_CREATURE_DIES","OPPOSING_CREATURE_DIES","DAMAGED_CREATURE_DIES"):
                        fail(location,"event keyword filter requires captured creature keywords")
                    options["required_event_keywords"]=filter_keywords(row["required_event_keywords"],location)
                if "allow_own_entry" in row:
                    if event!="OTHER_CREATURE_ENTERS":fail(location,"allow_own_entry requires OTHER_CREATURE_ENTERS")
                    options["allow_own_entry"]=boolean(row["allow_own_entry"],location)
                if "own_creature_minimum_power" in row:
                    options["own_creature_minimum_power"]=int_range(row["own_creature_minimum_power"],location,1,255)
                for flag in ("requires_opponent_life_loss","optional"):
                    if flag in row:options[flag]=boolean(row[flag],location+"."+flag)
                program=decode_program(row["program"],location+".program",trigger_key,rules,role="trigger",
                    allow_source_amount=version>=3 and event=="SELF_DIES",version=version,trigger_event=event,enums=enums)
                if event=="LIFE_CHANGED" and not options.get("once_per_turn") and any(c.op.name in ("LOSE_LIFE","DAMAGE") for c in program.commands):
                    fail(location,"unlimited life-change feedback requires a finite limit")
                if event=="SELF_TARGETED" and program.target is not None and not options.get("once_per_turn"):
                    fail(location,"targeting feedback requires a finite ability limit")
                if event=="SELF_COUNTERS_ADDED" and not options.get("once_per_turn") and any(c.op.name in ("PLUS_COUNTER","COUNTER_GROUP","COUNTER_OR_TOKEN") for c in program.commands):
                    fail(location,"unlimited counter feedback requires a finite limit")
                if "binding" in row:
                    binding=enum_value(rules.EventBinding,row["binding"],location)
                    if binding.name=="PLAYER" and event not in ("ATTACKS","OWN_CREATURE_ATTACKS","COMBAT_DAMAGE_PLAYER"):
                        fail(location,"event does not capture player binding")
                    if binding.name=="CREATURE" and event!="OTHER_CREATURE_ENTERS":
                        fail(location,"event does not capture creature binding")
                    if binding.name!="NONE" and program.target is not None:fail(location,"event and selected target bindings are distinct")
                    options["binding"]=binding
                if any(c.op.name=="COUNTER_OR_TOKEN" for c in program.commands):
                    if kind!="CREATURE" or options.get("optional") or row.get("binding","NONE")!="NONE":
                        fail(location,"counter-or-token requires a mandatory unbound creature trigger")
                if event=="OTHER_CREATURE_ENTERS" and any(c.op.name in ("CREATE_TOKENS","COUNTER_OR_TOKEN") for c in program.commands):
                    if not (options.get("once_per_turn") or options.get("filter") and options["filter"].nontoken):
                        fail(location,"creature entry token production requires a nontoken filter")
                binding=row.get("binding","NONE")
                if options.get("optional") and binding!="NONE":
                    fail(location,"optional event-bound resolution is unsupported")
                for c in program.commands:
                    if (c.op.name in ("CREATE_ATTACKING_TOKENS","DAMAGE_EVENT_SUBJECT","FORCE_SACRIFICE") or
                        getattr(getattr(c, "group", None), "bound_player", False)) and binding!="PLAYER":
                        fail(location,"operation needs captured player")
                    if c.op.name=="MODIFY_EVENT_CREATURE" and binding!="CREATURE":fail(location,"operation needs captured creature")
                    if c.op.name=="TAP_ATTACHED" and ("aura" not in fields or event!="SELF_ENTERS"):fail(location,"tap attached requires aura entry")
                lowered.append(rules.Trigger(rules.Event[event],program,**options))
            kwargs["triggers"] = tuple(lowered)
        if kind != "CREATURE":
            programs = [a.program for a in kwargs.get("activations", ())] + [t.program for t in kwargs.get("triggers", ())]
            if any(p.target is None and any(c.op.name in ("ADJUST_STATS", "PLUS_COUNTER", "MODIFY_SELF_BY_LAND_COUNT") for c in p.commands)
                   for p in programs):
                fail(where, "creature-only source effect on a noncreature permanent")
    else:
        permanent_fields = set(fields) & {"power", "toughness", "subtypes", "artifact", "activations", "triggers", "continuous", "mana_abilities"}
        if permanent_fields:
            fail(where, "permanent fields on a spell: " + ", ".join(sorted(permanent_fields)))
        if any(keyword != "can't be countered" for keyword in keywords):
            fail(where + ".keywords", "schema 1 supports only uncounterability on noncreature spells")
        if "modes" in fields:
            if "program" in fields or variable:
                fail(where, "modal spells require a fixed cost and no separate program")
            modes = sequence(fields["modes"], where + ".modes")
            if not 2 <= len(modes) <= 8:
                fail(where + ".modes", "expected 2 to 8 independently selectable modes")
            results, labels = [], set()
            for index, row in enumerate(modes):
                location = f"{where}.modes[{index}]"
                row = obj(row, location, required=("label", "program"),optional=("condition",) if version>=9 else ())
                label = string(row["label"], location + ".label")
                if label.casefold() in labels or not label.isascii() or any(not 32 <= ord(ch) < 127 for ch in label):
                    fail(location + ".label", "expected unique printable ASCII mode label")
                labels.add(label.casefold())
                results.append(rules.Mode(
                    label, decode_program(row["program"], location + ".program",
                                          f"{key}_mode_{index}", rules, role="mode", version=version, enums=enums),
                    **({"condition":decode_predicate(row["condition"],location,rules,enums=enums)} if "condition" in row else {})))
            kwargs["modes"] = tuple(results)
            if "mode_combinations" in fields:
                combos=sequence(fields["mode_combinations"],where)
                if not 1<=len(combos)<=128:fail(where,"invalid mode combination count")
                children=[]
                for combo in combos:
                    indices=tuple(int_range(n,where,0,len(results)-1) for n in sequence(combo,where))
                    if not indices or len(set(indices))!=len(indices) or tuple(sorted(indices))!=indices:fail(where,"invalid ordered mode combination")
                    children.append(rules.Choice(indices))
                if len(set(children))!=len(children):fail(where,"duplicate mode combination")
                kwargs["choice"]=rules.Choice(tuple(children),choose_one=True)
        else:
            if "program" not in fields:
                fail(where + ".program", "missing spell program")
            program = decode_program(fields["program"], where + ".program",
                                     key + "_spell", rules, role="spell", allow_x=version >= 2, version=version, enums=enums)
            uses_x = any(getattr(command, "adds_x", False) for command in program.commands)
            scalar_x=any(e and e.kind=="payment_x" for c in program.commands for e in (getattr(c,"amount_expr",None),getattr(c,"toughness_expr",None)))
            if variable != (uses_x or scalar_x or getattr(program,"target_maximum_is_x",False)) or (variable and not scalar_x and len(program.commands) != 1) or (scalar_x and (uses_x or program.target_maximum_is_x)):
                fail(where, "X requires exactly one DAMAGE operation with adds_x=true and an X cost")
            kwargs["program"] = program
    if "mode_combinations" in fields and "modes" not in fields:fail(where,"mode combinations require modes")
    return rules.RuleCard(**kwargs)


def reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise InputError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def load_cards(paths, rules, enums, *, reserved_ids=(), reserved_names=()):
    ids = set(reserved_ids) | {rule.id for rule in rules.RULE_CARDS}
    names = {name.casefold() for name in reserved_names} | {rule.name.casefold() for rule in rules.RULE_CARDS}
    cards = []
    for path in map(Path, paths):
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=reject_duplicate_keys)
        except (OSError, ValueError) as error:
            fail(str(path), str(error))
        fields = obj(data, str(path), required=("schema_version", "cards"), optional=("batch",))
        version = fields["schema_version"]
        if type(version) is not int or not 1 <= version <= SCHEMA_VERSION:
            fail(str(path), f"expected schema_version 1 through {SCHEMA_VERSION}")
        if "batch" in fields:
            string(fields["batch"], str(path) + ".batch")
        rows = sequence(fields["cards"], str(path) + ".cards")
        for index, raw in enumerate(rows):
            where = f"{path}:cards[{index}]"
            card = decode_card(raw, where, rules, enums, version=version)
            if card.id in ids:
                fail(where + ".id", f"duplicate or reserved native ID {card.id!r}")
            if card.name.casefold() in names:
                fail(where + ".name", f"duplicate card name {card.name!r}")
            ids.add(card.id)
            names.add(card.name.casefold())
            cards.append(card)
    if not cards:
        fail("definitions", "no cards supplied")
    return tuple(cards)


def install(paths, *, reserved_ids=(), reserved_names=()):
    """Install an in-process overlay before catalog generators capture globals.

    Only called inside the isolated compiler worker. Never changes the source
    worktree. No external data or rules are fetched or inferred.
    """
    rules = importlib.import_module("game.cards.rule_catalog")
    enums = importlib.import_module("game.enums")
    control = importlib.import_module("game.cards.control_cards")
    captured = (
        "native.tools.catalog.generate_rule_catalog",
        "native.tools.catalog.generate_encoder_catalog",
        "native.tools.catalog.generate_entity_catalog",
        "native.checks.differential",
    )
    if any(module in sys.modules for module in captured):
        fail("reference", "catalog generators imported before the authored overlay; refuse stale globals")
    cards = load_cards(paths, rules, enums, reserved_ids=reserved_ids, reserved_names=reserved_names)
    rules.APPENDED_RULE_CARDS += cards
    rules.RULE_CARDS += cards
    # game.__init__ may have imported control_cards early. It copied RULE_CARDS
    # by value and caches its compiled runtime definitions.
    control.RULE_CARDS = rules.RULE_CARDS
    control._static_control_catalog.cache_clear()
    def special_targets(card):
        programs = [("spell", getattr(card, "program", None))] + [
            ("activation", ability.program) for ability in card.activations]
        return {role: program.target.name for role, program in programs
                if program is not None and getattr(program, "target", None) is not None
                and program.target.name in ("GRAVEYARD_CARD", "ARTIFACT", "ENCHANTMENT", "SPELL")}
    return [
        {"id": card.id, "name": card.name, "kind": card.kind.name,
         "has_activation": bool(card.activations), "has_trigger": bool(card.triggers),
         **({"mana_abilities": [p.color.name for p in card.mana_abilities]}
            if getattr(card, "mana_abilities", ()) else {}),
         **({"special_probe_targets": targets} if (targets := special_targets(card)) else {}),
         **({"sacrifice_subtype": card.activations[0].sacrifice_subtype.name}
            if card.activations and getattr(card.activations[0], "sacrifice_subtype", None) is not None else {}),
         **({"sacrifice_kind": card.activations[0].sacrifice_kind.name}
            if card.activations and getattr(card.activations[0], "sacrifice_kind", None) is not None else {}),
         **({"requires_dynamic_recipe": True, "choice_modes": len(getattr(card, "modes", ()))}
            if "{X}" in (card.mana or "") or getattr(card, "modes", ()) else {})}
        for card in cards
    ]
