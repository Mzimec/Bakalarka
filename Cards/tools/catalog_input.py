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
SCOPED_TARGETS = ("CREATURE", "ARTIFACT", "ENCHANTMENT", "PLAYER")
PERMANENT_KINDS = ("CREATURE", "ARTIFACT", "ENCHANTMENT")
STAT_RECIPIENTS = ("SELF", "OTHER_OWN_CREATURES")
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
MANA_TOKEN = re.compile(r"\{([0-9]+|[WUBRGX])\}")
OPS = {
    "DAMAGE": {"ANY_DAMAGEABLE", "CREATURE", "PLAYER"},
    "ADJUST_STATS": {"CREATURE", None},
    "DESTROY": {"ARTIFACT", "ENCHANTMENT", "CREATURE"},
    "EXILE": {"GRAVEYARD_CARD"},
    "SCRY": {None, "CREATURE", "ARTIFACT", "ENCHANTMENT"},
    "DRAW": {None, "CREATURE", "ARTIFACT", "ENCHANTMENT"},
    "COUNTER": {"SPELL"},
    "DESTROY_ALL_CREATURES": {None},
    "GAIN_LIFE": {None, "CREATURE", "ARTIFACT", "ENCHANTMENT"},
    "PLUS_COUNTER": {None, "CREATURE"},
    "RETURN_TO_HAND": {"CREATURE", "ARTIFACT", "ENCHANTMENT"},
    "CREATE_TOKENS": {None},
    "MODIFY_GROUP": {None},
    "DESTROY_GROUP": {None},
}


NATIVE_EXTENSION_OPS = {
    "MILL": {None}, "DRAIN_LIFE": {None}, "RETURN_LANDS": {None},
    "RETURN_DEAD_SOURCE": {None}, "RETURN_SELF": {None}, "FORCE_DISCARD": {None},
    "BOTH_LOSE_LIFE": {None}, "COUNTER_AND_UNTAP": {"CREATURE"},
    "DAMAGE_BY_LAND_COUNT": {"PLAYER"}, "FIGHT_TARGET": {"CREATURE"},
    "CREATE_TOKENS_FROM_GRAVEYARD_COUNT": {None}, "COUNTER_GROUP": {None},
    "TAP_GROUP": {None, "PLAYER"}, "MODIFY_TARGET_BY_GRAVEYARD_COUNT": {"CREATURE"},
    "MODIFY_SELF_BY_LAND_COUNT": {None},
    "CREATE_ATTACKING_TOKENS": {None}, "DAMAGE_EVENT_SUBJECT": {None},
    "MODIFY_EVENT_CREATURE": {None}, "DAMAGE_GROUP": {None},
    "FORCE_SACRIFICE": {None}, "CREATURE_DEALS_DAMAGE": {"CREATURE"},
    "TAP_ATTACHED": {None},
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
        fail(where, "only fixed generic and single-color mana symbols, plus optional X, are supported")
    if tokens.count("X") > (1 if allow_x else 0):
        fail(where, "schema 1 supports only fixed generic and single-color mana symbols; schema 2 allows one X in a spell")
    generic = [token for token in tokens if token.isdigit()]
    if len(generic) > 1 or any(len(token) > 3 or int(token) > 255 for token in generic):
        fail(where, "invalid generic mana requirement")
    if len(tokens) > 256 or any(tokens.count(symbol) > 255 for symbol in COLOR_NAMES):
        fail(where, "mana cost exceeds native limits")
    return text, tuple(name for symbol, name in COLOR_NAMES.items() if symbol in tokens)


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
        optional += GROUP_EXTENDED_FIELDS + ("same_definition","declared_attackers_only","skip_next_untap","bound_player","unless_controls")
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
             for key in ("same_definition","declared_attackers_only","skip_next_untap","bound_player") if key in fields}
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


def decode_static(raw, where, kind, rules, enums, version=8):
    fields = obj(raw, where, required=("recipient",),
                 optional=("power", "toughness", "minimum_life", "subtype", "required_keywords")
                 + (("generic_discount","per_basic_land","characteristic_defining") if version >= 9 else ()))
    recipient = enum_value(rules.StaticRecipient, string(fields["recipient"], where + ".recipient").upper(),
                           where + ".recipient")
    if recipient.name not in STAT_RECIPIENTS:
        if version < 9 or recipient.name not in SPELL_REDUCTION_RECIPIENTS:
            fail(where, "spell cost reductions require schema 9")
        if "generic_discount" not in fields or set(fields) & {"power", "toughness", "minimum_life","per_basic_land","characteristic_defining"}:
            fail(where, "cost reduction needs generic_discount and no stat operands")
        if recipient.name != "OWN_CREATURE_SPELLS" and set(fields) & {"subtype", "required_keywords"}:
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
    if not (power or toughness):
        fail(where, "empty static stat modifier")
    if recipient.name == "SELF":
        if kind != "CREATURE" or set(fields) & {"subtype", "required_keywords"}:
            fail(where, "self static modifier requires a creature and no recipient filter")
    elif "minimum_life" in fields:
        fail(where, "minimum_life is supported only for self static modifiers")
    subtype = (enum_value(enums.CardSubtype, string(fields["subtype"], where + ".subtype").upper(), where + ".subtype")
               if "subtype" in fields else None)
    extra={}
    if "per_basic_land" in fields or "characteristic_defining" in fields:
        if recipient.name!="SELF" or kind!="CREATURE" or minimum_life or "per_basic_land" not in fields:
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
                     optional=("amount", "power_threshold", "enhanced_amount"))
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
        result.append(rules.ManaProduction(enums.ManaType[color], amount=amount,
                                           power_threshold=threshold, enhanced_amount=enhanced))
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
        return {**raw, "op": "DAMAGE"}
    if op == "ADD_COUNTERS":
        keys = set(raw) & {"counter", "counter_type"}
        if len(keys) != 1:
            fail(where, "ADD_COUNTERS requires one counter kind")
        key, = keys
        fields = obj(raw, where, required=("op", "amount", key), optional=("recipient",))
        if string(fields[key], where + "." + key).upper() not in ("+1/+1", "PLUS_ONE_PLUS_ONE"):
            fail(where, "only positive power/toughness counters are supported")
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


def decode_predicate(raw,where,rules,depth=0):
    if depth>8:fail(where,"predicate nesting exceeds 8")
    fields=obj(raw,where,required=("op",),optional=("field","comparison","value","children"))
    op=enum_value(rules.PredicateOp,string(fields["op"],where).upper(),where)
    if op.name=="COMPARE":
        obj(fields,where,required=("op","field","comparison","value"))
        return rules.Predicate.compare(enum_value(rules.PredicateField,fields["field"],where),
            enum_value(rules.Comparison,fields["comparison"],where),int_range(fields["value"],where,-2**31,2**31-1))
    obj(fields,where,required=("op","children"))
    children=sequence(fields["children"],where)
    if (op.name=="NEGATE" and len(children)!=1) or not 1<=len(children)<=16:
        fail(where,"invalid predicate operands")
    return rules.Predicate(op,tuple(decode_predicate(c,where,rules,depth+1) for c in children))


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


def decode_command(raw: Any, where: str, target: str | None, rules, *, enums=None, allow_x=False, allow_source_amount=False, version=1):
    condition=None
    if version>=9 and isinstance(raw,dict) and "condition" in raw:
        raw=dict(raw)
        condition=decode_predicate(raw.pop("condition"),where+".condition",rules)
    raw=normalize_instruction(raw,where,target,version)
    if version>=9 and isinstance(raw,dict) and raw.get("op")=="APPLY_LAYERS":
        command=decode_layer_command(raw,where,target,rules,enums)
    else:
        command=_decode_command(raw,where,target,rules,enums=enums,allow_x=allow_x,allow_source_amount=allow_source_amount,version=version)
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
        if op in ("MILL","DRAIN_LIFE","FORCE_DISCARD","BOTH_LOSE_LIFE","COUNTER_AND_UNTAP","DAMAGE_EVENT_SUBJECT","FORCE_SACRIFICE"):
            obj(fields,where,required=("op","amount"))
            return rules.Command(rules.Op[op],amount=int_range(fields["amount"],where+".amount",1,127))
        if op in ("CREATE_TOKENS_FROM_GRAVEYARD_COUNT","CREATE_ATTACKING_TOKENS"):
            obj(fields,where,required=("op","amount","token"))
            token=enum_value(rules.TokenKind,string(fields["token"],where+".token").upper(),where+".token")
            return rules.Command(rules.Op[op],amount=int_range(fields["amount"],where+".amount",1,8),token=token)
        if op in ("COUNTER_GROUP","TAP_GROUP","DAMAGE_GROUP"):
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
        token = string(fields["token"], where + ".token").upper()
        if token not in TOKEN_KINDS:
            fail(where + ".token", "unsupported fixed token kind")
        return rules.Command(rules.Op[op], amount=int_range(fields["amount"], where + ".amount", 1, 8),
                             token=enum_value(rules.TokenKind, token, where + ".token"))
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


def normalize_program(raw, version):
    """Canonicalize target syntax without changing the declared predicate."""
    if version >= 9 and isinstance(raw,dict):
        raw=dict(raw)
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
    return raw


def decode_program(raw: Any, where: str, key: str, rules, *, role: str, allow_x=False, allow_source_amount=False,
                   version=1, trigger_event=None, enums=None):
    raw = normalize_program(raw, version)
    fields = obj(raw, where, required=("commands",), optional=("target", "description")
                 + (("target_relation",) if version >= 7 else ())
                 + (("target_filter","blocking_or_blocked","second_target","target_range","target_maximum_is_x") if version >= 9 else ()))
    target = fields.get("target")
    if target is not None:
        target = string(target, where + ".target").upper()
    relation = string(fields.get("target_relation", "ANY"), where + ".target_relation").upper()
    relation = {"FRIENDLY": "OWN", "OPPONENT": "OPPOSING", "ENEMY": "OPPOSING"}.get(relation, relation) if version >= 9 else relation
    if relation not in ("ANY", "OWN", "OPPOSING"):
        fail(where, "unsupported target relation")
    if "target_relation" in fields and target not in SCOPED_TARGETS:
        fail(where, "target_relation requires a creature/artifact/enchantment or player target")
    if role == "mode" and (relation != "ANY" or target == "PLAYER"):
        fail(where, "scoped/player-only targets are not supported in modal programs")
    if "target_filter" in fields and (target != "CREATURE" or role == "mode"):
        fail(where + ".target_filter", "requires a nonmodal battlefield creature target")
    commands = tuple(
        decode_command(row, f"{where}.commands[{index}]", target, rules, allow_x=allow_x,
                       allow_source_amount=allow_source_amount, version=version, enums=enums)
        for index, row in enumerate(sequence(fields["commands"], where + ".commands"))
    )
    if not commands:
        fail(where + ".commands", "at least one command is required")
    op_names = tuple(command.op.name for command in commands)
    if version < 9 and target is not None and any(op in ("DRAW","GAIN_LIFE","SCRY") for op in op_names):
        fail(where, "mixed targeted/controller commands require schema 9")
    if target is not None and target!="PLAYER" and all(op in ("DRAW", "GAIN_LIFE", "SCRY") for op in op_names):
        fail(where, "target is not consumed by any operation")
    if any(getattr(command, "adds_x", False) for command in commands) and (
            relation != "ANY" or target == "PLAYER" or "target_filter" in fields):
        fail(where, "scoped/player-only or filtered targets are not supported in X programs")
    if "RETURN_TO_HAND" in op_names and op_names != ("RETURN_TO_HAND",):
        fail(where, "return to hand requires a standalone instruction")
    if "COUNTER" in op_names and (role != "spell" or op_names != ("COUNTER",)):
        fail(where, "counter requires a single spell instruction")
    if role == "mode" and any(op in GROUP_OPS for op in op_names):
        fail(where, "group instructions are not supported in modal programs")
    if role == "mode" and "SCRY" in op_names:
        fail(where, "modal programs do not support SCRY continuations")
    if role != "spell" and target is not None and any(op in ("DRAW","GAIN_LIFE","SCRY") for op in op_names):
        fail(where, "controller-only continuation with target currently requires a spell")
    if version < 9 and any(op in NATIVE_EXTENSION_OPS for op in op_names):
        fail(where,"native primitive requires schema 9")
    allowed_native = {
        "spell": {"FORCE_DISCARD","BOTH_LOSE_LIFE","COUNTER_AND_UNTAP","CREATE_TOKENS_FROM_GRAVEYARD_COUNT",
                  "TAP_GROUP","MODIFY_TARGET_BY_GRAVEYARD_COUNT","CREATURE_DEALS_DAMAGE"},
        "trigger": {"MILL","RETURN_LANDS","RETURN_DEAD_SOURCE","DAMAGE_BY_LAND_COUNT","FIGHT_TARGET",
                    "COUNTER_GROUP","MODIFY_SELF_BY_LAND_COUNT","CREATE_ATTACKING_TOKENS","DAMAGE_EVENT_SUBJECT","MODIFY_EVENT_CREATURE","DAMAGE_GROUP","FORCE_SACRIFICE","TAP_ATTACHED"},
        "activation": {"DRAIN_LIFE","RETURN_SELF"},
        "mode": set(),
    }[role]
    if any(op in NATIVE_EXTENSION_OPS and op not in allowed_native for op in op_names):
        fail(where,"operation is not supported in this program role")
    if any(c.op.name=="APPLY_LAYERS" for c in commands) and role not in ("spell","mode"):
        fail(where,"layer command currently requires a spell")
    if "FORCE_DISCARD" in op_names and len(op_names)<2:
        fail(where,"FORCE_DISCARD currently requires a spell continuation")
    if "RETURN_DEAD_SOURCE" in op_names or "RETURN_LANDS" in op_names:
        if trigger_event!="SELF_DIES":fail(where,"return operation requires SELF_DIES")
    if role == "trigger":
        if "FORCE_SACRIFICE" in op_names and len(commands)!=1:
            fail(where,"sacrifice decision requires a standalone instruction")
        if "CREATE_ATTACKING_TOKENS" in op_names and trigger_event not in ("ATTACKS","OWN_CREATURE_ATTACKS"):
            fail(where,"attacking tokens require an attack event")
        permitted = ("DRAW", "GAIN_LIFE")
        if version>=9 and len(commands)==1:permitted+=("SCRY",)
        if version>=9:permitted+=("MILL","COUNTER_GROUP","MODIFY_SELF_BY_LAND_COUNT","CREATE_ATTACKING_TOKENS","DAMAGE_EVENT_SUBJECT","MODIFY_EVENT_CREATURE","DAMAGE_GROUP","FORCE_SACRIFICE","TAP_ATTACHED","DESTROY_GROUP")
        if version>=9 and trigger_event=="SELF_DIES":permitted+=("RETURN_DEAD_SOURCE","RETURN_LANDS")
        if version >= 4 and trigger_event not in (None, "SELF_DIES"):
            permitted += ("ADJUST_STATS", "PLUS_COUNTER")
            if version >= 8:
                permitted += ("MODIFY_GROUP",)
        if trigger_event == "LIFE_GAINED":
            # A direct unbounded self-loop is not an authored program.
            permitted = tuple(op for op in permitted if op != "GAIN_LIFE")
        if version >= 5 and trigger_event != "OTHER_CREATURE_ENTERS":
            permitted += ("CREATE_TOKENS",)
        if target is not None:
            if version < 5 or trigger_event != "SELF_ENTERS" or len(commands) != 1:
                fail(where, "targeted trigger requires schema 5 and one mandatory SELF_ENTERS instruction")
            permitted = ("DAMAGE", "ADJUST_STATS", "DESTROY", "EXILE")
            if version >= 9:
                permitted += ("PLUS_COUNTER", "RETURN_TO_HAND","DAMAGE_BY_LAND_COUNT","FIGHT_TARGET")
        if any(op not in permitted for op in op_names):
            fail(where, "unsupported trigger operation for this event/schema")
    if role == "activation" and (len(commands) != 1 or "SCRY" in op_names):
        fail(where, "schema 1 activations require one immediate non-SCRY command")
    if "PLUS_COUNTER" in op_names and target is None and role not in ("trigger", "activation"):
        fail(where, "PLUS_COUNTER requires a permanent activation or trigger")
    if target is None and "ADJUST_STATS" in op_names and role not in ("activation", "trigger"):
        fail(where, "self adjustment requires an activation or trigger")
    options = {"slot": key + "_target"} if role == "mode" else {}
    if relation != "ANY":
        options["target_relation"] = enum_value(rules.RecipientController, relation, where + ".target_relation")
    if "second_target" in fields:
        second=obj(fields["second_target"],where,required=("target","target_relation"))
        if role!="spell" or op_names!=("CREATURE_DEALS_DAMAGE",) or target!="CREATURE" or relation!="OWN" or second!={"target":"CREATURE","target_relation":"OPPOSING"}:
            fail(where,"two creature bindings require CREATURE_DEALS_DAMAGE (own, opposing)")
        options.update(second_target=rules.Target.CREATURE,second_target_relation=rules.RecipientController.OPPOSING)
    elif "CREATURE_DEALS_DAMAGE" in op_names:
        fail(where,"CREATURE_DEALS_DAMAGE requires two targets")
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
        if target!="CREATURE" or role=="mode":fail(where,"combat filter requires a battlefield creature")
        options["blocking_or_blocked"]=boolean(fields["blocking_or_blocked"],where+".blocking_or_blocked")
    if "target_filter" in fields:
        options["target_filter"] = decode_target_filter(fields["target_filter"], where + ".target_filter", rules, enums)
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


def accepted_trigger_events(version):
    events = (DEATH_TRIGGER_EVENTS if version >= 6 else TOKEN_TRIGGER_EVENTS if version >= 5 else
              EXTENDED_TRIGGER_EVENTS if version >= 4 else BASE_TRIGGER_EVENTS)
    return (*events, "NONCREATURE_CAST", "DAMAGED_CREATURE_DIES", "COMBAT_DAMAGE_PLAYER") if version >= 9 else events


def trigger_fields(raw, where, version, *, land=False):
    return obj(raw, where, required=("event", "program"),
               optional=("maximum_event_power","required_event_keywords","allow_own_entry",
                         "own_creature_minimum_power","requires_opponent_life_loss","optional","binding")
                        if version >= 9 and not land else ())


def normalize_trigger_event(event, version):
    if version >= 9:
        return {"SELF_ATTACKS":"ATTACKS","CONTROLLER_GAINS_LIFE":"LIFE_GAINED",
                "CONTROLLER_OTHER_CREATURE_ENTERS":"OTHER_CREATURE_ENTERS",
                "CONTROLLER_UPKEEP":"UPKEEP","CONTROLLER_END_STEP":"END_STEP"}.get(event,event)
    return event


def decode_card(raw: Any, where: str, rules, enums, *, version=1):
    # Explicit lands use independent tap-for-mana abilities; Gate is a literal subtype.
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
        fields = obj(raw, where, required=("id", "name", "kind", "mana_abilities"),
                     optional=("description", "enters_tapped", "entry_modifiers", "triggers", "subtypes"))
        key = string(fields["id"], where + ".id")
        name = string(fields["name"], where + ".name")
        if not CARD_ID.fullmatch(key) or key == "count":
            fail(where, "invalid land ID")
        if name != name.strip() or not name.isascii() or any(not 32 <= ord(ch) < 127 for ch in name) or any(m in name for m in ('"', chr(92), "//")):
            fail(where, "invalid land name")
        productions = decode_mana_abilities(fields["mana_abilities"], where + ".mana_abilities", rules, enums)
        if any(p.amount != 1 or p.power_threshold or p.enhanced_amount for p in productions):
            fail(where, "land requires unconditional single-mana alternatives")
        subtypes = sequence(fields.get("subtypes", []), where + ".subtypes")
        if subtypes not in ([], ["GATE"], (), ("GATE",)):
            fail(where, "only the literal GATE land subtype is supported")
        land_subtypes = tuple(enum_value(enums.CardSubtype, s, where + ".subtypes") for s in subtypes)
        tapped = decode_entry_tapped(fields, where)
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
            if program.target is not None or any(c.op.name not in ("DRAW", "GAIN_LIFE") for c in program.commands):
                fail(location, "only untargeted draw and life gain land triggers supported")
            triggers.append(rules.Trigger(rules.Event.SELF_ENTERS, program))
        return rules.RuleCard(id=key, name=name, kind=enums.CardType.LAND,
                              mana=None, color=enums.ManaType.COLORLESS, colors=(),
                              oracle=string(fields.get("description", ""), where + ".description", allow_empty=True),
                              mana_abilities=productions, enters_tapped=tapped, triggers=tuple(triggers), subtypes=land_subtypes)
    fields = obj(raw, where, required=("id", "name", "kind", "mana"), optional=(
        "description", "primary_color", "power", "toughness", "subtypes",
        "keywords", "artifact", "program", "activations", "triggers",
    ) + (("modes",) if version >= 2 else ()) + (("continuous",) if version >= 8 else ()) + (("mana_abilities", "enters_tapped", "entry_modifiers","cast_zones","token","token_color","payment_options","aura","flash","gain_replacement_bonus","requires_attacker","own_flying_discount","discard_cost","mode_combinations") if version >= 9 else ()))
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
        if kind!="CREATURE" or cost!="{0}" or "token_color" not in fields:
            fail(where,"token requires creature, {0} and explicit token_color")
        primary=string(fields["token_color"],where+".token_color").upper()
        if primary not in (*COLOR_NAMES.values(),"COLORLESS"):fail(where,"unsupported token color")
        colors=() if primary=="COLORLESS" else (primary,)
    elif "token_color" in fields:
        fail(where,"token_color requires token=true")
    keywords = unique_strings(fields.get("keywords", []), where + ".keywords", normalize=str.lower)
    keyword_flash = version >= 9 and "flash" in keywords
    if keyword_flash:
        if kind != "CREATURE" or token:fail(where, "keyword flash currently requires a nontoken creature")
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
        if ("aura" not in fields and kind != "CREATURE") or token:
            fail(where,"flash requires a nontoken creature or supported aura")
        kwargs["flash"]=boolean(fields.get("flash",True),where)
    if "cast_zones" in fields:
        zones=unique_strings(fields["cast_zones"],where+".cast_zones",normalize=str.upper)
        if not zones or "HAND" not in zones or not set(zones)<= {"HAND","EXILE","GRAVEYARD"} or token:
            fail(where,"cast_zones requires HAND and optional EXILE/GRAVEYARD on a nontoken")
        kwargs["cast_zones"]=tuple(enum_value(enums.ZoneType,z,where) for z in zones)
    if "enters_tapped" in fields or "entry_modifiers" in fields:
        if kind not in PERMANENT_KINDS:
            fail(where, "entry modifiers require a permanent")
        kwargs["enters_tapped"] = decode_entry_tapped(fields, where)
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
        elif (set(fields) & ({"power", "toughness", "artifact"} if "aura" in fields else {"power", "toughness", "artifact", "subtypes"})
              or any(keyword != "can't be countered" for keyword in keywords)):
            fail(where, "standalone artifacts/enchantments cannot have creature stats, subtypes or creature keywords")
        continuous = sequence(fields.get("continuous", []), where + ".continuous")
        if "continuous" in fields:
            if not 1 <= len(continuous) <= 4:
                fail(where + ".continuous", "expected one to four static modifiers")
            kwargs["continuous"] = tuple(decode_static(row, f"{where}.continuous[{index}]", kind, rules, enums, version)
                                         for index, row in enumerate(continuous))
        if kind=="CREATURE" and kwargs["toughness"]==0 and not any(getattr(m,"characteristic_defining",False) for m in kwargs.get("continuous",())):
            fail(where,"zero printed toughness requires characteristic-defining static modifier")
        activations = sequence(fields.get("activations", []), where + ".activations")
        triggers = sequence(fields.get("triggers", []), where + ".triggers")
        if len(activations) > 1 or len(triggers) > (4 if version >= 6 else 1):
            fail(where, "at most one activation and one trigger (four triggers in schema 6)")
        if "mana_abilities" in fields:
            if activations:
                fail(where, "mixed mana and ordinary activation indices are not yet supported")
            kwargs["mana_abilities"] = decode_mana_abilities(fields["mana_abilities"], where + ".mana_abilities", rules, enums)
        if activations:
            if version >= 9 and isinstance(activations[0],dict):
                a=dict(activations[0])
                if isinstance(a.get("cost"),dict) and set(a["cost"]) <= {"mana","tap"} and not (set(a["cost"]) & set(a)):
                    a.update(a.pop("cost"))
                if a.get("active_zones") == ["BATTLEFIELD"]: a.pop("active_zones")
                if a.get("timing") in ("INSTANT","ANY_TIME"): a.pop("timing")
                activations=[a]
            row = obj(activations[0], where + ".activations[0]", required=("program",) if version >= 9 else ("mana", "program"),
                      optional=(("mana","active_zones","payment_options") if version >= 9 else ()) + (("tap", "sacrifice_subtype", "sacrifice") if version >= 7 else
                                ("tap", "sacrifice_subtype") if version >= 6 else ("tap",) if version >= 5 else ()))
            tap = row.get("tap", False)
            if type(tap) is not bool:
                fail(where + ".activations[0].tap", "expected boolean")
            sacrifice = None
            if "sacrifice_subtype" in row:
                if tap:
                    fail(where + ".activations[0]", "combined tap and sacrifice costs are not supported")
                sacrifice = enum_value(enums.CardSubtype, string(row["sacrifice_subtype"], where + ".activations[0].sacrifice_subtype").upper(),
                                       where + ".activations[0].sacrifice_subtype")
            sacrifice_kind = None
            if "sacrifice" in row:
                if tap or sacrifice is not None:
                    fail(where + ".activations[0]", "combined tap or subtype sacrifice costs are not supported")
                name = string(row["sacrifice"], where + ".activations[0].sacrifice").upper()
                if name not in SACRIFICE_KINDS:
                    fail(where, "unsupported sacrifice kind")
                sacrifice_kind = enum_value(rules.SacrificeKind, name, where + ".activations[0].sacrifice")
            if "mana" not in row and not (tap or "sacrifice" in row or "sacrifice_subtype" in row):
                fail(where + ".activations[0].mana", "missing mana cost; use {0} for a free activation")
            activation_cost, _ = mana("{0}" if version >= 9 and row.get("mana") == "" and (tap or sacrifice is not None or sacrifice_kind is not None) else row.get("mana", "{0}"), where + ".activations[0].mana")
            program=decode_program(row["program"], where + ".activations[0].program",
                               key + "_activation", rules, role="activation", version=version, enums=enums)
            zone_options={}
            if "active_zones" in row:
                zones=unique_strings(row["active_zones"],where+".active_zones",normalize=str.upper)
                if zones!=("GRAVEYARD",) or tap or sacrifice or sacrifice_kind or tuple(c.op.name for c in program.commands)!=("RETURN_SELF",):
                    fail(where,"graveyard activation currently requires RETURN_SELF without tap/sacrifice")
                zone_options["active_zones"]=(enums.ZoneType.GRAVEYARD,)
            elif any(c.op.name=="RETURN_SELF" for c in program.commands):
                fail(where,"RETURN_SELF requires active_zones GRAVEYARD")
            if "payment_options" in row:
                zone_options["payment_options"]=decode_payment_options(row["payment_options"],where+".activation.payment_options",rules)
            kwargs["activations"] = (rules.Activation(
                activation_cost, program, **zone_options,
                **({"tap": tap} if tap else {}),
                **({"sacrifice_subtype": sacrifice} if sacrifice is not None else {}),
                **({"sacrifice_kind": sacrifice_kind} if sacrifice_kind is not None else {}),
            ),)
        if triggers:
            accepted = accepted_trigger_events(version)
            lowered = []
            for index, raw_trigger in enumerate(triggers):
                location = f"{where}.triggers[{index}]"
                row = trigger_fields(raw_trigger, location, version)
                event = string(row["event"], location + ".event").upper()
                event = normalize_trigger_event(event, version)
                if event not in accepted:
                    fail(location + ".event", "unsupported trigger event")
                if kind != "CREATURE" and event in ("SELF_DIES", "ATTACKS", "BECOMES_BLOCKED"):
                    fail(location, "creature-only event on a noncreature permanent")
                trigger_key = key + "_trigger" + (f"_{index}" if len(triggers) > 1 else "")
                options={}
                if "maximum_event_power" in row:
                    if event not in ("OTHER_CREATURE_ENTERS","OWN_CREATURE_ATTACKS"):
                        fail(location,"event power filter requires a captured creature power")
                    options["maximum_event_power"]=int_range(row["maximum_event_power"],location,0,32767)
                if "required_event_keywords" in row:
                    if event not in ("OTHER_CREATURE_ENTERS","ANY_CREATURE_ATTACKS"):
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
                if "binding" in row:
                    binding=enum_value(rules.EventBinding,row["binding"],location)
                    if binding.name=="PLAYER" and event not in ("ATTACKS","OWN_CREATURE_ATTACKS","COMBAT_DAMAGE_PLAYER"):
                        fail(location,"event does not capture player binding")
                    if binding.name=="CREATURE" and event!="OTHER_CREATURE_ENTERS":
                        fail(location,"event does not capture creature binding")
                    if binding.name!="NONE" and program.target is not None:fail(location,"event and selected target bindings are distinct")
                    options["binding"]=binding
                binding=row.get("binding","NONE")
                for c in program.commands:
                    if (c.op.name in ("CREATE_ATTACKING_TOKENS","DAMAGE_EVENT_SUBJECT","FORCE_SACRIFICE") or
                        (c.group and getattr(c.group,"bound_player",False))) and binding!="PLAYER":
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
                    **({"condition":decode_predicate(row["condition"],location,rules)} if "condition" in row else {})))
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
            if variable != (uses_x or getattr(program,"target_maximum_is_x",False)) or (variable and len(program.commands) != 1):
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
