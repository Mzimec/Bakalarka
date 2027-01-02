"""Strict, typed, immutable source of truth for the R1 ability language.

Programs can suspend at explicit native player-choice boundaries. Rules and graph backends
both consume Node, never the authored JSON. Runtime representations are private
to their lowering. All names resolve to lexical slots before lowering.
"""
from dataclasses import dataclass
from enum import Enum
import re

SCHEMA_VERSION = 10
LIMIT = 1_000_000
MAX_SLOTS, MAX_DEPTH, MAX_NODES = 32, 24, 512
MAX_QUERY_DEPTH = 2


class Type(str, Enum):
    INT = "int"
    BOOL = "bool"
    PLAYER = "player"
    DAMAGEABLE = "damageable"
    SPELL = "spell"
    OBJECT = "object"
    PERMANENT = "permanent"
    OBJECT_REF = "object_ref"  # nullable identity, no live characteristic reads
    QUERY = "query"
    UNIT = "unit"


@dataclass(frozen=True, slots=True)
class Node:
    op: str
    type: Type
    args: tuple["Node", ...] = ()
    # One immediate: a literal, lexical slot, zone, type or subtype.
    value: int | bool | str | None = None


@dataclass(frozen=True, slots=True)
class Program:
    id: str
    body: Node
    locals: int
    target: str = "none"
    event: str = "none"
    second_target: str = "none"


class DecodeError(ValueError):
    pass


# Types and properties are semantic names, not runtime numeric enum values.
TYPES = frozenset(("CREATURE", "LAND", "ARTIFACT", "ENCHANTMENT", "INSTANT", "SORCERY"))
KEYWORDS = {name.replace("_", " "): name for name in (
    "flying", "reach", "vigilance", "haste", "first_strike", "double_strike", "deathtouch", "trample",
    "lifelink", "defender", "unblockable", "indestructible", "hexproof")}
KEYWORDS["can't block"] = "cant_block"
ZONES = frozenset(("BATTLEFIELD", "GRAVEYARD", "EXILE"))
EFFECTS = frozenset(("gain_life", "lose_life", "draw", "mill"))
CHOICES = frozenset(("scry", "surveil", "discard","force_sacrifice"))
OBJECT_EFFECTS = {"tap", "untap", "add_counters", "destroy", "exile", "return_hand", "modify_until_cleanup", "sacrifice","return_battlefield","return_battlefield_tapped","tap_skip_untap"}
CONTEXT = {"controller": Type.PLAYER, "active_player": Type.PLAYER, "source": Type.OBJECT_REF}
SIGNATURES = {
    "add": ((Type.INT, Type.INT), Type.INT), "sub": ((Type.INT, Type.INT), Type.INT),
    "mul": ((Type.INT, Type.INT), Type.INT), "min": ((Type.INT, Type.INT), Type.INT),
    "max": ((Type.INT, Type.INT), Type.INT),
    "lt": ((Type.INT, Type.INT), Type.BOOL), "le": ((Type.INT, Type.INT), Type.BOOL),
    "gt": ((Type.INT, Type.INT), Type.BOOL), "ge": ((Type.INT, Type.INT), Type.BOOL),
    "not": ((Type.BOOL,), Type.BOOL), "and": ((Type.BOOL, Type.BOOL), Type.BOOL),
    "or": ((Type.BOOL, Type.BOOL), Type.BOOL),
    "opponent": ((Type.PLAYER,), Type.PLAYER), "life": ((Type.PLAYER,), Type.INT),
    "owner": ((Type.OBJECT,), Type.PLAYER), "controller_of": ((Type.PERMANENT,), Type.PLAYER),
    "power": ((Type.PERMANENT,), Type.INT), "toughness": ((Type.PERMANENT,), Type.INT),
    "mana_value": ((Type.OBJECT,), Type.INT), "tapped": ((Type.PERMANENT,), Type.BOOL),
    "token": ((Type.OBJECT,), Type.BOOL), "exists": ((Type.OBJECT_REF,), Type.BOOL),
    "same_as_source": ((Type.OBJECT,), Type.BOOL), "attached_to": ((Type.OBJECT_REF,), Type.OBJECT_REF),
    "counters": ((Type.PERMANENT,), Type.INT), "attacking": ((Type.PERMANENT,), Type.BOOL),
    "declared_attacker": ((Type.PERMANENT,), Type.BOOL),
    "payment_x": ((), Type.INT), "payment_bonus": ((), Type.INT),
    "land_count_by_source_color": ((Type.PLAYER,), Type.INT),
    "source_power_lki": ((), Type.INT), "source_toughness_lki": ((), Type.INT), "source_counters_lki": ((), Type.INT),
    "life_lost": ((Type.PLAYER,), Type.INT), "life_gained": ((Type.PLAYER,), Type.INT),
    "attack_groups": ((Type.PLAYER,), Type.INT), "spells_cast": ((Type.PLAYER,), Type.INT),
    "cards_drawn": ((Type.PLAYER,), Type.INT), "creatures_died": ((), Type.INT),
}
OBJECT_TYPES = frozenset((Type.OBJECT, Type.PERMANENT, Type.OBJECT_REF))


def compatible(actual, expected):
    return actual == expected or (expected == Type.OBJECT and actual == Type.PERMANENT) or (
        expected == Type.OBJECT_REF and actual in OBJECT_TYPES)


HISTORY = frozenset(("life_lost", "life_gained", "attack_groups", "spells_cast", "cards_drawn", "creatures_died"))


def error(path, message):
    raise DecodeError(f"{path}: {message}")


def fields(raw, path, required, optional=()):
    if not isinstance(raw, dict):
        error(path, "expected object")
    missing, extra = set(required) - raw.keys(), raw.keys() - set(required) - set(optional)
    if missing or extra:
        error(path, f"missing {sorted(missing)}, unsupported {sorted(extra)}")


def identifier(raw, path):
    if not isinstance(raw, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", raw):
        error(path, "expected lower-case identifier")
    return raw


class Decoder:
    def __init__(self, subtypes=(), tokens=(), target="none", event="none", second_target="none"):
        self.subtypes = frozenset(subtypes)
        self.tokens = frozenset(tokens)
        self.context = dict(CONTEXT)
        self.target=target
        if target not in ("none","object_range"):
            self.context["target"] = {"player":Type.PLAYER,"object":Type.OBJECT_REF,"optional_object":Type.OBJECT_REF,"damageable":Type.DAMAGEABLE,"spell":Type.SPELL}[target]
        if second_target in ("object","optional_object"):
            self.context["second_target"]=Type.OBJECT_REF
        if event != "none":
            self.context["event_subject"] = Type.PLAYER if event == "player" else Type.OBJECT_REF
        self.next_slot = self.nodes = 0

    def visit(self, path, depth):
        self.nodes += 1
        if depth > MAX_DEPTH or self.nodes > MAX_NODES:
            error(path, "semantic complexity limit exceeded")

    def alloc(self, name, env, path, kind):
        name = identifier(name, path)
        if name in CONTEXT or name in ("target", "second_target", "event_subject") or name in env:
            error(path, "binding already in scope or reserved")
        if self.next_slot >= MAX_SLOTS:
            error(path, "too many lexical bindings")
        slot = self.next_slot
        self.next_slot += 1
        env[name] = (slot, kind)
        return slot

    def expect(self, node, kind, path):
        if not compatible(node.type, kind):
            error(path, f"expected {kind.value}, got {node.type.value}")
        return node

    def expr(self, raw, env, path, depth=0, query_depth=0):
        self.visit(path, depth)
        sub = lambda obj, at: self.expr(obj, env, at, depth+1, query_depth)
        if type(raw) is bool:
            return Node("literal", Type.BOOL, value=raw)
        if type(raw) is int:
            if not -LIMIT <= raw <= LIMIT:
                error(path, "integer literal out of range")
            return Node("literal", Type.INT, value=raw)
        if not isinstance(raw, dict):
            error(path, "expected literal, reference or operation")
        if "ref" in raw:
            fields(raw, path, ("ref",))
            name = identifier(raw["ref"], path)
            if name in self.context:
                return Node(name, self.context[name])
            if name not in env:
                error(path, f"unbound reference {name}")
            slot, kind = env[name]
            return Node("local", kind, value=slot)
        op = raw.get("op")
        if not isinstance(op, str):
            error(path, "expected op")
        if op in ("count", "sum","distinct_count"):
            fields(raw, path, ("op", "select") + (("value",) if op != "count" else ()))
            if query_depth >= MAX_QUERY_DEPTH:
                error(path, "nested query depth exceeded")
            query, scope = self.selector(raw["select"], env, path+".select", depth, query_depth)
            args = (query,)
            if op != "count":
                args += (self.expect(self.expr(raw["value"], scope, path+".value", depth+1, query_depth+1), Type.INT, path),)
            return Node(op, Type.INT, args)
        if op in ("in_zone","moved_to"):
            fields(raw,path,("op","object","zone"))
            zone=raw["zone"]
            if zone not in ZONES: error(path,"unsupported reference zone")
            obj=self.expect(sub(raw["object"],path+".object"),Type.OBJECT_REF,path)
            if op=="moved_to" and zone not in ("GRAVEYARD","EXILE"): error(path,"unsupported successor zone")
            return Node(op,Type.BOOL if op=="in_zone" else Type.OBJECT_REF,(obj,),zone)
        if op == "if_live":
            # A pure expression can narrow a nullable identity for a single
            # evaluation. No mutation or live binding can escape this scope.
            fields(raw, path, ("op", "object", "zone", "bind", "then", "else"))
            obj = self.expect(sub(raw["object"], path+".object"), Type.OBJECT_REF, path)
            zone = raw["zone"]
            if not isinstance(zone, str) or zone not in ZONES:
                error(path, "unsupported live zone")
            scope = dict(env)
            kind = Type.PERMANENT if zone == "BATTLEFIELD" else Type.OBJECT
            slot = self.alloc(raw["bind"], scope, path+".bind", kind)
            yes = self.expr(raw["then"], scope, path+".then", depth+1, query_depth)
            no = sub(raw["else"], path+".else")
            if yes.type != no.type or yes.type not in (Type.INT, Type.BOOL, Type.PLAYER, Type.OBJECT_REF):
                error(path, "live expression branches must have one scalar or nullable reference type")
            return Node("if_live", yes.type, (obj, Node("live_bind", kind, value=slot), yes, no), zone)
        if op == "has_color":
            fields(raw,path,("op","object","color"))
            color=raw["color"]
            if color not in ("WHITE","BLUE","BLACK","RED","GREEN"):
                error(path,"unsupported color")
            return Node(op,Type.BOOL,(self.expect(sub(raw["object"],path+".object"),Type.OBJECT,path),),color)
        if op == "has_keyword":
            fields(raw, path, ("op", "object", "keyword"))
            keyword = raw["keyword"]
            if not isinstance(keyword, str) or keyword not in KEYWORDS:
                error(path, "unknown supported keyword")
            obj = self.expect(sub(raw["object"], path+".object"), Type.PERMANENT, path)
            return Node(op, Type.BOOL, (obj,), keyword)
        if op in ("has_type", "has_subtype"):
            key = "type" if op == "has_type" else "subtype"
            fields(raw, path, ("op", "object", key))
            label = raw[key]
            vocabulary = TYPES if op == "has_type" else self.subtypes
            if not isinstance(label, str) or label not in vocabulary:
                error(path, f"unknown {key}")
            return Node(op, Type.BOOL, (self.expect(sub(raw["object"], path+".object"), Type.OBJECT, path),), label)
        fields(raw, path, ("op", "args"))
        args = raw["args"]
        if not isinstance(args, list) or len(args) > 3:
            error(path, "expected up to three operands")
        if op not in SIGNATURES and op not in ("eq", "ne", "if"):
            error(path, f"unsupported expression {op}")
        nodes = tuple(sub(x, f"{path}.args[{i}]") for i, x in enumerate(args))
        if op in ("eq", "ne"):
            if len(nodes) != 2 or (nodes[0].type != nodes[1].type and not {nodes[0].type, nodes[1].type} <= OBJECT_TYPES):
                error(path, "equality requires two operands of one type")
            return Node(op, Type.BOOL, nodes)
        if op == "if":
            if len(nodes) != 3 or nodes[0].type != Type.BOOL or nodes[1].type != nodes[2].type:
                error(path, "conditional expression needs bool and two equal branch types")
            return Node(op, nodes[1].type, nodes)
        expected, result = SIGNATURES[op]
        if len(nodes) != len(expected) or not all(compatible(n.type, t) for n, t in zip(nodes, expected)):
            error(path, f"{op} expects {[x.value for x in expected]}")
        return Node(op, result, nodes)

    def selector(self, selector, env, path, depth, query_depth):
        fields(selector, path, ("zone", "bind", "where"))
        zone = selector["zone"]
        if not isinstance(zone, str) or (zone not in ZONES and not (zone=="TARGETS" and self.target=="object_range")):
            error(path+".zone", "unsupported query zone or target collection")
        scope = dict(env)
        kind = Type.PERMANENT if zone in ("BATTLEFIELD","TARGETS") else Type.OBJECT
        slot = self.alloc(selector["bind"], scope, path+".bind", kind)
        filt = self.expect(self.expr(selector["where"], scope, path+".where", depth+1, query_depth+1), Type.BOOL, path)
        return Node("select", Type.QUERY, (Node("query_bind", kind, value=slot), filt), zone), scope

    def object_effect(self, row, env, path, depth):
        op = row["do"]
        is_group = "select" in row
        selection = "select" if is_group else "object"
        extras = ("amount",) if op == "add_counters" else ("power", "toughness") if op == "modify_until_cleanup" else ()
        required = ("do", selection) + extras
        if not is_group:
            required += ("zone",)
        fields(row, path, required, ("grant_keywords",) if op == "modify_until_cleanup" else ())
        grants = row.get("grant_keywords", [])
        if not isinstance(grants, list) or any(not isinstance(k, str) or k not in KEYWORDS for k in grants) or len(set(grants)) != len(grants):
            error(path, "invalid keyword grant")
        if is_group:
            obj, _ = self.selector(row[selection], env, path+".select", depth, 0)
            zone = "BATTLEFIELD" if obj.value=="TARGETS" else obj.value
        else:
            zone = row["zone"]
            obj = self.expect(self.expr(row[selection], env, path+".object", depth+1), Type.OBJECT_REF, path)
        if not isinstance(zone, str) or zone not in ZONES:
            error(path, "unsupported object effect zone")
        if op in ("return_battlefield","return_battlefield_tapped") and zone not in ("GRAVEYARD","EXILE"):
            error(path,"entry move requires graveyard or exile")
        if op not in ("exile", "return_hand","return_battlefield","return_battlefield_tapped") and zone != "BATTLEFIELD":
            error(path, "operation requires battlefield")
        if op == "sacrifice" and is_group:
            error(path, "group sacrifice not admitted")
        values = tuple(self.expect(self.expr(row[k], env, path+"."+k, depth+1), Type.INT, path) for k in extras)
        # Both selector and scalar operands are evaluated before mutation. The
        # filter variable cannot escape, and amounts are uniform for the batch.
        spec = Node("object_operation", Type.UNIT, tuple(Node("keyword", Type.UNIT, value=k) for k in sorted(grants)), op)
        return Node("batch_effect" if is_group else "object_effect", Type.UNIT, (spec, obj, *values), zone)

    def layer_spec(self, row, env, path, depth):
        dynamic="selector" in row
        fields(row,path,("do","duration","changes","selector" if dynamic else "object"))
        if row["duration"]!="UNTIL_CLEANUP": error(path,"unsupported layer duration")
        changes=row["changes"]
        if not isinstance(changes,list) or not 1<=len(changes)<=16:
            error(path,"expected 1–16 layer changes")
        permanent_types=TYPES-{"INSTANT","SORCERY"}
        def unique_list(raw,allowed,at):
            if not isinstance(raw,list) or any(not isinstance(x,str) or x not in allowed for x in raw) or len(set(raw))!=len(raw):
                error(at,"invalid layer list")
            return sorted(raw)
        decoded=[]; tags=set(); deps=set(); controls=0
        layers={"KEYWORD","SET_PT","ADD_PT","MULTIPLY_PT","SWITCH_PT","CONTROL","SUPPRESS_ABILITIES","TYPE"}
        for change in changes:
            self.visit(path,depth+1)
            fields(change,path,("layer",),("power","toughness","grant","remove","tag","depends_on","add_types","remove_types"))
            layer=change["layer"]
            if not isinstance(layer,str) or layer not in layers: error(path,"unsupported layer")
            power,toughness=change.get("power",0),change.get("toughness",0)
            if any(type(x) is not int or not -32768<=x<=32767 for x in (power,toughness)): error(path,"layer value outside range")
            grant=unique_list(change.get("grant",[]),KEYWORDS,path)
            remove=unique_list(change.get("remove",[]),KEYWORDS,path)
            added=unique_list(change.get("add_types",[]),permanent_types,path)
            removed=unique_list(change.get("remove_types",[]),permanent_types,path)
            tag=change.get("tag",0); depends=change.get("depends_on",[])
            if type(tag) is not int or not 0<=tag<=32 or tag in tags: error(path,"invalid layer tag")
            if not isinstance(depends,list) or any(type(x) is not int or not 1<=x<=32 for x in depends) or len(set(depends))!=len(depends):
                error(path,"invalid layer dependency")
            if tag: tags.add(tag)
            deps.update(depends)
            if layer=="KEYWORD":
                if power or toughness or set(grant)&set(remove): error(path,"invalid keyword layer")
            elif grant or remove: error(path,"keyword change outside keyword layer")
            if layer=="TYPE":
                if power or toughness or set(added)&set(removed): error(path,"invalid type layer")
            elif added or removed: error(path,"type change outside type layer")
            if layer in ("SWITCH_PT","SUPPRESS_ABILITIES") and (power or toughness): error(path,"unexpected numeric layer value")
            if layer=="CONTROL":
                controls+=1
                if power not in (0,1) or toughness or controls>1: error(path,"invalid control layer")
            if layer=="MULTIPLY_PT" and not all(0<=x<=16 for x in (power,toughness)): error(path,"invalid P/T multiplier")
            attributes=[Node("power",Type.INT,value=power),Node("toughness",Type.INT,value=toughness),Node("tag",Type.INT,value=tag)]
            for key,items in (("grant",grant),("remove",remove),("add_types",added),("remove_types",removed),("depends_on",sorted(depends))):
                attributes.append(Node(key,Type.UNIT,tuple(Node("member",Type.UNIT,value=x) for x in items)))
            decoded.append(Node("layer_change",Type.UNIT,tuple(attributes),layer))
        if not deps<=tags: error(path,"unknown layer dependency")
        args=(Node("layer_program",Type.UNIT,tuple(decoded),row["duration"]),)
        if dynamic:
            selector=row["selector"]
            fields(selector,path,("required","excluded","controller"))
            req=unique_list(selector["required"],permanent_types,path)
            excl=unique_list(selector["excluded"],permanent_types,path)
            relation=selector["controller"]
            if relation not in ("ANY","OWN","OPPOSING") or set(req)&set(excl) or any(n.value!="TYPE" for n in decoded):
                error(path,"invalid dynamic type selector")
            args+=(Node("dynamic_layer_selector",Type.UNIT,tuple(Node(key,Type.UNIT,tuple(Node("member",Type.UNIT,value=v) for v in group))
                   for key,group in (("required",req),("excluded",excl))),relation),)
        else:
            args+=(self.expect(self.expr(row["object"],env,path+".object",depth+1),Type.OBJECT_REF,path),)
        return Node("apply_layers",Type.UNIT,args)

    def search_spec(self, raw, path):
        # Canonical semantic selection, not runtime masks or enum ordinals.
        defaults = {"kinds":[], "subtypes":[], "basic":False, "basic_or_subtype":False,
                    "minimum_mana_value":-1, "maximum_mana_value":-1, "minimum":0, "maximum":1,
                    "destination":"HAND", "reveal":False, "tapped":False, "optional":False,
                    "look_count":0, "remaining_destination":"ABSENT", "remaining_bottom_random":False,
                    "types_or_subtypes":False,"post_untap_minimum_lands":0}
        fields(raw,path,(),defaults)
        q={**defaults,**raw}
        for key, allowed in (("kinds",TYPES),("subtypes",self.subtypes)):
            values=q[key]
            if not isinstance(values,list) or any(not isinstance(v,str) or v not in allowed for v in values) or len(set(values))!=len(values):
                error(path,"invalid selection "+key)
        for key, default in defaults.items():
            value=q[key]
            if type(default) is bool and type(value) is not bool:
                error(path,"expected bool "+key)
            if type(default) is int and (type(value) is not int or not (-1 if "mana_value" in key else 0)<=value<=(255 if "mana_value" in key or key=="post_untap_minimum_lands" else 8)):
                error(path,"invalid selection bound "+key)
        if not 0<=q["minimum"]<=q["maximum"] or not q["maximum"]:
            error(path,"invalid selection cardinality")
        lo,hi=q["minimum_mana_value"],q["maximum_mana_value"]
        if lo>=0 and hi>=0 and lo>hi: error(path,"invalid mana value range")
        if q["basic"] and not q["kinds"]: q["kinds"]=["LAND"]
        if q["basic_or_subtype"] and not (q["basic"] and q["subtypes"]):
            error(path,"invalid basic-or-subtype selector")
        if q["types_or_subtypes"] and not (q["kinds"] and q["subtypes"] and not q["basic"] and q["look_count"]):
            error(path,"invalid type-or-subtype selector")
        if q["look_count"]:
            if q["optional"] or q["remaining_destination"] not in ("GRAVEYARD","EXILE","LIBRARY") or q["remaining_bottom_random"]!=(q["remaining_destination"]=="LIBRARY"):
                error(path,"unsupported prefix remainder disposition")
        elif q["remaining_destination"]!="ABSENT" or q["remaining_bottom_random"]:
            error(path,"full search must shuffle, without prefix remainder")
        d=q["destination"]
        if d not in ("HAND","GRAVEYARD","EXILE","BATTLEFIELD") and not (d=="LIBRARY" and q["look_count"] and q["maximum"]==1 and not q["remaining_bottom_random"] and not q["reveal"]):
            error(path,"unsupported selection destination")
        if (q["tapped"] and d!="BATTLEFIELD") or (d=="BATTLEFIELD" and q["kinds"]!=["LAND"]):
            error(path,"battlefield selection requires land-only filter")
        if q["post_untap_minimum_lands"] and (q["look_count"] or q["maximum"]!=1 or not q["tapped"] or d!="BATTLEFIELD"):
            error(path,"post-search untap requires one selected tapped battlefield land")
        # Each named field is a semantic graph node, preserving filter meaning.
        return Node("library_selection",Type.UNIT,tuple(
            Node(key,Type.UNIT,tuple(Node("symbol",Type.UNIT,value=v) for v in value)) if isinstance(value,list)
            else Node(key,Type.UNIT,value=value) for key,value in q.items() if key!="post_untap_minimum_lands" or value))

    def sequence(self, raw, env, path, depth=0):
        self.visit(path, depth)
        if not isinstance(raw, list):
            error(path, "expected statement list")
        if len(raw) > MAX_NODES:
            error(path, "too many statements")
        env = dict(env)
        out = []
        for i, row in enumerate(raw):
            at = f"{path}[{i}]"
            self.visit(at, depth+1)
            if not isinstance(row, dict):
                error(at, "expected statement object")
            if "let" in row:
                if "effect" in row:
                    fields(row,at,("let","effect"))
                    f=row["effect"]
                    fields(f,at+".effect",("op","player","amount","condition"))
                    if f["op"] not in ("draw","lose_life"):error(at,"unsupported result-producing effect")
                    expr=Node("effect_result",Type.INT,(
                        self.expect(self.expr(f["player"],env,at+".player",depth+1),Type.PLAYER,at),
                        self.expect(self.expr(f["amount"],env,at+".amount",depth+1),Type.INT,at),
                        self.expect(self.expr(f["condition"],env,at+".condition",depth+1),Type.BOOL,at)),f["op"])
                else:
                    fields(row, at, ("let", "value"))
                    expr = self.expr(row["value"], env, at+".value", depth+1)
                slot = self.alloc(row["let"], env, at+".let", expr.type)
                out.append(Node("let", Type.UNIT, (expr,), slot))
            elif "choose" in row:
                fields(row,at,("choose","player"))
                player=self.expect(self.expr(row["player"],env,at+".player",depth+1),Type.PLAYER,at)
                slot=self.alloc(row["choose"],env,at+".choose",Type.BOOL)
                out.append(Node("choose_binary",Type.UNIT,(player,),slot))
            elif "if" in row:
                fields(row, at, ("if", "then"), ("else",))
                condition = self.expect(self.expr(row["if"], env, at+".if", depth+1), Type.BOOL, at)
                out.append(Node("branch", Type.UNIT, (condition, self.sequence(row["then"], env, at+".then", depth+1),
                    self.sequence(row.get("else", []), env, at+".else", depth+1))))
            elif "do" in row:
                if isinstance(row["do"], str) and row["do"] in OBJECT_EFFECTS:
                    out.append(self.object_effect(row, env, at, depth+1))
                    continue
                if row["do"] == "apply_layers":
                    out.append(self.layer_spec(row,env,at,depth+1))
                    continue
                if row["do"] == "damage":
                    selected = "select" in row
                    key = "select" if selected else "recipient"
                    fields(row, at, ("do", key, "amount"), ("from",))
                    if selected:
                        receiver, _ = self.selector(row[key], env, at+".select", depth+1, 0)
                        if receiver.value not in ("BATTLEFIELD","TARGETS"):
                            error(at, "damage requires battlefield selection")
                    else:
                        receiver = self.expr(row[key], env, at+".recipient", depth+1)
                        if receiver.type not in OBJECT_TYPES | {Type.PLAYER, Type.DAMAGEABLE}:
                            error(at, "damage requires player or creature reference")
                    amount = self.expect(self.expr(row["amount"], env, at+".amount", depth+1), Type.INT, at)
                    args=(receiver,amount)
                    if "from" in row:
                        args+=(self.expect(self.expr(row["from"],env,at+".from",depth+1),Type.OBJECT_REF,at),)
                    out.append(Node("batch_damage" if selected else "damage", Type.UNIT, args))
                    continue
                if row["do"] == "counter_spell":
                    fields(row, at, ("do", "spell"))
                    spell = self.expect(self.expr(row["spell"], env, at+".spell", depth+1), Type.SPELL, at)
                    out.append(Node("counter_spell", Type.UNIT, (spell,)))
                    continue
                if row["do"] == "fight":
                    fields(row, at, ("do", "first", "second"))
                    args = tuple(self.expect(self.expr(row[k], env, at+"."+k, depth+1), Type.OBJECT_REF, at) for k in ("first","second"))
                    out.append(Node("fight", Type.UNIT, args))
                    continue
                if row["do"] == "search_library":
                    fields(row,at,("do","player","selection"))
                    player=self.expect(self.expr(row["player"],env,at+".player",depth+1),Type.PLAYER,at)
                    spec=self.search_spec(row["selection"],at+".selection")
                    out.append(Node("search_library",Type.UNIT,(player,spec)))
                    continue
                if row["do"] == "create_tokens":
                    fields(row, at, ("do", "player", "amount", "token"),("attacking","delay"))
                    token = row["token"]
                    if not isinstance(token, str) or token not in self.tokens:
                        error(at, "unlinked token identity")
                    player = self.expect(self.expr(row["player"], env, at+".player", depth+1), Type.PLAYER, at)
                    amount = self.expect(self.expr(row["amount"], env, at+".amount", depth+1), Type.INT, at)
                    args=(player,amount)
                    if "attacking" in row:
                        defender=self.expect(self.expr(row["attacking"],env,at+".attacking",depth+1),Type.PLAYER,at)
                        args+=(Node("attacking_defender",Type.PLAYER,(defender,)),)
                    if "delay" in row:
                        delay=row["delay"]
                        if delay not in ("SACRIFICE","EXILE"): error(at,"unsupported delayed move")
                        args+=(Node("next_end_step",Type.UNIT,value=delay),)
                    out.append(Node("create_tokens",Type.UNIT,args,token))
                    continue
                fields(row, at, ("do", "player", "amount"))
                if not isinstance(row["do"], str) or row["do"] not in EFFECTS | CHOICES:
                    error(at, "unsupported operation")
                player = self.expect(self.expr(row["player"], env, at+".player", depth+1), Type.PLAYER, at)
                amount = self.expect(self.expr(row["amount"], env, at+".amount", depth+1), Type.INT, at)
                if row["do"] in ("scry", "surveil") and (amount.op != "literal" or not 1 <= amount.value <= 4):
                    error(at, "look choice requires a literal count from 1 to 4")
                out.append(Node("choice" if row["do"] in CHOICES else "effect", Type.UNIT, (player, amount), row["do"]))
            else:
                error(at, "unknown statement")
        return Node("sequence", Type.UNIT, tuple(out))


def decode_module(raw, *, subtypes=(), tokens=()):
    fields(raw, "$", ("schema_version", "abilities"))
    if type(raw["schema_version"]) is not int or raw["schema_version"] != SCHEMA_VERSION:
        error("$", "expected ability module schema 10")
    if not isinstance(raw["abilities"], list) or not raw["abilities"]:
        error("$.abilities", "expected nonempty ability list")
    result, seen = [], set()
    for i, row in enumerate(raw["abilities"]):
        at = f"$.abilities[{i}]"
        fields(row, at, ("id", "program"), ("target","event","second_target"))
        name = identifier(row["id"], at+".id")
        if name in seen:
            error(at, "duplicate definition")
        seen.add(name)
        target = row.get("target", "none")
        if target not in ("none", "object", "player", "damageable", "spell","optional_object","object_range"):
            error(at, "unsupported required target binding")
        event = row.get("event", "none")
        if event not in ("none", "object", "player"):
            error(at, "unsupported event-subject binding")
        second=row.get("second_target","none")
        if second not in ("none","object","optional_object") or (second!="none" and target!="object"):
            error(at,"unsupported second target binding")
        decoder = Decoder(subtypes, tokens, target, event, second)
        body = decoder.sequence(row["program"], {}, at+".program")
        result.append(Program(name, body, decoder.next_slot, target, event, second))
    return tuple(result)
