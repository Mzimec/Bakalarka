"""Conservative migration of decoded schema-9 *bodies* to R1 source.

The owning spell, trigger, activation, costs, and legal-action semantics remain
outside this adapter. Reject unhandled operands instead of dropping them.
The audit is evidence of body translation, not permission to install cards.
"""
from dataclasses import fields
from functools import reduce

from catalog_compiler import ir
from .semantic import decode_module, KEYWORDS
from .bytecode import compile_program
from .graph import semantic_graph


class Unsupported(ValueError):
    pass


def ref(name):
    return {"ref": name}


def op(name, *args):
    return {"op": name, "args": list(args)}


def merge(name, args, identity):
    return reduce(lambda a, b: op(name, a, b), args, identity)


CONTROLLER = ref("controller")
OPPONENT = op("opponent", CONTROLLER)


class Translator:
    def __init__(self):
        self.counter = 0
        self.target = None
        self.binding = "none"
        self.event = "none"
        self.second_binding="none"
        self.bound_slot="target"
        self.payment_bonus=False

    def name(self, prefix):
        self.counter += 1
        return f"{prefix}_{self.counter}"

    def count(self, q):
        if q is None or q.zone.name not in ("BATTLEFIELD", "GRAVEYARD", "EXILE"):
            raise Unsupported("query zone")
        if (q.has_counter or q.attacking) and q.zone.name != "BATTLEFIELD":
            raise Unsupported("query characteristic outside battlefield")
        if any(c.name=="COLORLESS" for c in q.colors):
            raise Unsupported("colorless query")
        bind = self.name("object")
        obj = ref(bind)
        conditions = []
        if q.relation is not ir.RecipientController.ANY:
            relation = CONTROLLER if q.relation is ir.RecipientController.OWN else OPPONENT
            conditions.append(op("eq", op("controller_of" if q.zone.name == "BATTLEFIELD" else "owner", obj), relation))

        def type_test(t):
            return {"op":"has_type", "object":obj, "type":t.name}

        if q.kinds:
            conditions.append(merge("or", [type_test(t) for t in q.kinds], False))
        if q.excluded_kinds:
            conditions.append(op("not", merge("or", [type_test(t) for t in q.excluded_kinds], False)))
        if q.subtype:
            conditions.append({"op":"has_subtype", "object":obj, "subtype":q.subtype.name})
        if q.any_subtypes:
            conditions.append(merge("or",[{"op":"has_subtype","object":obj,"subtype":v.name} for v in q.any_subtypes],False))
        if q.minimum_power is not None:
            conditions.extend((type_test(ir.CardType.CREATURE), op("ge", op("power", obj), q.minimum_power)))
        if q.token is not None:
            conditions.append(op("eq", op("token", obj), q.token))
        if q.colors:
            conditions.append(merge("or",[{"op":"has_color","object":obj,"color":c.name} for c in q.colors],False))
        if q.has_counter:
            conditions.append(op("gt",op("counters",obj),0))
        if q.attacking:
            conditions.append(op("attacking",obj))
        if q.exclude_source:
            conditions.append(op("ne", obj, ref("source")))
        return {"op":"count", "select":{"zone":q.zone.name, "bind":bind, "where":merge("and", conditions, True)}}

    def predicate(self, p):
        if p.op is ir.PredicateOp.NEGATE:
            return op("not", self.predicate(p.children[0]))
        if p.op is not ir.PredicateOp.COMPARE:
            return merge("and" if p.op is ir.PredicateOp.ALL else "or",
                         [self.predicate(child) for child in p.children], p.op is ir.PredicateOp.ALL)
        field = p.field.name
        if field == "TARGET_LIFE":
            if self.binding != "player": raise Unsupported("player target required")
            value = op("life", ref("target"))
            return op({"EQUAL":"eq","AT_LEAST":"ge","AT_MOST":"le"}[p.comparison.name],value,p.value)
        if field == "TARGET_POWER":
            if self.binding not in ("object","optional_object"): raise Unsupported("object target required")
            name=self.name("live")
            return {"op":"if_live","object":ref("target"),"zone":"BATTLEFIELD","bind":name,
                    "then":op({"EQUAL":"eq","AT_LEAST":"ge","AT_MOST":"le"}[p.comparison.name],op("power",ref(name)),p.value),
                    "else":False}
        if field == "SCALAR_RESULT":
            value=ref(f"result_{p.result_slot}")
        elif field in ("CARD_COUNT","CARD_POWER_SUM"):
            value = self.count(p.count)
            if field=="CARD_POWER_SUM":
                value["op"]="sum"
                value["value"]=op("power",ref(value["select"]["bind"]))
        elif field in ("CONTROLLER_LIFE", "OPPONENT_LIFE"):
            value = op("life", CONTROLLER if field == "CONTROLLER_LIFE" else OPPONENT)
        elif field in ("CONTROLLER_LIFE_GAINED_AMOUNT","CONTROLLER_LIFE_LOST_AMOUNT",
                       "OPPONENT_LIFE_GAINED_AMOUNT","OPPONENT_LIFE_LOST_AMOUNT"):
            value=op("life_gained" if "GAINED" in field else "life_lost",
                     CONTROLLER if field.startswith("CONTROLLER_") else OPPONENT)
        else:
            flag = {
                "CONTROLLER_TURN": op("eq", CONTROLLER, ref("active_player")),
                "OPPONENT_LOST_LIFE": op("gt", op("life_lost", OPPONENT), 0),
                "CONTROLLER_ATTACKED": op("gt", op("attack_groups", CONTROLLER), 0),
                "CREATURE_DIED": op("gt", op("creatures_died"), 0),
                "CONTROLLER_LIFE_CHANGED": op("or", op("gt", op("life_gained", CONTROLLER), 0),
                                               op("gt", op("life_lost", CONTROLLER), 0)),
                "CONTROLLER_CAST_SPELL": op("gt", op("spells_cast", CONTROLLER), 0),
            }.get(field)
            if flag is None:
                raise Unsupported("predicate " + field)
            value = op("if", flag, 1, 0)
        return op({"EQUAL":"eq", "AT_LEAST":"ge", "AT_MOST":"le"}[p.comparison.name], value, p.value)

    def scalar(self, e):
        if e.kind in ("count","distinct_mana_values"):
            value = self.count(e.count)
            if e.kind=="distinct_mana_values":
                value["op"]="distinct_count"
                value["value"]=op("mana_value",ref(value["select"]["bind"]))
        elif e.kind in ("source_power","source_counters","target_power","target_toughness"):
            name=self.bound_slot if e.kind.startswith("target_") else "source"
            prop="counters" if e.kind=="source_counters" else "toughness" if e.kind=="target_toughness" else "power"
            if name!="source" and self.binding not in ("object","optional_object"):
                raise Unsupported("object target required")
            value={"op":"if_live","object":ref(name),"zone":"BATTLEFIELD","bind":self.name("live"),
                   "then":None,"else":0}
            value["then"]=op(prop,ref(value["bind"]))
        elif e.kind == "payment_x":
            value = op("payment_x")
        elif e.kind == "result":
            value = ref(f"result_{e.slot}")
        elif e.kind == "conditional":
            value = op("if", self.predicate(e.condition), e.when_true, e.when_false)
        else:
            raise Unsupported("scalar " + e.kind)
        if e.minimum_zero:
            value = op("max", 0, value)
        return op("mul", e.multiplier, value) if e.multiplier != 1 else value

    def group_selector(self, g):
        bind = self.name("member")
        obj = ref(bind)
        cond = [{"op":"has_type", "object":obj, "type":"CREATURE"}]
        if g:
            if g.unless_controls:
                raise Unsupported("group characteristic or timing")
            if g.same_definition:
                cond.append(op("same_as_source",obj))
            if g.attacking:
                cond.append(op("attacking",obj))
            if g.declared_attackers_only:
                cond.append(op("declared_attacker",obj))
            if g.bound_player:
                if self.event == "player":
                    recipient=ref("event_subject")
                elif self.binding=="player":
                    recipient=ref("target")
                else:
                    raise Unsupported("group player binding")
            else:
                recipient = {ir.RecipientController.ANY:None, ir.RecipientController.OWN:CONTROLLER,
                             ir.RecipientController.OPPOSING:OPPONENT}[g.controller]
            if recipient is not None:
                cond.append(op("eq", op("controller_of", obj), recipient))
            for keyword in (*g.required_keywords, *g.excluded_keywords):
                if keyword not in KEYWORDS:
                    raise Unsupported("group keyword " + keyword)
                test = {"op":"has_keyword", "object":obj, "keyword":keyword}
                cond.append(op("not", test) if keyword in g.excluded_keywords else test)
            if g.subtype:
                cond.append({"op":"has_subtype", "object":obj, "subtype":g.subtype.name})
            if g.exclude_source:
                cond.append(op("ne", obj, ref("source")))
            for prop in ("power", "toughness"):
                for bound, compare in (("minimum_", "ge"), ("maximum_", "le")):
                    value = getattr(g, bound+prop)
                    if value is not None:
                        cond.append(op(compare, op(prop,obj), value))
        return {"zone":"BATTLEFIELD", "bind":bind, "where":merge("and",cond,True)}

    def command(self, c):
        allowed = {"op", "amount", "player", "condition", "amount_expr", "result_slot", "use_second_target"}
        grouped = {ir.Op.TAP_GROUP:"tap", ir.Op.UNTAP_GROUP:"untap", ir.Op.COUNTER_GROUP:"add_counters",
                   ir.Op.DESTROY_GROUP:"destroy", ir.Op.DESTROY_ALL_CREATURES:"destroy", ir.Op.MODIFY_GROUP:"modify_until_cleanup"}
        objects = {ir.Op.TAP:"tap", ir.Op.UNTAP:"untap", ir.Op.PLUS_COUNTER:"add_counters", ir.Op.DESTROY:"destroy",
                   ir.Op.RETURN_TO_HAND:"return_hand", ir.Op.EXILE:"exile", ir.Op.ADJUST_STATS:"modify_until_cleanup",
                   ir.Op.RETURN_CREATURE_TO_BATTLEFIELD:"return_battlefield", ir.Op.RETURN_BATTLEFIELD_SOURCE:"return_hand", ir.Op.RETURN_SELF:"return_hand", ir.Op.SACRIFICE_SOURCE:"sacrifice"}
        modifies = c.op in (ir.Op.ADJUST_STATS, ir.Op.MODIFY_GROUP, ir.Op.MODIFY_EVENT_CREATURE,ir.Op.MODIFY_SELF_BY_LAND_COUNT,ir.Op.MODIFY_TARGET_BY_GRAVEYARD_COUNT)
        if modifies:
            if c.duration is not ir.Duration.UNTIL_CLEANUP:
                raise Unsupported("stat modifier duration")
            allowed.update(("duration", "toughness", "toughness_expr", "grant_keywords"))
        if c.op in grouped or c.op is ir.Op.DAMAGE_GROUP:
            allowed.add("group")
        if c.op is ir.Op.GAIN_LIFE:
            allowed.add("source_amount")
        if c.op is ir.Op.DAMAGE:
            allowed.add("adds_x")
        if c.op is ir.Op.APPLY_LAYERS:
            allowed.update(("duration","layers","type_selector"))
        if c.op in (ir.Op.CREATE_TOKENS,ir.Op.CREATE_ATTACKING_TOKENS,ir.Op.CREATE_TOKENS_FROM_GRAVEYARD_COUNT,ir.Op.COUNTER_OR_TOKEN):
            allowed.add("token")
        if c.op is ir.Op.CREATE_ATTACKING_TOKENS:
            allowed.add("delay")
        if c.op is ir.Op.SEARCH_LIBRARY:
            allowed.add("search")
        defaults = ir.Command(c.op)
        for f in fields(c):
            if f.name not in allowed and getattr(c, f.name) != getattr(defaults, f.name):
                raise Unsupported("command operand " + f.name)
        amount = self.scalar(c.amount_expr) if c.amount_expr else c.amount
        if c.adds_x:
            if c.amount_expr: raise Unsupported("conflicting X amount")
            amount=op("add",amount,op("payment_x"))
        if self.payment_bonus:
            if c.op not in (ir.Op.DAMAGE,ir.Op.ADJUST_STATS) or c.amount_expr or c.toughness_expr:
                raise Unsupported("payment-dependent program")
            amount=op("add",amount,op("payment_bonus"))
        if c.source_amount:
            if c.amount_expr or c.amount:
                raise Unsupported("conflicting source amount")
            amount=op("max",0,op("source_"+c.source_amount.name.lower()+"_lki"))
        if c.op is ir.Op.STORE_SCALAR:
            if c.condition or c.player or c.result_slot < 0:
                raise Unsupported("conditional or invalid scalar store")
            return [{"let":f"result_{c.result_slot}", "value":amount}]
        if c.result_slot != -1 and c.op not in ir.SCALAR_RESULT_OPS:
            raise Unsupported("unexpected scalar result slot")
        if c.op in (ir.Op.DAMAGE,ir.Op.DAMAGE_EVENT_SUBJECT,ir.Op.DAMAGE_GROUP):
            if c.op is ir.Op.DAMAGE_GROUP:
                if c.player is not None: raise Unsupported("group player operand")
                group=c.group
                guard=None
                if group and group.unless_controls:
                    # Legacy group guard applies to the whole selected player set.
                    from dataclasses import replace
                    selection=self.group_selector(replace(group, unless_controls=None, subtype=group.unless_controls,
                        excluded_keywords=(),required_keywords=(),exclude_source=False,minimum_power=None,maximum_power=None,
                        minimum_toughness=None,maximum_toughness=None,same_definition=False,attacking=False,
                        declared_attackers_only=False,skip_next_untap=False))
                    guard=op("eq",{"op":"count","select":selection},0)
                    group=replace(group,unless_controls=None)
                rows=[{"do":"damage","select":self.group_selector(group),"amount":amount}]
                if guard: rows=[{"if":guard,"then":rows}]
            else:
                if c.op is ir.Op.DAMAGE_EVENT_SUBJECT:
                    if self.event!="player" or c.player is not None: raise Unsupported("damage event recipient")
                    recipient=ref("event_subject")
                elif c.player is None:
                    if self.binding not in ("player","object","damageable"): raise Unsupported("damage recipient")
                    recipient=ref("target")
                else:
                    recipients={ir.PlayerRecipient.CONTROLLER:CONTROLLER,ir.PlayerRecipient.OPPONENT:OPPONENT,
                                ir.PlayerRecipient.ACTIVE_PLAYER:ref("active_player")}
                    if self.binding=="player": recipients[ir.PlayerRecipient.BOUND_PLAYER]=ref("target")
                    if c.player not in recipients: raise Unsupported("damage recipient")
                    recipient=recipients[c.player]
                rows=[{"do":"damage","recipient":recipient,"amount":amount}]
        elif c.op is ir.Op.COUNTER:
            if self.binding!="spell" or c.player is not None or c.amount or c.amount_expr:
                raise Unsupported("counter spell operands")
            rows=[{"do":"counter_spell","spell":ref("target")}]
        elif c.op is ir.Op.DAMAGE_BY_LAND_COUNT:
            if self.binding!="player" or c.player is not None or c.amount or c.amount_expr:
                raise Unsupported("land-dependent damage operands")
            rows=[{"do":"damage","recipient":ref("target"),"amount":op("land_count_by_source_color",CONTROLLER)}]
        elif c.op is ir.Op.FIGHT_BETWEEN_TARGETS:
            if self.binding!="object" or self.second_binding not in ("object","optional_object") or c.player is not None or c.amount or c.amount_expr:
                raise Unsupported("two object fight bindings")
            rows=[{"do":"fight","first":ref("target"),"second":ref("second_target")}]
        elif c.op is ir.Op.CREATURE_DEALS_DAMAGE:
            if self.binding!="object" or self.second_binding not in ("object","optional_object") or c.player is not None or c.amount_expr:
                raise Unsupported("two object damage bindings")
            name=self.name("live")
            scaled={"op":"if_live","object":ref("target"),"zone":"BATTLEFIELD","bind":name,
                    "then":op("mul",max(1,c.amount),op("power",ref(name))),"else":0}
            rows=[{"do":"damage","from":ref("target"),"recipient":ref("second_target"),"amount":scaled}]
        elif c.op is ir.Op.APPLY_LAYERS:
            if c.duration is not ir.Duration.UNTIL_CLEANUP or c.amount or c.amount_expr or c.player:
                raise Unsupported("layer duration or operands")
            changes=[]
            for change in c.layers:
                values={}
                for f in fields(change):
                    v=getattr(change,f.name)
                    if f.name=="layer": v=v.name
                    elif isinstance(v,tuple): v=[x.name if hasattr(x,"name") else x for x in v]
                    values[f.name]=v
                changes.append(values)
            row={"do":"apply_layers","duration":c.duration.name,"changes":changes}
            if c.type_selector:
                if self.target is not None: raise Unsupported("dynamic layer target")
                q=c.type_selector
                row["selector"]={"required":[v.name for v in q.required],"excluded":[v.name for v in q.excluded],"controller":q.controller.name}
            elif self.binding in ("object","optional_object"):
                row["object"]=ref("target")
            else:
                raise Unsupported("layer object binding")
            rows=[row]
        elif c.op is ir.Op.FIGHT_TARGET:
            if self.binding not in ("object","optional_object") or c.player is not None or c.amount or c.amount_expr:
                raise Unsupported("fight operands")
            rows=[{"do":"fight","first":ref("source"),"second":ref("target")}]
        elif c.op is ir.Op.MODIFY_EVENT_CREATURE:
            if self.event!="object" or c.player is not None:
                raise Unsupported("event creature binding")
            row={"do":"modify_until_cleanup","object":ref("event_subject"),"zone":"BATTLEFIELD",
                 "power":amount,"toughness":self.scalar(c.toughness_expr) if c.toughness_expr else c.toughness}
            if c.grant_keywords: row["grant_keywords"]=list(c.grant_keywords)
            rows=[row]
        elif c.op in (ir.Op.MODIFY_SELF_BY_LAND_COUNT,ir.Op.MODIFY_TARGET_BY_GRAVEYARD_COUNT):
            if c.player or c.grant_keywords or c.amount_expr or c.toughness_expr:
                raise Unsupported("scaled modifier operands")
            if c.op is ir.Op.MODIFY_TARGET_BY_GRAVEYARD_COUNT:
                if self.binding not in ("object","optional_object"): raise Unsupported("object target required")
                bind=self.name("member")
                count={"op":"count","select":{"zone":"GRAVEYARD","bind":bind,"where":op("and",op("eq",op("owner",ref(bind)),CONTROLLER),op("same_as_source",ref(bind)))}}
                coef=op("add",1,count)
                recipient=ref("target")
            else:
                bind=self.name("member")
                coef={"op":"count","select":{"zone":"BATTLEFIELD","bind":bind,"where":op("and",op("eq",op("controller_of",ref(bind)),CONTROLLER),{"op":"has_type","object":ref(bind),"type":"LAND"})}}
                recipient=ref("source")
            rows=[{"do":"modify_until_cleanup","object":recipient,"zone":"BATTLEFIELD","power":op("mul",amount,coef),"toughness":op("mul",c.toughness,coef)}]
        elif c.op is ir.Op.RETURN_DEAD_SOURCE:
            rows=[{"do":"return_hand","object":{"op":"moved_to","object":ref("source"),"zone":"GRAVEYARD"},"zone":"GRAVEYARD"}]
        elif c.op is ir.Op.RETURN_LANDS:
            bind=self.name("land")
            rows=[{"do":"return_battlefield_tapped","select":{"zone":"GRAVEYARD","bind":bind,"where":op("and",op("eq",op("owner",ref(bind)),CONTROLLER),{"op":"has_type","object":ref(bind),"type":"LAND"})}}]
        elif c.op is ir.Op.TAP_ATTACHED:
            rows=[{"do":"tap","object":op("attached_to",ref("source")),"zone":"BATTLEFIELD"}]
        elif c.op in objects or c.op in grouped or c.op is ir.Op.COUNTER_AND_UNTAP:
            if c.player is not None:
                raise Unsupported("object player operand")
            if c.op in grouped:
                operation=grouped[c.op]
                if c.group and c.group.skip_next_untap:
                    if c.op!=ir.Op.TAP_GROUP: raise Unsupported("group timing")
                    operation="tap_skip_untap"
                row = {"do":operation, "select":self.group_selector(c.group)}
            else:
                source_ops = (ir.Op.RETURN_BATTLEFIELD_SOURCE,ir.Op.RETURN_SELF,ir.Op.SACRIFICE_SOURCE)
                bind = "source" if self.target is None or c.op in source_ops else self.bound_slot
                if bind != "source" and self.binding not in ("object","optional_object","object_range"):
                    raise Unsupported("object target required")
                if bind == "source" and c.op in (ir.Op.DESTROY, ir.Op.EXILE, ir.Op.RETURN_TO_HAND, ir.Op.COUNTER_AND_UNTAP):
                    raise Unsupported("object target required")
                zone = "GRAVEYARD" if c.op is ir.Op.RETURN_SELF or (bind != "source" and self.target is ir.Target.GRAVEYARD_CARD) else "BATTLEFIELD"
                row = {"do":"add_counters" if c.op is ir.Op.COUNTER_AND_UNTAP else objects[c.op], "object":ref(bind), "zone":zone}
            if row["do"] == "add_counters":
                row["amount"] = amount
            elif row["do"] == "modify_until_cleanup":
                row["power"] = amount
                row["toughness"] = self.scalar(c.toughness_expr) if c.toughness_expr else c.toughness
                if c.grant_keywords:
                    row["grant_keywords"] = list(c.grant_keywords)
            if c.op not in grouped and self.binding=="object_range":
                if c.op is not ir.Op.ADJUST_STATS or c.condition: raise Unsupported("target range operation")
                row.pop("object");row.pop("zone")
                row["select"]={"zone":"TARGETS","bind":self.name("selected"),"where":True}
            rows = [row]
            if c.op is ir.Op.COUNTER_AND_UNTAP:
                rows.append({"do":"untap", "object":row["object"], "zone":row["zone"]})
        elif c.op in (ir.Op.CREATE_TOKENS,ir.Op.CREATE_ATTACKING_TOKENS,ir.Op.CREATE_TOKENS_FROM_GRAVEYARD_COUNT,ir.Op.COUNTER_OR_TOKEN):
            if c.player is not None:
                raise Unsupported("token recipient")
            token = c.token.name.lower()+"_token" if isinstance(c.token,ir.TokenKind) else c.token.id if isinstance(c.token,ir.TokenReference) else None
            if not token:
                raise Unsupported("unlinked token identity")
            row={"do":"create_tokens","token":token,"player":CONTROLLER,"amount":amount}
            if c.op is ir.Op.CREATE_ATTACKING_TOKENS:
                if self.event!="player": raise Unsupported("attacking token defender")
                row["attacking"]=ref("event_subject")
                if c.delay: row["delay"]=c.delay
            if c.op is ir.Op.CREATE_TOKENS_FROM_GRAVEYARD_COUNT:
                name=self.name("member")
                row["amount"]=op("add",amount,{"op":"count","select":{"zone":"GRAVEYARD","bind":name,"where":op("and",op("eq",op("owner",ref(name)),CONTROLLER),op("same_as_source",ref(name)))}})
            rows=[row]
            if c.op is ir.Op.COUNTER_OR_TOKEN:
                if self.target is not None or c.amount_expr: raise Unsupported("counter or token operands")
                row["amount"]=1
                name=self.name("choice")
                rows=[{"if":{"op":"in_zone","object":ref("source"),"zone":"BATTLEFIELD"},
                       "then":[{"choose":name,"player":CONTROLLER},
                               {"if":ref(name),"then":[{"do":"add_counters","object":ref("source"),"zone":"BATTLEFIELD","amount":amount}],"else":[row]}],
                       "else":[row]}]
        elif c.op is ir.Op.DRAIN_LIFE:
            rows = [{"do":"lose_life", "player":OPPONENT, "amount":amount}, {"do":"gain_life", "player":CONTROLLER, "amount":amount}]
            if c.amount_expr:
                raise Unsupported("dynamic drain amount")
        elif c.op is ir.Op.SEARCH_LIBRARY:
            if c.search is None or c.player is not None or c.amount_expr:
                raise Unsupported("library selection operands")
            q={f.name:getattr(c.search,f.name) for f in fields(c.search)}
            for key in ("kinds","subtypes"):
                q[key]=[v.name for v in q[key]]
            rows=[{"do":"search_library","player":CONTROLLER,"selection":q}]
        elif c.op is ir.Op.FORCE_SACRIFICE:
            if self.event!="player" or c.player is not None: raise Unsupported("sacrifice event recipient")
            rows=[{"do":"force_sacrifice","player":ref("event_subject"),"amount":amount}]
        elif c.op in (ir.Op.SCRY, ir.Op.SURVEIL, ir.Op.DISCARD, ir.Op.FORCE_DISCARD):
            recipient = c.player or (ir.PlayerRecipient.OPPONENT if c.op is ir.Op.FORCE_DISCARD else ir.PlayerRecipient.CONTROLLER)
            recipients = {ir.PlayerRecipient.CONTROLLER:CONTROLLER, ir.PlayerRecipient.OPPONENT:OPPONENT}
            if recipient not in recipients:
                raise Unsupported("choice recipient")
            if c.op in (ir.Op.SCRY, ir.Op.SURVEIL) and c.amount_expr:
                raise Unsupported("dynamic library look count")
            rows = [{"do":"discard" if c.op is ir.Op.FORCE_DISCARD else c.op.name.lower(),
                     "player":recipients[recipient], "amount":amount}]
        elif c.op in ir.PLAYER_OPS or c.op is ir.Op.BOTH_LOSE_LIFE:
            player = ir.PlayerRecipient.BOTH if c.op is ir.Op.BOTH_LOSE_LIFE else c.player or (
                ir.PlayerRecipient.BOUND_PLAYER if c.op is ir.Op.DRAW and self.target is ir.Target.PLAYER else ir.PlayerRecipient.CONTROLLER)
            recipients = {
                ir.PlayerRecipient.CONTROLLER:CONTROLLER, ir.PlayerRecipient.OPPONENT:OPPONENT,
                ir.PlayerRecipient.ACTIVE_PLAYER:ref("active_player"), ir.PlayerRecipient.BOTH:None,
            }
            if self.binding == "player":
                recipients[ir.PlayerRecipient.BOUND_PLAYER] = ref("target")
            if player not in recipients:
                raise Unsupported("bound player")
            effect = "lose_life" if c.op is ir.Op.BOTH_LOSE_LIFE else c.op.name.lower()
            if c.result_slot!=-1:
                if player is ir.PlayerRecipient.BOTH:raise Unsupported("multi-player effect result")
                return [{"let":f"result_{c.result_slot}","effect":{"op":effect,"player":recipients[player],"amount":amount,
                          "condition":self.predicate(c.condition) if c.condition else True}}]
            if player is ir.PlayerRecipient.BOTH:
                name = self.name("amount")
                rows = [{"let":name, "value":amount}] + [
                    {"do":effect, "player":who, "amount":ref(name)}
                    for who in (ref("active_player"), op("opponent", ref("active_player")))]
            else:
                rows = [{"do":effect, "player":recipients[player], "amount":amount}]
        else:
            raise Unsupported("operation " + c.op.name)
        return [{"if":self.predicate(c.condition), "then":rows}] if c.condition else rows

    def body(self, program, *, role="spell"):
        try:
            ir.validate_scalar_program(program, role)
        except ValueError as exc:
            raise Unsupported(str(exc)) from exc
        if program.second_target is not None:
            if program.target is not ir.Target.CREATURE or program.second_target is not ir.Target.CREATURE or program.target_optional or program.target_range is not None:
                raise Unsupported("target cardinality or optional binding")
            self.second_binding="optional_object" if program.second_target_optional else "object"
        if program.target_range is not None and (program.target is not ir.Target.CREATURE or len(program.commands)!=1
                or program.commands[0].op is not ir.Op.ADJUST_STATS):
            raise Unsupported("target range operation")
        self.target = program.target
        if self.target is ir.Target.PLAYER:
            self.binding = "player"
        elif self.target in (ir.Target.CREATURE, ir.Target.ARTIFACT, ir.Target.ENCHANTMENT, ir.Target.BATTLEFIELD_PERMANENT, ir.Target.GRAVEYARD_CARD):
            self.binding = "object"
        elif self.target is ir.Target.ANY_DAMAGEABLE:
            self.binding="damageable"
        elif self.target is ir.Target.SPELL:
            self.binding="spell"
        elif self.target is not None:
            raise Unsupported("target union or stack binding")
        if program.target_optional:
            if self.binding!="object": raise Unsupported("optional nonobject binding")
            self.binding="optional_object"
        if program.target_range is not None: self.binding="object_range"
        rows=[]
        for c in program.commands:
            self.bound_slot="second_target" if c.use_second_target else "target"
            if c.use_second_target and self.second_binding not in ("object","optional_object"):raise Unsupported("unbound second target")
            rows.extend(self.command(c))
        self.bound_slot="target"
        return rows


def bodies(card):
    """Report each executable body individually; do not conflate with card coverage."""
    if card.program is not None:
        payment = bool(card.kicker or any(p.effect_bonus for p in card.payment_options))
        yield "spell", card.program, "payment-dependent program" if payment and len(card.program.commands)!=1 else None
    for i, mode in enumerate(card.modes):
        yield f"mode_{i}", mode.program, None
    for i, ability in enumerate(card.triggers):
        yield f"trigger_{i}", ability.program, None
    for i, ability in enumerate(card.activations):
        yield f"activation_{i}", ability.program, "payment-dependent program" if any(p.effect_bonus for p in ability.payment_options) and len(ability.program.commands)!=1 else None


def audit(cards, subtypes, *, known_tokens=()):
    from collections import Counter
    rows, translated, reason_counts = [], [], Counter()
    tokens = {c.id for c in cards if c.token} | set(known_tokens)
    for card in cards:
        for role, body, restriction in bodies(card):
            key = f"{card.id}_{role}"
            try:
                if restriction:
                    raise Unsupported(restriction)
                # Source ids can be longer than the module identifier limit;
                # use a deterministic index, never truncate and collide.
                id_ = f"body_{len(rows)}"
                translator = Translator()
                if role=="spell":
                    translator.payment_bonus=bool(card.kicker or any(p.effect_bonus for p in card.payment_options))
                elif role.startswith("activation_"):
                    translator.payment_bonus=any(p.effect_bonus for p in card.activations[int(role.split("_")[1])].payment_options)
                if role.startswith("trigger_"):
                    binding=card.triggers[int(role.split("_")[1])].binding
                    translator.event={ir.EventBinding.NONE:"none",ir.EventBinding.PLAYER:"player",ir.EventBinding.CREATURE:"object"}[binding]
                source = {"id":id_, "program":translator.body(body, role=role.split("_", 1)[0])}
                if translator.event != "none": source["event"]=translator.event
                if translator.second_binding!="none": source["second_target"]=translator.second_binding
                if translator.binding != "none":
                    source["target"] = translator.binding
                p, = decode_module({"schema_version":10, "abilities":[source]}, subtypes=subtypes, tokens=tokens)
                code = compile_program(p)
                if code.reads_payment and not (role=="spell" or role.startswith("activation_")):
                    raise Unsupported("payment context requires spell or activation")
                if code.can_suspend and role.startswith("mode_"):
                    raise Unsupported("suspending modal wrapper")
                if code.can_suspend and role.startswith("trigger_") and card.triggers[int(role.split("_")[1])].optional:
                    raise Unsupported("suspending optional trigger wrapper")
                graph = semantic_graph(p)
                translated.append(source)
                rows.append({"card_id":card.id,"role":role,"status":"translated","module_id":id_,
                             "target_binding":translator.binding, "instructions":len(code.instructions),"graph_nodes":len(graph["nodes"])})
            except ValueError as exc:
                reason = str(exc)
                reason_counts[reason] += 1
                rows.append({"card_id":card.id,"role":role,"status":"blocked","reason":reason})
    return ({"cards_examined":len(cards),"program_bodies":len(rows),"translated":len(translated),
             "blocked":len(rows)-len(translated),"primary_reasons":dict(reason_counts.most_common()),
             "target_wrapper":"original_schema9_required", "runtime_parity":"not_validated_per_body","installable":False,"rows":rows},
            {"schema_version":10,"abilities":translated})
