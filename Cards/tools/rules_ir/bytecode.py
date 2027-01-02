"""Compile semantic programs into immutable C++ bytecode, with constant folding.

Branch destinations are local offsets into a program's code span. Queries hold
separate expression ranges sharing a fixed lexical frame; no author can inject
raw runtime opcodes. Only this backend knows native enum spellings.
"""
from dataclasses import dataclass
from .semantic import LIMIT, HISTORY, Node, Type, KEYWORDS
from .bindings import analyze_bindings

MAX_CODE = 4096


def clamp(n):
    return max(-LIMIT, min(LIMIT, n))


@dataclass(frozen=True)
class Instruction:
    op: str
    a: int | str = 0
    b: int | str = 0
    c: str | int = 0


@dataclass(frozen=True)
class Query:
    zone: str
    slot: int
    predicate: int
    value: int  # -1 for count


@dataclass(frozen=True, slots=True)
class SuspensionOffset:
    path: tuple[int, ...]
    choice_pc: int
    resume_pc: int
    kind: str
    operand: int


@dataclass(frozen=True)
class Code:
    id: str
    instructions: tuple[Instruction, ...]
    queries: tuple[Query, ...]
    locals: int
    reads_library: bool
    reads_history: bool
    target: str
    creates_tokens: bool
    modifies_toughness: bool
    grants_keywords: bool
    can_suspend: bool
    persistent_locals: int
    binary_locals: int
    searches: tuple[Node, ...]
    event: str
    reads_source_facts: bool
    schedules_delays: bool
    skips_untap: bool
    second_target: str
    layers: tuple[Node, ...]
    reads_payment: bool
    suspensions: tuple[SuspensionOffset, ...]


def fold(n):
    # Pure literal subtrees only. Never reorder across effects or fold a live query.
    args = tuple(fold(x) for x in n.args)
    n = Node(n.op, n.type, args, n.value)
    if n.op == "if" and args[0].op == "literal":
        return args[1] if args[0].value else args[2]
    if n.op in ("and", "or") and args[0].op == "literal":
        return args[1] if bool(args[0].value) == (n.op == "and") else args[0]
    if args and all(x.op == "literal" for x in args):
        v = tuple(x.value for x in args)
        f = {"add": lambda a,b: clamp(a+b), "sub": lambda a,b: clamp(a-b), "mul": lambda a,b: clamp(a*b),
             "min": min, "max": max, "lt": lambda a,b:a<b, "le": lambda a,b:a<=b, "gt":lambda a,b:a>b,
             "ge": lambda a,b:a>=b, "eq":lambda a,b:a==b, "ne":lambda a,b:a!=b, "not":lambda a:not a}
        if n.op in f:
            return Node("literal", n.type, value=f[n.op](*v))
    return n


class Compiler:
    def __init__(self):
        self.code, self.queries, self.pending = [], [], []
        self.reads_library = self.reads_history = False
        self.creates_tokens = self.modifies_toughness = self.grants_keywords = False
        self.can_suspend = False
        self.persistent_locals = self.binary_locals = 0
        self.object_locals = False
        self.suspensions = []
        self.searches = []
        self.layers = []
        self.reads_payment=False
        self.reads_source_facts = False
        self.schedules_delays = self.skips_untap = False

    def emit(self, op, a=0, b=0, c=0):
        self.code.append(Instruction(op, a, b, c))
        if len(self.code) > MAX_CODE:
            raise ValueError("bytecode exceeds instruction budget")
        return len(self.code)-1

    def patch(self, pc):
        self.code[pc] = Instruction(self.code[pc].op, len(self.code))

    def branch(self, condition, yes, no, path=None):
        self.node(condition)
        skip = self.emit("jump_false")
        self.node(yes, None if path is None else path + (1,))
        end = self.emit("jump")
        self.patch(skip)
        self.node(no, None if path is None else path + (2,))
        self.patch(end)

    def choice(self, path, kind, operand=0):
        if path is None:
            raise ValueError("suspension emitted outside statement traversal")
        pc = self.emit("choice", kind, operand)
        self.suspensions.append(SuspensionOffset(path, pc, pc + 1, kind, operand))

    def node(self, n, path=None):
        if n.op in ("source_power_lki","source_toughness_lki","source_counters_lki","same_as_source","land_count_by_source_color"):
            self.reads_source_facts = True
        if n.op in ("payment_x","payment_bonus"): self.reads_payment=True
        if n.op in HISTORY:
            self.reads_history = True
        if n.op == "sequence":
            for i, child in enumerate(n.args):
                self.node(child, None if path is None else path + (i,))
        elif n.op == "let":
            self.node(n.args[0]); self.emit("store", n.value)
            self.persistent_locals |= 1 << n.value
            self.binary_locals |= (1 << n.value) if n.args[0].type in (Type.BOOL, Type.PLAYER) else 0
            self.object_locals |= n.args[0].type not in (Type.INT, Type.BOOL, Type.PLAYER)
        elif n.op == "branch" or n.op == "if":
            self.branch(*n.args, path=path if n.op == "branch" else None)
        elif n.op in ("and", "or"):
            a, b = n.args
            literal = Node("literal", Type.BOOL, value=n.op == "or")
            self.branch(a, b if n.op == "and" else literal, literal if n.op == "and" else b)
        elif n.op == "literal":
            self.emit("push", int(n.value))
        elif n.op == "local":
            self.emit("load", n.value)
        elif n.op in ("in_zone","moved_to"):
            self.node(n.args[0]); self.emit(n.op,n.value)
        elif n.op == "if_live":
            obj, bind, yes, no = n.args
            self.node(obj)
            self.emit("bind_live", bind.value, n.value)
            skip = self.emit("jump_false")
            self.node(yes)
            end = self.emit("jump")
            self.patch(skip)
            self.node(no)
            self.patch(end)
        elif n.op in ("count", "sum","distinct_count"):
            index = len(self.queries)
            self.queries.append(None)
            self.pending.append((index, n))
            self.emit("aggregate", index,int(n.op=="distinct_count"))
        elif n.op in ("object_effect", "batch_effect"):
            spec, obj, *amounts = n.args
            self.modifies_toughness |= spec.value == "modify_until_cleanup"
            self.skips_untap |= spec.value=="tap_skip_untap"
            self.grants_keywords |= bool(spec.args)
            grants = " | ".join(KEYWORDS[k.value] for k in spec.args) or 0
            if n.op == "object_effect":
                self.node(obj)
            for value in amounts:
                self.node(value)
            for _ in range(2-len(amounts)):
                self.emit("push", 0)
            if n.op == "batch_effect":
                index = len(self.queries)
                self.queries.append(None)
                self.pending.append((index, Node("batch", Type.UNIT, (obj,))))
                self.emit("batch_effect", spec.value, index, grants)
            else:
                self.emit("object_effect", spec.value, n.value, grants)
        elif n.op in ("damage", "batch_damage"):
            receiver, amount,*origin = n.args
            self.reads_source_facts |= not origin
            if n.op == "damage":
                self.node(receiver)
                self.node(amount)
                if origin: self.node(origin[0])
                kind = "player" if receiver.type == Type.PLAYER else "damageable" if receiver.type == Type.DAMAGEABLE else "object"
                self.emit("damage",kind,int(bool(origin)))
            else:
                self.node(amount)
                if origin: self.node(origin[0])
                index = len(self.queries)
                self.queries.append(None)
                self.pending.append((index, Node("batch",Type.UNIT,(receiver,))))
                self.emit("batch_damage",index,int(bool(origin)))
        elif n.op=="apply_layers":
            spec,recipient=n.args
            dynamic=recipient.op=="dynamic_layer_selector"
            self.modifies_toughness |= any(c.value in ("SET_PT","ADD_PT","MULTIPLY_PT","SWITCH_PT","TYPE") for c in spec.args)
            self.grants_keywords |= any(c.value=="KEYWORD" for c in spec.args)
            if not dynamic: self.node(recipient)
            self.emit("apply_layers",len(self.layers),int(dynamic))
            self.layers.append(Node("layer_instruction",Type.UNIT,(spec,recipient) if dynamic else (spec,)))
        elif n.op in ("counter_spell","fight"):
            for child in n.args:
                self.node(child)
            self.emit(n.op)
        elif n.op == "create_tokens":
            self.creates_tokens = True
            player,amount,*options=n.args
            self.node(player);self.node(amount)
            attack=next((x for x in options if x.op=="attacking_defender"),None)
            delay=next((x for x in options if x.op=="next_end_step"),None)
            if attack: self.node(attack.args[0])
            self.schedules_delays |= bool(delay)
            self.reads_source_facts |= bool(delay)
            self.emit("create_tokens",n.value,delay.value.lower() if delay else "none",int(bool(attack)))
        elif n.op == "choose_binary":
            self.can_suspend=True
            self.persistent_locals |= 1<<n.value
            self.binary_locals |= 1<<n.value
            self.node(n.args[0]);self.emit("push",1);self.choice(path,"binary",n.value)
        elif n.op == "search_library":
            self.can_suspend = self.reads_library = True
            player,spec=n.args
            self.node(player)
            self.emit("push",next(field.value for field in spec.args if field.op=="maximum"))
            self.choice(path,"library_search",len(self.searches))
            self.searches.append(spec)
        elif n.op == "choice":
            self.can_suspend = True
            self.reads_library |= n.value in ("scry", "surveil")
            for child in n.args:
                self.node(child)
            self.choice(path, n.value)
        elif n.op == "effect_result":
            player,amount,condition=n.args
            self.node(condition)
            skip=self.emit("jump_false")
            self.node(player);self.node(amount)
            self.reads_library |= n.value=="draw"
            self.emit("effect",n.value,1)
            end=self.emit("jump")
            self.patch(skip)
            self.emit("push",0)
            self.patch(end)
        elif n.op == "effect":
            for child in n.args:
                self.node(child)
            self.reads_library |= n.value in ("draw", "mill")
            self.emit("effect", n.value)
        elif n.op in ("has_type", "has_subtype", "has_keyword","has_color"):
            self.node(n.args[0])
            self.emit(n.op, n.value)
        else:
            for child in n.args:
                self.node(child)
            self.emit("logical_not" if n.op == "not" else n.op)

    def compile(self, program):
        bindings = analyze_bindings(program)
        self.node(fold(program.body), ())
        self.emit("halt")
        cursor = 0
        # Aggregation predicate/value fragments may themselves contain nested
        # aggregates. Append each fragment, no cyclic query dependencies.
        while cursor < len(self.pending):
            i, node = self.pending[cursor]
            cursor += 1
            query = node.args[0]
            bind, filt = query.args
            start = len(self.code)
            self.node(filt)
            self.emit("result")
            value = -1
            if node.op in ("sum","distinct_count"):
                value = len(self.code)
                self.node(node.args[1])
                self.emit("result")
            self.queries[i] = Query(query.value, bind.value, start, value)
        if self.can_suspend and program.target=="object_range":
            raise ValueError("target collection across choice not yet supported")
        if self.can_suspend and self.object_locals:
            raise ValueError("object local across choice not yet supported")
        code = Code(program.id, tuple(self.code), tuple(self.queries), program.locals,
                    self.reads_library, self.reads_history, program.target, self.creates_tokens, self.modifies_toughness, self.grants_keywords,
                    self.can_suspend, self.persistent_locals, self.binary_locals, tuple(self.searches), program.event, self.reads_source_facts, self.schedules_delays,self.skips_untap,program.second_target,tuple(self.layers),self.reads_payment,tuple(self.suspensions))
        validate_suspension_offsets(code, bindings)
        return code


def validate_suspension_offsets(code, bindings):
    """Check statement-to-PC bijection against the semantic suspension plan.

    The first halt separates executable statements from appended query ranges.
    All explicit choice instructions must be in the former, in source order.
    """
    halts = [pc for pc, i in enumerate(code.instructions) if i.op == "halt"]
    if len(halts) != 1:
        raise ValueError("invalid main bytecode boundary")
    halt, = halts
    choices = tuple(pc for pc, i in enumerate(code.instructions) if i.op == "choice")
    if (len(choices) != len(bindings.suspensions) or len(choices) != len(code.suspensions)
            or code.can_suspend != bool(choices)):
        raise ValueError("suspension count mismatch")
    for pc, offset, semantic in zip(choices, code.suspensions, bindings.suspensions):
        instruction = code.instructions[pc]
        if (not isinstance(offset, SuspensionOffset)
                or offset.path != semantic.path or type(offset.choice_pc) is not int
                or type(offset.resume_pc) is not int or offset.choice_pc != pc
                or offset.resume_pc != pc + 1 or pc >= halt
                or offset.kind != instruction.a or offset.operand != instruction.b
                or type(offset.operand) is not int):
            raise ValueError("invalid suspension offset")
        result = offset.operand if offset.kind == "binary" else None
        if result != semantic.result_slot:
            raise ValueError("suspension result mismatch")
    return halt + 1



def compile_program(program):
    return Compiler().compile(program)


def emit_cpp(code, *, subtype_identifier=lambda name: name.lower()):
    """Emit declarations inside namespace cards (e.g. generated fixture include)."""
    def operand(i):
        if i.op in ("object_effect", "batch_effect"): return f"static_cast<int>(r1::ObjectEffect::{i.a})"
        if i.op == "create_tokens": return f"static_cast<int>(CardKind::{i.a})"
        if i.op == "choice": return f"static_cast<int>(r1::Choice::{i.a})"
        if i.op in ("in_zone","moved_to"): return f"static_cast<int>(Zone::{i.a.lower()})"
        if i.op == "damage": return f"static_cast<int>(r1::Binding::{i.a})"
        if i.op == "effect": return f"static_cast<int>(r1::Effect::{i.a})"
        if i.op == "has_keyword": return KEYWORDS[i.a]
        if i.op == "has_color": return f"1 << static_cast<int>(Color::{i.a.lower()})"
        if i.op == "has_type": return f"event_{i.a.lower()}"
        if i.op == "has_subtype": return f"static_cast<int>(Subtype::{subtype_identifier(i.a)})"
        return str(i.a)
    def secondary(i):
        if i.op=="create_tokens": return f"static_cast<int>(DelayedAction::{i.b})"
        if i.op in ("bind_live", "object_effect"): return f"static_cast<int>(Zone::{i.b.lower()})"
        return str(i.b)
    p = "r1_program_" + code.id
    lines = [f"inline constexpr r1::Instruction {p}_code[]{{"]
    lines += [f"    {{r1::Opcode::{i.op}, {operand(i)}, {secondary(i)}, {i.c}}}," for i in code.instructions]
    lines += ["};"]
    queries = "{}"
    if code.queries:
        queries = p + "_queries"
        lines += [f"inline constexpr r1::Query {queries}[]{{"]
        lines += [f"    {{Zone::{'battlefield' if q.zone=='TARGETS' else q.zone.lower()}, {q.slot}, {q.predicate}, {q.value}, {str(q.zone=='TARGETS').lower()}}}," for q in code.queries]
        lines += ["};"]
    searches="{}"
    if code.searches:
        names=[]
        for j,spec in enumerate(code.searches):
            q={f.op:([v.value for v in f.args] if f.op in ("kinds","subtypes") else f.value) for f in spec.args}
            name=f"{p}_search_{j}"
            subtypes="{}"
            if q["subtypes"]:
                subtypes=name+"_subtypes"
                values=", ".join("Subtype::"+subtype_identifier(v) for v in q["subtypes"])
                lines.append(f"inline constexpr Subtype {subtypes}[]{{{values}}};")
            kinds=" | ".join("event_"+v.lower() for v in q["kinds"]) or "0"
            values=[f".any_types = {kinds}", f".subtypes = {subtypes}"]
            for key,v in q.items():
                if key in ("kinds","subtypes"): continue
                literal="Zone::"+v.lower() if key.endswith("destination") else str(v).lower()
                values.append(f".{key} = {literal}")
            lines.append(f"inline constexpr LibrarySearch {name}{{"+", ".join(values)+"};")
            lines.append(f"static_assert({name}.valid());")
            names.append("&"+name)
        searches=p+"_searches"
        lines.append(f"inline constexpr const LibrarySearch* {searches}[]{{"+", ".join(names)+"};")
    layers="{}"
    if code.layers:
        from catalog_compiler import ir
        from catalog_compiler.lower import layer_literal
        names=[]
        for j,instruction in enumerate(code.layers):
            spec,*dynamic=instruction.args
            changes=[]
            for row in spec.args:
                attrs={n.op:(n.value if n.value is not None else tuple(x.value for x in n.args)) for n in row.args}
                for key in ("add_types","remove_types"):
                    attrs[key]=tuple(ir.CardType[k] for k in attrs[key])
                changes.append(ir.LayerChange(ir.CharacteristicLayer[row.value],**attrs))
            selector=None
            if dynamic:
                d=dynamic[0]
                required,excluded=[tuple(ir.CardType[x.value] for x in n.args) for n in d.args]
                selector=ir.TypeSelector(required,excluded,ir.RecipientController[d.value])
            name=f"{p}_layer_{j}"
            layer_literal(ir.Command(ir.Op.APPLY_LAYERS,duration=ir.Duration[spec.value],layers=tuple(changes),type_selector=selector),name,lines)
            names.append("&"+name)
        layers=p+"_layers"
        lines.append(f"inline constexpr const LayerProgram* {layers}[]{{"+", ".join(names)+"};")
    lines += [f"inline constexpr r1::Program {p}{{{p}_code, {queries}, {code.locals}, "
              f"{str(code.reads_library).lower()}, {str(code.reads_history).lower()}, r1::Binding::{code.target}, "
              f"{str(code.creates_tokens).lower()}, {str(code.modifies_toughness).lower()}, {str(code.grants_keywords).lower()}, "
              f"{str(code.can_suspend).lower()}, {code.persistent_locals}u, {code.binary_locals}u, {searches}, r1::Binding::{code.event}, {str(code.reads_source_facts).lower()}, {str(code.schedules_delays).lower()}, {str(code.skips_untap).lower()}, r1::Binding::{code.second_target}, {layers}, {str(code.reads_payment).lower()}}};"]
    return "\n".join(lines)+"\n"
