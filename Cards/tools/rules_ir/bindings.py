"""Static binding analysis for resolved semantic IR.

This pass is independent of native frame layout and opcode generation. Lexical
slots remain globally unique; visibility is determined by the structural scope,
not by whether a slot number was allocated somewhere in the program.
"""
from dataclasses import dataclass

from .semantic import (
    CONTEXT, MAX_DEPTH, MAX_QUERY_DEPTH, MAX_SLOTS, Node, Type, ZONES, compatible,
)


Path = tuple[int, ...]
_CONTEXT_NAMES = frozenset(CONTEXT) | {"target", "second_target", "event_subject"}
_DECLARATIONS = frozenset({"let", "choose_binary", "query_bind", "live_bind"})
_VALUE_TYPES = frozenset({
    Type.INT, Type.BOOL, Type.PLAYER, Type.OBJECT_REF, Type.DAMAGEABLE, Type.SPELL,
})
_NARROWED = frozenset({Type.INT, Type.BOOL, Type.PLAYER, Type.OBJECT_REF})
_PERSISTENT = frozenset({"let", "choose_binary"})
_TARGET_COLLECTION = -1  # Analysis sentinel, never a lexical slot or runtime operand.


class BindingError(ValueError):
    """Malformed or out-of-scope resolved binding."""


@dataclass(frozen=True, slots=True)
class Binding:
    slot: int
    type: Type
    kind: str
    declaration: Path
    readers: tuple[Path, ...]


@dataclass(frozen=True, slots=True)
class Collection:
    path: Path
    zone: str
    member_slot: int


@dataclass(frozen=True, slots=True)
class Suspension:
    path: Path
    live_slots: tuple[int, ...]
    target_collection_live: bool
    result_slot: int | None = None


@dataclass(frozen=True, slots=True)
class BindingPlan:
    bindings: tuple[Binding, ...]
    collections: tuple[Collection, ...]
    suspensions: tuple[Suspension, ...]


def fail(path, reason):
    location = "body" + "".join(f"[{i}]" for i in path)
    raise BindingError(f"{location}: {reason}")


def context_types(program):
    targets = {"none": None, "object_range": None, "object": Type.OBJECT_REF,
               "optional_object": Type.OBJECT_REF, "player": Type.PLAYER,
               "damageable": Type.DAMAGEABLE, "spell": Type.SPELL}
    events = {"none": None, "object": Type.OBJECT_REF, "player": Type.PLAYER}
    if (type(program.target) is not str or type(program.event) is not str
            or program.target not in targets or program.event not in events):
        fail((), "invalid target or event binding")
    if program.second_target not in ("none", "object", "optional_object") or (
            program.second_target != "none" and program.target != "object"):
        fail((), "invalid second target binding")
    context = dict(CONTEXT)
    if targets[program.target] is not None:
        context["target"] = targets[program.target]
    if events[program.event] is not None:
        context["event_subject"] = events[program.event]
    if program.second_target != "none":
        context["second_target"] = Type.OBJECT_REF
    return context


class _Analyzer:
    def __init__(self, program):
        if type(program.locals) is not int or not 0 <= program.locals <= MAX_SLOTS:
            fail((), "invalid lexical frame size")
        self.program = program
        self.context = context_types(program)
        self.declarations = {}
        self.readers = {}
        self.collections = []

    def node(self, n, path):
        if (not isinstance(n, Node) or type(n.op) is not str
                or not isinstance(n.type, Type) or type(n.args) is not tuple):
            fail(path, "invalid resolved node")
        if len(path) > MAX_DEPTH * 3:
            fail(path, "resolved binding nesting exceeds limit")
        return n

    def shape(self, n, path, op, kind, arity=None):
        self.node(n, path)
        if n.op != op or n.type is not kind or (arity is not None and len(n.args) != arity):
            fail(path, f"invalid {op} binding shape")

    def require(self, n, path, kind):
        self.node(n, path)
        if not compatible(n.type, kind):
            fail(path, f"expected {kind.value}, got {n.type.value}")

    def slot(self, n, path):
        if type(n.value) is not int or not 0 <= n.value < self.program.locals:
            fail(path, "lexical slot outside frame")
        return n.value

    def declare(self, n, kind, path, scope):
        slot = self.slot(n, path)
        if slot in self.declarations:
            fail(path, f"duplicate lexical slot {slot}")
        self.declarations[slot] = (kind, n.op, path)
        self.readers[slot] = []
        scope[slot] = kind
        return slot

    def sequence(self, n, env, path):
        self.shape(n, path, "sequence", Type.UNIT)
        scope = dict(env)
        for i, child in enumerate(n.args):
            at = path + (i,)
            self.node(child, at)
            if child.op in ("let", "choose_binary"):
                self.shape(child, at, child.op, Type.UNIT, 1)
                value, = child.args
                self.node(value, at + (0,))
                # Initializers run before the declaration becomes visible.
                if value.op=="effect_result":
                    self.shape(value,at+(0,),"effect_result",Type.INT,3)
                    if child.op!="let" or value.value not in ("draw","lose_life"):
                        fail(at,"invalid result-producing effect")
                    for j,kind in enumerate((Type.PLAYER,Type.INT,Type.BOOL)):
                        self.require(value.args[j],at+(0,j),kind)
                        self.visit(value.args[j],scope,at+(0,j))
                else:self.visit(value, scope, at + (0,))
                if child.op == "choose_binary":
                    self.require(value, at + (0,), Type.PLAYER)
                    kind = Type.BOOL
                else:
                    kind = value.type
                    if kind not in _VALUE_TYPES:
                        fail(at, "non-storable local type")
                self.declare(child, kind, at, scope)
            elif child.op == "branch":
                self.shape(child, at, "branch", Type.UNIT, 3)
                cond, yes, no = child.args
                self.require(cond, at + (0,), Type.BOOL)
                self.visit(cond, scope, at + (0,))
                self.sequence(yes, scope, at + (1,))
                self.sequence(no, scope, at + (2,))
            else:
                self.require(child, at, Type.UNIT)
                self.visit(child, scope, at, statement=True)

    def selector(self, n, env, path, query_depth):
        self.shape(n, path, "select", Type.QUERY, 2)
        if query_depth >= MAX_QUERY_DEPTH:
            fail(path, "nested query depth exceeded")
        zone = n.value
        if not isinstance(zone, str) or (
                zone not in ZONES and not (zone == "TARGETS" and self.program.target == "object_range")):
            fail(path, "invalid query zone or target collection")
        kind = Type.PERMANENT if zone in ("BATTLEFIELD", "TARGETS") else Type.OBJECT
        bind, predicate = n.args
        self.shape(bind, path + (0,), "query_bind", kind, 0)
        scope = dict(env)
        slot = self.declare(bind, kind, path + (0,), scope)
        self.collections.append(Collection(path, zone, slot))
        self.require(predicate, path + (1,), Type.BOOL)
        self.visit(predicate, scope, path + (1,), query_depth + 1)
        return scope

    def visit(self, n, env, path, query_depth=0, *, statement=False):
        self.node(n, path)
        if n.op in _DECLARATIONS or n.op in ("sequence", "branch","effect_result"):
            fail(path, f"misplaced {n.op} declaration or statement")
        if n.op in ("choice", "search_library") and not statement:
            fail(path, "suspension must be a sequence statement")
        if n.op == "local":
            slot = self.slot(n, path)
            if n.args:
                fail(path, "local reference has operands")
            if slot not in env:
                fail(path, f"lexical slot {slot} not in scope")
            if env[slot] is not n.type:
                fail(path, f"lexical slot {slot} type mismatch: expected {env[slot].value}, got {n.type.value}")
            self.readers[slot].append(path)
            return
        if n.op in _CONTEXT_NAMES:
            if n.op not in self.context:
                fail(path, f"context {n.op} is not bound")
            if n.type is not self.context[n.op] or n.args or n.value is not None:
                fail(path, f"context {n.op} type or shape mismatch")
            return
        if n.op == "if_live":
            if (len(n.args) != 4 or n.type not in _NARROWED
                    or not isinstance(n.value, str) or n.value not in ZONES):
                fail(path, "invalid live binding shape")
            obj, bind, yes, no = n.args
            self.require(obj, path + (0,), Type.OBJECT_REF)
            self.visit(obj, env, path + (0,), query_depth)
            kind = Type.PERMANENT if n.value == "BATTLEFIELD" else Type.OBJECT
            self.shape(bind, path + (1,), "live_bind", kind, 0)
            scope = dict(env)
            self.declare(bind, kind, path + (1,), scope)
            self.node(yes, path + (2,))
            self.node(no, path + (3,))
            if yes.type is not n.type or no.type is not n.type:
                fail(path, "live binding branches must have one scalar or nullable reference type")
            self.visit(yes, scope, path + (2,), query_depth)
            self.visit(no, env, path + (3,), query_depth)
            return
        if n.op in ("count", "sum", "distinct_count"):
            self.shape(n, path, n.op, Type.INT, 1 if n.op == "count" else 2)
            scope = self.selector(n.args[0], env, path + (0,), query_depth)
            if n.op != "count":
                self.require(n.args[1], path + (1,), Type.INT)
                self.visit(n.args[1], scope, path + (1,), query_depth + 1)
            return
        if n.op in ("batch_effect", "batch_damage"):
            self.require(n, path, Type.UNIT)
            selector_index = 1 if n.op == "batch_effect" else 0
            if len(n.args) <= selector_index:
                fail(path, "missing batch collection")
            self.selector(n.args[selector_index], env, path + (selector_index,), query_depth)
            # Aggregate amounts and other operands are outside the query's scope.
            for i, child in enumerate(n.args):
                if i != selector_index:
                    self.visit(child, env, path + (i,), query_depth)
            return
        if n.op == "select" or n.type is Type.QUERY:
            fail(path, "collection used outside an aggregate or batch")
        for i, child in enumerate(n.args):
            self.visit(child, env, path + (i,), query_depth)

    @staticmethod
    def within(inner, outer):
        return inner[:len(outer)] == outer

    def liveness(self, bindings):
        """Conservative path-sensitive def/use analysis at explicit suspensions.

        A choice result is assigned on resume, not a pre-existing value to save.
        Query members and narrowed live bindings are expression-local; neither
        may be stored in a continuation frame. This analysis does not relax
        runtime restrictions or prescribe a frame encoding.
        """
        persistent_uses = [(path, b.slot) for b in bindings if b.kind in _PERSISTENT
                           for path in b.readers]
        collection_uses = [q.path for q in self.collections if q.zone == "TARGETS"]
        suspensions = []

        def reads(path):
            result = {slot for at, slot in persistent_uses if self.within(at, path)}
            if any(self.within(at, path) for at in collection_uses):
                result.add(_TARGET_COLLECTION)
            return result

        def walk(n, path, live_after):
            live = set(live_after)
            for i in reversed(range(len(n.args))):
                child = n.args[i]
                at = path + (i,)
                if child.op == "branch":
                    yes = walk(child.args[1], at + (1,), live)
                    no = walk(child.args[2], at + (2,), live)
                    live = yes | no | reads(at + (0,))
                    continue
                if child.op in _PERSISTENT:
                    live.discard(child.value)
                if child.op in ("choice", "choose_binary", "search_library"):
                    suspensions.append(Suspension(
                        at, tuple(sorted(live - {_TARGET_COLLECTION})),
                        _TARGET_COLLECTION in live,
                        child.value if child.op == "choose_binary" else None,
                    ))
                live.update(reads(at))
            return live

        walk(self.program.body, (), set())
        return tuple(sorted(suspensions, key=lambda s: s.path))

    def analyze(self):
        self.sequence(self.program.body, {}, ())
        if len(self.declarations) != self.program.locals:
            fail((), "lexical frame contains undeclared slots")
        bindings = tuple(Binding(slot, *self.declarations[slot], tuple(sorted(self.readers[slot])))
                         for slot in sorted(self.declarations))
        return BindingPlan(bindings, tuple(sorted(self.collections, key=lambda q: q.path)),
                           self.liveness(bindings))


def analyze_bindings(program):
    """Return a deterministic binding plan or fail before lowering resolved IR."""
    return _Analyzer(program).analyze()
