"""Owned rule fields with write invalidation and bounded pure-data sharing.

Receipts still check untracked nested edits and viewer-dependent references.
Only context-free input graphs enter the search-local pool. Epochs never hash.
"""
from copyreg import _slotnames
from dataclasses import is_dataclass
from enum import Enum
from types import FunctionType

from immutabledict import immutabledict
from helper.mutability_objs import ImmutableDict, ImmutableSet, ImmutableSequence
from helper.runtime_object import ImmutableKeyedCollection
from helper.static_definition import RuntimeBinding, is_static_definition
from game.ai.information.runtime_field_cache import Dependencies
from game.ai.information.structured_values import structural_digest
from game.game_state.stat import Stat, ModifiableReferenceStat
from game.game_actions.data_structs.action_node import ImmutableEffectToSlotMap
from game.mana.mana_value import ImmutableManaValue
from game.stat_type import STAT_TRIGGERS, STAT_STATIC_ABILITIES, STAT_ATTACH_MODS


RULE_FIELDS = ('abilities', 'triggers', 'static_abilities', 'attachment_restrictions')
_STATS = (STAT_TRIGGERS, STAT_STATIC_ABILITIES, STAT_ATTACH_MODS)
_POOL_LIMIT = 512


def rule_readers():
    """Admit native renderers and explicitly transparent diagnostic wrappers.

    Return a data-free token, never code objects or wrappers/closures retaining
    an audit or a world. Unknown renderer replacements keep the live reader.
    """
    from game.ai.information import (observation, runtime_observation)
    cls = observation.PlayerObservationBuilder
    current = (cls.ability, cls._ability, cls.describe, cls._describe,
               observation.effect_features, runtime_observation.restriction_keywords)
    manifest = runtime_observation._NATIVE_RULE_RENDERERS
    for actual, (native, code, defaults, kwdefaults) in zip(current, manifest):
        if (getattr(actual, '__runtime_rule_passthrough__', actual) is not native
                or native.__code__ is not code or native.__defaults__ is not defaults
                or native.__kwdefaults__ is not kwdefaults):
            return None
    return runtime_observation._NATIVE_RULE_RENDERER_TOKEN


def context_free(sources):
    """Prove current owned edges, including malformed reflective additions.

    Publication alone is insufficient for a pool that must never retain a world.
    Function globals retain the engine's no mutable-global-runtime contract.
    """
    seen = set()

    def visit(value):
        cls = type(value)
        if value is None or cls in (str, int, float, bool, bytes) or isinstance(value, (type, Enum)):
            return True
        if isinstance(value, RuntimeBinding):
            return False
        if id(value) in seen:
            return True
        seen.add(id(value))
        if cls in (tuple, frozenset, ImmutableSet, ImmutableSequence):
            return not getattr(value, '__dict__', {}) and all(visit(v) for v in value)
        if cls in (immutabledict, ImmutableDict, ImmutableKeyedCollection,
                   ImmutableManaValue, ImmutableEffectToSlotMap):
            attrs = getattr(value, '__dict__', {})
            if (set(attrs) - {'_dict', '_hash'}
                    or type(attrs.get('_hash')) not in (int, type(None))
                    or ('_dict' in attrs and type(attrs['_dict']) is not dict)):
                return False
            return all(visit(k) and visit(v) for k, v in value.items())
        if cls is FunctionType and is_static_definition(value):
            values = (value.__defaults__, value.__kwdefaults__, value.__annotations__)
            if value.__dict__:
                return False
            for item in values:
                if isinstance(item, dict):
                    if not all(visit(k) and visit(v) for k, v in item.items()):
                        return False
                elif not visit(item):
                    return False
            for cell in value.__closure__ or ():
                try:
                    if not visit(cell.cell_contents):
                        return False
                except ValueError:
                    pass
            return True
        params = getattr(cls, '__dataclass_params__', None)
        if (not cls.__module__.startswith(('game.', 'helper.'))
                or not (is_static_definition(value) or (is_dataclass(value) and params.frozen))):
            return False
        attrs = object.__getattribute__(value, '__dict__') if hasattr(value, '__dict__') else {}
        return (all(visit(v) for v in attrs.values())
                and all(visit(getattr(value, name)) for name in (_slotnames(cls) or ())
                        if hasattr(value, name)))

    try:
        return all(visit(value) for value in sources)
    finally:
        # Recursive closure -> its own cell -> closure is otherwise a cycle on
        # every certification. Release the visited-ID set by refcount as well.
        visit = None


class RuleFieldValues:
    """Detached outputs plus receipts; pooled only after context-free proof."""
    def __init__(self, sources, checks, values, readers):
        self.sources, self.checks, self.values, self.readers = sources, checks, values, readers
        self.parts = tuple(structural_digest(value) for value in values)
        self.loan = None  # Optional weak native-loan proof, never an owning edge.

    def matches(self, view, sources, *, readers=None):
        if (self.readers != (view._rule_readers if readers is None else readers)
                or any(old is not new for old, new in zip(self.sources, sources))):
            return False
        memo = view._versions
        if id(self) in memo:
            return True
        for plan in self.checks:
            if id(plan) not in memo:
                if not plan.matches(view.builder):
                    return False
                memo[id(plan)] = plan
        memo[id(self)] = self
        return True


class RuleFieldGroup:
    """The card's revision binding, distinct from reusable pure rule values."""
    def __init__(self, token, stats, values):
        self.token, self.stats, self.values = token, stats, values

    def matches(self, row, token, sources):
        return (self.token is token and self.stats is row.card.stats
                and self.values.matches(row.view, sources))


def rule_field_parts(row):
    """Reuse four rule subtrees; uncertain inputs retain the ordinary reader."""
    card, view = row.card, row.view
    from game.ai.information import runtime_observation
    if (view._rule_readers is None or not view.state._observation_readers.fields.limit
            or runtime_observation.restriction_keywords is not runtime_observation._NATIVE_RESTRICTION_READ):
        return tuple(structural_digest(row[key]) for key in RULE_FIELDS)
    sources = (card.get_ability_defs(view.state), *(card.stats.get(key) for key in _STATS))
    if any(type(stat) not in (Stat, ModifiableReferenceStat) for stat in sources[1:]):
        return tuple(structural_digest(row[key]) for key in RULE_FIELDS)
    runtime = card.state
    token = getattr(runtime, '_observation_fields_revision', None)
    counts = view.state._observation_readers.digest_counts
    entry = row._rule_group
    if entry is not None and entry.matches(row, token, sources):
        row.memo.update(zip(RULE_FIELDS, entry.values.values))
        counts['digest_rule_group_hits'] += 1
        return entry.values.parts

    if any(key in row.memo for key in RULE_FIELDS):
        # Earlier consumers have values whose receipts were not captured here.
        row._rule_group = None
        return tuple(structural_digest(row[key]) for key in RULE_FIELDS)

    if token is None:
        runtime._observation_fields_revision = token = object()
    session = runtime_observation._session.get()
    pool = session.rule_groups if session is not None else None
    key = tuple(id(source) for source in sources)
    values = pool.get(key) if pool is not None else None
    if values is not None:
        if values.matches(view, sources):
            pool.move_to_end(key)
            row._rule_group = RuleFieldGroup(token, card.stats, values)
            row.memo.update(zip(RULE_FIELDS, values.values))
            counts['digest_rule_pool_hits'] += 1
            return values.parts
        del pool[key]

    outer = view._versions
    view._versions = captured = {}
    try:
        rendered = tuple(row[name] for name in RULE_FIELDS)
    finally:
        view._versions = outer
        outer.update(captured)

    inputs = Dependencies()
    abilities = sources[0]
    inputs.checks.append(('mapping', abilities, tuple(abilities.items())))
    for stat in sources[1:]:
        inputs.attrs(stat, ('base_value',))
    triggers = sources[1].base_value
    inputs.checks.append(('mapping', triggers, tuple(triggers.items())))
    inputs.watch(view.builder, sources[3].base_value)
    values = RuleFieldValues(sources, (inputs, *captured.values()), rendered, view._rule_readers)
    row._rule_group = RuleFieldGroup(token, card.stats, values)
    counts['digest_rule_group_builds'] += 1
    if pool is not None and context_free(sources):
        pool[key] = values
        counts['digest_rule_pool_admissions'] += 1
        if len(pool) > _POOL_LIMIT:
            pool.popitem(last=False)
            counts['digest_rule_pool_evictions'] += 1
    return values.parts
