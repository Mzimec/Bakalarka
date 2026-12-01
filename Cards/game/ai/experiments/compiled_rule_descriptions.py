"""Opt-in, bounded projection of verified native structural description versions."""
from collections import Counter, OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
import json
from sys import getsizeof
from time import perf_counter

from game.game_actions.generation.structural_templates import finalize_description_structure


MISS = object()
_CURRENT = ContextVar('compiled_rule_descriptions', default=None)
_BUILDER = None
_READERS = None


def bind_native_reader(builder):
    """! @brief Register native dispatch once, after its class has been defined. """
    global _BUILDER, _READERS
    if _BUILDER is None:
        _BUILDER = builder
        _READERS = builder.describe, builder._describe


def current_descriptions():
    return _CURRENT.get()


class RuleDescriptionCatalog:
    """!
    @brief Share detached plans across owned worlds in one explicit scope.
    @var rows Bounded LRU keyed by a fully verified structural version and depth.
    @var counts Actual renders, admissions, hits and reasoned native fallbacks.
    @var seconds Optional diagnostic times; disabled for latency comparisons.

    Sources, sampled worlds, effects and observers are NEVER retained here.
    An immutable-wrapper mutation produces a different verified version, even
    when all Python identities are unchanged. The source is checked on every hit.
    """
    def __init__(self, *, limit=256, max_bytes=1024*1024, timing=False):
        if any(type(value) is not int or value < 0 for value in (limit, max_bytes)):
            raise ValueError('Catalog limits must be nonnegative integers')
        self.limit, self.max_bytes, self.timing = limit, max_bytes, timing
        self.rows, self.bytes = OrderedDict(), 0
        self.counts, self.seconds = Counter(), Counter()

    def fallback(self, reason):
        self.counts['fallback.'+reason] += 1
        return MISS

    def project(self, builder, part, depth):
        started = perf_counter() if self.timing else None
        if (type(builder) is not _BUILDER or (_BUILDER.describe, _BUILDER._describe) != _READERS
                or any(name in vars(builder) for name in ('describe', '_describe'))):
            return self.fallback('reader_protocol')
        if not self.limit or not self.max_bytes:
            return self.fallback('disabled')
        if depth < 0 or depth >= 10:
            return self.fallback('depth')
        receipt, reason = finalize_description_structure(part)
        if receipt is None:
            return self.fallback(reason)
        key = receipt.version, depth
        cached = self.rows.get(key)
        if cached is None:
            # A version carries actual verified input data, not output similarity.
            plan = self.compile(receipt.version, depth+1)
            # Conservative retained-data accounting; not RSS or allocation count.
            charge = 512 + self.size(key) + self.size(plan)
            if charge > self.max_bytes:
                return self.fallback('size')
            while self.rows and (len(self.rows) >= self.limit or self.bytes+charge > self.max_bytes):
                _, (_, removed) = self.rows.popitem(last=False)
                self.bytes -= removed
                self.counts['evictions'] += 1
            cached = plan, charge
            self.rows[key] = cached
            self.bytes += charge
            self.counts['admissions'] += 1
        else:
            self.rows.move_to_end(key)
            self.counts['hits'] += 1
        if started is not None:
            self.seconds['lookup_validation_compile'] += perf_counter()-started
            started = perf_counter()
        result = {'kind': 'SubAbilityDefinition', 'action_node': self.render(cached[0]),
                  'mana_cost': builder.describe(part.mana_cost, depth+1),
                  'slots': builder.describe(part.slots, depth+1),
                  'effects': builder.describe(part.effects, depth+1),
                  'resolution_speed': builder.describe(part.resolution_speed, depth+1)}
        self.counts['renders'] += 1
        if started is not None:
            self.seconds['render_live_fields'] += perf_counter()-started
        return result

    @classmethod
    def compile(cls, version, depth):
        """! @brief Precompute depth-sensitive shape, retaining only native literals. """
        if not version:
            return ('literal', None)
        kind, payload = version
        if depth >= 10:
            return ('cutoff', kind)
        if kind == 'EffectActionNode':
            if depth+1 >= 10:
                return ('effect_cutoff',)
            return ('effect', tuple((key, targets if depth+2 < 10 else None) for key, targets in payload))
        if depth+1 >= 10:
            return ('children_cutoff', kind)
        return ('children', kind, tuple(cls.compile(child, depth+2) for child in payload))

    @classmethod
    def render(cls, plan):
        """! @brief Fresh containers; set order still uses the live JSON renderer. """
        tag = plan[0]
        if tag == 'literal':
            return plan[1]
        if tag == 'cutoff':
            return {'kind': plan[1], 'description_unavailable': True}
        if tag == 'effect_cutoff':
            return {'kind': 'EffectActionNode', 'effect_map':
                    {'kind': 'ImmutableEffectToSlotMap', 'description_unavailable': True}}
        if tag == 'effect':
            return {'kind': 'EffectActionNode', 'effect_map': {
                key: sorted(targets, key=lambda item: json.dumps(item, sort_keys=True)) if targets is not None
                else {'kind': 'frozenset', 'description_unavailable': True}
                for key, targets in plan[1]}}
        if tag == 'children_cutoff':
            return {'kind': plan[1], 'children': {'kind': 'tuple', 'description_unavailable': True}}
        return {'kind': plan[1], 'children': [cls.render(child) for child in plan[2]]}

    @classmethod
    def size(cls, value):
        if type(value) in (tuple, frozenset):
            return getsizeof(value) + sum(cls.size(item) for item in value)
        return getsizeof(value)

    def summary(self):
        return dict(counts=dict(self.counts), seconds=dict(self.seconds), entries=len(self.rows), charged_bytes=self.bytes)


@contextmanager
def compiled_rule_descriptions(*, enabled=True, **options):
    """! @brief Public opt-in API; thread/task-local, cold by default, RAM-only. """
    catalog = RuleDescriptionCatalog(**options) if enabled else None
    token = _CURRENT.set(catalog)
    try:
        yield catalog
    finally:
        _CURRENT.reset(token)
