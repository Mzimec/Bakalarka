"""Small immutable knowledge rows with content-addressed, bounded leaf digests.

Only exact scalar rows use this path. Public knowledge exports stay detached;
custom/nested payloads keep their original copy and general hashing behavior.
"""
from collections.abc import Mapping

from game.ai.information.runtime_digest import DigestReader
from game.ai.information.structured_values import structural_digest
from game.ai.information import knowledge as memory
from game.ai.information.knowledge import (PlayerKnowledge, PlayerEvent, _EVENT_FIELDS)


_SEEN = ('card_id', 'name', 'owner')
_LOCATION = ('card_id', 'name', 'owner', 'zone', 'provenance')
_LIMIT = 512


class ScalarKnowledgeRow(Mapping, DigestReader):
    """Data-only leaf; immutable API and a direct C-level get for policy readers."""
    __slots__ = ('_data', '_digest', 'get')

    def __init__(self, fields, values):
        self._data = dict(zip(fields, values))
        self.get = self._data.get
        self._digest = structural_digest(self._data)

    def identity_digest(self):
        return self._digest

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)


def scalar_row(source, fields, pool, counts):
    if (type(source) is not dict or tuple(source) != fields
            or any(type(key) is not str for key in source)):
        return None
    values = tuple(source.values())
    # These types have disjoint equality. Bool and float (including signed zero)
    # retain general typed hashing rather than a Python tuple equality shortcut.
    if any(type(value) not in (str, int, type(None)) for value in values):
        return None
    return scalar_values(fields, values, pool, counts)


def scalar_values(fields, values, pool, counts):
    """Intern an already checked, exact scalar row without another input dict."""
    key = fields, values
    row = pool.get(key)
    if row is not None:
        pool.move_to_end(key)
        counts['digest_knowledge_row_hits'] += 1
        return row
    row = ScalarKnowledgeRow(fields, values)
    pool[key] = row
    counts['digest_knowledge_row_builds'] += 1
    if len(pool) > _LIMIT:
        pool.popitem(last=False)
        counts['digest_knowledge_row_evictions'] += 1
    return row


def knowledge_view(view, knowledge):
    """Read current authoritative containers; reuse only equal scalar leaf data."""
    if (type(knowledge) is not PlayerKnowledge
            or getattr(knowledge.view, '__func__', None) is not memory._NATIVE_KNOWLEDGE_VIEW
            or memory.event_view is not memory._NATIVE_EVENT_VIEW):
        return knowledge.view()
    from game.ai.information.runtime_observation import _session
    session = _session.get()
    readers = view.state._observation_readers
    pool = session.knowledge_rows if session is not None else readers.knowledge_rows
    counts = readers.digest_counts
    observed = tuple(rows(knowledge.seen.values(), _SEEN, pool, counts))
    locations = tuple(rows(knowledge.locations.values(), _LOCATION, pool, counts))
    events = []
    for event in knowledge.events[-64:]:
        row = (scalar_row(vars(event), _EVENT_FIELDS, pool, counts)
               if type(event) is PlayerEvent else None)
        events.append(row if row is not None else memory.event_view(event))
    counts['digest_knowledge_views'] += 1
    return {'observed_cards': observed, 'known_locations': locations,
            'recent_events': tuple(events), 'event_count': len(knowledge.events),
            'coverage': 'Zone changes and draws published since this agent joined; no general reveal/scry adapter yet.'}


def rows(sources, fields, pool, counts):
    for source in sources:
        row = scalar_row(source, fields, pool, counts)
        yield dict(source) if row is None else row
