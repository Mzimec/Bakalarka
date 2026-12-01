"""Opt-in write receipts for a narrow native card identity path.

Revisions invalidate receipts; they are never hashed. Unknown rules, modifiers,
masked identities and custom readers retain the existing live path.
"""
from dataclasses import dataclass

from helper.mutability_objs import ImmutableDict, ImmutableSet
from helper.runtime_object import ImmutableKeyedCollection
from game.game_state.stat import Stat, ModifiableReferenceStat
from game.stat_type import STAT_ABILITIES, STAT_TRIGGERS, STAT_STATIC_ABILITIES, STAT_ATTACH_MODS
from game.ai.information.runtime_digest import (native_card_header, native_card_parts)


@dataclass(frozen=True, eq=False)
class CardReceipt:
    card_token: object
    runtime_token: object
    manager_token: object
    stats: object
    base: object
    primitives: tuple
    mana: tuple
    digest: bytes

    def matches(self, other):
        return (self.card_token is other.card_token and self.runtime_token is other.runtime_token
                and self.manager_token is other.manager_token and self.stats is other.stats
                and self.base is other.base and self.primitives == other.primitives and self.mana == other.mana)


def receipt(row, header, digest=b''):
    card, state = row.card, row.view.state
    if state._effects_dirty or card.attached_to is not None or card.state.skip_untap is not None:
        return None
    # Empty live containers also catch bypasses of their tracked public API.
    for key, kinds in ((STAT_ABILITIES, (ImmutableKeyedCollection,)),
                       (STAT_TRIGGERS, (ImmutableKeyedCollection,)),
                       (STAT_STATIC_ABILITIES, (ImmutableSet, frozenset)),
                       (STAT_ATTACH_MODS, (ImmutableDict,))):
        stat = card.stats.get(key)
        if type(stat) not in (Stat, ModifiableReferenceStat) or type(stat.base_value) not in kinds or stat.base_value:
            return None
    if card.get_ability_defs(state) or card.get_trigger_defs(state):
        return None
    mana = card.get_mana_fields(state)
    if (type(mana) is not tuple or len(mana) != 3
            or type(mana[0]) is not str or type(mana[1]) is not str or type(mana[2]) is not int):
        return None
    runtime = card.state
    data = vars(runtime)
    # Reuse existing tracked-container notifications. Scalar fields are checked
    # in the exact header, so ordinary card writes need no additional hooks.
    if '_observation_fields_revision' not in data:
        data['_observation_fields_revision'] = object()
    return CardReceipt(card.definition, data['_observation_fields_revision'],
        state._cont_effect_manager.change_token, header[0], header[1], header[2], mana, digest)


def card_digest(row):
    """Reuse only a proved complete row; all other paths keep exact live hashing."""
    header = native_card_header(row)
    counts = row.view.state._observation_readers.digest_counts
    if header is None:
        row._actor_receipt = None
        return row._identity_digest_live(native_inputs=None)
    current = receipt(row, header)
    previous = row._actor_receipt
    if current is not None and previous is not None and previous.matches(current):
        counts['actor_card_revision_hits'] += 1
        return previous.digest
    counts['actor_card_revision_misses'] += 1
    digest = row._identity_digest_live(native_inputs=(*header, native_card_parts(row)))
    # Intrinsic abilities may exist even when the base ability map is empty.
    # Never admit them based only on the outer stat table.
    if (current is not None and all(name in row.memo and not row.memo[name]
            for name in ('abilities', 'triggers', 'static_abilities', 'attachment_restrictions'))):
        after = receipt(row, header, digest)
        row._actor_receipt = after if after is not None and current.matches(after) else None
    else:
        row._actor_receipt = None
    return digest
