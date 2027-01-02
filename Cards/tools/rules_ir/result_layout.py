"""Experimental fixed-frame layout from the R1-M binding plan.

This is metadata for a separate, bounded runtime storage component. It does
not alter the installed VM, bytecode, graph schema, or continuation ABI.
"""
from dataclasses import dataclass
from enum import Enum
import re

from .bindings import analyze_bindings
from .semantic import LIMIT, MAX_SLOTS, Type

TARGET_COLLECTION_SLOT = MAX_SLOTS
MAX_COLLECTION_SIZE = 32
MAX_WORDS = 128


class FrameKind(str, Enum):
    INTEGER = "integer"
    BOOLEAN = "boolean"
    PLAYER = "player"
    OBJECT = "object"
    COLLECTION = "collection"


_VALUE_KINDS = {
    Type.INT: FrameKind.INTEGER,
    Type.BOOL: FrameKind.BOOLEAN,
    Type.PLAYER: FrameKind.PLAYER,
    Type.OBJECT_REF: FrameKind.OBJECT,
}


@dataclass(frozen=True, slots=True)
class FrameSlot:
    slot: int
    kind: FrameKind
    offset: int
    capacity: int = 0

    @property
    def words(self):
        return 1 + self.capacity if self.kind is FrameKind.COLLECTION else 1


@dataclass(frozen=True, slots=True)
class FrameSite:
    path: tuple[int, ...]
    live_mask: int
    result_slot: int | None


@dataclass(frozen=True, slots=True)
class ResultLayout:
    slots: tuple[FrameSlot, ...]
    sites: tuple[FrameSite, ...]
    word_count: int

    @property
    def payload_bytes(self):
        return self.word_count * 8


def plan_result_layout(program, *, target_collection_capacity=None, word_budget=MAX_WORDS):
    """Allocate only the slots needed at a suspension or on resume.

    Query and live bindings are ephemeral. The external target collection
    requires an explicit bound; a malformed or unrepresentable result never
    silently becomes a scalar or an unbounded allocation.
    """
    if type(word_budget) is not int or not 0 <= word_budget <= MAX_WORDS:
        raise ValueError(f"word budget must be an integer in [0, {MAX_WORDS}]")
    if target_collection_capacity is not None and (
        type(target_collection_capacity) is not int
        or not 1 <= target_collection_capacity <= MAX_COLLECTION_SIZE
    ):
        raise ValueError(f"collection capacity must be an integer in [1, {MAX_COLLECTION_SIZE}]")

    plan = analyze_bindings(program)
    by_slot = {b.slot: b for b in plan.bindings}
    kinds = {}
    sites = []

    for suspension in plan.suspensions:
        live = set(suspension.live_slots)
        needed = set(live)
        if suspension.result_slot is not None:
            if suspension.result_slot in live:
                raise ValueError("resume result cannot be captured before it exists")
            result = by_slot[suspension.result_slot]
            if result.kind != "choose_binary" or result.type is not Type.BOOL:
                raise ValueError("unsupported resume result type")
            needed.add(suspension.result_slot)

        for slot in needed:
            binding = by_slot[slot]
            if binding.kind not in ("let", "choose_binary") or binding.type not in _VALUE_KINDS:
                raise ValueError(f"slot {slot}: unsupported continuation type {binding.type.value}")
            kinds[slot] = (_VALUE_KINDS[binding.type], 0)
        if suspension.target_collection_live:
            if target_collection_capacity is None:
                raise ValueError("live target collection requires an explicit capacity")
            kinds[TARGET_COLLECTION_SLOT] = (FrameKind.COLLECTION, target_collection_capacity)
            live.add(TARGET_COLLECTION_SLOT)

        mask = sum(1 << slot for slot in live)
        sites.append(FrameSite(suspension.path, mask, suspension.result_slot))

    slots = []
    offset = 0
    for slot, (kind, capacity) in sorted(kinds.items()):
        s = FrameSlot(slot, kind, offset, capacity)
        if offset + s.words > word_budget:
            raise ValueError("typed result layout exceeds word budget")
        slots.append(s)
        offset += s.words
    return ResultLayout(tuple(slots), tuple(sites), offset)


def emit_result_layout_cpp(layout, name):
    """Emit C++ descriptors. Paths are compiler metadata, not runtime PCs."""
    if type(name) is not str or not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", name):
        raise ValueError("invalid C++ layout identifier")
    # Emission deliberately requires planner-produced canonical metadata.
    if (not isinstance(layout, ResultLayout) or type(layout.word_count) is not int
            or type(layout.slots) is not tuple or type(layout.sites) is not tuple):
        raise ValueError("invalid result layout")
    offset = 0
    prior_slot = -1
    occupied = 0
    by_slot = {}
    for s in layout.slots:
        if (not isinstance(s, FrameSlot) or type(s.slot) is not int or not prior_slot < s.slot <= TARGET_COLLECTION_SLOT
                or not isinstance(s.kind, FrameKind) or type(s.offset) is not int or s.offset != offset
                or type(s.capacity) is not int):
            raise ValueError("noncanonical result slot")
        if s.kind is FrameKind.COLLECTION:
            if not 1 <= s.capacity <= MAX_COLLECTION_SIZE:
                raise ValueError("invalid collection capacity")
        elif s.capacity or s.slot == TARGET_COLLECTION_SLOT:
            raise ValueError("invalid scalar slot capacity")
        occupied |= 1 << s.slot
        by_slot[s.slot] = s
        prior_slot = s.slot
        offset += s.words
    if offset != layout.word_count or offset > MAX_WORDS:
        raise ValueError("invalid result word count")
    prior_path = None
    for site in layout.sites:
        if (not isinstance(site, FrameSite) or type(site.live_mask) is not int
                or site.live_mask < 0 or site.live_mask & ~occupied
                or type(site.path) is not tuple or any(type(i) is not int or i < 0 for i in site.path)
                or (prior_path is not None and site.path <= prior_path)):
            raise ValueError("invalid suspension metadata")
        prior_path = site.path
        if site.result_slot is not None:
            if (type(site.result_slot) is not int or site.result_slot not in by_slot
                    or by_slot[site.result_slot].kind is not FrameKind.BOOLEAN
                    or site.live_mask & (1 << site.result_slot)):
                raise ValueError("invalid resume result")

    ns = "cards::r1::results"
    name = "r1_result_" + name  # Even a C++ keyword can be a valid semantic identifier.
    output = [f"static_assert({ns}::lexical_slots == {MAX_SLOTS});",
              f"static_assert({ns}::max_collection_size == {MAX_COLLECTION_SIZE});",
              f"static_assert({ns}::max_words == {MAX_WORDS});",
              f"static_assert({ns}::integer_limit == {LIMIT});",
              f"inline constexpr auto {name} = [] {{",
              f"    {ns}::Layout layout{{}};"]
    for s in layout.slots:
        output.append(f"    layout.slots[{s.slot}] = "
                      f"{{{ns}::Kind::{s.kind.value}, {s.offset}, {s.capacity}}};")
    output.extend(["    return layout;", "}();",
                   f"static_assert({name}.valid_for({layout.word_count}));",
                   f"inline constexpr std::array<{ns}::SuspensionSite, {len(layout.sites)}> {name}_sites{{{{"])
    for site in layout.sites:
        result = -1 if site.result_slot is None else site.result_slot
        output.append(f"    {{{site.live_mask}ull, {result}}},")
    output.append("}};")
    for i in range(len(layout.sites)):
        output.append(f"static_assert({name}_sites[{i}].valid_for({name}));")
    return "\n".join(output) + "\n"
