"""Offline targets on retained same-seat roots (not a full decision trajectory)."""
from collections import defaultdict
import numpy as np

LANES = {
    "mc": ("mc", 1., 0.),
    "search-0.25": ("search", .25, 0.),
    "search-0.5": ("search", .5, 0.),
    "td-search-0.5": ("td-search", .5, 0.),
    "td-search-0.8": ("td-search", .8, 0.),
    "td-frozen-0.5": ("td-frozen", .5, 0.),
    "td-frozen-0.8": ("td-frozen", .8, 0.),
}


def make_targets(data, frozen, mode, amount, cheap_weight=0.):
    """Use actual terminal labels; never bootstrap from placeholder or masked rows.

    Search targets use current root or later retained roots. Lambda is per retained
    eligible root, not per engine decision. Frozen targets use an immutable model.
    Cheap roots have configurable confidence; value-only rows retain terminal labels.
    """
    if mode not in {"mc", "search", "td-search", "td-frozen"} or not 0 <= amount <= 1 or not 0 <= cheap_weight <= 1:
        raise ValueError("Invalid target parameters")
    z = np.asarray(data["outcome"], dtype=np.float64)
    n = len(z)
    ids = np.asarray(data["decision_id"])
    seeds, seats = data["seeds"], data["seats"]
    weights = np.asarray(data.get("value_weight", np.ones(n)))
    offsets = np.asarray(data["actions_offsets"])
    root = np.asarray(data["root_value"], dtype=np.float64)
    frozen = np.asarray(frozen, dtype=np.float64)
    flags = np.asarray(data["context_flags"])
    if any(np.shape(x) != (n,) for x in (ids, seeds, seats, weights, root, frozen, flags)) or offsets.shape != (n+1,):
        raise ValueError("Incompatible archived target shapes")
    if not np.isfinite(root).all() or not np.isfinite(frozen).all() or np.any(np.abs(root) > 1) or np.any(np.abs(frozen) > 1):
        raise ValueError("Invalid bootstrap values")
    valid = (weights > 0) & np.isin(z, (-1, 0, 1))
    if np.any((weights > 0) & ~valid):
        raise ValueError("Unmasked nonterminal outcome")
    searched = valid & (ids > 0) & (np.diff(offsets) > 0)
    confidence = np.where((flags & 4) != 0, cheap_weight, 1.)
    target = z.copy()
    tracks = defaultdict(list)
    for i in np.flatnonzero(searched):
        tracks[int(seeds[i]), int(seats[i])].append(i)
    links = 0
    for track in tracks.values():
        track.sort(key=ids.__getitem__)
        if len(set(ids[track])) != len(track) or len(set(z[track])) != 1:
            raise ValueError("Duplicate decision or inconsistent terminal label within game/seat")
        if mode == "search":
            target[track] = z[track] + amount * confidence[track] * (root[track] - z[track])
        elif mode.startswith("td-"):
            source = root if mode == "td-search" else frozen
            for i, later in zip(track[-2::-1], track[:0:-1]):
                mix = (1 - amount) * confidence[later]
                target[i] = target[later] + mix * (source[later] - target[later])
                links += 1
    return target, dict(eligible=int(valid.sum()), searched=int(searched.sum()), tracks=len(tracks),
                        links=links, changed=int(np.count_nonzero(valid & (target != z))))
