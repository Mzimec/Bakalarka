"""Batch-local arrays and shared immutable semantic rows for tactical fitting."""

from dataclasses import dataclass
from math import sqrt
from typing import NamedTuple

import numpy as np


FIT_KERNELS = ("reference", "semantic", "arrays", "combined")
ROW_NAMES = ("entities", "relations", "actions", "arguments")


class FitTarget(NamedTuple):
    policy: np.ndarray
    outcome: float
    visit_policy: np.ndarray
    terminal: float
    transition: np.ndarray | None
    policy_weight: float
    value_weight: float


@dataclass(frozen=True)
class FittingBatch:
    features: dict
    targets: list

    def __len__(self):
        return len(self.targets)

    def __iter__(self):
        return iter(self.targets)


def batch_inputs(batch):
    if isinstance(batch, FittingBatch):
        return batch.features
    return [(item.state, item.actions) for item in batch]


class SemanticRows:
    """Keep immutable raw features and bundle multiplicity across weight updates."""

    def __init__(self, bundles, width):
        identities = {}
        self.bundles = bundles
        self.by_identity = {id(bundle): i for i, bundle in enumerate(bundles)}
        self.by_content = {bundle: i for i, bundle in enumerate(bundles)}
        self.ids = tuple(np.asarray([identities.setdefault(row, len(identities)) for row in bundle], dtype=np.intp)
                         for bundle in bundles)
        self.features = np.asarray(list(identities), dtype=np.float64).reshape(-1, width)
        self.features.setflags(write=False)

    def id(self, bundle):
        found = self.by_identity.get(id(bundle))
        return self.by_content[bundle] if found is None else found

    def prepare(self, sources, deduplicate):
        references = np.concatenate(sources)
        if not len(references):
            return self.features[:0], references, references, None
        if deduplicate:
            ids, inverse = np.unique(references, return_inverse=True)
            rows = [self.ids[i] for i in ids]
            atom_ids, atoms = np.unique(np.concatenate(rows), return_inverse=True)
            owners = np.repeat(np.arange(len(ids)), list(map(len, rows)))
            multiplicity = np.zeros((len(ids), len(atom_ids)))
            np.add.at(multiplicity, (owners, atoms), 1)
            return self.features[atom_ids], owners, inverse, multiplicity
        rows = [self.ids[i] for i in references]
        owners = np.repeat(np.arange(len(rows)), list(map(len, rows)))
        return self.features[np.concatenate(rows)], owners, np.arange(len(rows)), None


def offsets(counts):
    return np.concatenate(([0], np.cumsum(counts, dtype=np.intp)))


def rebase(local, start):
    return np.where(local >= 0, local + start, -1)


def from_shards(rows, groups):
    """Gather only the chosen positions, preserving the randomized batch order."""
    data = {"globals": np.asarray([shard.data["state"][index] for shard, index in rows], dtype=np.float64)}
    tables, indexes, counts, owners = {}, {}, {}, {}
    for name in ROW_NAMES:
        spans = [(shard.data, slice(*shard.data[name + "_offsets"][i:i + 2])) for shard, i in rows]
        tables[name] = np.concatenate([archive[name][span] for archive, span in spans], dtype=np.float64)
        indexes[name] = np.concatenate([archive[name + "_index"][span] for archive, span in spans], dtype=np.intp)
        counts[name] = np.asarray([span.stop - span.start for _, span in spans], dtype=np.intp)
        owners[name] = np.repeat(np.arange(len(rows)), counts[name])

    entity_offset = offsets(counts["entities"])
    owner, gfrom, gto, gbundles, parents = indexes["arguments"].T
    gowners = owner + offsets(counts["actions"])[owners["arguments"]]
    parents = rebase(parents, offsets(counts["arguments"])[owners["arguments"]])
    gsource = rebase(gfrom, entity_offset[owners["arguments"]])
    gtarget = rebase(gto, entity_offset[owners["arguments"]])
    if np.any(gowners[1:] < gowners[:-1]):
        # Older inputs can interleave trees from different actions. Match the
        # reference grouping and keep the original relative order in each tree.
        order = np.argsort(gowners, kind="stable")
        inverse = np.empty_like(order)
        inverse[order] = np.arange(len(order))
        parent_map = np.append(inverse, -1)
        parents = parent_map[parents[order]]
        gowners, gsource, gtarget, gbundles = (values[order] for values in (gowners, gsource, gtarget, gbundles))
        tables["arguments"] = tables["arguments"][order]

    data.update(tables, counts=counts["actions"], egroups=indexes["entities"][:, 0] + owners["entities"] * groups,
                ebundles=indexes["entities"][:, 1], rowners=owners["relations"], aowners=owners["actions"],
                rsource=rebase(indexes["relations"][:, 0], entity_offset[owners["relations"]]),
                rtarget=rebase(indexes["relations"][:, 1], entity_offset[owners["relations"]]),
                asource=rebase(indexes["actions"][:, 0], entity_offset[owners["actions"]]),
                abundles=indexes["actions"][:, 1], gowners=gowners, gsource=gsource, gtarget=gtarget,
                gbundles=gbundles, parents=parents)
    return FittingBatch(data, [shard.target(i) for shard, i in rows])


def from_objects(items, model, semantics):
    """Pack the original immutable records for the semantic-only comparison."""
    rows = {name: [] for name in ROW_NAMES}
    meta = {name: [] for name in ("egroups", "ebundles", "rsource", "rtarget", "rowners", "asource", "abundles", "aowners",
                                  "gsource", "gtarget", "gowners", "gbundles", "parents", "counts")}

    def reference(index, offset):
        return index + offset if index >= 0 else -1

    for sample, (state, actions) in enumerate(items):
        state.validate()
        start = len(rows["entities"])
        rows["entities"].extend(state.entities)
        meta["egroups"].extend(sample * model.groups + group for group in state.groups)
        meta["ebundles"].extend(semantics.id(bundle) for bundle in state.semantics)
        for source, target, row in state.relations:
            rows["relations"].append(row)
            meta["rsource"].append(reference(source, start))
            meta["rtarget"].append(reference(target, start))
            meta["rowners"].append(sample)
        meta["counts"].append(len(actions))
        for action in actions:
            action.validate(state)
            owner = len(rows["actions"])
            rows["actions"].append(action.features)
            meta["asource"].append(reference(action.source, start))
            meta["abundles"].append(semantics.id(action.semantics))
            meta["aowners"].append(sample)
            base = len(rows["arguments"])
            for argument, parent in zip(action.arguments, action.argument_parents):
                rows["arguments"].append(argument.features)
                meta["gsource"].append(reference(argument.source, start))
                meta["gtarget"].append(reference(argument.target, start))
                meta["gowners"].append(owner)
                meta["gbundles"].append(semantics.id(argument.semantics))
                meta["parents"].append(reference(parent, base))
    packed = {key: np.asarray(value, dtype=np.intp) for key, value in meta.items()}
    for name, width in zip(ROW_NAMES, (model.entity_size, model.relation_size, model.action_size, model.argument_size)):
        packed[name] = np.asarray(rows[name], dtype=np.float64).reshape(-1, width)
    packed["globals"] = np.asarray([state.globals for state, _ in items], dtype=np.float64)
    return packed


def argument_depths(parents):
    depths = np.zeros(len(parents), dtype=np.intp)
    for index in np.flatnonzero(parents >= 0):
        depths[index] = depths[parents[index]] + 1
    return depths


def stack_message_links(relations, source, target, egroups, groups):
    stacks = np.full(len(egroups), -1, dtype=np.int64)
    valid = (source >= 0) & (target >= 0)
    links = np.flatnonzero((relations[:, 3] != 0) & valid)
    links = links[np.isin(egroups[target[links]] % groups, (2, 7))]
    stacks[source[links]] = target[links]
    messages = np.flatnonzero((relations[:, 4] != 0) & valid)
    messages = messages[stacks[source[messages]] >= 0]
    spells = stacks[source[messages]]
    return messages, spells, 1 / np.bincount(spells)[spells]


def argument_hidden(inputs, parents, weights):
    depths = argument_depths(parents)
    base = inputs @ weights["wargument"] + weights["bargument"]
    hidden, children = np.zeros_like(base), np.zeros_like(base)
    for depth in range(int(depths.max(initial=-1)), -1, -1):
        rows = np.flatnonzero(depths == depth)
        hidden[rows] = np.tanh(base[rows] + children[rows] @ weights["wtree"])
        valid = rows[parents[rows] >= 0]
        np.add.at(children, parents[valid], hidden[valid])
    return hidden, (parents, depths, children), parents < 0


def project(model, packed, semantics, deduplicate):
    """Use the same projections, pooling, masks and value scaling as the reference model."""
    weights, h = model.weights, model.hidden
    data = packed.copy()

    def layer(inputs, name):
        return np.tanh(inputs @ weights["w" + name] + weights["b" + name])

    bundle_keys = ("ebundles", "abundles", "gbundles")
    if model.measure_packing is not None:
        Xsem, semowners, inverse, multiplicity = model.measure_packing(
            "pack_semantics", semantics.prepare, [data[key] for key in bundle_keys], deduplicate)
    else:
        Xsem, semowners, inverse, multiplicity = semantics.prepare([data[key] for key in bundle_keys], deduplicate)
    hsem = layer(Xsem, "sem")
    if multiplicity is None:
        pooled = np.zeros((len(inverse), h))
        np.add.at(pooled, semowners, hsem)
    else:
        pooled = multiplicity @ hsem
    for key in bundle_keys:
        end = len(data[key])
        data[key], inverse = inverse[:end], inverse[end:]

    Xe = np.concatenate((data["entities"], pooled[data["ebundles"]]), axis=1)
    he = layer(Xe, "entity")
    endpoints = np.vstack((he, np.zeros((1, h))))
    Xr = np.concatenate((data["relations"], endpoints[data["rsource"]], endpoints[data["rtarget"]]), axis=1)
    hr = layer(Xr, "relation")
    places = len(data["globals"])
    groups = np.zeros((places * model.groups, h))
    relation_pool = np.zeros((places, h))
    np.add.at(groups, data["egroups"], he)
    np.add.at(relation_pool, data["rowners"], hr)
    group_counts = np.bincount(data["egroups"], minlength=len(groups))
    relation_counts = np.bincount(data["rowners"], minlength=places)
    if model.relation_pooling != "sum":
        scale = model._relation_scale(relation_counts)
        relation_pool *= scale[:, None]
        data["relation_scale"] = scale
    if model.mean_entity_groups:
        scale = 1 / np.maximum(group_counts, 1)
        groups *= scale[:, None]
        data["group_scale"] = scale
    Xs = np.concatenate((data["globals"], groups.reshape(places, -1),
                         np.log1p(group_counts.reshape(places, -1)), relation_pool,
                         np.log1p(relation_counts)[:, None]), axis=1)
    data.update(Xsem=Xsem, hsem=hsem, pooled_sem=pooled, semowners=semowners, semantic_multiplicity=multiplicity,
                Xe=Xe, he=he, Xr=Xr, hr=hr, Xs=Xs, endpoints=endpoints)
    if model.stack_context == "entity-mean":
        endpoints = model._contextual_endpoints(data)
    Xg = np.concatenate((data["arguments"], endpoints[data["gsource"]], endpoints[data["gtarget"]],
                         pooled[data["gbundles"]]), axis=1)
    hg, argument_aux, roots = argument_hidden(Xg, data["parents"], weights)
    pooled_arguments = np.zeros((len(data["actions"]), h))
    np.add.at(pooled_arguments, data["gowners"][roots], hg[roots])
    Xa = np.concatenate((data["actions"], endpoints[data["asource"]], pooled[data["abundles"]], pooled_arguments), axis=1)
    hs, ha = layer(Xs, "s"), layer(Xa, "a")
    logits = ha @ weights["wp"] + np.sum(ha * hs[data["aowners"]], axis=1) / sqrt(h)
    values = np.tanh(hs @ weights["wv"] + weights["bv"][0])
    data.update(hs=hs, ha=ha, Xg=Xg, hg=hg, argument_aux=argument_aux, argument_roots=roots,
                Xa=Xa, logits=logits, values=values)
    return data
