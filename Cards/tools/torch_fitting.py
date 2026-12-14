"""Float64 PyTorch autograd over the existing compact fitting batch."""

from math import sqrt
import os

import numpy as np

from packed_fitting import FittingBatch, argument_depths, offsets, stack_message_links


class TorchFitting:
    def __init__(self, model, device, precision="float64", transfer_mode="separate"):
        # Deterministic CUDA matmul must be configured before opening a CUDA context.
        if device == "cuda":
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("The optional fitting backend requires PyTorch") from error
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("This PyTorch installation cannot access CUDA")
        torch.use_deterministic_algorithms(True)
        if precision == "float32":
            torch.set_float32_matmul_precision("highest")
        self.torch = torch
        self.model = model
        self.device = torch.device(device)
        self.dtype = {"float64": torch.float64, "float32": torch.float32}[precision]
        self.host_float = np.dtype(precision)
        self.transfer_mode = transfer_mode

    def tensor(self, values):
        dtype = self.dtype if np.asarray(values).dtype.kind == "f" else None
        return self.torch.tensor(values, device=self.device, dtype=dtype)

    def upload(self, arrays):
        if self.transfer_mode == "separate":
            return {key: self.tensor(array) for key, array in arrays.items()}
        result = {}
        for floating, dtype in ((True, self.host_float), (False, np.int64)):
            rows = [(key, np.asarray(array)) for key, array in arrays.items() if (np.asarray(array).dtype.kind == "f") == floating]
            if not rows:
                continue
            data = np.concatenate([array.reshape(-1) for _, array in rows], dtype=dtype)
            packed = self.torch.from_numpy(data).to(self.device, non_blocking=True)
            start = 0
            for key, array in rows:
                stop = start + array.size
                result[key] = packed[start:stop].reshape(array.shape)
                start = stop
        return result

    def memory(self):
        if self.device.type != "cuda":
            return None
        return dict(allocated_peak_bytes=self.torch.cuda.max_memory_allocated(self.device),
                    reserved_peak_bytes=self.torch.cuda.max_memory_reserved(self.device))

    def forward(self, packed, weights):
        torch, model, h = self.torch, self.model, self.model.hidden
        cat = torch.cat

        def layer(inputs, name):
            return (inputs @ weights["w" + name] + weights["b" + name]).tanh()

        def pool(rows, owners, size):
            return rows.new_zeros((size, h)).index_add(0, owners, rows)

        bundle_keys = ("ebundles", "abundles", "gbundles")
        sem, _, inverse, multiplicity = model.fit_semantics.prepare([packed[key] for key in bundle_keys], True)
        split = np.cumsum([len(packed[key]) for key in bundle_keys[:-1]])
        places = len(packed["globals"])
        group_counts = np.bincount(packed["egroups"], minlength=places * model.groups)
        relation_counts = np.bincount(packed["rowners"], minlength=places)
        fields = ("entities", "relations", "globals", "arguments", "actions", "rsource", "rtarget", "rowners",
                  "egroups", "aowners", "asource", "gsource", "gtarget")
        host = {key: packed[key] for key in fields}
        host.update(zip(bundle_keys, np.split(inverse, split)))
        host["sem"] = sem
        host["group_counts"] = np.log1p(group_counts.reshape(places, -1))
        host["relation_counts"] = np.log1p(relation_counts)[:, None]
        if multiplicity is not None:
            host["multiplicity"] = multiplicity
        if model.mean_entity_groups:
            host["group_scale"] = 1 / np.maximum(group_counts, 1)
        if model.relation_pooling != "sum":
            host["relation_scale"] = model._relation_scale(relation_counts)
        if model.stack_context == "entity-mean":
            messages, spells, scales = stack_message_links(packed["relations"], packed["rsource"], packed["rtarget"],
                                                           packed["egroups"], model.groups)
            if len(messages):
                host.update(messages=messages, spells=spells, scales=scales)
        parents = packed["parents"]
        depths = argument_depths(parents)
        levels = range(int(depths.max(initial=-1)), -1, -1)
        for depth in levels:
            indices = np.flatnonzero(depths == depth)
            parent_rows = parents[indices]
            valid = np.flatnonzero(parent_rows >= 0)
            host[depth, "indices"] = indices
            if len(valid):
                host[depth, "parents"] = parent_rows[valid]
                host[depth, "valid"] = valid
        roots = np.flatnonzero(parents < 0)
        host.update(roots=roots, root_owners=packed["gowners"][roots])
        data = self.upload(host)

        hsem = layer(data["sem"], "sem")
        pooled = hsem if multiplicity is None else data["multiplicity"] @ hsem
        he = layer(cat((data["entities"], pooled[data["ebundles"]]), dim=1), "entity")
        endpoints = cat((he, he.new_zeros((1, h))))
        hr = layer(cat((data["relations"], endpoints[data["rsource"]], endpoints[data["rtarget"]]), dim=1), "relation")
        groups = pool(he, data["egroups"], len(group_counts))
        if "group_scale" in data:
            groups = groups * data["group_scale"][:, None]
        relations = pool(hr, data["rowners"], places)
        if "relation_scale" in data:
            relations = relations * data["relation_scale"][:, None]
        hs = layer(cat((data["globals"], groups.reshape(places, -1), data["group_counts"], relations,
                        data["relation_counts"]), dim=1), "s")
        if "messages" in data:
            endpoints = endpoints.index_add(0, data["spells"], hr[data["messages"]] * data["scales"][:, None])
        arguments = cat((data["arguments"], endpoints[data["gsource"]], endpoints[data["gtarget"]],
                         pooled[data["gbundles"]]), dim=1)
        base = arguments @ weights["wargument"] + weights["bargument"]
        hidden, children = torch.zeros_like(base), torch.zeros_like(base)
        for depth in levels:
            rows = data[depth, "indices"]
            values = (base[rows] + children[rows] @ weights["wtree"]).tanh()
            hidden = hidden.index_copy(0, rows, values)
            if (depth, "parents") in data:
                children = children.index_add(0, data[depth, "parents"], values[data[depth, "valid"]])
        pooled_arguments = pool(hidden[data["roots"]], data["root_owners"], len(data["actions"]))
        ha = layer(cat((data["actions"], endpoints[data["asource"]], pooled[data["abundles"]], pooled_arguments), dim=1), "a")
        ao = data["aowners"]
        state = hs[ao]
        logits = ha @ weights["wp"] + (ha * state).sum(dim=1) / sqrt(h)
        value_logits = hs @ weights["wv"] + weights["bv"][0]
        return logits, value_logits, state, ha, ao

    def loss_gradients(self, batch, *, weight_decay=0.0001, value_weight=1.0):
        torch, model = self.torch, self.model
        if not isinstance(batch, FittingBatch) or not len(batch) or any(not np.isfinite(v) or v < 0 for v in (weight_decay, value_weight)):
            raise ValueError("PyTorch fitting requires a nonempty packed batch and valid loss weights")
        weights = {key: value.requires_grad_() for key, value in self.upload(model.weights).items()}
        logits, value_logits, state, actions, owners = self.forward(batch.features, weights)
        expected = np.asarray([item.outcome for item in batch])
        if not np.isfinite(expected).all() or np.any(np.abs(expected) > 1):
            raise ValueError("Invalid value targets")
        counts = batch.features["counts"]
        for item, count in zip(batch, counts):
            if not count and not item.policy_weight and item.policy.shape == (0,):
                continue
            if item.policy.shape != (count,) or not count or np.any(item.policy < 0) or not np.isclose(item.policy.sum(), 1):
                raise ValueError("Invalid policy target")
        policy_weights = np.asarray([item.policy_weight for item in batch], dtype=np.float64)
        value_weights = np.asarray([item.value_weight for item in batch], dtype=np.float64)
        labels = self.upload(dict(outcomes=expected, policy_scale=policy_weights / max(1., policy_weights.sum()),
                                  value_scale=value_weights / max(1., value_weights.sum()),
                                  policies=np.concatenate([item.policy for item in batch])))
        policy_scale = labels["policy_scale"][owners]
        value_scale, targets = labels["value_scale"], labels["outcomes"]
        maximum = logits.new_full((len(batch),), -torch.inf).scatter_reduce(0, owners, logits.detach(), reduce="amax")
        centered = logits - maximum[owners]
        sums = logits.new_zeros(len(batch)).index_add(0, owners, centered.exp())
        policy_loss = -(labels["policies"] * (centered - sums[owners].log()) * policy_scale).sum()
        if model.value_objective == "bce":
            errors = torch.nn.functional.binary_cross_entropy_with_logits(2 * value_logits, (targets + 1) / 2, reduction="none")
        else:
            errors = (value_logits.tanh() - targets).square()
        value_loss = (errors * value_scale).sum()
        transition_loss = logits.new_zeros(())
        labeled = [i for i, item in enumerate(batch) if item.transition is not None]
        if labeled:
            from transition_training import TRANSITION_SCALE

            starts = offsets(counts)
            rows = self.tensor(np.asarray([j for i in labeled for j in range(starts[i], starts[i + 1])]))
            left, right = state[rows], actions[rows]
            inputs = torch.cat((left, right, left * right), dim=1)
            truth = self.tensor(np.stack([batch.targets[i].transition for i in labeled]) / TRANSITION_SCALE)
            error = (inputs @ weights["wtransition"] + weights["btransition"]).reshape(truth.shape) - truth
            transition_loss = (error.square().sum() + 2 * (error[:, 1] - error[:, 0]).square().sum()) / error.numel()
        regularization = weight_decay / 2 * sum(value.square().sum() for key, value in weights.items() if key.startswith("w"))
        loss = policy_loss + value_weight * value_loss + model.transition_weight * transition_loss + regularization
        grads = torch.autograd.grad(loss, tuple(weights.values()), allow_unused=True)
        metrics = (policy_loss, value_loss, transition_loss, regularization, loss)
        flattened = [(torch.zeros_like(weight) if grad is None else grad).reshape(-1)
                     for weight, grad in zip(weights.values(), grads)]
        payload = torch.cat([torch.stack(metrics), *flattened]).detach().cpu().numpy().astype(np.float64, copy=False)
        result = dict(zip(("policy_loss", "value_loss", "transition_loss", "regularization", "loss"), map(float, payload[:5])))
        gradients = np.split(payload[5:], np.cumsum([value.numel() for value in weights.values()])[:-1])
        return result, {key: grad.reshape(weight.shape) for (key, weight), grad in zip(weights.items(), gradients)}
