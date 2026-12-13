"""Train an action-conditioned combat transition head on the schema-4 encoder."""

from io import BytesIO
from math import sqrt

import numpy as np

from game.ai.training.tactical_model import TacticalPolicyValueModel
from packed_fitting import FIT_KERNELS, SemanticRows, batch_inputs, from_objects, project


TRANSITION_FIELDS = ("own_life", "opponent_life", "own_hand", "opponent_hand",
                     "own_creatures", "opponent_creatures", "own_ready_creatures", "opponent_ready_creatures")
TRANSITION_SCALE = np.asarray((20, 20, 8, 8, 8, 8, 8, 8), dtype=np.float64)
HEAD_PARAMETERS = ("wtransition", "btransition")
RELATION_POOLING = ("sum", "mean", "sqrt", "log-mean")
VALUE_OBJECTIVES = ("mse", "bce")
STACK_CONTEXTS = ("none", "arguments", "entity-mean")


class TransitionPolicyValueModel(TacticalPolicyValueModel):
    def __init__(self, *, transition_weight, hidden, seed, relation_pooling="sum", mean_entity_groups=False,
                 value_objective="mse", stack_context="none"):
        super().__init__(hidden=hidden, seed=seed)
        if relation_pooling not in RELATION_POOLING:
            raise ValueError(f"Unknown relation pooling {relation_pooling}")
        self.relation_pooling = relation_pooling
        self.mean_entity_groups = mean_entity_groups
        if value_objective not in VALUE_OBJECTIVES:
            raise ValueError(f"Unknown value objective {value_objective}")
        self.value_objective = value_objective
        if stack_context not in STACK_CONTEXTS or (stack_context != "none" and
                                                   (relation_pooling != "mean" or not mean_entity_groups)):
            raise ValueError("Stack context requires dual mean pooling")
        self.stack_context = stack_context
        self.fit_kernels = "reference"
        self.transition_weight = transition_weight
        rng = np.random.default_rng(seed ^ 0x434F4D42)
        self.weights["wtransition"] = rng.normal(0, 0.01 / sqrt(3 * hidden), (3 * hidden, len(TRANSITION_FIELDS)))
        self.weights["btransition"] = np.zeros(len(TRANSITION_FIELDS))
        for key in HEAD_PARAMETERS:
            self.first[key] = np.zeros_like(self.weights[key])
            self.second[key] = np.zeros_like(self.weights[key])

    def resume(self, base, path):
        self.step, self.training_games_seen = base.step, base.training_games_seen
        with np.load(path, allow_pickle=False) as archive:
            version = int(archive["transition_version"]) if "transition_version" in archive else 0
            if version not in (0, 1):
                raise ValueError("Unsupported transition checkpoint version")
            for prefix, rows, existing in (("w", self.weights, base.weights), ("m", self.first, base.first),
                                            ("v", self.second, base.second)):
                rows.update(existing)
                if version:
                    for key in HEAD_PARAMETERS:
                        value = archive[f"{prefix}_{key}"]
                        if value.shape != rows[key].shape or not np.isfinite(value).all():
                            raise ValueError("Invalid transition checkpoint parameters")
                        rows[key] = np.asarray(value, dtype=np.float64).copy()
        return bool(version)

    def to_bytes(self):
        # Keep the standard policy/value revision readable by the legacy loader.
        base = TacticalPolicyValueModel(hidden=self.hidden)
        base.step, base.training_games_seen = self.step, self.training_games_seen
        extra = {"transition_version": np.asarray(1)}
        for prefix, rows, regular in (("w", self.weights, base.weights), ("m", self.first, base.first),
                                      ("v", self.second, base.second)):
            for key in regular:
                regular[key] = rows[key]
            for key in HEAD_PARAMETERS:
                extra[f"{prefix}_{key}"] = rows[key]
        with np.load(BytesIO(base.to_bytes()), allow_pickle=False) as archive, BytesIO() as stream:
            np.savez(stream, **archive, **extra)
            return stream.getvalue()

    def _transition_input(self, data):
        state = data["hs"][data["aowners"]]
        action = data["ha"]
        return np.concatenate((state, action, state * action), axis=1)

    def configure_fitting(self, kernels, bundles, measure=None):
        if kernels not in FIT_KERNELS:
            raise ValueError(f"Unknown fitting kernels {kernels}")
        self.fit_kernels = kernels
        if kernels != "reference":
            self.fit_semantics = SemanticRows(bundles, self.semantic_size)
            self.measure_packing = measure

    def _relation_scale(self, relation_counts):
        counts = relation_counts.astype(np.float64)
        scale = np.ones_like(counts)
        present = counts > 0
        if self.relation_pooling == "mean":
            scale[present] = 1 / counts[present]
        elif self.relation_pooling == "sqrt":
            scale[present] = 1 / np.sqrt(counts[present])
        elif self.relation_pooling == "log-mean":
            scale[present] = np.log1p(counts[present]) / counts[present]
        return scale

    def _forward(self, items, *, use_native=False):
        if self.fit_kernels != "reference" and not use_native:
            if isinstance(items, dict):
                packed = items
            elif self.measure_packing is not None:
                packed = self.measure_packing("pack_objects", from_objects, items, self, self.fit_semantics)
            else:
                packed = from_objects(items, self, self.fit_semantics)
            return project(self, packed, self.fit_semantics, self.fit_kernels != "arrays")
        if self.relation_pooling == "sum" and not self.mean_entity_groups:
            return super()._forward(items, use_native=use_native)
        if use_native:
            raise ValueError("Normalized inference requires a native model exported with pooling metadata")
        # The reference encoder already gives us the per-state relation sums and
        # the action embeddings. Only the state projection and output heads use
        # the changed input, so reuse the rest of that forward pass.
        data = super()._forward(items)
        if self.relation_pooling != "sum":
            scale = self._relation_scale(data["relation_counts"])
            data["relation_pool"] *= scale[:, None]
            data["relation_scale"] = scale
            data["Xs"][:, -self.hidden - 1:-1] = data["relation_pool"]
        if self.mean_entity_groups:
            data["group_scale"] = 1 / np.maximum(data["group_counts"].reshape(-1), 1)
            groups = data["groups"] * data["group_scale"][:, None]
            data["Xs"][:, self.global_size:self.global_size + self.groups * self.hidden] = groups.reshape(len(items), -1)
        if self.stack_context == "entity-mean":
            self._encode_contextual_actions(data, items)
        weights = self.weights
        state = np.tanh(data["Xs"] @ weights["ws"] + weights["bs"])
        actions = data["ha"]
        logits = actions @ weights["wp"] + np.sum(actions * state[data["aowners"]], axis=1) / sqrt(self.hidden)
        values = np.tanh(state @ weights["wv"] + weights["bv"][0])
        data.update(hs=state, logits=logits, values=values)
        return data

    def _contextual_endpoints(self, data):
        # Relation types 3 and 4 connect a public stack entity to its
        # spell card and its targets respectively. Only spell cards get
        # a residual based on messages to their visible targets.
        source, target = data["rsource"], data["rtarget"]
        rows = data["Xr"]
        stacks = np.full(len(data["he"]), -1, dtype=np.int64)
        valid = (source >= 0) & (target >= 0)
        links = np.flatnonzero((rows[:, 3] != 0) & valid)
        links = links[np.isin(data["egroups"][target[links]] % self.groups, (2, 7))]
        stacks[source[links]] = target[links]
        messages = np.flatnonzero((rows[:, 4] != 0) & valid)
        messages = messages[stacks[source[messages]] >= 0]
        if not len(messages):
            return data["endpoints"]
        spells = stacks[source[messages]]
        scales = 1 / np.bincount(spells)[spells]
        endpoints = data["endpoints"].copy()
        np.add.at(endpoints, spells, data["hr"][messages] * scales[:, None])
        data.update(context_messages=messages, context_spells=spells, context_scales=scales)
        return endpoints

    def _encode_contextual_actions(self, data, items):
        endpoints = self._contextual_endpoints(data)
        if endpoints is data["endpoints"]:
            return
        h = self.hidden
        argument_inputs = data["Xg"]
        argument_inputs[:, self.argument_size:self.argument_size + h] = endpoints[data["gsource"]]
        argument_inputs[:, self.argument_size + h:self.argument_size + 2 * h] = endpoints[data["gtarget"]]
        arguments, auxiliary, roots = self._argument_hidden(argument_inputs, items)
        action_inputs = data["Xa"]
        action_inputs[:, self.action_size:self.action_size + h] = endpoints[data["asource"]]
        pooled = action_inputs[:, -h:]
        pooled.fill(0.)
        np.add.at(pooled, data["gowners"][roots], arguments[roots])
        action = np.tanh(action_inputs @ self.weights["wa"] + self.weights["ba"])
        data.update(hg=arguments, argument_aux=auxiliary, argument_roots=roots, ha=action)

    def predict_transitions(self, items):
        encoded = self._transition_input(self._forward(items))
        return (encoded @ self.weights["wtransition"] + self.weights["btransition"]) * TRANSITION_SCALE

    def _transition_gradients(self, data, batch):
        inputs = self._transition_input(data)
        prediction = inputs @ self.weights["wtransition"] + self.weights["btransition"]
        gradient = np.zeros_like(prediction)
        offset, pairs = 0, 0
        absolute_error, contrast_error = 0.0, 0.0
        for item, actions in zip(batch, data["counts"]):
            if item.transition is not None:
                scope = slice(offset, offset + actions)
                error = prediction[scope] - item.transition / TRANSITION_SCALE
                difference = error[1] - error[0]
                absolute_error += float(np.sum(error ** 2))
                contrast_error += float(np.sum(difference ** 2))
                # The contrast term teaches the shared trunk which changes differ between actions.
                gradient[scope] = error + np.stack((-2 * difference, 2 * difference))
                pairs += 1
            offset += actions
        normalizer = max(1, 2 * pairs * len(TRANSITION_FIELDS))
        loss = (absolute_error + 2 * contrast_error) / normalizer
        gradient *= 2 * self.transition_weight / normalizer
        upstream = gradient @ self.weights["wtransition"].T
        state_grad, action_grad, joint_grad = np.split(upstream, 3, axis=1)
        state_grad = state_grad + joint_grad * data["ha"]
        action_grad = action_grad + joint_grad * data["hs"][data["aowners"]]
        return loss, state_grad, action_grad, dict(wtransition=inputs.T @ gradient, btransition=gradient.sum(axis=0))

    def loss_gradients(self, batch, *, weight_decay=0.0001, value_weight=1.0):
        """Backpropagate the three losses through one shared Deep Sets forward pass."""
        if not batch or any(not np.isfinite(v) or v < 0 for v in (weight_decay, value_weight)):
            raise ValueError("Invalid training batch or loss weights")
        data = self._forward(batch_inputs(batch))
        hidden, weights = self.hidden, self.weights
        targets = np.asarray([item.outcome for item in batch])
        policy_weights = np.asarray([getattr(item, "policy_weight", 1.0) for item in batch], dtype=np.float64)
        value_weights = np.asarray([getattr(item, "value_weight", 1.0) for item in batch], dtype=np.float64)
        policy_weights = policy_weights / max(1.0, float(policy_weights.sum()))
        value_weights = value_weights / max(1.0, float(value_weights.sum()))
        if not np.isfinite(targets).all() or np.any(np.abs(targets) > 1):
            raise ValueError("Invalid value targets")
        delta = np.zeros_like(data["logits"])
        policy_loss, offset = 0.0, 0
        for item, count, weight in zip(batch, data["counts"], policy_weights):
            target = np.asarray(item.policy)
            if not count and not weight and target.shape == (0,):
                # Value-only successors use the same empty action menu as leaf inference.
                continue
            if target.shape != (count,) or not count or np.any(target < 0) or not np.isclose(target.sum(), 1):
                raise ValueError("Invalid policy target")
            scope = slice(offset, offset + count)
            scores = data["logits"][scope]
            stable = scores - scores.max()
            logp = stable - np.log(np.exp(stable).sum())
            policy_loss -= float((target @ logp) * weight)
            delta[scope] = (np.exp(logp) - target) * weight
            offset += count

        state, action, value = data["hs"], data["ha"], data["values"]
        if self.value_objective == "bce":
            # sigmoid(2u) == (tanh(u) + 1) / 2. Compute the loss in logit
            # space so even a confident wrong prediction retains its gradient.
            logits = 2 * (state @ weights["wv"] + weights["bv"][0])
            expected = (targets + 1) / 2
            errors = expected * np.logaddexp(0, -logits) + (1 - expected) * np.logaddexp(0, logits)
            value_delta = value_weight * value_weights * (value - targets)
        else:
            errors = (value - targets) ** 2
            value_delta = 2 * value_weight * value_weights * (value - targets) * (1 - value ** 2)
        state_grad = value_delta[:, None] * weights["wv"]
        np.add.at(state_grad, data["aowners"], delta[:, None] * action / sqrt(hidden))
        action_grad = delta[:, None] * (weights["wp"] + state[data["aowners"]] / sqrt(hidden))
        grads = dict(wp=action.T @ delta, wv=state.T @ value_delta, bv=np.array([value_delta.sum()]))
        transition_loss, state_aux, action_aux, aux_grads = self._transition_gradients(data, batch)
        np.add.at(state_grad, data["aowners"], state_aux)
        action_grad += action_aux
        grads.update(aux_grads)

        def layer(name, inputs, outputs, gradient):
            dz = gradient * (1 - outputs ** 2)
            grads["w" + name] = inputs.T @ dz
            grads["b" + name] = dz.sum(axis=0)
            return dz @ weights["w" + name].T

        action_input = layer("a", data["Xa"], action, action_grad)
        state_input = layer("s", data["Xs"], state, state_grad)
        entity_grad = np.zeros_like(data["he"])
        semantics_grad = np.zeros_like(data["pooled_sem"])

        def endpoint(indexes, gradient):
            present = indexes >= 0
            np.add.at(entity_grad, indexes[present], gradient[present])

        action_base = self.action_size
        endpoint(data["asource"], action_input[:, action_base:action_base + hidden])
        np.add.at(semantics_grad, data["abundles"], action_input[:, action_base + hidden:action_base + 2 * hidden])
        argument_grad = np.zeros_like(data["hg"])
        roots = data["argument_roots"]
        argument_grad[roots] = action_input[:, action_base + 2 * hidden:][data["gowners"][roots]]
        argument_input, argument_weights = self._argument_backward(data, argument_grad)
        grads.update(argument_weights)
        argument_base = self.argument_size
        endpoint(data["gsource"], argument_input[:, argument_base:argument_base + hidden])
        endpoint(data["gtarget"], argument_input[:, argument_base + hidden:argument_base + 2 * hidden])
        np.add.at(semantics_grad, data["gbundles"], argument_input[:, argument_base + 2 * hidden:])
        if "context_messages" in data:
            context_grad = entity_grad[data["context_spells"]] * data["context_scales"][:, None]
        relation_offset = self.global_size + self.groups * (hidden + 1)
        groups = state_input[:, self.global_size:relation_offset - self.groups].reshape((-1, hidden))
        if "group_scale" in data:
            groups = groups * data["group_scale"][:, None]
        entity_grad += groups[data["egroups"]]
        relation_grad = state_input[:, relation_offset:relation_offset + hidden][data["rowners"]]
        if "relation_scale" in data:
            relation_grad *= data["relation_scale"][data["rowners"], None]
        if "context_messages" in data:
            relation_grad[data["context_messages"]] += context_grad
        relation_input = layer("relation", data["Xr"], data["hr"], relation_grad)
        endpoint(data["rsource"], relation_input[:, self.relation_size:self.relation_size + hidden])
        endpoint(data["rtarget"], relation_input[:, self.relation_size + hidden:])
        entity_input = layer("entity", data["Xe"], data["he"], entity_grad)
        np.add.at(semantics_grad, data["ebundles"], entity_input[:, self.entity_size:])
        multiplicity = data.get("semantic_multiplicity")
        semantic_grad = semantics_grad[data["semowners"]] if multiplicity is None else multiplicity.T @ semantics_grad
        layer("sem", data["Xsem"], data["hsem"], semantic_grad)
        regularization = 0.0
        for name, weight in weights.items():
            if name.startswith("w"):
                grads[name] += weight_decay * weight
                regularization += weight_decay * float(np.sum(weight ** 2)) / 2
        value_loss = float(value_weights @ errors)
        loss = policy_loss + value_weight * value_loss + self.transition_weight * transition_loss + regularization
        return dict(policy_loss=policy_loss, value_loss=value_loss, transition_loss=transition_loss,
                    regularization=regularization, loss=loss), grads
