"""Time the reference forward path with two marker scopes for feature packing."""

import ast
from collections import defaultdict
from contextlib import contextmanager
import inspect
from textwrap import dedent
from time import perf_counter_ns, process_time_ns


class BatchClock:
    def __init__(self):
        self.times = defaultdict(lambda: [0, 0])

    @contextmanager
    def scope(self, label):
        wall, cpu = perf_counter_ns(), process_time_ns()
        try:
            yield
        finally:
            self.times[label][0] += perf_counter_ns() - wall
            self.times[label][1] += process_time_ns() - cpu

    def wrap(self, label, method):
        def timed(*args, **kwargs):
            with self.scope(label):
                return method(*args, **kwargs)
        return timed


def scoped_forward(function, scope):
    """Run the exact inherited forward body with packing scopes inserted for the probe."""
    source, first_line = inspect.getsourcelines(function)
    tree = ast.parse(dedent("".join(source)))
    forward, = tree.body
    matrices, = (node for node in forward.body if isinstance(node, ast.FunctionDef) and node.name == "matrix")
    projection, = (i for i, node in enumerate(forward.body) if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "hsem" for target in node.targets))

    def timed(label, body):
        block = ast.With(items=[ast.withitem(ast.Call(ast.Name("_fit_probe_scope", ast.Load()),
                                                     [ast.Constant(label)], []))], body=body)
        return ast.copy_location(block, body[0])

    # matrix() is defined in the first scope. Its calls during the projection
    # phase get their own timer for dense NumPy conversions.
    matrices.body = [timed("dense_copies", matrices.body)]
    forward.body[:projection] = [timed("packing", forward.body[:projection])]
    ast.increment_lineno(ast.fix_missing_locations(tree), first_line - 1)
    namespace = dict(function.__globals__, _fit_probe_scope=scope)
    exec(compile(tree, function.__code__.co_filename, "exec"), namespace)
    return namespace[function.__name__]


def semantic_repetition(batch):
    seen = {}
    references = rows = 0

    def include(bundle):
        nonlocal references, rows
        references += 1
        rows += len(bundle)
        seen[id(bundle)] = bundle

    for item in batch:
        for bundle in item.state.semantics:
            include(bundle)
        for action in item.actions:
            include(action.semantics)
            for argument in action.arguments:
                include(argument.semantics)
    distinct = {row for bundle in seen.values() for row in bundle}
    width = len(next(iter(distinct))) if distinct else 0
    return dict(bundle_references=references, distinct_bundle_objects=len(seen), logical_rows=rows,
                distinct_rows=len(distinct), repeated_rows=rows - len(distinct),
                expanded_float64_payload_bytes=rows * width * 8)


def batch_throughput(model, batch, base_class, repeats, np):
    clock = BatchClock()
    original = base_class._forward
    inputs = [(item.state, item.actions) for item in batch]
    reference = model._forward(inputs)
    base_class._forward = scoped_forward(original, clock.scope)
    try:
        prediction = model._forward(inputs)
        for key in ("logits", "values"):
            np.testing.assert_array_equal(reference[key], prediction[key])
        del reference, prediction
        clock.times.clear()
        model._forward = clock.wrap("packing_and_forward", model._forward)
        model.loss_gradients = clock.wrap("loss_and_gradients", model.loss_gradients)
        try:
            for _ in range(repeats):
                with clock.scope("train_batch"):
                    model.train_batch(batch)
        finally:
            del model._forward, model.loss_gradients
    finally:
        base_class._forward = original

    times = clock.times
    packing = tuple(a + b for a, b in zip(times["packing"], times["dense_copies"]))
    combined_forward = times["packing_and_forward"]
    gradients = times["loss_and_gradients"]
    total = times["train_batch"]
    split = dict(feature_packing=packing, forward=tuple(a - b for a, b in zip(combined_forward, packing)),
                 loss_and_backward=tuple(a - b for a, b in zip(gradients, combined_forward)),
                 optimizer_and_clipping=tuple(a - b for a, b in zip(total, gradients)))
    positions = len(batch) * repeats
    primary_rows = sum(len(item.state.entities) + len(item.state.relations)
                       + sum(1 + len(action.arguments) for action in item.actions) for item in batch) * repeats
    for label, (wall, cpu) in [*split.items(), ("training_update", total)]:
        wall_seconds = wall / 1e9
        split[label] = dict(wall_seconds=wall_seconds, cpu_seconds=cpu / 1e9,
                            positions_per_second=positions / wall_seconds if wall else None,
                            primary_rows_per_second=primary_rows / wall_seconds if wall else None)
    return dict(repeats=repeats, observed_positions=positions, primary_feature_rows=primary_rows,
                semantics=semantic_repetition(batch), phases=split)
