"""Check optional autograd parity and time matched archived fitting batches."""

import argparse
from pathlib import Path
from time import perf_counter, process_time

from benchmark_fitting import archived_inputs, positive_int, write_report
from compare_fitting_kernels import pick_batches


def run(args):
    manifest, native, semantics = archived_inputs(args)
    from fit_profile import peak_rss_bytes
    from torch_fitting import TorchFitting

    np = native.np
    reference = native.load_training_model(args.checkpoint)
    model = native.load_training_model(args.checkpoint)
    for learner in (model, reference):
        learner.configure_fitting("combined", semantics)
    backend = TorchFitting(model, args.backend.removeprefix("torch-")) if args.backend.startswith("torch-") else None
    batches = pick_batches(args, native)
    shards = {}
    for rows in batches.values():
        for path, _, _ in rows:
            if path not in shards:
                shards[path] = native.Shard(path, semantics, schema=manifest["schema"])

    def pack(rows):
        return native.from_shards([(shards[path], index) for path, index, _ in rows], model.groups)

    error = {"forward": 0., "loss": 0., "gradient": 0., "weights": 0., "adam": 0.}

    def compare(stage, expected, actual):
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-8)
        error[stage] = max(error[stage], float(np.max(np.abs(actual - expected), initial=0)))

    if backend:
        model.loss_gradients = backend.loss_gradients
        for rows in batches.values():
            batch = pack(rows)
            expected = reference._forward(batch.features)
            parameters = {key: backend.tensor(value) for key, value in model.weights.items()}
            logits, values, *_ = backend.forward(batch.features, parameters)
            compare("forward", expected["logits"], logits.cpu().numpy())
            compare("forward", expected["values"], values.tanh().cpu().numpy())
            exp_loss, exp_grads = reference.loss_gradients(batch)
            loss, grads = backend.loss_gradients(batch)
            compare("loss", np.asarray(list(exp_loss.values())), np.asarray(list(loss.values())))
            for key, expected in exp_grads.items():
                compare("gradient", expected, grads[key])
            reference.train_batch(batch)
            model.train_batch(batch)
            for key in model.weights:
                compare("weights", reference.weights[key], model.weights[key])
                compare("adam", reference.first[key], model.first[key])
                compare("adam", reference.second[key], model.second[key])

    model = native.load_training_model(args.checkpoint)
    model.configure_fitting("combined", semantics)
    if backend:
        backend.model = model
        model.loss_gradients = backend.loss_gradients
    model.train_batch(pack(next(iter(batches.values()))))
    measurements = []
    for name, rows in batches.items():
        wall, cpu = perf_counter(), process_time()
        for _ in range(args.repeats):
            model.train_batch(pack(rows))
        elapsed = perf_counter() - wall
        positions = len(rows) * args.repeats
        measurements.append(dict(phase=name, positions=positions, wall_seconds=elapsed, cpu_seconds=process_time() - cpu,
                                 positions_per_second=positions / elapsed))
    write_report(args.output, dict(backend=args.backend, threads=args.threads, measurements=measurements,
                                   maximum_absolute_error=error if backend else None, peak_rss_bytes=peak_rss_bytes(),
                                   device_memory=backend.memory() if backend else None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "checkpoint", "library", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name, default in (("seed", 71), ("threads", 8), ("batch-size", 64), ("scan-shards", 6), ("repeats", 8)):
        parser.add_argument(f"--{name}", type=positive_int, default=default)
    parser.add_argument("--backend", choices=("numpy", "torch-cpu", "torch-cuda"), required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
