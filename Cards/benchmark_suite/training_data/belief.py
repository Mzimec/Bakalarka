"""Fit an opponent-hand belief head on public native self-play observations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes as c
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import train_native as native

import numpy as np


HISTORY_LIMIT = 24
MANA_COLORS = 5
EVENT_WIDTH = 7 + MANA_COLORS
PHASES = 17
EVENT_KINDS = (0, 1, 2, 4, 5, 9, 10, 14)
TEACHERS = {"uct-uniform": 27, "uct-uniform-mana": 52}


class Event(c.Structure):
    _fields_ = [(name, c.c_int32) for name in
                ("actor", "turn", "phase", "kind", "definition", "target_definition", "stack_size")]
    _fields_ += [("available_mana", c.c_int32 * MANA_COLORS)]


class Observation(c.Structure):
    _fields_ = [(name, c.c_int32) for name in ("viewer", "turn", "phase", "active", "stack_size")]
    _fields_ += [
        ("players", (c.c_int32 * (3 + MANA_COLORS)) * 2),
        ("summary", c.POINTER(native.PUBLIC_HISTORY)), ("events", c.POINTER(Event)),
        ("event_count", c.c_size_t), ("definitions", c.c_size_t),
        ("own_hand", c.POINTER(c.c_int32)), ("opponent_revealed", c.POINTER(c.c_int32)),
        ("opponent_unseen", c.POINTER(c.c_int32)),
    ]


Observer = c.CFUNCTYPE(c.c_int, c.c_void_p, c.POINTER(Observation), c.POINTER(c.c_int32))


def initialize(library, budget):
    native.initialize(library, None, budget)
    entry = native._library.cards_play_belief_training_match
    entry.argtypes = (c.POINTER(native._GameConfig), c.POINTER(native._Agent), c.c_int, c.c_int,
                      c.POINTER(native._Report), Observer, c.c_void_p)
    entry.restype = c.c_int


def play(task):
    split, matchup, seed, teacher, max_positions = task
    game = native.create_game(native.PAIRINGS[matchup], seed, seed % 2)
    agents = (native._Agent * 2)(*(native._Agent(TEACHERS[teacher], 0, *native._budget, None)
                                    for _ in range(2)))
    report = native._Report()
    rng = np.random.default_rng(seed)
    rows = []
    errors = []
    decisions = 0

    @Observer
    def observe(_, pointer, hidden):
        nonlocal decisions
        try:
            row = pointer.contents
            decisions += 1
            index = len(rows) if len(rows) < max_positions else int(rng.integers(decisions))
            if index >= max_positions:
                return 1
            viewer = row.viewer
            players = np.ctypeslib.as_array(row.players)[[viewer, 1 - viewer]].copy()
            summary = np.zeros((2, native.HISTORY_WIDTH), dtype=np.int32)
            if row.summary:
                summary[:] = np.ctypeslib.as_array(row.summary.contents)[[viewer, 1 - viewer]]
            # Pad on the left so the last observation is at a fixed offset.
            events = np.zeros((HISTORY_LIMIT, EVENT_WIDTH), dtype=np.int32)
            if row.event_count:
                words = c.cast(row.events, c.POINTER(c.c_int32))
                events[-row.event_count:] = np.ctypeslib.as_array(
                    words, shape=(row.event_count * EVENT_WIDTH,)).reshape(-1, EVENT_WIDTH)
                events[-row.event_count:, 0] = 1 + (events[-row.event_count:, 0] != viewer)
            observation = dict(
                position=np.array([row.turn, row.phase, row.active == viewer, row.stack_size], dtype=np.int32),
                players=players, summary=summary, events=events,
                own=np.ctypeslib.as_array(row.own_hand, shape=(row.definitions,)).copy(),
                revealed=np.ctypeslib.as_array(row.opponent_revealed, shape=(row.definitions,)).copy(),
                unseen=np.ctypeslib.as_array(row.opponent_unseen, shape=(row.definitions,)).copy(),
            )
            label = np.ctypeslib.as_array(hidden, shape=(row.definitions,)).copy()
            if index == len(rows):
                rows.append((observation, label))
            else:
                rows[index] = (observation, label)
            return 1
        except Exception as error:
            errors.append(error)
            return 0

    ok = native._library.cards_play_belief_training_match(c.byref(game), agents, 100, 8000, c.byref(report), observe, None)
    if errors:
        raise RuntimeError(f"Belief observer failed on seed {seed}") from errors[0]
    if not ok or not 0 <= report.status <= 3 or not rows:
        raise RuntimeError(f"Belief match failed on seed {seed}, status {report.status}")
    return split, matchup, seed, rows


def collect(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    budget = (args.worlds, args.iterations, args.depth, 8)
    if not 1 <= args.worlds <= min(args.iterations, 64) or not 1 <= args.depth <= 128:
        raise ValueError("Invalid native search budget")
    if not 1 <= args.games <= 5000 or not 1 <= args.validation_games <= 5000:
        raise ValueError("Use 1–5000 games per matchup and split")
    tasks = [
        (split, matchup, args.seed + 10_000 * matchup + 5000 * split + repeat, args.teacher, args.positions)
        for split, games in enumerate((args.games, args.validation_games))
        for matchup in range(len(native.PAIRINGS)) for repeat in range(games)
    ]
    features, labels, splits, matchups, seeds = [], [], [], [], []
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=initialize,
                             initargs=(args.library.resolve(), budget)) as pool:
        for index, (split, matchup, seed, rows) in enumerate(pool.map(play, tasks), 1):
            for observation, label in rows:
                features.append(observation)
                labels.append(label)
                splits.append(split)
                matchups.append(matchup)
                seeds.append(seed)
            if index % 20 == 0 or index == len(tasks):
                print(f"{index}/{len(tasks)} games, {len(labels)} positions", flush=True)
    packed = {key: np.stack([row[key] for row in features]) for key in features[0]}
    packed.update(hidden=np.stack(labels), split=np.array(splits), seed=np.array(seeds), matchup=np.array(matchups))
    validate(packed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    packed.update(native_sha256=np.array(native.digest(args.library)), teacher=np.array(args.teacher),
                  budget=np.array(budget))
    with args.output.open("xb") as file:
        np.savez_compressed(file, **packed)


def validate(data):
    unseen, hidden, revealed = (data[key] for key in ("unseen", "hidden", "revealed"))
    if np.any(hidden < 0) or np.any(revealed < 0) or np.any(unseen < 0) or np.any(hidden > unseen):
        raise ValueError("Card counts do not fit the open deck-list assumption")
    hand = data["players"][:, 1, 1]
    if np.any(hand != (hidden + revealed).sum(axis=1)) or np.any(hand - revealed.sum(axis=1) > unseen.sum(axis=1)):
        raise ValueError("Unknown hand size disagrees with labels or unseen pool")
    if set(data["seed"][data["split"] == 0]) & set(data["seed"][data["split"] == 1]):
        raise ValueError("Train and validation games overlap")
    if np.any((data["events"][:, :, 0] > 0) & (data["events"][:, :, 1] > data["position"][:, 0, None])):
        raise ValueError("History contains a future event")


def baseline(data):
    """Exact marginal of finding at least one hidden copy in a uniform hand."""
    counts = data["unseen"]
    total = counts.sum(axis=1)
    hand = data["players"][:, 1, 1] - data["revealed"].sum(axis=1)
    absent = np.ones_like(counts, dtype=np.float64)
    for draw in range(int(hand.max())):
        remaining = np.maximum(1, total - draw)[:, None]
        probability = np.maximum(0, remaining - counts) / remaining
        absent *= np.where((draw < hand)[:, None], probability, 1)
    return (1 - absent).astype(np.float32)


def features(data, mode):
    turn, phase, active, stack = data["position"].T
    pieces = [
        np.column_stack((np.log1p(turn), active, np.log1p(stack))),
        np.eye(PHASES, dtype=np.float32)[phase],
        np.log1p(data["players"].reshape(len(phase), -1)),
        *(np.log1p(data[key]) for key in ("own", "revealed", "unseen")),
    ]
    if mode in ("summary", "ordered"):
        pieces.append(np.log1p(data["summary"].reshape(len(phase), -1)))
    if mode == "ordered":
        event = data["events"]
        present = event[:, :, :1] != 0
        event_fields = [
            np.eye(3, dtype=np.float32)[event[:, :, 0]],
            np.log1p(np.maximum(0, turn[:, None] - event[:, :, 1]))[:, :, None],
            np.eye(PHASES, dtype=np.float32)[event[:, :, 2]],
            event[:, :, 3, None] == np.array(EVENT_KINDS),
            np.log1p(event[:, :, 6:]),
        ]
        # Presence and chronological position are explicit, with no private IDs.
        definitions = data["unseen"].shape[1]
        identity = np.eye(definitions, dtype=np.float32)
        event_fields.extend((identity[event[:, :, 4]], identity[event[:, :, 5]]))
        pieces.append((np.concatenate(event_fields, axis=2) * present).reshape(len(phase), -1))
    return np.concatenate(pieces, axis=1).astype(np.float32)


def sigmoid(logit):
    return 1 / (1 + np.exp(-np.clip(logit, -30, 30)))


class BeliefHead:
    """Predict per-card presence as a learned residual over deck-count odds."""

    def __init__(self, mode, weights):
        self.mode = mode
        self.weights = weights

    def predict(self, data):
        prior = baseline(data)
        possible = (prior > 0) & (prior < 1)
        hidden = np.tanh(features(data, self.mode) @ self.weights[0] + self.weights[1])
        odds = np.clip(prior, 1e-6, 1 - 1e-6)
        logits = np.log(odds / (1 - odds)) + hidden @ self.weights[2] + self.weights[3]
        return np.where(possible, sigmoid(logits), prior)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(str(data["mode"]), [data[name] for name in ("w1", "b1", "w2", "b2")])


def fit_head(inputs, prior, truth, train, args):
    rng = np.random.default_rng(args.seed)
    w1 = rng.normal(0, 1 / np.sqrt(inputs.shape[1]), (inputs.shape[1], args.hidden)).astype(np.float32)
    b1 = np.zeros(args.hidden, dtype=np.float32)
    w2 = np.zeros((args.hidden, prior.shape[1]), dtype=np.float32)
    b2 = np.zeros(prior.shape[1], dtype=np.float32)
    parameters = [w1, b1, w2, b2]
    first = [np.zeros_like(p) for p in parameters]
    second = [np.zeros_like(p) for p in parameters]
    odds = np.clip(prior, 1e-6, 1 - 1e-6)
    prior_logit = np.log(odds / (1 - odds))
    uncertain = (prior > 0) & (prior < 1)
    step = 0
    for _ in range(args.epochs):
        order = rng.permutation(train)
        for start in range(0, len(order), 64):
            batch = order[start:start + 64]
            mask = uncertain[batch]
            if not mask.any():
                continue
            context = inputs[batch]
            activation = np.tanh(context @ w1 + b1)
            estimate = sigmoid(prior_logit[batch] + activation @ w2 + b2)
            error = (estimate - truth[batch]) * mask / mask.sum()
            upstream = (error @ w2.T) * (1 - activation * activation)
            gradients = (context.T @ upstream, upstream.sum(0), activation.T @ error, error.sum(0))
            step += 1
            for param, m, v, gradient in zip(parameters, first, second, gradients):
                m[:] = 0.9 * m + 0.1 * gradient
                v[:] = 0.999 * v + 0.001 * gradient ** 2
                param -= args.rate * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
    return parameters


def metrics(probabilities, truth, mask):
    p, y = probabilities[mask], truth[mask]
    q = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    bins = np.minimum((10 * p).astype(int), 9)
    count = np.bincount(bins, minlength=10)
    ex = np.bincount(bins, weights=p, minlength=10)
    obs = np.bincount(bins, weights=y, minlength=10)
    return dict(predictions=int(len(p)), brier=float(np.mean((p - y) ** 2)),
                log_loss=float(-np.mean(np.where(y, np.log(q), np.log1p(-q)))),
                ece=float(np.abs(ex - obs).sum() / len(p)),
                reliability=[dict(count=int(n), predicted=float(x / n), observed=float(o / n))
                             for n, x, o in zip(count, ex, obs) if n])


def paired_log_loss_interval(prior, learned, truth, mask, seeds, seed):
    """Bootstrap paired validation games, keeping each game's positions together."""
    def loss(p):
        p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
        return -np.where(truth, np.log(p), np.log1p(-p))

    _, game = np.unique(seeds, return_inverse=True)
    weights = np.bincount(game, weights=mask.sum(axis=1))
    totals = np.bincount(game, weights=((loss(learned) - loss(prior)) * mask).sum(axis=1))
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(weights), size=(2000, len(weights)))
    sum_weights = weights[draws].sum(axis=1)
    differences = totals[draws].sum(axis=1)[sum_weights > 0] / sum_weights[sum_weights > 0]
    return np.quantile(differences, [0.025, 0.975]).tolist()


def train(args):
    with np.load(args.data, allow_pickle=False) as source:
        data = {key: source[key] for key in source.files}
    validate(data)
    training = np.flatnonzero(data["split"] == 0)
    heldout = np.flatnonzero(data["split"] == 1)
    prior = baseline(data)
    truth = data["hidden"] > 0
    mask = (prior[heldout] > 0) & (prior[heldout] < 1)
    if not len(training) or not mask.any():
        raise ValueError("The training split and uncertain validation targets must both be present")
    args.output.mkdir(parents=True, exist_ok=False)
    scores = {"deck_counts": metrics(prior[heldout], truth[heldout], mask)}
    validation = {key: data[key][heldout] for key in ("position", "players", "summary", "events", "own", "revealed", "unseen")}
    validation_truth = truth[heldout]
    validation_seeds = data["seed"][heldout]
    previous_name, previous = "deck_counts", prior[heldout]
    for mode in ("state", "summary", "ordered"):
        weights = fit_head(features(data, mode), prior, truth, training, args)
        head = BeliefHead(mode, weights)
        np.savez_compressed(args.output / f"{mode}.npz", mode=mode, **dict(zip(("w1", "b1", "w2", "b2"), weights)))
        probabilities = head.predict(validation)
        scores[mode] = metrics(probabilities, validation_truth, mask)
        scores[mode]["log_loss_delta_vs_deck_counts_ci95"] = paired_log_loss_interval(
            prior[heldout], probabilities, validation_truth, mask, validation_seeds, args.seed)
        if previous_name != "deck_counts":
            scores[mode][f"log_loss_delta_vs_{previous_name}_ci95"] = paired_log_loss_interval(
                previous, probabilities, validation_truth, mask, validation_seeds, args.seed)
        previous_name, previous = mode, probabilities
    result = dict(training_positions=len(training), validation_positions=len(heldout),
                  training_games=len(set(data["seed"][training])), validation_games=len(set(data["seed"][heldout])),
                  dataset_sha256=native.digest(args.data), teacher=str(data["teacher"]), metrics=scores,
                  epochs=args.epochs, hidden=args.hidden, seed=args.seed, rate=args.rate)
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for mode, score in scores.items():
        print(f"{mode:12s}  log loss {score['log_loss']:.5f}  Brier {score['brier']:.5f}  ECE {score['ece']:.5f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("collect", help="collect public observations and separate hidden-hand labels")
    capture.add_argument("--library", type=Path, default=native.LIBRARY)
    capture.add_argument("--teacher", choices=TEACHERS, default="uct-uniform-mana")
    capture.add_argument("--games", type=native.count_arg, default=8, help="training games per matchup")
    capture.add_argument("--validation-games", type=native.count_arg, default=4, help="held-out games per matchup")
    capture.add_argument("--positions", type=native.count_arg, default=48, help="maximum retained positions per game")
    capture.add_argument("--jobs", type=native.count_arg, default=2)
    capture.add_argument("--worlds", type=native.count_arg, default=4)
    capture.add_argument("--iterations", type=native.count_arg, default=64)
    capture.add_argument("--depth", type=native.count_arg, default=16)
    capture.add_argument("--seed", type=native.count_arg, default=60210003)
    fit = commands.add_parser("train", help="train and compare belief heads on a saved dataset")
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--epochs", type=native.count_arg, default=15)
    fit.add_argument("--hidden", type=native.count_arg, default=24)
    fit.add_argument("--rate", type=float, default=0.001)
    fit.add_argument("--seed", type=native.count_arg, default=71)
    for command in (capture, fit):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train" and (not np.isfinite(args.rate) or args.rate <= 0):
        parser.error("--rate must be finite and positive")
    if args.command == "collect":
        collect(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
