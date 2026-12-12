"""Regression checks for cumulative experience and dataset splits."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from learning_curve import checkpoints
from validation_cost import native


class LearningCurveTest(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def generation(self, name, number, seed, *, replay=0):
        dataset = self.root / name
        dataset.mkdir()
        (dataset / "dataset.json").write_text(json.dumps(dict(games=100, train_matchups=["white/blue"],
                                                                seed=seed, native="dll")), encoding="utf-8")
        (dataset / "collection.json").write_text(json.dumps({"matchups": {"train-white-blue": {"cpu_seconds": 3600},
                                                                           "validation-white-blue": {"cpu_seconds": 1800}}}),
                                                encoding="utf-8")
        weights = dataset / "checkpoint.npz"
        weights.with_suffix(".metrics.json").write_text(json.dumps(dict(
            train_games=100 + replay, train_examples=1000 + replay * 10, fit_examples=800,
            cpu_seconds=360, best_epoch=1, epochs=[{"epoch": 1}])), encoding="utf-8")
        return dict(number=number, dataset=str(dataset), candidate=dict(sha256=name, weights=str(weights)), arena=None)

    @staticmethod
    def run_record(initial, *generations):
        return dict(options={"initial": {"sha256": initial}}, generations=generations)

    def test_overlap_in_sliding_replay_windows_does_not_count_again(self):
        first = self.generation("a", 1, 1)
        second = self.generation("b", 2, 2, replay=100)
        third = self.generation("c", 3, 3, replay=200)
        rows = list(checkpoints([self.run_record("import", first, second, third)]))
        self.assertEqual([row["cumulative_unique_training_games"] for row in rows], [100, 200, 300])
        self.assertEqual([row["replay_training_games"] for row in rows], [0, 100, 200])
        self.assertEqual(rows[-1]["available_training_examples"], 3000)
        self.assertEqual(rows[-1]["selected_training_examples"], 800)
        self.assertIsNone(rows[-1]["total_chain_training_games"])

    def test_resume_and_copied_dataset_in_chained_run(self):
        first = self.generation("a", 1, 1)
        second = self.generation("b", 2, 2)
        repeated = self.generation("copy", 1, 2)
        third = self.generation("c", 2, 3)
        rows = list(checkpoints([self.run_record("import", first), self.run_record("import", first, second),
                                 self.run_record("b", repeated, third)], initial_training_games=900))
        self.assertEqual([row["new_training_games"] for row in rows], [100, 100, 0, 100])
        self.assertEqual([row["run_generated_training_games"] for row in rows], [100, 200, 100, 200])
        self.assertEqual([row["total_chain_training_games"] for row in rows], [1000, 1100, 1100, 1200])
        self.assertEqual(rows[-1]["cumulative_train_cpu_hours"], 3)
        self.assertAlmostEqual(rows[-1]["cumulative_experiment_cpu_hours"], 4.9)

    def test_generalization_pool_is_excluded_from_validation_and_training(self):
        train, validation, test = native.collection_splits(generalization_deck="red")
        self.assertEqual(train, validation)
        self.assertEqual(len(train), 6)
        self.assertEqual(len(test), 4)
        self.assertTrue(all("red" not in pair for pair in train))
        self.assertTrue(all("red" in pair for pair in test))


if __name__ == "__main__":
    unittest.main()
