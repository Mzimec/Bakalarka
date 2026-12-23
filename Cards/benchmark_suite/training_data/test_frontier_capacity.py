import unittest

from run_frontier_capacity import schedule
from summarize_frontier_ab import distribution


class CapacityExperimentTests(unittest.TestCase):
    def test_pair_order_is_counterbalanced(self):
        orders = schedule(["cap8", "cap64"], 7)
        self.assertEqual(orders[::2], [("cap8", "cap64")]*4)
        self.assertEqual(orders[1::2], [("cap64", "cap8")]*3)

    def test_multiple_variants_rotate_first_position(self):
        orders = schedule(["cap8", "cap32", "cap64"], 6)
        self.assertEqual(len(orders), 6)
        for name in ("cap8", "cap32", "cap64"):
            self.assertEqual(sum(row[0]==name for row in orders), 2)
        for row in orders:
            self.assertEqual(set(row), {"cap8", "cap32", "cap64"})

    def test_single_trial_percentiles(self):
        self.assertEqual(distribution([4]), {"p10":4,"median":4,"p90":4})

    def test_paired_dispersion(self):
        result = distribution([-3, 0, 5, 6, 8, 9, 10])
        self.assertEqual(result["median"], 6)
        self.assertLess(result["p10"], 0)
        self.assertGreater(result["p90"], 9)


if __name__ == "__main__":
    unittest.main()
