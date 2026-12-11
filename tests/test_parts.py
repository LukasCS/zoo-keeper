import unittest

import numpy as np

from zookeeper import data, drift
from zookeeper.keeper import canary_verdict
from zookeeper.router import Router, in_canary


class Drift(unittest.TestCase):
    def test_same_distribution_has_small_psi(self):
        a, b = data.week(1), data.week(2)
        for f in data.FEATURES:
            self.assertLess(drift.psi(a[f], b[f]), 0.1, f)

    def test_patch_week_shifts_features(self):
        before, after = data.week(6), data.week(data.DRIFT_WEEK)
        self.assertGreater(drift.psi(before["level"], after["level"]), drift.PSI_ALARM)
        self.assertGreater(drift.psi(before["deaths_per_hour"], after["deaths_per_hour"]), drift.PSI_ALARM)

    def test_accuracy_drop_alone_raises_alarm(self):
        a = data.week(1)
        r = drift.check(a, a, data.FEATURES, 0.80, 0.70)
        self.assertTrue(r["alarm"])
        self.assertIn("accuracy", r["reasons"][0])

    def test_logging_bug_only_changes_minutes(self):
        ok, bad = data.week(3), data.week(3, minutes_in_seconds=True)
        self.assertTrue((bad["minutes_played"] == ok["minutes_played"] * 60).all())
        self.assertTrue((bad["level"] == ok["level"]).all())


class Canary(unittest.TestCase):
    def test_split_is_close_to_share_and_stable(self):
        ids = [f"p{i}" for i in range(20000)]
        share = np.mean([in_canary(p, 0.1) for p in ids])
        self.assertAlmostEqual(share, 0.1, delta=0.01)
        self.assertEqual([in_canary(p, 0.1) for p in ids[:50]], [in_canary(p, 0.1) for p in ids[:50]])

    def test_no_challenger_means_no_canary(self):
        class M:
            def predict(self, df):
                return np.ones(len(df), dtype=int)
        df = data.week(1).head(500)
        preds, mask = Router(M(), None).route(df)
        self.assertFalse(mask.any())

    def test_verdict(self):
        y = np.array([1] * 100)
        same = np.array([1] * 90 + [0] * 10)
        self.assertFalse(canary_verdict(y, same, same)["rollback"])
        worse = np.array([1] * 70 + [0] * 30)
        self.assertTrue(canary_verdict(y, same, worse)["rollback"])
        better = np.array([1] * 100)
        self.assertFalse(canary_verdict(y, same, better)["rollback"])


if __name__ == "__main__":
    unittest.main()
