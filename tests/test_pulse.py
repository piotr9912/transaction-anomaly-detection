import json
import multiprocessing
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pulse.__main__ import write
from pulse.data import FEATURES, features, generate
from pulse.tracking import client, log
from pulse.train import calibrate, metrics, train


def tracking_roundtrip(result, folder):
    ids = log(result, folder)
    db = client(folder)
    return ids, {k: db.get_run(i) for k, i in ids.items()}


class Features(unittest.TestCase):
    def test_seed(self):
        self.assertEqual(generate(11, 10), generate(11, 10))
        self.assertNotEqual(generate(11, 10), generate(12, 10))

    def test_history(self):
        a = generate(n=1)[0]
        b = dict(a, time="2026-01-01T01:00:00+00:00", amount=a["amount"] * 2)
        c = dict(a, time="2026-01-01T01:00:01+00:00")
        x = features([a, b, c])
        self.assertEqual(x[:, 2].tolist(), [0, 1, 1])
        self.assertEqual(x[:, 3].tolist(), [1, 0, 0])
        self.assertEqual(x[1, 1], 2)

    def test_accounts_isolated(self):
        a = generate(n=1)[0]
        b = dict(a, time="2026-01-01T00:02:00+00:00", account="AC-X")
        self.assertEqual(features([a, b])[1, 1:4].tolist(), [1, 0, 1])

    def test_no_future_access(self):
        rows = generate(n=100)
        np.testing.assert_array_equal(features(rows[:51]), features(rows)[:51])

    def test_label_excluded(self):
        rows = generate(n=100)
        np.testing.assert_array_equal(
            features(rows),
            features([dict(r, label=1 - r["label"], scenario="changed") for r in rows]),
        )

    def test_invalid_order(self):
        with self.assertRaises(ValueError):
            features(generate(n=2)[::-1])

    def test_bad_amount(self):
        for amount in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                features([dict(generate(n=1)[0], amount=amount)])


class Metrics(unittest.TestCase):
    def test_empty_alerts(self):
        m = metrics([1, 0], [0.1, 0.2], 0.9)
        self.assertEqual((m["precision"], m["recall"], m["f1"]), (0, 0, 0))

    def test_ties(self):
        y = [1, 0, 0, 0]
        s = [0.9, 0.9, 0.2, 0.1]
        self.assertGreater(calibrate(y, s, 0.25), 0.9)
        self.assertEqual(calibrate(y, s, 0.5), 0.9)

    def test_threshold_inclusive(self):
        self.assertEqual(metrics([0, 1], [0.3, 0.5], 0.5)["tp"], 1)

    def test_counts(self):
        m = metrics([0, 1, 0, 1], [0.1, 0.3, 0.6, 0.7], 0.5)
        self.assertEqual(
            [m[k] for k in ("tp", "fp", "fn", "tn", "f1")], [1, 1, 1, 1, 0.5]
        )


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = cls.enterClassContext(tempfile.TemporaryDirectory())
        cls.result = train()

    def test_split(self):
        self.assertEqual(self.result["split"], [3600, 1200, 1200])
        self.assertEqual(len(self.result["events"]), 1200)
        self.assertEqual(len(FEATURES), 7)

    def test_budget(self):
        for model in self.result["models"].values():
            self.assertLessEqual(model["validation"]["alerts"], 60)
            self.assertEqual(
                model["validation"]["threshold"], model["test"]["threshold"]
            )

    def test_test_metrics(self):
        for key, model in self.result["models"].items():
            events = self.result["events"]
            m = metrics(
                [r["label"] for r in events],
                [r[key] for r in events],
                model["test"]["threshold"],
            )
            for k, v in m.items():
                self.assertEqual(v, model["test"][k])

    def test_shap(self):
        for r in self.result["events"]:
            self.assertAlmostEqual(
                self.result["base"] + sum(r["shap"]), r["rf"], places=5
            )

    def test_tracking(self):
        # MLflow caches SQL connections. Exit the worker before Windows deletes the DB.
        with ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            ids, runs = pool.submit(tracking_roundtrip, self.result, self.out).result()
        self.assertEqual(len(set(ids.values())), 2)
        for k, run in runs.items():
            self.assertEqual(run.info.status, "FINISHED")
            self.assertEqual(
                run.data.metrics["test_tp"], self.result["models"][k]["test"]["tp"]
            )

    def test_dashboard(self):
        target = write(dict(self.result, runs={"rf": "a", "iso": "b"}), self.out)
        html = target.read_text(encoding="utf-8")
        self.assertIn("TX-14801", html)
        self.assertNotIn("/*DATA*/", html)
        summary = json.loads((target.parent / "metrics.json").read_text())
        self.assertNotIn("events", summary)
