import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from triage import calibrated, check_calibration, expected_calibration_error, fit_calibration


class CalibrationTests(unittest.TestCase):
    def test_isotonic_fit_rejects_unaligned_or_invalid_training_inputs(self):
        scores = [.2, .8] * 10
        outcomes = [0, 1] * 10
        self.assertEqual(fit_calibration(scores, outcomes)["values"], [0, 1])
        for bad_scores, bad_outcomes in ((scores, outcomes[:-1]), (scores, [0, 2] * 10),
                                         ([.2, 1.1] * 10, outcomes),
                                         ([.2, float("nan")] * 10, outcomes)):
            with self.subTest(scores=bad_scores, outcomes=bad_outcomes), self.assertRaises(ValueError):
                fit_calibration(bad_scores, bad_outcomes)

    def test_calibration_error_validates_inputs_and_accepts_plain_lists(self):
        self.assertAlmostEqual(expected_calibration_error([.1, .9], [0, 1]), .1)
        for scores, correct in (([.5], [0, 1]), ([1.1], [1]), ([float("nan")], [1]), ([.2], [2])):
            with self.subTest(scores=scores, correct=correct), self.assertRaises(ValueError):
                expected_calibration_error(scores, correct)

    def test_metrics_include_missed_class_but_ignore_absent_classes(self):
        from triage import metrics

        rows = [{"label": label} for label in ["a", "a", "b"]]
        probs = np.array([[.8, .1, .1], [.1, .8, .1], [.8, .1, .1]])
        routes = [{"label": "a", "status": "routed"}, {"label": None, "status": "review"},
                  {"label": "a", "status": "routed"}]
        result = metrics(rows, probs, routes, ["a", "b", "absent"])
        self.assertAlmostEqual(result["macro_f1"], .25)
        self.assertAlmostEqual(result["accuracy"], 1 / 3)
        self.assertAlmostEqual(result["routing_coverage"], 2 / 3)
        self.assertAlmostEqual(result["routed_accuracy"], .5)
        self.assertEqual(result["by_label"], {
            "a": {"support": 2, "routed": 1, "review": 1, "routing_coverage": .5, "routed_accuracy": 1},
            "b": {"support": 1, "routed": 1, "review": 0, "routing_coverage": 1, "routed_accuracy": 0},
            "absent": {"support": 0, "routed": 0, "review": 0, "routing_coverage": None,
                       "routed_accuracy": None},
        })

    def test_tied_scores_and_monotonic_mapping(self):
        scores = np.array([.2, .2, .8, .8] * 5)
        hits = np.array([True, False, True, True] * 5)
        state = check_calibration(fit_calibration(scores, hits))
        self.assertEqual([calibrated(x, state) for x in (0, .2, .8, 1)], [.5, .5, 1, 1])
        self.assertAlmostEqual(expected_calibration_error(scores, hits), .25)
        self.assertEqual(expected_calibration_error([.5, .5, 1, 1], hits[:4]), 0)
        self.assertIsNone(expected_calibration_error([], np.array([])))
        with self.assertRaisesRegex(ValueError, "calibration needs"):
            fit_calibration(scores, np.ones(20))
        for edges in ([.8, .2], [float("nan")], [True]):
            with self.assertRaisesRegex(ValueError, "checkpoint calibration"):
                check_calibration({"method": "isotonic_top_label", "upper_edges": edges,
                                   "values": [0.5] * len(edges)})

    def test_nfkc_checkpoint_can_also_apply_calibration(self):
        from triage import main

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model.json"
            inbox = root / "inbox.jsonl"
            output = root / "results.jsonl"
            inbox.write_text(json.dumps({"text": "ｃａｆé"}) + "\n", encoding="utf8")
            model.write_text(json.dumps({
                "version": 3, "tokenization": "nfkc", "labels": ["a", "b"],
                "vocabulary": ["café"], "threshold": .5,
                "weights": [[[0]], [0], [[0, 0]], [0, 0]],
                "calibration": {"method": "isotonic_top_label",
                                "upper_edges": [1.0], "values": [.75]},
            }), encoding="utf8")
            status = main(["predict", str(inbox), "--model", str(model), "--output", str(output)])
            outcome = json.loads(output.read_text())
            self.assertEqual((status, outcome["confidence"], outcome["token_coverage"]), (0, .75, 1))

    def test_train_evaluate_and_predict_through_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def write(name, rows):
                path = root / name
                path.write_text("".join(json.dumps({"text": t, "label": label}) + "\n"
                                        for t, label in rows), encoding="utf-8")
                return str(path)

            def cli(*args):
                return subprocess.run([sys.executable, "triage.py", *args], capture_output=True, text=True)

            train = write("train.jsonl", [(f"{word} {word} train{i}", label) for i in range(10)
                                          for word, label in (("refund", "billing"), ("login", "account"))])
            cal = write("cal.jsonl", [(f"{word} cal{i}", label if i % 3 else other) for i in range(12)
                                      for word, label, other in (("refund", "billing", "account"),
                                                                 ("login", "account", "billing"))])
            evaluation = write("eval.jsonl", [("refund evalzero", "billing"), ("login evalone", "account"),
                                               ("unseen", "account")])
            model = root / "model.json"
            def fit(eval_path):
                return cli("train", train, "--model", str(model), "--calibration-data", cal,
                           "--evaluation-data", eval_path)

            overlap = write("overlap.jsonl", [("ＲＥＦＵＮＤ, CAL0!", "billing")])
            bad = fit(overlap)
            self.assertEqual(bad.returncode, 2)
            self.assertIn("overlapping normalized text", bad.stderr)
            self.assertFalse(model.exists())
            run = fit(evaluation)
            self.assertEqual(run.returncode, 0, run.stderr)
            report = json.loads(run.stdout)
            self.assertEqual(report["ece_eligible_rows"], 2)
            self.assertEqual(report["evaluation_rows"], 3)
            self.assertEqual(report["raw"]["accuracy"], report["calibrated"]["accuracy"])
            for mode in ("raw", "calibrated"):
                self.assertLessEqual(report[mode]["routing_coverage"], 2 / 3)
                self.assertTrue(0 <= report[mode]["ece"] <= 1)
                by_label = report[mode]["by_label"]
                self.assertEqual(by_label["account"]["support"], 2)
                self.assertGreaterEqual(by_label["account"]["review"], 1)
                self.assertEqual(sum(row["support"] for row in by_label.values()), 3)
            predicted = cli("predict", evaluation, "--model", str(model))
            self.assertEqual(predicted.returncode, 0, predicted.stderr)
            rows = [json.loads(line) for line in predicted.stdout.splitlines()]
            self.assertEqual(rows[-1]["review_reason"], "no_known_tokens")
            self.assertIsNone(rows[-1]["confidence"])
            checkpoint = json.loads(model.read_text())
            self.assertEqual(checkpoint["version"], 2)
            saved = checkpoint.pop("calibration")
            model.write_text(json.dumps(checkpoint))
            missing = cli("predict", evaluation, "--model", str(model))
            self.assertEqual(missing.returncode, 2)
            self.assertIn("invalid checkpoint calibration", missing.stderr)
            checkpoint["version"] = 1
            self.assertEqual(rows[0]["confidence"], round(calibrated(1.0, saved), 6))
            model.write_text(json.dumps(checkpoint))
            legacy = cli("predict", evaluation, "--model", str(model))
            self.assertEqual(legacy.returncode, 0, legacy.stderr)
            checkpoint["version"] = 2
            checkpoint["calibration"] = {**saved, "values": [-1] * len(saved["values"])}
            model.write_text(json.dumps(checkpoint))
            bad = cli("predict", evaluation, "--model", str(model))
            self.assertEqual(bad.returncode, 2)
            self.assertIn("invalid checkpoint calibration", bad.stderr)
