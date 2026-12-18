"""Integration tests for the public CLI and safety checks for incoming data."""
import json
import os
import stat
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples"


class TriageTests(unittest.TestCase):
    def test_malformed_multiline_csv_reports_where_the_record_starts(self):
        from triage import read_rows

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "inbox.csv"
            path.write_text('text,label\n"valid\nmessage",billing\n"unfinished\nmessage',
                            encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "row 4: malformed CSV record"):
                read_rows(path, labeled=True)
            path.write_text('"unfinished header\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "row 1: malformed CSV header"):
                read_rows(path, labeled=True)

    @unittest.skipUnless(os.name == "posix", "requires POSIX file permission bits")
    def test_predict_creates_owner_only_routing_and_review_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model, routing, review = [root / f"{name}.jsonl" for name in ("model", "routing", "review")]
            command = [sys.executable, str(ROOT / "triage.py")]
            subprocess.run(command + ["train", str(DATA / "labeled.jsonl"), "--epochs", "2",
                                      "--model", str(model)], capture_output=True, check=True)
            old_umask = os.umask(0)
            try:
                subprocess.run(command + ["predict", str(DATA / "inbox.jsonl"), "--model", str(model),
                                          "--output", str(routing), "--review", str(review)],
                               capture_output=True, check=True)
            finally:
                os.umask(old_umask)
            for path in (routing, review):
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
                self.assertTrue(path.read_text(encoding="utf-8").strip())

    def test_jsonl_accepts_only_a_leading_file_level_bom(self):
        from triage import read_rows

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.jsonl"
            path.write_text('\ufeff{"text": "café"}\n{"text": "access"}\n', encoding="utf-8")
            self.assertEqual([row["text"] for row in read_rows(path)], ["café", "access"])
            path.write_text('{"text": "first"}\n\ufeff{"text": "second"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "row 2: invalid JSON"):
                read_rows(path)

    def test_training_metrics_can_match_prediction_token_coverage_policy(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            rows = path / "labeled.csv"
            rows.write_text("text,label\npayment id1,billing\npayment id2,billing\n"
                            "login id3,access\nlogin id4,access\n", encoding="utf-8")
            common = ("train", rows, "--threshold", "0", "--epochs", "1")
            base_model = path / "base.json"
            base = self.cli(*common, "--model", base_model)
            stricter_model = path / "strict.json"
            stricter = self.cli(*common, "--model", stricter_model, "--min-token-coverage", "1")
            self.assertEqual(base.returncode, 0, base.stderr)
            self.assertEqual(stricter.returncode, 0, stricter.stderr)
            self.assertEqual(json.loads(base.stdout)["routing_coverage"], 1)
            self.assertEqual(json.loads(stricter.stdout)["routing_coverage"], 0)
            self.assertEqual(json.loads(stricter.stdout)["min_token_coverage"], 1)
            self.assertEqual(base_model.read_bytes(), stricter_model.read_bytes())

    def test_serialized_artifacts_use_lf_and_utf8(self):
        from triage import stream_json, write_text

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "unicode.jsonl"
            write_text(path, stream_json([{"text": "café"}, {"text": "日本語"}]))
            self.assertEqual(path.read_bytes(), '{"text": "café"}\n{"text": "日本語"}\n'.encode("utf-8"))

    def test_stratified_split_remains_reproducible_with_interleaved_labels(self):
        import numpy as np
        from triage import split

        rows = [{"label": label, "text": f"example {label} {i}"}
                for i in range(6) for label in ("c", "a", "b")]
        train, holdout, labels = split(rows, 1 / 3, np.random.default_rng(17))
        self.assertEqual((train, holdout, labels), split(rows, 1 / 3, np.random.default_rng(17)))
        self.assertEqual(labels, ["a", "b", "c"])
        for label in labels:
            self.assertEqual(sum(r["label"] == label for r in train), 4)
            self.assertEqual(sum(r["label"] == label for r in holdout), 2)

    def test_checkpoint_threshold_must_be_json_number_not_bool_or_text(self):
        from triage import load_model

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.json"
            model = {"version": 1, "labels": ["a", "b"], "vocabulary": ["x"],
                     "weights": [[[0]], [0], [[0, 0]], [0, 0]]}
            for threshold in (True, "0.5", None):
                with self.subTest(threshold=threshold), self.assertRaisesRegex(ValueError, "confidence threshold"):
                    path.write_text(json.dumps({**model, "threshold": threshold}))
                    load_model(path)
            path.write_text(json.dumps({**model, "threshold": 0}))
            self.assertEqual(load_model(path)[-1], 0)

    def test_prediction_rejects_overflowed_scores_from_finite_weights(self):
        import numpy as np
        from triage import probability

        weights = (np.array([[1000.]]), np.zeros(1), np.array([[1e308, 1e308]]),
                   np.array([1e308, 1e308]))
        with self.assertRaisesRegex(ValueError, "non-finite scores"):
            probability(np.array([[1.]]), weights)

    def test_split_rejects_unicode_equivalent_texts_before_training(self):
        import numpy as np
        from triage import split

        rows = [{"label": "a", "text": text} for text in ("café", "cafe\u0301")]
        rows += [{"label": "b", "text": text} for text in ("payment", "refund")]
        with self.assertRaisesRegex(ValueError, "duplicate normalized training text"):
            split(rows, .25, np.random.default_rng(0))

    def test_checkpoint_requires_four_weight_arrays(self):
        from triage import load_model

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad-model.json"
            for weights in (None, {}, [], [[], [], [], [], []]):
                with self.subTest(weights=weights):
                    path.write_text(json.dumps({"version": 1, "labels": ["a", "b"],
                                               "vocabulary": ["x"], "weights": weights}))
                    with self.assertRaisesRegex(ValueError, "checkpoint weight shapes"):
                        load_model(path)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)

    def cli(self, *args):
        return subprocess.run([sys.executable, str(ROOT / "triage.py"), *map(str, args)],
                              capture_output=True, text=True, check=False)

    def train(self):
        model = self.path / "model.json"
        run = self.cli("train", DATA / "labeled.jsonl", "--model", model)
        self.assertEqual(run.returncode, 0, run.stderr)
        return model, json.loads(run.stdout)

    def test_jsonl_uses_line_numbers_only_for_missing_ids(self):
        from triage import read_rows

        path = self.path / "ids.jsonl"
        path.write_text('{"text":"ticket"}\n', encoding="utf-8")
        self.assertEqual(read_rows(path)[0]["id"], "1")
        for invalid in (None, False, 0, "", [], {}):
            with self.subTest(invalid=invalid):
                path.write_text(json.dumps({"text": "ticket", "id": invalid}) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "id must be a unique nonempty string"):
                    read_rows(path)

        csv_path = self.path / "ids.csv"
        csv_path.write_text("id,text\n,ticket\n", encoding="utf-8")
        self.assertEqual(read_rows(csv_path)[0]["id"], "2")

    def test_train_deterministically_and_report_holdout(self):
        model, summary = self.train()
        self.assertEqual(summary["train_rows"] + summary["validation_rows"], 18)
        self.assertGreater(summary["validation_rows"], 0)
        self.assertGreater(summary["accuracy"], 0.5)
        second = self.path / "second.json"
        run = self.cli("train", DATA / "labeled.jsonl", "--model", second)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(model.read_bytes(), second.read_bytes())

    def test_predict_csv_and_queue_unknown_text(self):
        model, _ = self.train()
        inbox = self.path / "queue.csv"
        inbox.write_text("id,text\nA,invoice card payment\nB,quetzal glockenspiel\n", encoding="utf-8")
        review = self.path / "review.jsonl"
        run = self.cli("predict", inbox, "--model", model, "--review", review)
        self.assertEqual(run.returncode, 0, run.stderr)
        routes = [json.loads(line) for line in run.stdout.splitlines()]
        self.assertEqual(routes[0]["label"], "billing")
        self.assertEqual(routes[1]["status"], "review")
        self.assertIsNone(routes[1]["confidence"])
        cases = [json.loads(line) for line in review.read_text().splitlines()]
        self.assertEqual([item["review_reason"] for item in cases], ["no_known_tokens"])
        self.assertEqual(cases[0]["text"], "quetzal glockenspiel")

    def test_token_coverage_gate_reviews_sparse_matches_without_changing_defaults(self):
        model, _ = self.train()
        inbox = self.path / "coverage.csv"
        inbox.write_text("id,text\nA,invoice quetzal glockenspiel xylophonic\n"
                         "B,invoice quetzal\nC,quetzal\n", encoding="utf-8")
        review = self.path / "coverage.jsonl"
        args = ("predict", inbox, "--model", model, "--threshold", "0")
        baseline = self.cli(*args)
        self.assertEqual(baseline.returncode, 0, baseline.stderr)
        self.assertEqual(json.loads(baseline.stdout.splitlines()[0])["status"], "routed")
        gated = self.cli(*args, "--min-token-coverage", ".5", "--review", review)
        self.assertEqual(gated.returncode, 0, gated.stderr)
        sparse, boundary, unknown = map(json.loads, gated.stdout.splitlines())
        self.assertEqual((sparse["status"], sparse["review_reason"], sparse["token_coverage"]),
                         ("review", "below_token_coverage_threshold", .25))
        self.assertIsNone(sparse["label"])
        self.assertIsNotNone(sparse["suggestion"])
        self.assertEqual((boundary["status"], boundary["token_coverage"]), ("routed", .5))
        self.assertEqual(unknown["review_reason"], "no_known_tokens")
        self.assertEqual([json.loads(row)["id"] for row in review.read_text().splitlines()], ["A", "C"])

    def test_rejects_invalid_token_coverage_threshold(self):
        model, _ = self.train()
        for value in ("-0.1", "1.1", "nan", "inf"):
            with self.subTest(value=value):
                run = self.cli("predict", DATA / "inbox.jsonl", "--model", model,
                               "--min-token-coverage", value)
                self.assertEqual(run.returncode, 2, run.stderr)
                self.assertIn("ratio must be between zero and one", run.stderr)
                self.assertEqual(run.stdout, "")

    def test_override_threshold_and_never_overwrite_checkpoint(self):
        model, _ = self.train()
        before = model.read_bytes()
        again = self.cli("train", DATA / "labeled.jsonl", "--model", model)
        self.assertEqual(again.returncode, 2)
        self.assertEqual(before, model.read_bytes())
        run = self.cli("predict", DATA / "inbox.jsonl", "--model", model, "--threshold", "1")
        self.assertEqual(run.returncode, 0, run.stderr)
        routes = [json.loads(line) for line in run.stdout.splitlines()]
        self.assertEqual({row["status"] for row in routes}, {"review"})
        self.assertIn("below_confidence_threshold", {row["review_reason"] for row in routes})

    def test_duplicate_text_prevents_train_validation_leak(self):
        dataset = self.path / "duplicate.jsonl"
        dataset.write_text('{"text":"Hi!","label":"a"}\n{"text":"Hi","label":"b"}\n', encoding="utf-8")
        run = self.cli("train", dataset, "--model", self.path / "model.json")
        self.assertEqual(run.returncode, 2)
        self.assertIn("duplicate normalized training text", run.stderr)

    def test_predict_rejects_duplicate_checkpoint_routing_threshold(self):
        model, _ = self.train()
        original = model.read_text(encoding="utf-8").rstrip()
        model.write_text(original[:-1] + ', "threshold": 0.0}\n', encoding="utf-8")
        output = self.path / "routed.jsonl"
        review = self.path / "review.jsonl"

        run = self.cli("predict", DATA / "inbox.jsonl", "--model", model,
                       "--output", output, "--review", review)

        self.assertEqual(run.returncode, 2)
        self.assertIn("checkpoint", run.stderr)
        self.assertIn("duplicate JSON key 'threshold'", run.stderr)
        self.assertNotIn("Traceback", run.stderr)
        self.assertEqual(run.stdout, "")
        self.assertFalse(output.exists())
        self.assertFalse(review.exists())

    def test_checkpoint_rejects_coerced_weights_and_invalid_labels(self):
        model = self.path / "bad-model.json"
        out = self.path / "bad-output.jsonl"
        review = self.path / "bad-review.jsonl"
        for field, value, error in (
            ("weights", [[["0"]], [0], [[0, 0]], [0, 0]], "must be JSON numbers"),
            ("weights", [[[0]], [False], [[0, 0]], [0, 0]], "must be JSON numbers"),
            ("weights", [[[0]], [0], [[0, ["1"]]], [0, 0]], "must be JSON numbers"),
            ("labels", ["a", chr(0xD800)], "must be valid Unicode"),
            ("vocabulary", [chr(0xD800)], "must be valid Unicode"),
        ):
            with self.subTest(field=field, value=value):
                checkpoint = {"version": 1, "labels": ["a", "b"], "vocabulary": ["hello"],
                              "weights": [[[0]], [0], [[0, 0]], [0, 0]], "threshold": .5}
                checkpoint[field] = value
                model.write_text(json.dumps(checkpoint), encoding="utf-8")
                run = self.cli("predict", DATA / "inbox.jsonl", "--model", model,
                               "--output", out, "--review", review)
                self.assertEqual(run.returncode, 2, run.stderr)
                self.assertIn(error, run.stderr)
                self.assertFalse(out.exists())
                self.assertFalse(review.exists())

    def test_rejects_checkpoint_with_wrong_dimensions(self):
        model = self.path / "invalid.json"
        model.write_text('{"version":1,"labels":["a","b"],"vocabulary":["a"],"weights":[[[]],[],[],[]],"threshold":0.5}')
        run = self.cli("predict", DATA / "inbox.jsonl", "--model", model)
        self.assertEqual(run.returncode, 2)
        self.assertIn("invalid checkpoint weight shapes", run.stderr)

    def test_predict_rejects_ambiguous_or_malformed_csv(self):
        model, _ = self.train()
        inbox = self.path / "queue.csv"
        for data, error in [
            ("id,text,text\nA,old text,new text\n", "nonempty and unique"),
            ("id,text\nA,new text,extra\n", "expected 2 CSV fields, got 3"),
            ("id,text\nA\n", "expected 2 CSV fields, got 1"),
            ("id,message\nA,unknown\n", "missing required columns: text"),
            ('id,text\nA,"unfinished\n', "unexpected end of data"),
        ]:
            with self.subTest(data=data):
                inbox.write_text(data, encoding="utf-8")
                run = self.cli("predict", inbox, "--model", model)
                self.assertEqual(run.returncode, 2, run.stderr)
                self.assertIn(error, run.stderr)
                self.assertNotIn("Traceback", run.stderr)
                self.assertEqual(run.stdout, "")

    def test_jsonl_rejects_duplicate_keys_before_training_or_routing(self):
        model, _ = self.train()
        source = self.path / "duplicate.jsonl"
        output = self.path / "predictions.jsonl"
        for command, args, record, field in [
            ("train", ("--model", self.path / "new-model.json"),
             '{"text":"have invoice question","label":"billing","label":"access"}', "label"),
            ("predict", ("--model", model, "--output", output),
             '{"text":"first","text":"replacement"}', "text"),
        ]:
            with self.subTest(command=command):
                source.write_text("\n" + record + "\n", encoding="utf-8")
                run = self.cli(command, source, *args)
                self.assertEqual(run.returncode, 2, run.stderr)
                self.assertIn(f"row 2: duplicate JSON key {field!r}", run.stderr)
                self.assertNotIn("Traceback", run.stderr)
                self.assertEqual(run.stdout, "")
        self.assertFalse(output.exists())
        self.assertFalse((self.path / "new-model.json").exists())

    def test_rejects_unpaired_surrogates_before_creating_outputs(self):
        model, _ = self.train()
        source = self.path / "invalid-unicode.jsonl"
        output = self.path / "routed.jsonl"
        review = self.path / "review.jsonl"
        for field in ("id", "text", "label"):
            with self.subTest(field=field):
                row = {"text": "normal text", "label": "billing", field: chr(0xD800)}
                source.write_text(json.dumps(row) + "\n", encoding="utf-8")
                if field == "label":
                    checkpoint = self.path / "new-model.json"
                    run = self.cli("train", source, "--model", checkpoint)
                    self.assertFalse(checkpoint.exists())
                else:
                    run = self.cli("predict", source, "--model", model, "--output", output,
                                   "--review", review)
                    self.assertFalse(output.exists())
                    self.assertFalse(review.exists())
                self.assertEqual(run.returncode, 2, run.stderr)
                self.assertIn(f"row 1: {field} contains invalid Unicode", run.stderr)

    def test_evaluate_reuses_the_existing_checkpoint_and_handles_missing_evidence(self):
        model, _ = self.train()
        prior = model.read_bytes()
        checkpoint = json.loads(prior)
        first = checkpoint["labels"][0]
        inbox = self.path / "score.csv"
        inbox.write_text(f"text,label\nnovelunseeninput,{first}\n", encoding="utf8")
        result = self.cli("evaluate", inbox, "--model", model, "--threshold", "0")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["routing_coverage"], 0)
        self.assertIsNone(report["ece"])
        self.assertEqual(report["ece_eligible_rows"], 0)
        self.assertNotIn("input_sha256", report)
        self.assertEqual(model.read_bytes(), prior)
        inbox.write_text("text,label\nnovelunseeninput,unknown-new-class\n", encoding="utf8")
        rejected = self.cli("evaluate", inbox, "--model", model)
        self.assertEqual(rejected.returncode, 2, rejected.stderr)
        self.assertIn("evaluation labels must occur in the checkpoint", rejected.stderr)
        self.assertEqual(rejected.stdout, "")

    def test_evaluate_can_hash_checkpoint_and_evaluation_snapshots(self):
        from hashlib import sha256

        model, _ = self.train()
        label = json.loads(model.read_bytes())["labels"][0]
        source = self.path / "holdout.csv"
        raw = f"text,label\r\nnew ticket details,{label}\r\n".encode("utf-8-sig")
        source.write_bytes(raw)
        evaluated = self.cli("evaluate", source, "--model", model, "--report-input-hashes")
        self.assertEqual(evaluated.returncode, 0, evaluated.stderr)
        self.assertEqual(json.loads(evaluated.stdout)["input_sha256"], {
            "checkpoint": sha256(model.read_bytes()).hexdigest(),
            "evaluation": sha256(raw).hexdigest(),
        })

    def test_provenance_hashes_exact_snapshot_bytes_and_is_opt_in(self):
        import hashlib

        data = self.path / "utf8.csv"
        holdout = self.path / "holdout.csv"
        raw = "text,label\r\ncafé question,billing\r\nreset login,access\r\n".encode("utf-8-sig")
        later = b"text,label\ninvoice help,billing\nlogin issue,access\n"
        data.write_bytes(raw)
        holdout.write_bytes(later)
        args = ("train", data, "--evaluation-data", holdout)
        for enabled in (False, True):
            argv = ("--report-input-hashes",) if enabled else ()
            out = self.cli(*args, "--model", self.path / f"hash-{enabled}.json", *argv)
            self.assertEqual(out.returncode, 0, out.stderr)
            report = json.loads(out.stdout)
            if enabled:
                self.assertEqual(report["input_sha256"], {
                    "training": hashlib.sha256(raw).hexdigest(),
                    "evaluation": hashlib.sha256(later).hexdigest(),
                })
            else:
                self.assertNotIn("input_sha256", report)

    def test_bounded_reader_checks_bytes_not_path_metadata(self):
        from unittest.mock import Mock
        from io import BytesIO
        from triage import read_bounded

        path = Mock()
        path.open.return_value = BytesIO(b"12345")
        with self.assertRaisesRegex(ValueError, "dataset exceeds"):
            read_bounded(path, 4, "dataset")
        path.stat.assert_not_called()

    def test_inspect_validates_and_reports_metadata_without_contents(self):
        model, _ = self.train()
        original = model.read_bytes()
        checkpoint = json.loads(original)
        run = self.cli("inspect", "--model", model)
        self.assertEqual(run.returncode, 0, run.stderr)
        report = json.loads(run.stdout)
        self.assertEqual(report, {
            "checkpoint_version": 1, "labels": len(checkpoint["labels"]),
            "vocabulary_size": len(checkpoint["vocabulary"]),
            "hidden_units": len(checkpoint["weights"][1]), "threshold": checkpoint["threshold"],
            "calibration": None, "tokenization": "legacy",
        })
        self.assertEqual(model.read_bytes(), original)
        checkpoint["weights"] = []
        model.write_text(json.dumps(checkpoint), encoding="utf8")
        run = self.cli("inspect", "--model", model)
        self.assertEqual(run.returncode, 2, run.stderr)
        self.assertEqual(run.stdout, "")

    def test_prediction_summary_explains_deferrals_without_ticket_text(self):
        model, _ = self.train()
        inbox = self.path / "telemetry.jsonl"
        inbox.write_text('{"id":"private-ticket-000","text":"privateSyntheticUnseen"}\n', encoding="utf8")
        result = self.cli("predict", inbox, "--model", model, "--threshold", "0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("private-ticket", result.stderr)
        self.assertNotIn("privateSyntheticUnseen", result.stderr)
        self.assertEqual(json.loads(result.stderr), {
            "total": 1, "review": 1, "routing_coverage": 0,
            "review_by_reason": {"no_known_tokens": 1},
            "routed_by_label": {}, "mean_token_coverage": 0,
        })

    def test_label_coverage_gate_refuses_to_save_for_unseen_or_absent_labels(self):
        training = self.path / "training.csv"
        holdout = self.path / "holdout.csv"
        model = self.path / "gated.json"
        training.write_text("text,label\nrefund needed,billing\nreset login,access\n", encoding="utf8")
        args = ("train", training, "--evaluation-data", holdout, "--threshold", "0",
                "--min-label-coverage", ".5", "--model", model)
        for contents, expected in (
            ("refund question,billing\npasswordless words,access\n", 0),
            ("refund question,billing\n", None),
        ):
            with self.subTest(expected=expected):
                holdout.write_text("text,label\n" + contents, encoding="utf8")
                run = self.cli(*args)
                self.assertEqual(run.returncode, 1, run.stderr)
                gate = json.loads(run.stdout)["label_coverage_gate"]
                self.assertEqual(gate["by_label"]["access"], expected)
                self.assertEqual(gate["unmet_labels"], ["access"])
                self.assertFalse(gate["passed"])
                self.assertFalse(model.exists())
        holdout.write_text("text,label\nrefund question,billing\nlogin question,access\n",
                           encoding="utf8")
        run = self.cli(*args)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertTrue(json.loads(run.stdout)["label_coverage_gate"]["passed"])
        self.assertTrue(model.is_file())

    def test_unicode_tokenization_is_opt_in_and_persisted(self):
        training = self.path / "training.csv"
        holdout = self.path / "holdout.csv"
        inbox = self.path / "inbox.csv"
        training.write_text("text,label\ncafé question,billing\nlogin failed,access\n", encoding="utf8")
        holdout.write_text("text,label\ncafé general,billing\nlogin help,access\n", encoding="utf8")
        inbox.write_text("text\ncafe\u0301\nｃａｆé\n", encoding="utf8")
        for flag in ((), ("--normalize-unicode",)):
            with self.subTest(normalized=bool(flag)):
                model = self.path / ("normalized.json" if flag else "legacy.json")
                trained = self.cli("train", training, "--evaluation-data", holdout,
                                   "--model", model, *flag)
                self.assertEqual(trained.returncode, 0, trained.stderr)
                self.assertEqual(json.loads(model.read_text())["version"], 3 if flag else 1)
                predicted = self.cli("predict", inbox, "--model", model, "--threshold", "0")
                self.assertEqual(predicted.returncode, 0, predicted.stderr)
                outcomes = [json.loads(line) for line in predicted.stdout.splitlines()]
                self.assertEqual([o["token_coverage"] for o in outcomes], [1 if flag else 0] * 2)

    def test_predict_does_not_publish_routes_when_review_destination_fails(self):
        model, _ = self.train()
        review = self.path / "missing-directory" / "review.jsonl"
        routing = self.path / "routes.jsonl"
        for options in ((), ("--output", routing)):
            run = self.cli("predict", DATA / "inbox.jsonl", "--model", model,
                           "--review", review, *options)
            self.assertEqual(run.returncode, 2, run.stderr)
            self.assertEqual(run.stdout, "")
            self.assertFalse(routing.exists())
            self.assertFalse(review.exists())

    def test_external_evaluation_without_calibration_uses_only_training_vocabulary(self):
        training = self.path / "training.csv"
        evaluation = self.path / "held-out.csv"
        model = self.path / "holdout-model.json"
        training.write_text("text,label\nrefund needed,billing\nreset login,access\n", encoding="utf-8")
        args = ("train", training, "--model", model, "--evaluation-data", evaluation)
        evaluation.write_text("text,label\nＲｅｆｕｎｄ needed,billing\n", encoding="utf-8")
        result = self.cli(*args)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("overlapping normalized text in evaluation set", result.stderr)
        self.assertFalse(model.exists())
        evaluation.write_text("text,label\nrefund reimbursement,billing\naccount restore,access\n",
                              encoding="utf-8")
        conflict = self.cli(*args, "--validation-fraction", ".5")
        self.assertEqual(conflict.returncode, 2, conflict.stderr)
        self.assertIn("not both", conflict.stderr)
        result = self.cli(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual((report["validation_source"], report["train_rows"], report["validation_rows"]),
                         ("external", 2, 2))
        checkpoint = json.loads(model.read_text(encoding="utf-8"))
        self.assertEqual(checkpoint["version"], 1)
        self.assertNotIn("reimbursement", checkpoint["vocabulary"])
        self.assertNotIn("calibration", checkpoint)

    def test_spreadsheet_csv_with_bom_works_for_train_and_predict(self):
        data = self.path / "spreadsheet.csv"
        data.write_text("text,label\nbill invoice,billing\nbill due,billing\n"
                        "login denied,access\nlogin password,access\n", encoding="utf-8-sig")
        model = self.path / "spreadsheet-model.json"
        run = self.cli("train", data, "--model", model)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout)["validation_rows"], 2)

        inbox = self.path / "inbox.CSV"
        inbox.write_text("text,id\nbill invoice,T-1\n", encoding="utf-8-sig")
        run = self.cli("predict", inbox, "--model", model, "--threshold", "0")
        self.assertEqual(run.returncode, 0, run.stderr)
        decision = json.loads(run.stdout)
        self.assertEqual((decision["id"], decision["status"]), ("T-1", "routed"))

    def test_train_csv_requires_label_header(self):
        source = self.path / "labeled.csv"
        source.write_text("id,text\nA,example\n", encoding="utf-8")
        run = self.cli("train", source, "--model", self.path / "model.json")
        self.assertEqual(run.returncode, 2, run.stderr)
        self.assertIn("missing required columns: label", run.stderr)
