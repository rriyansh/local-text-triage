"""Train and run an offline issue-routing model using only NumPy and the stdlib."""
import argparse
from collections import Counter
from contextlib import ExitStack
from bisect import bisect_left
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import unicodedata

import numpy as np

TOKEN = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)
MAX_VOCAB = 10_000
MAX_HIDDEN = 128


class DuplicateJSONKey(ValueError):
    """A JSON object has repeated keys and cannot be read unambiguously."""


def unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateJSONKey(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_bounded(path, limit, name):
    with path.open("rb") as handle:
        snapshot = handle.read(limit + 1)
    if len(snapshot) > limit:
        raise ValueError(f"{name} exceeds {limit // (1024 * 1024)} MiB")
    return snapshot


def read_rows(path, *, labeled=False):
    return read_rows_snapshot(path, labeled=labeled)[0]


def read_rows_snapshot(path, *, labeled=False):
    suffix = path.suffix.lower()
    snapshot = read_bounded(path, 16 * 1024 * 1024, "dataset")
    # Hash the same bytes the parser reads, including BOM and line endings.
    with io.StringIO(snapshot.decode("utf-8-sig"), newline="") as handle:
        if suffix == ".csv":
            reader = csv.reader(handle, strict=True)
            try:
                fields = next(reader, [])
            except csv.Error as exc:
                raise ValueError(f"row 1: malformed CSV header ({exc})") from exc
            if not fields or any(not name.strip() for name in fields) or len(set(fields)) != len(fields):
                raise ValueError("CSV headers must be nonempty and unique")
            required = {"text", "label"} if labeled else {"text"}
            if missing := required.difference(fields):
                raise ValueError("CSV missing required columns: " + ", ".join(sorted(missing)))

            def parse_records():
                while True:
                    start_line = reader.line_num + 1
                    try:
                        record = next(reader)
                    except StopIteration:
                        return
                    except csv.Error as exc:
                        raise ValueError(f"row {start_line}: malformed CSV record ({exc})") from exc
                    if not record:
                        continue
                    if len(record) != len(fields):
                        raise ValueError(f"row {start_line}: expected {len(fields)} CSV fields, got {len(record)}")
                    # Preserve historical default IDs for valid multiline records.
                    yield reader.line_num, dict(zip(fields, record))

            raw = parse_records()
        elif suffix == ".jsonl":
            def parse_lines():
                for n, line in enumerate(handle, 1):
                    if line.strip():
                        try:
                            yield n, json.loads(line, object_pairs_hook=unique_json_object)
                        except DuplicateJSONKey as exc:
                            raise ValueError(f"row {n}: {exc}") from exc
                        except ValueError as exc:
                            raise ValueError(f"row {n}: invalid JSON") from exc
            raw = parse_lines()
        else:
            raise ValueError("input suffix must be .jsonl or .csv")

        rows, ids = [], set()
        for n, row in raw:
            if not isinstance(row, dict):
                raise ValueError(f"row {n}: expected an object")
            if not isinstance(row.get("text"), str) or not row["text"].strip():
                raise ValueError(f"row {n}: text must be nonempty")
            row_id = row.get("id", str(n))
            if suffix == ".csv" and row_id == "":
                row_id = str(n)
            label = row.get("label")
            if not isinstance(row_id, str) or not row_id.strip() or row_id in ids:
                raise ValueError(f"row {n}: id must be a unique nonempty string")
            if labeled and (not isinstance(label, str) or not label.strip()):
                raise ValueError(f"row {n}: label must be nonempty")
            # JSON escapes can represent unpaired surrogates even in UTF-8 input.
            # Reject them before training or creating any output files.
            for field in ("id", "text", "label") if labeled else ("id", "text"):
                value = row_id if field == "id" else row[field]
                try:
                    value.encode("utf-8")
                except UnicodeEncodeError as exc:
                    raise ValueError(f"row {n}: {field} contains invalid Unicode") from exc
            ids.add(row_id)
            rows.append({"id": row_id, "text": row["text"], "label": label.strip() if labeled else None})
    if not rows:
        raise ValueError("dataset is empty")
    return rows, hashlib.sha256(snapshot).hexdigest()


def tokens(text, *, normalize_unicode=False):
    if normalize_unicode:
        text = unicodedata.normalize("NFKC", text)
    return TOKEN.findall(text.casefold())


def duplicate_key(text):
    # Keep leakage checks Unicode-aware without changing the vocabulary
    # interpretation of checkpoints trained by previous versions.
    return tuple(tokens(text, normalize_unicode=True))


def vectorize(rows, vocabulary, *, normalize_unicode=False):
    index = {token: i for i, token in enumerate(vocabulary)}
    if len(rows) * len(vocabulary) > 10_000_000:
        raise ValueError("dense token matrix is too large; split prediction into smaller batches")
    matrix = np.zeros((len(rows), len(vocabulary)))
    coverage = np.zeros(len(rows))
    for i, row in enumerate(rows):
        counts = Counter(tokens(row["text"], normalize_unicode=normalize_unicode))
        known = sum(count for word, count in counts.items() if word in index)
        coverage[i] = known / max(sum(counts.values()), 1)
        for word, count in counts.items():
            if word in index:
                matrix[i, index[word]] = count / known
    return matrix, coverage


def split(rows, fraction, rng):
    train, validation = [], []
    groups = {}
    for row in rows:
        groups.setdefault(row["label"], []).append(row)
    labels = sorted(groups)
    if not 2 <= len(labels) <= 1000:
        raise ValueError("training requires 2 to 1000 labels")
    seen = set()
    for row in rows:
        key = duplicate_key(row["text"])
        if key in seen:
            raise ValueError("duplicate normalized training text; remove duplicates before splitting")
        seen.add(key)
    for label in labels:
        bucket = groups[label]
        if len(bucket) < 2:
            raise ValueError(f"label {label!r} needs at least two examples")
        order = rng.permutation(len(bucket))
        n = max(1, min(len(bucket) - 1, round(len(bucket) * fraction)))
        validation.extend(bucket[i] for i in order[:n])
        train.extend(bucket[i] for i in order[n:])
    return train, validation, labels


def softmax(values):
    # A finite score difference outside the float range has zero weight.
    with np.errstate(over="ignore"):
        exp = np.exp(values - values.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def probability(x, weights):
    w1, b1, w2, b2 = weights
    with np.errstate(over="ignore", invalid="ignore"):
        logits = np.tanh(x @ w1 + b1) @ w2 + b2
    if not np.isfinite(logits).all():
        raise ValueError("model produced non-finite scores; retrain or replace the checkpoint")
    return softmax(logits)


def validate_groups(groups):
    seen = set()
    for name, rows in groups:
        for row in rows:
            key = duplicate_key(row["text"])
            if key in seen:
                raise ValueError(f"duplicate or overlapping normalized text in {name} set")
            seen.add(key)


def calibration_inputs(scores, correct):
    scores, correct = np.asarray(scores, dtype=float), np.asarray(correct)
    if scores.ndim != 1 or scores.shape != correct.shape:
        raise ValueError("calibration needs aligned one-dimensional scores and outcomes")
    if (not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))
            or not np.isin(correct, [0, 1]).all()):
        raise ValueError("calibration scores must be probabilities and outcomes must be binary")
    return scores, correct.astype(bool)


def fit_calibration(scores, correct):
    """Weighted pool-adjacent-violators on top-label correctness."""
    scores, correct = calibration_inputs(scores, correct)
    if not 20 <= len(scores) <= 10_000 or len(set(correct)) != 2 or len(set(scores)) < 2:
        raise ValueError("calibration needs 20–10000 token-bearing rows, both correct and incorrect predictions, and varied scores")
    groups = {}
    order = np.argsort(scores)
    for i in order:
        score, hit = float(scores[i]), int(correct[i])
        n, wins = groups.get(score, (0, 0))
        groups[score] = (n + 1, wins + hit)
    blocks = []
    for score, (count, hits) in groups.items():
        blocks.append((score, count, hits))
        while len(blocks) > 1:
            _, n, wins = blocks[-2]
            edge, m, hits = blocks[-1]
            if wins * m <= hits * n:
                break
            blocks[-2:] = [(edge, n + m, wins + hits)]
    return {"method": "isotonic_top_label", "upper_edges": [x for x, _, _ in blocks],
            "values": [hits / n for _, n, hits in blocks]}


def check_calibration(state):
    if not isinstance(state, dict) or state.get("method") != "isotonic_top_label":
        raise ValueError("invalid checkpoint calibration method")
    edges, values = state.get("upper_edges"), state.get("values")
    if (not isinstance(edges, list) or not isinstance(values, list) or
            not 1 <= len(edges) == len(values) <= 10_000 or
            any(type(x) not in (float, int) or not 0 <= x <= 1 for x in edges + values) or
            any(x >= y for x, y in zip(edges, edges[1:])) or
            any(x > y for x, y in zip(values, values[1:]))):
        raise ValueError("invalid checkpoint calibration mapping")
    return state


def calibrated(score, state):
    i = bisect_left(state["upper_edges"], score)
    return state["values"][min(i, len(state["values"]) - 1)]


def expected_calibration_error(scores, correct):
    """Ten equal-width bins; probability 1 goes in the last bin."""
    scores, correct = calibration_inputs(scores, correct)
    if not len(scores):
        return None
    error = 0.0
    bins = np.minimum((scores * 10).astype(int), 9)
    for i in range(10):
        mask = bins == i
        if mask.any():
            error += mask.sum() * abs(np.mean(scores[mask]) - np.mean(correct[mask]))
    return float(error / len(scores))


def decisions(rows, coverage, probs, labels, threshold, min_token_coverage=0, calibration=None):
    result = []
    for row, fraction, scores in zip(rows, coverage, probs):
        best = int(scores.argmax())
        confidence = float(scores[best])
        if calibration is not None and fraction > 0:
            confidence = calibrated(confidence, calibration)
        reason = None
        if fraction == 0:
            reason = "no_known_tokens"
        elif fraction < min_token_coverage:
            reason = "below_token_coverage_threshold"
        elif confidence < threshold:
            reason = "below_confidence_threshold"
        result.append({"id": row["id"], "status": "review" if reason else "routed",
                       "label": None if reason else labels[best],
                       "suggestion": None if fraction == 0 else labels[best],
                       "confidence": None if fraction == 0 else round(confidence, 6),
                       "token_coverage": round(float(fraction), 6), "review_reason": reason})
    return result


def metrics(validation, probs, results, labels):
    truth = [r["label"] for r in validation]
    guesses = [labels[i] for i in probs.argmax(axis=1)]
    routed = [(row["label"], expected) for row, expected in zip(results, truth)
              if row["status"] == "routed"]
    routed_counts = Counter(expected for _, expected in routed)
    routed_correct = Counter(expected for guess, expected in routed if guess == expected)
    true_counts = Counter(truth)
    guess_counts = Counter(guesses)
    good_counts = Counter(expected for guess, expected in zip(guesses, truth) if guess == expected)
    f1s = []
    for label in labels:
        tp = good_counts[label]
        predicted, actual = guess_counts[label], true_counts[label]
        if predicted + actual:
            f1s.append(2 * tp / (predicted + actual))
    by_label = {}
    for label in labels:
        support, accepted = true_counts[label], routed_counts[label]
        by_label[label] = {
            "support": support, "routed": accepted, "review": support - accepted,
            "routing_coverage": accepted / support if support else None,
            "routed_accuracy": routed_correct[label] / accepted if accepted else None,
        }
    return {"validation_rows": len(truth), "accuracy": sum(good_counts.values()) / len(truth),
            "macro_f1": float(np.mean(f1s)), "routing_coverage": len(routed) / len(truth),
            "routed_accuracy": sum(routed_correct.values()) / len(routed) if routed else None,
            "by_label": by_label}


def fit(rows, *, seed, fraction, epochs, hidden, threshold, calibration=None, evaluation=None,
        min_token_coverage=0.0, normalize_unicode=False):
    rng = np.random.default_rng(seed)
    if evaluation is None:
        if calibration is not None:
            raise ValueError("calibration requires a separate evaluation set")
        train, validation, labels = split(rows, fraction, rng)
    else:
        groups = [("training", rows)]
        if calibration is not None:
            groups.append(("calibration", calibration))
        groups.append(("evaluation", evaluation))
        validate_groups(groups)
        train, validation = rows, evaluation
        labels = sorted({r["label"] for r in train})
        if not 2 <= len(labels) <= 1000:
            raise ValueError("training requires 2 to 1000 labels")
        for name, group in groups[1:]:
            if any(row["label"] not in labels for row in group):
                raise ValueError(f"{name} labels must occur in training")
    settings = {"normalize_unicode": normalize_unicode}
    counts = Counter(t for r in train for t in tokens(r["text"], **settings))
    vocab = sorted(counts, key=lambda t: (-counts[t], t))[:MAX_VOCAB]
    if not vocab:
        raise ValueError("training text has no usable tokens")
    x, _ = vectorize(train, vocab, **settings)
    xv, cv = vectorize(validation, vocab, **settings)
    label_ids = {label: i for i, label in enumerate(labels)}
    y = np.eye(len(labels))[[label_ids[r["label"]] for r in train]]
    w1 = rng.normal(0, 1 / math.sqrt(len(vocab)), (len(vocab), hidden))
    b1 = np.zeros(hidden)
    w2 = rng.normal(0, 1 / math.sqrt(hidden), (hidden, len(labels)))
    b2 = np.zeros(len(labels))
    states = [(np.zeros_like(p), np.zeros_like(p)) for p in (w1, b1, w2, b2)]
    for epoch in range(1, epochs + 1):
        h = np.tanh(x @ w1 + b1)
        d2 = (softmax(h @ w2 + b2) - y) / len(x)
        d1 = (d2 @ w2.T) * (1 - h * h)
        for p, g, (m, v) in zip((w1, b1, w2, b2), (x.T @ d1, d1.sum(0), h.T @ d2, d2.sum(0)), states):
            m *= .9
            m += .1 * g
            v *= .999
            v += .001 * g * g
            p -= .02 * (m / (1 - .9**epoch)) / (np.sqrt(v / (1 - .999**epoch)) + 1e-8)
    weights = (w1, b1, w2, b2)
    pv = probability(xv, weights)
    policy = {"min_token_coverage": min_token_coverage}
    result = metrics(validation, pv, decisions(validation, cv, pv, labels, threshold, **policy), labels)
    model = {"version": 1, "labels": labels, "vocabulary": vocab, "threshold": threshold,
             "weights": [p.tolist() for p in weights]}
    if normalize_unicode:
        model.update(version=3, tokenization="nfkc")
    if calibration is None:
        if evaluation is not None:
            result["validation_source"] = "external"
        return model, {"train_rows": len(train), **(policy if min_token_coverage else {}), **result}
    xc, cc = vectorize(calibration, vocab, **settings)
    pc = probability(xc[cc > 0], weights)
    yc = np.array([r["label"] for r, c in zip(calibration, cc) if c > 0])
    fit_scores = pc.max(axis=1)
    fit_correct = np.asarray(labels)[pc.argmax(axis=1)] == yc
    state = model["calibration"] = fit_calibration(fit_scores, fit_correct)
    if not normalize_unicode:
        model["version"] = 2
    calibrated_result = metrics(validation, pv, decisions(validation, cv, pv, labels, threshold,
                                                          calibration=state, **policy), labels)
    scores = pv[cv > 0].max(axis=1)
    correct = (np.asarray(labels)[pv.argmax(axis=1)] == [r["label"] for r in validation])[cv > 0]
    return model, {"train_rows": len(train), "calibration_rows": len(calibration),
                   "calibration_eligible_rows": len(pc), "evaluation_rows": len(validation),
                   "ece_eligible_rows": len(scores), "ece_bins": 10, "threshold": threshold,
                   **(policy if min_token_coverage else {}),
                   "raw": {**result, "ece": expected_calibration_error(scores, correct)},
                   "calibrated": {**calibrated_result,
                                  "ece": expected_calibration_error([calibrated(x, state) for x in scores], correct)}}


def load_model(path, *, with_calibration=False, with_tokenization=False, with_hash=False):
    snapshot = read_bounded(path, 32 * 1024 * 1024, "checkpoint")
    try:
        raw = json.loads(snapshot.decode("utf-8"), object_pairs_hook=unique_json_object)
    except DuplicateJSONKey as exc:
        raise ValueError(f"invalid checkpoint: {exc}") from exc
    if (not isinstance(raw, dict) or type(raw.get("version")) is not int or
            raw["version"] not in (1, 2, 3)):
        raise ValueError("unsupported checkpoint version")
    version = raw["version"]
    if (version == 3 and raw.get("tokenization") != "nfkc") or (
            version != 3 and "tokenization" in raw):
        raise ValueError("invalid checkpoint tokenization")
    labels, vocab = raw.get("labels"), raw.get("vocabulary")
    for values, minimum, cap in ((labels, 2, 1000), (vocab, 1, MAX_VOCAB)):
        if (not isinstance(values, list) or not minimum <= len(values) <= cap or
                any(not isinstance(v, str) or not v for v in values) or len(set(values)) != len(values)):
            raise ValueError("invalid checkpoint labels or vocabulary")
        try:
            for entry in values:
                entry.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("checkpoint labels and vocabulary must be valid Unicode") from exc
    raw_weights = raw.get("weights")
    if not isinstance(raw_weights, list) or len(raw_weights) != 4:
        raise ValueError("invalid checkpoint weight shapes")
    # Check nesting before NumPy conversion; conversion would silently accept
    # booleans and numeric strings as if they were genuine model parameters.
    def shape_of(matrix):
        if not isinstance(matrix, list) or not matrix or not isinstance(matrix[0], list):
            raise ValueError("invalid checkpoint weight shapes")
        return len(matrix), len(matrix[0])

    _, h = shape_of(raw_weights[0])
    if not 1 <= h <= MAX_HIDDEN:
        raise ValueError("invalid checkpoint weight shapes")

    def numeric_vector(vector, size):
        if not isinstance(vector, list) or len(vector) != size:
            raise ValueError("invalid checkpoint weight shapes")
        if any(type(value) not in (int, float) for value in vector):
            raise ValueError("checkpoint weights must be JSON numbers")

    for matrix, rows, columns in ((raw_weights[0], len(vocab), h),
                                  (raw_weights[2], h, len(labels))):
        if shape_of(matrix) != (rows, columns):
            raise ValueError("invalid checkpoint weight shapes")
        for row in matrix:
            numeric_vector(row, columns)
    numeric_vector(raw_weights[1], h)
    numeric_vector(raw_weights[3], len(labels))
    weights = tuple(np.asarray(x, dtype=float) for x in raw_weights)
    if any(not np.isfinite(w).all() for w in weights):
        raise ValueError("checkpoint weights must be finite")
    if version == 1 and "calibration" in raw:
        raise ValueError("version 1 checkpoint cannot contain calibration")
    state = (check_calibration(raw.get("calibration"))
             if version == 2 or (version == 3 and "calibration" in raw) else None)
    threshold = raw.get("threshold")
    if type(threshold) not in (int, float):
        raise ValueError("invalid checkpoint confidence threshold")
    result = labels, vocab, weights, ratio(threshold)
    if with_calibration:
        result = (*result, state)
    if with_tokenization:
        result = (*result, version == 3)
    if with_hash:
        result = (*result, hashlib.sha256(snapshot).hexdigest())
    return result


def ratio(value):
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise ValueError("ratio must be between zero and one")
    return number


def write_text(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(data)


def write_prediction_files(destinations):
    """Reserve all requested outputs before writing and clean up a failed batch."""
    reserved = []
    try:
        with ExitStack() as stack:
            outputs = []
            for path, data in destinations:
                # The review queue can contain original ticket text. Set the
                # mode at creation, not with a later chmod.
                handle = stack.enter_context(open(
                    path, "x", encoding="utf-8", newline="\n",
                    opener=lambda name, flags: os.open(name, flags, 0o600),
                ))
                reserved.append((path, os.fstat(handle.fileno())))
                outputs.append((handle, data))
            for handle, data in outputs:
                handle.write(data)
    except OSError:
        for path, created in reserved:
            try:
                if os.path.samestat(path.lstat(), created):
                    path.unlink()
            except OSError:
                # Keep the original error; cleanup may also be denied.
                pass
        raise


def routing_summary(results):
    """Aggregate unlabeled traffic without copying any ticket text or IDs."""
    review = sum(row["status"] == "review" for row in results)
    reasons = Counter(row["review_reason"] for row in results if row["status"] == "review")
    routed = Counter(row["label"] for row in results if row["status"] == "routed")
    return {
        "total": len(results),
        "review": review,
        "routing_coverage": (len(results) - review) / len(results),
        "review_by_reason": dict(reasons),
        "routed_by_label": dict(routed),
        "mean_token_coverage": round(math.fsum(row["token_coverage"] for row in results) / len(results), 6),
    }


def stream_json(rows):
    return "".join(json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n" for row in rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="train and evaluate on a held-out split")
    train.add_argument("data", type=Path)
    train.add_argument("--model", type=Path, required=True)
    train.add_argument("--seed", type=int, default=17)
    train.add_argument("--validation-fraction", type=float,
                       help="stratified holdout fraction when no evaluation file is supplied (default: .25)")
    train.add_argument("--epochs", type=int, default=140)
    train.add_argument("--hidden", type=int, default=24)
    train.add_argument("--threshold", type=float, default=.70)
    train.add_argument("--min-token-coverage", type=float, default=0.0,
                       help="apply a minimum known-token fraction when evaluating routing (not saved)")
    train.add_argument("--min-label-coverage", type=float, metavar="FRACTION",
                       help="require routing coverage for every true holdout label; exit 1 and do not save on a miss")
    train.add_argument("--report-input-hashes", action="store_true",
                       help="include SHA-256 of the exact training/evaluation input files in the report")
    train.add_argument("--normalize-unicode", action="store_true",
                       help="use NFKC tokenization for new checkpoints (legacy default is unchanged)")
    train.add_argument("--calibration-data", type=Path, help="separate labeled set for optional top-label calibration")
    train.add_argument("--evaluation-data", type=Path, help="untouched labeled holdout (with or without calibration)")
    inspect = commands.add_parser("inspect", help="validate a checkpoint and print safe metadata")
    inspect.add_argument("--model", type=Path, required=True)
    evaluate = commands.add_parser("evaluate", help="score an existing checkpoint on labeled tickets")
    evaluate.add_argument("data", type=Path)
    evaluate.add_argument("--model", type=Path, required=True)
    evaluate.add_argument("--threshold", type=float)
    evaluate.add_argument("--min-token-coverage", type=float, default=0.0)
    evaluate.add_argument("--report-input-hashes", action="store_true",
                          help="include SHA-256 of the exact checkpoint and evaluation input bytes")
    predict = commands.add_parser("predict", help="classify a batch and write cases for human review")
    predict.add_argument("data", type=Path)
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--output", type=Path)
    predict.add_argument("--review", type=Path, help="JSONL review queue containing source text")
    predict.add_argument("--threshold", type=float)
    predict.add_argument("--min-token-coverage", type=float, default=0.0,
                         help="review if the fraction of known tokens is below this minimum (0 to disable)")
    args = parser.parse_args(argv)

    try:
        if args.command == "train":
            minimum_coverage = (None if args.min_label_coverage is None
                                else ratio(args.min_label_coverage))
            fraction = .25 if args.validation_fraction is None else ratio(args.validation_fraction)
            if args.evaluation_data and args.validation_fraction is not None:
                raise ValueError("use --validation-fraction or --evaluation-data, not both")
            if not 0 < fraction < 1:
                raise ValueError("validation fraction must be strictly between zero and one")
            if not 1 <= args.hidden <= MAX_HIDDEN or not 1 <= args.epochs <= 2000 or args.seed < 0:
                raise ValueError("hidden must be 1–128, epochs 1–2000, and seed nonnegative")
            if args.calibration_data and not args.evaluation_data:
                raise ValueError("--calibration-data requires --evaluation-data")
            datasets = {"training": args.data}
            if args.calibration_data:
                datasets["calibration"] = args.calibration_data
            if args.evaluation_data:
                datasets["evaluation"] = args.evaluation_data
            snapshots = {name: read_rows_snapshot(path, labeled=True) for name, path in datasets.items()}
            model, result = fit(snapshots["training"][0], seed=args.seed,
                                fraction=fraction, epochs=args.epochs,
                                hidden=args.hidden, threshold=ratio(args.threshold),
                                min_token_coverage=ratio(args.min_token_coverage),
                                normalize_unicode=args.normalize_unicode,
                                calibration=snapshots.get("calibration", (None,))[0],
                                evaluation=snapshots.get("evaluation", (None,))[0])
            if args.report_input_hashes:
                result["input_sha256"] = {name: digest for name, (_, digest) in snapshots.items()}
            if minimum_coverage is not None:
                measured = result["calibrated"] if args.calibration_data else result
                by_label = {label: row["routing_coverage"] for label, row in measured["by_label"].items()}
                missed = [label for label, coverage in by_label.items()
                          if coverage is None or coverage < minimum_coverage]
                result["label_coverage_gate"] = {
                    "minimum": minimum_coverage, "by_label": by_label, "unmet_labels": missed,
                    "passed": not missed, "score_mode": "calibrated" if args.calibration_data else "raw",
                }
                if missed:
                    print(json.dumps(result, sort_keys=True))
                    return 1
            checkpoint = json.dumps(model, allow_nan=False, sort_keys=True) + "\n"
            if len(checkpoint.encode("utf-8")) > 32 * 1024 * 1024:
                raise ValueError("checkpoint exceeds 32 MiB; reduce hidden width")
            write_text(args.model, checkpoint)
            print(json.dumps(result, sort_keys=True))
        elif args.command == "inspect":
            labels, vocab, weights, threshold, calibration, normalize = load_model(
                args.model, with_calibration=True, with_tokenization=True)
            metadata = {
                "checkpoint_version": 3 if normalize else 2 if calibration is not None else 1,
                "labels": len(labels), "vocabulary_size": len(vocab),
                "hidden_units": int(weights[0].shape[1]), "threshold": threshold,
                "calibration": calibration["method"] if calibration is not None else None,
                "tokenization": "nfkc" if normalize else "legacy",
            }
            print(json.dumps(metadata, sort_keys=True))
        elif args.command == "evaluate":
            labels, vocab, weights, default, state, normalize, checkpoint_hash = load_model(
                args.model, with_calibration=True, with_tokenization=True, with_hash=True)
            rows, data_hash = read_rows_snapshot(args.data, labeled=True)
            known_labels = set(labels)
            if any(row["label"] not in known_labels for row in rows):
                raise ValueError("evaluation labels must occur in the checkpoint")
            x, coverage = vectorize(rows, vocab, normalize_unicode=normalize)
            probs = probability(x, weights)
            threshold = default if args.threshold is None else ratio(args.threshold)
            token_minimum = ratio(args.min_token_coverage)
            routed = decisions(rows, coverage, probs, labels, threshold,
                               min_token_coverage=token_minimum, calibration=state)
            scored = coverage > 0
            scores = probs[scored].max(axis=1)
            if state is not None:
                scores = [calibrated(score, state) for score in scores]
            choices = np.asarray(labels)[probs.argmax(axis=1)]
            correct = (choices == [row["label"] for row in rows])[scored]
            report = {**metrics(rows, probs, routed, labels), "threshold": threshold,
                      "min_token_coverage": token_minimum, "ece": expected_calibration_error(scores, correct),
                      "ece_eligible_rows": int(scored.sum()), "confidence": "calibrated" if state else "raw"}
            if args.report_input_hashes:
                report["input_sha256"] = {"checkpoint": checkpoint_hash, "evaluation": data_hash}
            print(json.dumps(report, sort_keys=True))
        else:
            if args.output and args.review and args.output.resolve() == args.review.resolve():
                raise ValueError("output and review paths must differ")
            for destination in (args.output, args.review):
                if destination and destination.exists():
                    raise FileExistsError(f"refusing to overwrite {destination}")
            rows = read_rows(args.data)
            labels, vocab, weights, default, state, normalize_unicode = load_model(
                args.model, with_calibration=True, with_tokenization=True)
            x, coverage = vectorize(rows, vocab, normalize_unicode=normalize_unicode)
            result = decisions(rows, coverage, probability(x, weights), labels,
                               default if args.threshold is None else ratio(args.threshold),
                               min_token_coverage=ratio(args.min_token_coverage), calibration=state)
            routing = stream_json(result)
            outputs = []
            if args.output:
                outputs.append((args.output, routing))
            if args.review:
                pending = stream_json({**decision, "text": row["text"]}
                                      for row, decision in zip(rows, result)
                                      if decision["status"] == "review")
                outputs.append((args.review, pending))
            write_prediction_files(outputs)
            if not args.output:
                sys.stdout.write(routing)
            print(json.dumps(routing_summary(result), sort_keys=True), file=sys.stderr)
    except (OSError, ValueError, TypeError, KeyError, OverflowError, csv.Error) as error:
        parser.exit(2, f"triage: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
