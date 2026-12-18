# Local Text Triage

Route short issue and support-ticket messages to labels with a small, offline NumPy classifier. Cases the model cannot confidently route go to a review queue instead of being silently assigned.

## Run the sample

From the repository root, in a Python environment with NumPy:

~~~sh
python -m pip install -r requirements.txt
run_dir="$(mktemp -d)"
python triage.py train examples/labeled.jsonl --model "$run_dir/model.json"
python triage.py predict examples/inbox.jsonl --model "$run_dir/model.json" \
  --threshold .80 --output "$run_dir/routing.jsonl" --review "$run_dir/review.jsonl"
printf 'Sample files: %s\n' "$run_dir"
python -m unittest discover -s tests
~~~

Use a new output directory for each run. The CLI refuses to overwrite existing
checkpoints and reports; the shell example uses a fresh temporary directory so
it is safe to repeat. Remove that directory when you no longer need its files.

For reproducibility, `train --report-input-hashes` reports SHA-256 digests of
the exact input bytes that were parsed, including any BOM or original line
endings. The report does not include file names or ticket text. Keep its hashes
private if you need to hide whether a particular dataset was used.

Training takes newline-delimited JSON records with `text` and `label`; prediction takes nonempty `text` and an optional unique string `id` (omitted JSONL IDs or blank CSV ID cells default to the source line number; explicit JSONL IDs must be nonempty strings). Both commands also accept UTF-8 CSV with matching column names, including spreadsheet exports with a UTF-8 byte-order mark. Duplicate JSON object keys and duplicate CSV headers are rejected rather than silently replacing earlier fields. Training writes a JSON checkpoint and prints held-out metrics. Prediction rejects duplicate checkpoint keys rather than silently using the last value. The examples are synthetic, so use your own representative labeled set before choosing a threshold.

For text that arrives in different Unicode forms, train with
`--normalize-unicode`. For example, composed and decomposed accented letters
and full-width characters then share a vocabulary. This is normalization, not
transliteration. New version-3 checkpoints carry the setting into prediction;
existing versions 1 and 2 keep their original tokenization.

Use `python triage.py inspect --model model.json` as an offline checkpoint
preflight. It validates the file and prints version, model sizes, threshold,
tokenization, and calibration without exposing vocabulary, labels, or weights.

## Review before acting

- `routed` records include the suggested label and confidence. Inspect routing coverage alongside macro-F1: a higher threshold can route fewer tickets, even when the automatic predictions look better.
- `no_known_tokens` means the vocabulary had no matching tokens for the text. `below_confidence_threshold` means the model scored it but did not meet the threshold. Both appear in the review queue.
- To catch messages where just a few words match the training vocabulary, add `--min-token-coverage .50` to `predict`. Rows with some known tokens but less than 50% coverage are sent to review as `below_token_coverage_threshold`, even if confidence is high. Reviewers still see the suggestion. A row exactly at 50% meets this gate and still has to meet the confidence threshold. The option defaults to `0` (off). Pass the same flag to `train` to measure held-out routing coverage under that policy before deploying it. The option does not change model fitting or persist in the checkpoint; pass it again to `predict`.
- The review file includes the original message text. Keep it local or in approved storage, especially if you're routing real support tickets.

While routing, the CLI prints one aggregate JSON record to standard error with
routing coverage, mean token coverage, review reasons, and routed counts per
label. It does not include ticket IDs or text, so it can help you spot sudden
changes in known words or routing volume without retaining the tickets.

The CLI routes local files only. It does not connect to a ticketing system, write back to a repository, or guarantee calibrated probabilities.

## Evaluate on a separate holdout

If you already have a labeled holdout (for example, next month's tickets), pass
`--evaluation-data` without calibration. All rows in the training file fit the
classifier. Holdout rows are only scored; they do not alter the vocabulary or
weights. The CLI rejects normalized overlap, unknown holdout labels, and using
`--validation-fraction` at the same time.

~~~sh
python triage.py train training.csv --evaluation-data later-tickets.csv --model model.json
~~~

To check an existing checkpoint against fresh labeled tickets without
retraining, run `python triage.py evaluate later-tickets.csv --model model.json`.
The report reflects the checkpoint's calibration and tokenization, and shows
coverage, per-label accuracy, and calibration error on known-token rows. Pass
`--report-input-hashes` to identify the exact checkpoint and evaluation file
without including paths or ticket text. This
command cannot establish whether your evaluation file overlaps earlier training
data. Use a genuinely independent set and pass any production threshold or
minimum token coverage you want to test. For example, to record evidence
under a more conservative routing policy:

~~~sh
python triage.py evaluate later-tickets.csv --model model.json \
  --threshold 0.85 --min-token-coverage 0.5 --report-input-hashes > eval.json
~~~

Compare routing coverage alongside routed accuracy. An apparently better
accuracy can simply mean that more tickets were deferred to human review.
The thresholds above are examples, not recommendations for production.

## Optional confidence calibration

Provide three **separate labeled** JSONL or CSV files. In this mode, every row in
`training.jsonl` fits the classifier, `calibration.jsonl` fits an isotonic mapping,
and `evaluation.jsonl` is used only to report final metrics. With neither flag,
the normal stratified validation split and raw prediction behavior are unchanged.

~~~sh
python triage.py train training.jsonl --calibration-data calibration.jsonl \
  --evaluation-data evaluation.jsonl --threshold .80 --model calibrated.json
python triage.py predict examples/inbox.jsonl --model calibrated.json \
  --min-token-coverage .50 --output routed.jsonl --review review.jsonl
~~~

On POSIX systems the routing and review files are created with owner-only
permissions. The review file includes original ticket text; keep it private.

Keep tickets from the same incident, template, or source group together and use
representative later tickets for final evaluation. Case, compatibility Unicode,
whitespace and punctuation variants that tokenize identically are rejected across
splits and within each split; this does not detect semantic near-duplicates.
Calibration needs 20–10,000 rows with known tokens, varying scores, and both
correct and incorrect predictions. Twenty is a software minimum, not a sample-size
recommendation.

Isotonic regression estimates **whether the model's top suggestion is correct**;
it does not change which class wins or calibrate the whole class distribution.
A calibrated checkpoint applies the mapping automatically during prediction.
No-known-token inputs still go to review with no confidence. Existing checkpoints
continue to use raw scores. Calibrated checkpoints use format version 2 by default,
or version 3 with Unicode normalization. Older clients reject unsupported
formats rather than silently ignoring them.

The training command prints raw and calibrated reports on the same untouched
evaluation rows at the same threshold. ECE uses 10 equal-width bins in `[0, 1]`
and weights each bin's absolute confidence–accuracy gap by its eligible row count.
Both ECEs use exactly the same known-token rows (`ece_eligible_rows`; ECE is
`null` if none). Routing coverage is routed rows / all evaluation rows; routed
accuracy is measured only on routed rows. The separate `accuracy` field measures
top-label accuracy before review and therefore does not change with calibration.
Each report also includes `by_label`, grouped by the **true** ticket label:
held-out support, routed and review counts, routing coverage, and routed accuracy.
Coverage is `null` for labels absent from evaluation; routed accuracy is `null`
when no tickets of that label were routed. This makes it easier to spot a
small class that is rarely routed even when overall coverage looks healthy.
For CI, pass `--min-label-coverage .50` to require at least half the held-out
tickets for every true label to be routed. Without calibration it uses raw
confidence; with it the gate uses calibrated confidence. A failed gate (including
a missing label in the held-out data) prints its report, exits 1, and leaves the
new checkpoint unwritten. This checks coverage, not whether a routed label is
correct; review routed accuracy alongside it.
Use a separate tuning set if you select thresholds after seeing a report, and
check coverage and routed accuracy again on fresh tickets. Calibration can
overfit small samples or degrade as the ticket mix changes.

## Optional deep-learning walkthrough

Run `python demo.py --delay 0` to see scalar gradients, XOR training, causal attention, and character sampling on tiny examples. This is separate from the ticket router. The [learning guide](docs/learning.md) covers the math and maps examples to their source files.

MIT licensed.
