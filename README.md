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

Training takes newline-delimited JSON records with `text` and `label`; prediction takes nonempty `text` and an optional unique string `id` (omitted JSONL IDs or blank CSV ID cells default to the source line number; explicit JSONL IDs must be nonempty strings). Both commands also accept UTF-8 CSV with matching column names, including spreadsheet exports with a UTF-8 byte-order mark. Duplicate JSON object keys and duplicate CSV headers are rejected rather than silently replacing earlier fields. Training writes a JSON checkpoint and prints held-out metrics. Prediction rejects duplicate checkpoint keys rather than silently using the last value. The examples are synthetic, so use your own representative labeled set before choosing a threshold.

## Review before acting

- `routed` records include the suggested label and confidence. Inspect routing coverage alongside macro-F1: a higher threshold can route fewer tickets, even when the automatic predictions look better.
- `no_known_tokens` means the vocabulary had no matching tokens for the text. `below_confidence_threshold` means the model scored it but did not meet the threshold. Both appear in the review queue.
- To catch messages where just a few words match the training vocabulary, add `--min-token-coverage .50` to `predict`. Rows with some known tokens but less than 50% coverage are sent to review as `below_token_coverage_threshold`, even if confidence is high. Reviewers still see the suggestion. A row exactly at 50% meets this gate and still has to meet the confidence threshold. The option defaults to `0` (off); it does not change training or the checkpoint format.
- The review file includes the original message text. Keep it local or in approved storage, especially if you're routing real support tickets.

The CLI routes local files only. It does not connect to a ticketing system, write back to a repository, or guarantee calibrated probabilities.

## Optional deep-learning walkthrough

Run `python demo.py --delay 0` to see scalar gradients, XOR training, causal attention, and character sampling on tiny examples. This is separate from the ticket router. The [learning guide](docs/learning.md) covers the math and maps examples to their source files.

MIT licensed.
