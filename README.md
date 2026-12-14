# Local Text Triage

Batch-route short support tickets and issue reports without sending them to a hosted API. Train on your own labels, classify a new batch, and send uncertain cases to a separate JSONL review queue. Python 3.10+ and NumPy are the only requirements.

## Try it

```sh
python -m pip install -r requirements.txt
python triage.py train examples/labeled.jsonl --model triage-model.json
python triage.py predict examples/inbox.jsonl --model triage-model.json --output routed.jsonl --review needs-review.jsonl
python -m unittest discover
```

The examples use synthetic bug, billing, and access tickets. The CLI refuses to overwrite an existing model or output file. Use new filenames or remove outputs after reviewing them.

## Bring your own queue

Use UTF-8 CSV with a header or JSONL with one object per line. Training needs `text` and `label`; prediction needs only `text`. Supply a unique string `id` per row to join decisions back to your tracker. If omitted, the ID is the input line number. Here is one labeled JSONL row:

```json
{"id":"ISSUE-42","text":"Invoice card payment duplicated","label":"billing"}
```

1. Train with at least two examples per label so the stratified split can put each class in both sets. More real, diverse examples are needed for a useful router. The fixed seed and stable input ordering make reruns reproducible on the same environment.
2. Inspect held-out accuracy and macro F1 across all predictions, then compare `routing_coverage` (fraction auto-routed) and `routed_accuracy` (accuracy among routed rows; null when none are routed). Keep a separate test set if you tune against validation results.
3. Run `predict` on the new batch. Every row gets a status and a reason when held for review. A prediction below the confidence threshold retains its best suggestion, but its assigned label is null. An input with no known tokens gets neither a suggestion nor confidence.
4. Open the review JSONL, assign a label yourself, and convert reviewed examples to new training rows. The CLI neither changes your issue tracker nor retrains automatically.

The default threshold is 0.70, stored in the checkpoint and overridable at prediction time. Changing it adjusts the fraction of rows routed automatically, not the quality of the model. `token_coverage` is the fraction of input tokens seen in the training vocabulary. Review JSONL includes the original text, while route decisions omit it. Store both the review file and the checkpoint securely: the checkpoint includes vocabulary extracted from your data.

## What runs locally

The classifier uses normalized token counts, a tanh hidden layer, and softmax trained with full-batch Adam updates. The vocabulary is fitted on the training rows only. Exact normalized duplicates are rejected before splitting. Checkpoints contain JSON arrays rather than serialized Python objects; the CLI validates dimensions and finite weights when loading.

[fastText's supervised tutorial](https://fasttext.cc/docs/en/supervised-tutorial.html) already demonstrates offline training, held-out evaluation, and probability thresholds. [spaCy's TextCategorizer](https://spacy.io/api/textcategorizer) already returns category scores and supports exclusive or multi-label classification. This project's focus is the small-team handoff: batch predictions plus a review file with original text, explicit abstention reasons, and metrics that show how much work was actually auto-routed. It is not a new classification algorithm.

## Limits

Scores are uncalibrated, not guarantees. Bag-of-token features do not understand word order, negation, or meaning. Inputs containing some familiar words can still be misrouted. The bundled fixtures verify mechanics, not real-world performance. The dense NumPy implementation is intended for small inputs, not production-scale queues.

## Previous name and learning modules

The repo was formerly `dl-llm-from-scratch-live`. If your local Git remote still uses that name, update it with:

```sh
git remote set-url origin https://github.com/rriyansh/local-text-triage.git
```

The original scalar autograd, attention, and character sampling demo remains available with `python demo.py`. See [the learning guide](docs/learning.md) for its math and exercise map.

License: MIT.
