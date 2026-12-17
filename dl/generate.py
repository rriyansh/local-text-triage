"""A smoothed bigram baseline, deliberately separate from the attention demo."""
from collections import Counter
from itertools import pairwise
import math

import numpy as np

from .tokenizer import CharTokenizer


class CharPredictor:
    def fit(self, text, *, smoothing=0.25):
        if not isinstance(text, str) or len(text) < 2:
            raise ValueError("provide at least two training characters")
        if not math.isfinite(smoothing) or smoothing <= 0:
            raise ValueError("smoothing must be positive and finite")
        tokenizer = CharTokenizer().train(text)
        transitions = {}
        for first, second in pairwise(tokenizer.encode(text)):
            if first not in transitions:
                transitions[first] = Counter()
            transitions[first][second - 1] += 1
        self.tokenizer = tokenizer
        self._transitions = transitions
        self._smoothing = smoothing
        return self

    def stream(self, prompt, *, steps=40, temperature=0.8, seed=0):
        """Generate one character at a time, excluding the supplied prompt."""
        if not hasattr(self, "_transitions"):
            raise RuntimeError("fit the predictor first")
        if not isinstance(prompt, str) or not prompt or type(steps) is not int or steps < 0:
            raise ValueError("provide a nonempty prompt and nonnegative integer steps")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be positive and finite")
        token = self.tokenizer.encode(prompt)[-1]
        rng = np.random.default_rng(seed)
        counts = np.empty(self.tokenizer.vocab_size - 1, dtype=float)
        for _ in range(steps):
            # Materialize only the current row, including unseen destinations.
            counts.fill(self._smoothing)
            for destination, count in self._transitions.get(token, {}).items():
                counts[destination] += count
            logits = np.log(counts)
            with np.errstate(over="ignore", under="ignore"):
                probabilities = np.exp((logits - logits.max()) / temperature)
            probabilities /= probabilities.sum()
            token = int(rng.choice(probabilities.size, p=probabilities)) + 1
            yield self.tokenizer.decode([token])

    def generate(self, prompt, **options):
        return prompt + "".join(self.stream(prompt, **options))
