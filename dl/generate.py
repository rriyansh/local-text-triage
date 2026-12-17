"""A smoothed bigram baseline, deliberately separate from the attention demo."""
import math

import numpy as np

from .tokenizer import CharTokenizer


class CharPredictor:
    def fit(self, text, *, smoothing=0.25):
        if not isinstance(text, str) or len(text) < 2:
            raise ValueError("provide at least two training characters")
        if not math.isfinite(smoothing) or smoothing <= 0:
            raise ValueError("smoothing must be positive and finite")
        self.tokenizer = CharTokenizer().train(text)
        ids = np.array(self.tokenizer.encode(text)) - 1
        width = self.tokenizer.vocab_size - 1
        counts = np.full((width, width), smoothing)
        np.add.at(counts, (ids[:-1], ids[1:]), 1.0)
        self._logits = np.log(counts)
        return self

    def stream(self, prompt, *, steps=40, temperature=0.8, seed=0):
        """Generate one character at a time, excluding the supplied prompt."""
        if not hasattr(self, "_logits"):
            raise RuntimeError("fit the predictor first")
        if not isinstance(prompt, str) or not prompt or type(steps) is not int or steps < 0:
            raise ValueError("provide a nonempty prompt and nonnegative integer steps")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be positive and finite")
        token = self.tokenizer.encode(prompt)[-1] - 1
        rng = np.random.default_rng(seed)
        for _ in range(steps):
            logits = self._logits[token]
            with np.errstate(over="ignore"):
                probabilities = np.exp((logits - logits.max()) / temperature)
            probabilities /= probabilities.sum()
            token = int(rng.choice(probabilities.size, p=probabilities))
            yield self.tokenizer.decode([token + 1])

    def generate(self, prompt, **options):
        return prompt + "".join(self.stream(prompt, **options))
