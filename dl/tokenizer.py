"""Character IDs with a reserved padding ID of zero."""
from numbers import Integral


class CharTokenizer:
    pad_id = 0

    def __init__(self):
        self._chars = ()
        self._ids = {}

    @property
    def vocab_size(self):
        return len(self._chars) + 1

    def train(self, text):
        if not isinstance(text, str) or not text:
            raise ValueError("provide nonempty text")
        self._chars = tuple(sorted(set(text)))
        self._ids = {char: index for index, char in enumerate(self._chars, 1)}
        return self

    def encode(self, text):
        if not self._chars:
            raise RuntimeError("train the tokenizer first")
        if not isinstance(text, str):
            raise ValueError("encode expects a string")
        try:
            return [self._ids[char] for char in text]
        except KeyError as error:
            raise ValueError(f"character is not in vocabulary: {error.args[0]!r}") from error

    def decode(self, tokens):
        chars = []
        for token in tokens:
            if isinstance(token, bool) or not isinstance(token, Integral) or not 0 <= token < self.vocab_size:
                raise ValueError(f"invalid token ID {token!r}")
            if token != self.pad_id:
                chars.append(self._chars[token - 1])
        return "".join(chars)

    def pad(self, tokens, length):
        ids = list(tokens)
        if isinstance(length, bool) or not isinstance(length, Integral) or length < len(ids):
            raise ValueError("requested length would truncate tokens")
        self.decode(ids)  # Validate input IDs without changing them.
        return ids + [self.pad_id] * (length - len(ids))
