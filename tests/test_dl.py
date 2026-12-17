"""Numerical and behavior checks for the independent learning modules."""
import math
import unittest

import numpy as np

from dl import CharPredictor, CharTokenizer, MLP, Value, self_attention


class AutogradTests(unittest.TestCase):
    def test_central_difference_for_supported_operations(self):
        def objective(x):
            return (x * x + x ** 3).exp().log() + x.tanh() + (x - 0.5).relu()

        for center in (0.25, 1.1):
            with self.subTest(x=center):
                x = Value(center)
                result = objective(x)
                result.backward()
                step = 1e-6
                estimate = (objective(Value(center + step)).data -
                            objective(Value(center - step)).data) / (2 * step)
                self.assertAlmostEqual(x.grad, estimate, places=6)

    def test_shared_node_and_gradient_reset(self):
        x = Value(3)
        shared = x * x
        result = shared * shared + shared
        for _ in range(2):
            result.backward()
            self.assertEqual(x.grad, 114)

    def test_log_rejects_nonpositive_input(self):
        with self.assertRaises(ValueError):
            Value(0).log()

    def test_long_chain(self):
        x = value = Value(1)
        for _ in range(1800):
            value = value + 1
        value.backward()
        self.assertEqual(x.grad, 1)


class NetworkTests(unittest.TestCase):
    def test_mlp_forward_width_and_parameters(self):
        model = MLP(2, (4, 3), seed=3)
        predictions = model([1, 0])
        self.assertEqual(len(predictions), 3)
        self.assertEqual(len(model.parameters()), 27)
        self.assertTrue(all(math.isfinite(v.data) for v in predictions))

    def test_mlp_gradient_step_reduces_loss(self):
        model = MLP(2, (3, 1))
        loss = (model([1, -1])[0] - 2) ** 2
        loss.backward()
        for v in model.parameters():
            v.data -= 0.01 * v.grad
        self.assertLess((model([1, -1])[0] - 2).data ** 2, loss.data)


class AttentionTests(unittest.TestCase):
    def test_causal_attention_and_projection_shapes(self):
        x = np.array([[1, 0], [0, 1], [1, 1]])
        out, weights = self_attention(x, w_value=[[2], [3]], causal=True)
        self.assertEqual(out.shape, (3, 1))
        self.assertEqual(weights.shape, (3, 3))
        np.testing.assert_allclose(weights.sum(axis=1), np.ones(3))
        np.testing.assert_array_equal(np.triu(weights, 1), np.zeros((3, 3)))
        self.assertEqual(out[0, 0], 2)

    def test_equal_tokens_have_uniform_attention(self):
        out, weights = self_attention([[2, 4], [2, 4]])
        np.testing.assert_allclose(weights, [[0.5, 0.5], [0.5, 0.5]])
        np.testing.assert_allclose(out, [[2, 4], [2, 4]])

    def test_large_scaled_scores_keep_normalized_weights(self):
        with np.errstate(all="raise"):
            values, weights = self_attention([[9e153, 9e153, 9e153, 9e153],
                                              [-9e153, -9e153, -9e153, -9e153]])
        np.testing.assert_array_equal(weights, np.eye(2))
        self.assertTrue(np.isfinite(values).all())

    def test_rejects_unrepresentable_scores_under_strict_numpy_settings(self):
        with np.errstate(all="raise"), self.assertRaisesRegex(ValueError, "overflowed"):
            self_attention([[1e200]])

    def test_rejects_incompatible_projection(self):
        with self.assertRaises(ValueError):
            self_attention([[2, 4]], w_key=[[1], [1]])


class TextTests(unittest.TestCase):
    def test_tokenizer_encode_refuses_non_string_iterables(self):
        tokenizer = CharTokenizer().train("ab")
        for value in (["a", "b"], b"ab", 1):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "expects a string"):
                tokenizer.encode(value)
        self.assertEqual(tokenizer.encode(""), [])

    def test_character_predictor_requires_a_string_prompt(self):
        model = CharPredictor().fit("banana")
        for prompt in (["b"], 1, b"b"):
            with self.subTest(prompt=prompt), self.assertRaisesRegex(ValueError, "prompt"):
                model.generate(prompt)

    def test_tokenizer_rejects_booleans_as_ids_or_lengths(self):
        tokenizer = CharTokenizer().train("ab")
        with self.assertRaisesRegex(ValueError, "invalid token ID"):
            tokenizer.decode([True])
        with self.assertRaises(ValueError):
            tokenizer.pad([], True)
        self.assertEqual(tokenizer.decode([np.int64(1)]), "a")

    def test_tokenizer_roundtrip_and_pad(self):
        tokenizer = CharTokenizer().train("éba")
        ids = tokenizer.encode("béa")
        self.assertEqual(tokenizer.pad(ids, 5)[-2:], [0, 0])
        self.assertEqual(tokenizer.decode(tokenizer.pad(ids, 5)), "béa")
        with self.assertRaises(ValueError):
            tokenizer.encode("x")

    def test_bigram_generation_is_reproducible_and_respects_temperature(self):
        model = CharPredictor().fit("abababab")
        self.assertEqual(model.generate("a", steps=5, temperature=0.001, seed=33), "ababab")
        self.assertEqual(model.generate("a", seed=9), model.generate("a", seed=9))
        with self.assertRaises(ValueError):
            list(model.stream("a", temperature=0))


    def test_bigram_keeps_wide_unicode_corpora_sparse(self):
        from unittest.mock import patch

        corpus = "".join(chr(0x3400 + i) for i in range(4096))
        with patch("dl.generate.np.full", side_effect=AssertionError("no dense matrix")):
            model = CharPredictor().fit(corpus)
        self.assertEqual(sum(len(row) for row in model._transitions.values()), len(corpus) - 1)
        with np.errstate(all="raise"):
            self.assertEqual(model.generate(corpus[0], steps=3, temperature=.001), corpus[:4])
        # The final character has no observed successors but still samples
        # from the smoothed vocabulary rather than dead-ending.
        self.assertIn(next(model.stream(corpus[-1], steps=1, seed=13)), corpus)
