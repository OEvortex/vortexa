"""Tests for the embedding-path helpers (bag pooling and id uniquification)."""

from __future__ import annotations

import numpy as np

from vortexa.core.model import _unique_with_inverse


def test_unique_with_inverse_matches_numpy() -> None:
    rng = np.random.default_rng(3)
    flat = rng.integers(0, 500, size=5_000, dtype=np.int64)
    expected_ids, expected_inverse = np.unique(flat, return_inverse=True)
    ids, inverse = _unique_with_inverse(flat, vocab=512)
    assert np.array_equal(ids, expected_ids)
    assert np.array_equal(inverse, expected_inverse)


def test_unique_with_inverse_falls_back_above_vocabulary() -> None:
    flat = np.array([5, 9, 900], dtype=np.int64)
    expected_ids, expected_inverse = np.unique(flat, return_inverse=True)
    ids, inverse = _unique_with_inverse(flat, vocab=100)
    assert np.array_equal(ids, expected_ids)
    assert np.array_equal(inverse, expected_inverse)


def test_unique_with_inverse_handles_empty_input() -> None:
    ids, inverse = _unique_with_inverse(np.empty(0, dtype=np.int64), vocab=16)
    assert ids.size == 0 and inverse.size == 0


def test_segment_pooling_matches_reduceat() -> None:
    from vortexa.core.model import VortexEmbedderV4

    model = VortexEmbedderV4()
    model.embed_batch(["warmup text"])
    inner = model._model

    texts = [f"def f{i}(x):\n    return x + {i}\n" * (i % 5 + 1) for i in range(24)]
    token_lists = inner._tokenize_batch(texts)
    flat = np.concatenate(token_lists)
    unique_ids, inverse = _unique_with_inverse(flat, inner.vocab_size)
    table = inner._dequantize(unique_ids)
    lengths = np.asarray([len(x) for x in token_lists], dtype=np.int64)

    sums, denominators = inner._pool_tokens(
        table, inverse, lengths, unique_ids, flat, len(texts)
    )
    starts = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    reference = np.add.reduceat(table[inverse], starts, axis=0)
    assert np.allclose(sums, reference, atol=1e-4)
    assert np.allclose(denominators, np.maximum(lengths, 1))


def test_embedding_is_stable_across_blas_thread_counts() -> None:
    """Limiting BLAS threads must not change the vectors beyond rounding."""
    from vortexa.core.indexer import _single_threaded_blas
    from vortexa.core.model import VortexEmbedderV4

    model = VortexEmbedderV4()
    texts = [f"class C{i}:\n    def m(self):\n        return {i}\n" for i in range(32)]
    wide = model.embed_batch(texts)
    with _single_threaded_blas():
        narrow = model.embed_batch(texts)
    assert np.abs(wide - narrow).max() < 1e-5
    cosine = (wide * narrow).sum(axis=1)
    assert cosine.min() > 0.9999


def test_batch_encoder_picks_the_fastest_entry_point() -> None:
    """The adapter must work with 0.2x, 1.x and a plain tokenizer object."""

    class Legacy:
        def encode_batch(self, texts):
            return ["slow"]

        def encode_batch_fast(self, texts):
            return ["fast"]

    class OnlySlow:
        def encode_batch(self, texts):
            return ["slow"]

    class Compiled:
        def encode_batch(self, texts):
            return ["v1"]

    class Modern:
        def compile(self):
            return Compiled()

        def encode_batch(self, texts):
            return ["slow"]

    from vortexa.core.model import _batch_encoder

    assert _batch_encoder(Legacy())([]) == ["fast"]
    assert _batch_encoder(Modern())([]) == ["v1"]
    assert _batch_encoder(OnlySlow())([]) == ["slow"]


def test_bag_pooling_slices_instead_of_falling_back() -> None:
    """A batch too large for one count matrix must still use the bag."""
    import numpy as np

    from vortexa.core import model as model_module
    from vortexa.core.model import VortexEmbedderV4

    model = VortexEmbedderV4()
    model.embed_batch(["warmup text"])
    inner = model._model

    texts = [f"def g{i}(y):\n    return y * {i}\n" for i in range(40)]
    token_lists = inner._tokenize_batch(texts)
    flat = np.concatenate(token_lists)
    unique_ids, inverse = model_module._unique_with_inverse(flat, inner.vocab_size)
    table = inner._dequantize(unique_ids)
    lengths = np.asarray([len(x) for x in token_lists], dtype=np.int64)

    original_limit = model_module._BAG_LIMIT
    try:
        model_module._BAG_LIMIT = 64  # force several slices
        sums, denominators = inner._pool_tokens(
            table, inverse, lengths, unique_ids, flat, len(texts)
        )
    finally:
        model_module._BAG_LIMIT = original_limit

    starts = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    reference = np.add.reduceat(table[inverse], starts, axis=0)
    assert np.allclose(sums, reference, atol=1e-4)
    assert np.allclose(denominators, np.maximum(lengths, 1))
