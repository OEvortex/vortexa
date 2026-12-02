"""Tests for embedding quantization (8/4/2-bit) in the vector store."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vortexa.storage.vector_store import (
    VectorStore,
    _codes_to_vectors,
    _dequantize,
    _quantize,
    vector_bits,
)


def _random_matrix(rows: int = 300, dim: int = 64, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(rows, dim)).astype(np.float32)


def _write_float32(path: Path, vectors: np.ndarray) -> None:
    import struct

    with open(path, "wb") as handle:
        handle.write(struct.pack("<4sIQ", b"VTXV", vectors.shape[1], len(vectors)))
        handle.write(np.ascontiguousarray(vectors, dtype=np.float32).tobytes())


def _cosines(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    an = a / np.linalg.norm(a, axis=1, keepdims=True)
    bn = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (an * bn).sum(axis=1)


@pytest.mark.parametrize("bits,min_cos", [(8, 0.999), (4, 0.98), (2, 0.79)])
def test_quantization_roundtrip_preserves_direction(bits: int, min_cos: float) -> None:
    # Same shape as real embeddings: 256-d unit-ish vectors with small components.
    vectors = _random_matrix(rows=200, dim=256)
    packed, scale = _quantize(vectors, bits)
    restored = _codes_to_vectors(_dequantize(packed, bits, vectors.shape[1]), scale, bits, vectors.shape[1])
    assert restored.shape == vectors.shape
    assert _cosines(vectors, restored).min() >= min_cos


@pytest.mark.parametrize("bits", [8, 4, 2])
def test_stored_size_scales_with_bits(tmp_path: Path, bits: int) -> None:
    vectors = _random_matrix()
    ids = [f"id{i}" for i in range(len(vectors))]
    store = VectorStore(dim=vectors.shape[1], bits=bits)
    store.add(vectors, ids)
    (tmp_path / "f32").mkdir()
    _write_float32(tmp_path / "f32" / "vectors.bin", vectors)
    float_bytes = (tmp_path / "f32" / "vectors.bin").stat().st_size

    store.save(tmp_path / f"q{bits}", dirty_ids=None)
    quant_bytes = (tmp_path / f"q{bits}" / "vectors.bin").stat().st_size

    assert quant_bytes < float_bytes
    # 8/4/2 bits are 4x/7x/13x smaller once the per-row scale is accounted for.
    assert quant_bytes < float_bytes / (3.2 if bits == 8 else 6.0 if bits == 4 else 10.0)


@pytest.mark.parametrize("bits", [8, 4, 2])
def test_quantized_store_reloads_and_ranks_like_float32(tmp_path: Path, bits: int) -> None:
    vectors = _random_matrix(rows=400, dim=128)
    ids = [f"id{i}" for i in range(len(vectors))]
    queries = vectors[:5]

    exact = VectorStore(dim=128, bits=8)
    exact.add(vectors, ids)
    exact.save(tmp_path / "exact", dirty_ids=None)
    exact_loaded = VectorStore.load(tmp_path / "exact")
    assert exact_loaded is not None
    exact_top = [i for i, _ in exact_loaded.query(queries[0], k=5)]

    store = VectorStore(dim=128, bits=bits)
    store.add(vectors, ids)
    store.save(tmp_path / f"q{bits}", dirty_ids=None)

    loaded = VectorStore.load(tmp_path / f"q{bits}")
    assert loaded is not None
    assert loaded.size == len(vectors)
    assert loaded.get_id(0) == "id0"
    approx_top = [i for i, _ in loaded.query(queries[0], k=5)]
    # 8- and 4-bit keep the exact neighbours; 2-bit is a documented trade-off.
    expected_overlap = {8: 5, 4: 4, 2: 3}[bits]
    assert len(set(exact_top) & set(approx_top)) >= expected_overlap


def test_file_bit_width_wins_over_environment(tmp_path: Path, monkeypatch) -> None:
    vectors = _random_matrix(rows=50, dim=32)
    ids = [f"id{i}" for i in range(len(vectors))]
    store = VectorStore(dim=32, bits=2)
    store.add(vectors, ids)
    store.save(tmp_path / "idx", dirty_ids=None)

    monkeypatch.setenv("VORTEXA_VECTOR_BITS", "8")
    loaded = VectorStore.load(tmp_path / "idx")
    assert loaded is not None
    assert loaded._bits == 2
    # Appends keep the file's width instead of mixing formats.
    loaded.add(_random_matrix(rows=2, dim=32, seed=9), ["new0", "new1"])
    loaded.save(tmp_path / "idx", dirty_ids={"new0", "new1"})
    again = VectorStore.load(tmp_path / "idx")
    assert again is not None and again.size == 52


def test_float32_file_still_loads(tmp_path: Path) -> None:
    vectors = _random_matrix(rows=20, dim=16)
    ids = [f"id{i}" for i in range(len(vectors))]
    store = VectorStore(dim=16)
    store.add(vectors, ids)
    store.save(tmp_path / "idx", dirty_ids=None)

    # Rewrite as the legacy float32 layout (magic VTXV, raw float32 rows).
    import struct

    with open(tmp_path / "idx" / "vectors.bin", "wb") as handle:
        handle.write(struct.pack("<4sIQ", b"VTXV", 16, len(vectors)))
        handle.write(np.ascontiguousarray(vectors, dtype=np.float32).tobytes())

    loaded = VectorStore.load(tmp_path / "idx")
    assert loaded is not None
    assert loaded.size == len(vectors)
    result = loaded.query(vectors[0], k=1)
    assert result and result[0][0] == 0


def test_vector_bits_environment(monkeypatch) -> None:
    monkeypatch.delenv("VORTEXA_VECTOR_BITS", raising=False)
    assert vector_bits() == 8
    monkeypatch.setenv("VORTEXA_VECTOR_BITS", "4")
    assert vector_bits() == 4
    monkeypatch.setenv("VORTEXA_VECTOR_BITS", "nonsense")
    assert vector_bits() == 8
