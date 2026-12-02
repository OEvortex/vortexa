"""Delta-persistence tests: incremental saves must match a full rebuild."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from vortexa.core.indexer import CodebaseIndexer
from vortexa.storage.chunk_log import ChunkLog


class FakeEmbedder:
    """Small deterministic embedder so tests never download a model."""

    dim = 32

    @property
    def memo_key(self) -> tuple:
        return ("FakeEmbedder",)

    def embed(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", text.lower()):
                vectors[row, hash(token) % self.dim] += 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-12)


def _write_repo(root: Path) -> None:
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "auth.py").write_text(
        "def validate_jwt(token):\n"
        '    """Validate a JWT token."""\n'
        '    return token.startswith("eyJ")\n'
    )
    (root / "pkg" / "parser.py").write_text(
        "def parse_csv(path):\n"
        "    with open(path) as handle:\n"
        "        return [line.split(',') for line in handle]\n"
    )
    (root / "pkg" / "cache.py").write_text(
        "def cache_lookup(key):\n"
        "    return _STORE.get(key)\n"
    )


def _indexer(root: Path, index_dir: Path) -> CodebaseIndexer:
    return CodebaseIndexer(
        root=root, model=FakeEmbedder(), index_dir=index_dir, embed_batch_size=2
    )


def _persisted_rows(index_dir: Path) -> dict[str, list]:
    """Read every chunk row straight out of the append-only chunk log."""
    from vortexa.storage.chunk_log import ChunkLog

    rows = ChunkLog(index_dir).read(index_dir) or []
    return {row[0]: list(row[1:]) for row in rows}


def _snapshot(indexer: CodebaseIndexer, index_dir: Path) -> dict[str, tuple]:
    """Content plus persisted vector for every chunk id."""
    store = indexer.vector_store
    rows = _persisted_rows(index_dir)
    snapshot = {}
    for cid in indexer.chunk_ids:
        vector = store.get_vector(cid)
        assert vector is not None, f"missing vector for {cid}"
        snapshot[cid] = (rows[cid][0], rows[cid][1], tuple(np.round(vector, 6)))
    return snapshot


def _mutate_repo(root: Path) -> None:
    # changed content (different chunk count), one new file, one deletion
    (root / "pkg" / "auth.py").write_text(
        "def validate_jwt(token):\n"
        '    """Validate a JWT token."""\n'
        '    return token.startswith("eyJ")\n'
        "\n"
        "def refresh_jwt(token):\n"
        "    return validate_jwt(token)\n"
    )
    (root / "pkg" / "cache.py").unlink()
    (root / "pkg" / "queue.py").write_text(
        "def enqueue(job):\n"
        "    return _QUEUE.append(job)\n"
    )


def test_incremental_save_matches_a_full_rebuild(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _write_repo(root)
    incremental_dir = tmp_path / "incremental"

    indexer = _indexer(root, incremental_dir)
    indexer.index()
    _mutate_repo(root)
    stats = indexer.index()
    assert stats.changed_files == 2  # auth.py changed, queue.py added
    assert stats.removed_files == 1  # cache.py deleted

    # Same repository, fresh index built from scratch.
    rebuild_dir = tmp_path / "rebuild"
    rebuilt_indexer = _indexer(root, rebuild_dir)
    rebuilt_indexer.index(force=True)

    assert indexer.load() is True
    incremental = _snapshot(indexer, incremental_dir)
    assert rebuilt_indexer.load() is True
    rebuilt = _snapshot(rebuilt_indexer, rebuild_dir)

    assert set(incremental) == set(rebuilt)
    assert incremental == rebuilt

    # Deleted content is gone from the persisted rows, not just from memory.
    assert not any(row[0] == "pkg/cache.py" for row in incremental.values())
    assert any(row[0] == "pkg/queue.py" for row in incremental.values())


def test_incremental_save_survives_reload_and_search(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _write_repo(root)
    index_dir = tmp_path / "index"

    indexer = _indexer(root, index_dir)
    indexer.index()
    _mutate_repo(root)
    indexer.index()

    reloaded = _indexer(root, index_dir)
    assert reloaded.load() is True
    assert reloaded.vector_store.size == len(reloaded.chunks)
    assert all(row[0] != "pkg/cache.py" for row in _persisted_rows(index_dir).values())

    results = reloaded.search("enqueue job queue", top_k=5)
    assert results
    assert any(result.chunk.file_path == "pkg/queue.py" for result in results)
    assert all(result.chunk.file_path != "pkg/cache.py" for result in results)


def test_second_run_writes_no_chunk_rows(tmp_path: Path, monkeypatch) -> None:
    """A run that changes one file must not rewrite untouched chunk rows."""
    from vortexa.storage.vector_store import VectorStore

    root = tmp_path / "repo"
    _write_repo(root)
    index_dir = tmp_path / "index"
    indexer = _indexer(root, index_dir)
    indexer.index()

    from vortexa.storage.chunk_log import ChunkLog

    appended: dict[str, list] = {}
    real_append = ChunkLog.append

    def append_spy(self, dirty_ids, removed_ids, chunk_ids, chunks):
        appended["dirty"] = list(dirty_ids)
        appended["removed"] = list(removed_ids)
        return real_append(self, dirty_ids, removed_ids, chunk_ids, chunks)

    saved: dict[str, set | None] = {}
    real_save = VectorStore.save

    def spy_save(self, directory, env=None, dirty_ids=None, removed_ids=None):
        saved["dirty"] = None if dirty_ids is None else set(dirty_ids)
        saved["removed"] = set(removed_ids or ())
        return real_save(self, directory, env, dirty_ids, removed_ids)

    monkeypatch.setattr(ChunkLog, "append", append_spy)
    monkeypatch.setattr(VectorStore, "save", spy_save)

    (root / "pkg" / "queue.py").write_text("def enqueue(job):\n    return job\n")
    indexer.index()
    monkeypatch.undo()

    new_ids = {
        cid for cid, chunk in zip(indexer.chunk_ids, indexer.chunks, strict=False)
        if chunk.file_path == "pkg/queue.py"
    }
    assert new_ids
    # Only the new file's rows are appended and mapped.
    assert set(appended["dirty"]) == new_ids
    assert appended["removed"] == []
    assert saved["dirty"] == new_ids
    assert saved["removed"] == set()


def test_randomized_mutations_match_a_full_rebuild(tmp_path: Path) -> None:
    """Repeated adds, edits and deletions must equal a from-scratch index."""
    import random

    random.seed(1234)
    root = tmp_path / "repo"
    root.mkdir()
    for i in range(6):
        (root / f"mod_{i}.py").write_text(f"def handler_{i}(value):\n    return value\n")

    index_dir = tmp_path / "index"
    indexer = _indexer(root, index_dir)
    indexer.index()

    for round_no in range(6):
        # add a file
        (root / f"new_{round_no}.py").write_text(
            f"def added_{round_no}(item):\n    return item + {round_no}\n"
        )
        # edit a file
        target = root / f"mod_{random.randrange(6)}.py"
        target.write_text(
            f"def handler_{round_no}(value):\n    return value * {round_no}\n"
        )
        # sometimes delete a file
        candidates = sorted(root.glob("*.py"))
        if len(candidates) > 4:
            random.choice(candidates[:2]).unlink()

        indexer.index()

    rebuild_dir = tmp_path / "rebuild"
    rebuilt = _indexer(root, rebuild_dir)
    rebuilt.index(force=True)
    assert indexer.load() is True and rebuilt.load() is True

    incremental = _snapshot(indexer, index_dir)
    expected = _snapshot(rebuilt, rebuild_dir)
    assert set(incremental) == set(expected)
    assert incremental == expected
    assert indexer.vector_store.size == len(indexer.chunks)


def test_legacy_formats_are_upgraded_in_one_run(tmp_path: Path, monkeypatch) -> None:
    """A float32 / uncompressed index compacts itself on the next run."""
    import msgpack
    import numpy as np

    from vortexa.storage.vector_store import VectorStore

    monkeypatch.delenv("VORTEXA_COMPRESS_CHUNKS", raising=False)
    root = tmp_path / "repo"
    root.mkdir()
    for i in range(4):
        (root / f"m{i}.py").write_text("\n".join(f"def f{i}_{j}(): pass" for j in range(30)))

    index_dir = tmp_path / "idx"
    indexer = CodebaseIndexer(root=root, index_dir=index_dir)
    indexer.index()

    # Rewrite storage as an older index: float32 vectors, headerless log.
    bin_path = index_dir / "vectors.bin"
    vectors = VectorStore.load(index_dir)._vectors  # noqa: SLF001 - test fixture
    import struct

    with open(bin_path, "wb") as handle:
        handle.write(struct.pack("<4sIQ", b"VTXV", vectors.shape[1], len(vectors)))
        handle.write(np.ascontiguousarray(vectors, dtype=np.float32).tobytes())
    log_path = index_dir / "chunks.log"
    rows = ChunkLog(index_dir).read()
    assert rows is not None
    with open(log_path, "wb") as handle:
        for row in rows:
            handle.write(msgpack.packb(row, use_bin_type=True))

    legacy_log = log_path.stat().st_size
    legacy_vectors = bin_path.stat().st_size

    CodebaseIndexer(root=root, index_dir=index_dir).index()
    assert bin_path.read_bytes()[:4] == b"VTV8"
    assert log_path.read_bytes()[:4] == b"VTCL"
    assert log_path.stat().st_size < legacy_log
    assert bin_path.stat().st_size < legacy_vectors

    # The upgrade must not repeat on every run.
    before = log_path.read_bytes()
    stamp = log_path.stat().st_mtime_ns
    CodebaseIndexer(root=root, index_dir=index_dir).index()
    assert log_path.read_bytes() == before and log_path.stat().st_mtime_ns == stamp
