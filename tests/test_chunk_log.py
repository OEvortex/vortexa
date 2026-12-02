"""Tests for the append-only chunk log."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from vortexa.core.indexer import CodebaseIndexer
from vortexa.core.types import Chunk, Lineage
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


def _chunk(path: str, content: str, start: int = 1, end: int = 2) -> Chunk:
    return Chunk(
        content=content,
        file_path=path,
        start_line=start,
        end_line=end,
        language="python",
        lineage=Lineage(source_path=path, start_line=start, end_line=end),
        chunk_hash=content[:8],
    )


def test_append_and_read_roundtrip(tmp_path: Path) -> None:
    log = ChunkLog(tmp_path)
    chunks = [_chunk("a.py", "alpha"), _chunk("b.py", "beta")]
    log.append(["id0", "id1"], [], ["id0", "id1"], chunks)

    rows = log.read()
    assert rows is not None
    assert [row[0] for row in rows] == ["id0", "id1"]
    assert rows[0][1:] == ("a.py", "alpha", 1, 2, "python", "alpha")


def test_delete_record_removes_a_row(tmp_path: Path) -> None:
    log = ChunkLog(tmp_path)
    chunks = [_chunk("a.py", "alpha"), _chunk("b.py", "beta")]
    log.append(["id0", "id1"], [], ["id0", "id1"], chunks)
    log.append([], ["id0"], ["id0", "id1"], chunks)

    rows = log.read()
    assert rows is not None
    assert [row[0] for row in rows] == ["id1"]


def test_rewrite_after_delete_wins(tmp_path: Path) -> None:
    """A chunk deleted and later re-added (same id) must survive the reload."""
    log = ChunkLog(tmp_path)
    chunks = [_chunk("a.py", "alpha")]
    log.append(["id0"], [], ["id0"], chunks)
    log.append([], ["id0"], ["id0"], chunks)
    log.append(["id0"], [], ["id0"], chunks)  # re-added

    rows = log.read()
    assert rows is not None
    assert [row[0] for row in rows] == ["id0"]


def test_updated_row_replaces_the_previous_one(tmp_path: Path) -> None:
    log = ChunkLog(tmp_path)
    ids = ["id0"]
    log.append(ids, [], ids, [_chunk("a.py", "first")])
    log.append(ids, [], ids, [_chunk("a.py", "second")])

    rows = log.read()
    assert rows is not None
    assert rows == [("id0", "a.py", "second", 1, 2, "python", "second"[0:8])]


def test_compaction_keeps_only_live_rows(tmp_path: Path) -> None:
    log = ChunkLog(tmp_path / "idx")
    ids = [f"id{i}" for i in range(1400)]
    chunks = [_chunk(f"f{i}.py", f"content {i}") for i in range(1400)]
    log.append(ids, [], ids, chunks)
    size_before = log.path.stat().st_size

    # Every row is rewritten: dead records exceed the compaction threshold.
    log.append(ids, [], ids, chunks)
    assert log.path.stat().st_size < size_before * 1.2
    rows = log.read()
    assert rows is not None
    assert len(rows) == 1400


def test_legacy_index_migrates_to_the_log(tmp_path: Path) -> None:
    """An index whose rows still live in LMDB loads once and moves to the log."""
    import lmdb

    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "a.py").write_text("def alpha(value):\n    return value\n")
    index_dir = tmp_path / "index"

    indexer = CodebaseIndexer(root=root, model=FakeEmbedder(), index_dir=index_dir)
    indexer.index()
    log_file = index_dir / "chunks.log"
    assert log_file.exists()

    # Convert back to the legacy layout: rows in LMDB, no log file.
    from vortexa.core.indexer import _encode_chunk_row

    log_file.unlink()
    env = lmdb.open(str(index_dir / "state.lmdb"), map_size=256 * 1024 * 1024, max_dbs=10)
    try:
        db = env.open_db(b"chunks")
        with env.begin(write=True) as txn:
            for cid, chunk in zip(indexer.chunk_ids, indexer.chunks, strict=False):
                txn.put(cid.encode(), _encode_chunk_row(chunk), db=db)
    finally:
        env.close()

    legacy = CodebaseIndexer(root=root, model=FakeEmbedder(), index_dir=index_dir)
    assert legacy.load() is True
    assert len(legacy.chunks) == len(indexer.chunks)

    # A no-op run rewrites the log and drops the LMDB rows.
    legacy.index()
    assert log_file.exists()
    env = lmdb.open(str(index_dir / "state.lmdb"), max_dbs=10, readonly=True)
    try:
        db = env.open_db(b"chunks")
        with env.begin() as txn:
            assert txn.stat(db)["entries"] == 0
    finally:
        env.close()

    reloaded = CodebaseIndexer(root=root, model=FakeEmbedder(), index_dir=index_dir)
    assert reloaded.load() is True
    assert reloaded.search("alpha value", top_k=3)


def test_log_is_zstd_compressed_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("VORTEXA_COMPRESS_CHUNKS", raising=False)
    log = ChunkLog(tmp_path)
    chunks = [_chunk("a.py", f"line {i}") for i in range(40)]
    log.rewrite([f"c{i}" for i in range(40)], chunks)
    raw = (tmp_path / "chunks.log").read_bytes()
    assert raw[:4] == b"VTCL" and raw[4] == 2  # zstd
    assert len(raw) < sum(len(c.content) for c in chunks)


def test_compression_can_be_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("VORTEXA_COMPRESS_CHUNKS", "none")
    log = ChunkLog(tmp_path)
    log.rewrite(["c0"], [_chunk("a.py", "hello")])
    raw = (tmp_path / "chunks.log").read_bytes()
    assert raw[:5] == b"VTCL\x00"
    assert ChunkLog(tmp_path).read() is not None


def test_append_keeps_the_files_codec(tmp_path, monkeypatch):
    monkeypatch.setenv("VORTEXA_COMPRESS_CHUNKS", "zstd")
    log = ChunkLog(tmp_path)
    log.rewrite(["c0"], [_chunk("a.py", "first")])
    # Switching the setting must not corrupt an existing log: appends follow the
    # file, and codec_outdated() lets the indexer rewrite it in one go.
    monkeypatch.setenv("VORTEXA_COMPRESS_CHUNKS", "none")
    log.append(["c1"], [], ["c0", "c1"], [_chunk("a.py", "first"), _chunk("a.py", "second")])
    rows = ChunkLog(tmp_path).read()
    assert rows is not None and len(rows) == 2
    assert ChunkLog(tmp_path).codec_outdated() is True


def test_legacy_uncompressed_log_still_reads(tmp_path):
    import msgpack

    rows = [("c0", "a.py", "body", 1, 2, "python", "h0")]
    with open(tmp_path / "chunks.log", "wb") as handle:
        for row in rows:
            handle.write(msgpack.packb(row, use_bin_type=True))
    log = ChunkLog(tmp_path)
    assert log.read() is not None
    # Appending to a headerless file stays a valid headerless file.
    log.append([], [], [], [])
    log.append(["c1"], [], ["c0", "c1"], [_chunk("a.py", "x"), _chunk("a.py", "y")])
    again = ChunkLog(tmp_path).read()
    assert again is not None and len(again) == 2
