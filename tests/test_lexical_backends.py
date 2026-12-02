"""Tests for the lexical (BM25 / Tantivy) backend."""

from __future__ import annotations

from pathlib import Path

import pytest

from vortexa.core.types import Chunk, Lineage
from vortexa.storage.bm25 import BM25Index
from vortexa.storage.tantivy_index import TantivyIndex, tantivy_available


def _chunk(content: str, path: str, name: str | None = None) -> Chunk:
    rel = Path(path)
    return Chunk(
        content=content,
        file_path=path,
        start_line=1,
        end_line=max(1, content.count("\n") + 1),
        language="python",
        chunk_type="function" if name else "block",
        name=name,
        lineage=Lineage(repo_root="/repo", rel_path=rel, layer="src"),
    )


@pytest.fixture()
def sample() -> tuple[list[Chunk], list[str]]:
    chunks = [
        _chunk("def parse_jwt_token(header):\n    return header.split('.')\n", "src/auth/jwt.py", "parse_jwt_token"),
        _chunk("def connect_database(url):\n    return create_engine(url)\n", "src/db/engine.py", "connect_database"),
        _chunk("class UserRepository:\n    def find_by_email(self, email):\n        pass\n", "src/db/users.py", "UserRepository"),
    ]
    ids = ["c0", "c1", "c2"]
    return chunks, ids


@pytest.mark.skipif(not tantivy_available(), reason="tantivy not installed")
def test_tantivy_build_search_roundtrip(tmp_path: Path, sample) -> None:
    chunks, ids = sample
    index = BM25Index(index_dir=tmp_path / "bm25", backend="tantivy")
    index.build(chunks, ids, persist_dir=tmp_path / "bm25")
    assert index.backend == "tantivy"
    assert index.supports_incremental is True

    hits = index.search("jwt token", chunks, ids, top_k=5)
    assert hits
    assert ids[hits[0][0]] == "c0"


@pytest.mark.skipif(not tantivy_available(), reason="tantivy not installed")
def test_tantivy_incremental_sync(tmp_path: Path, sample) -> None:
    chunks, ids = sample
    index = BM25Index(index_dir=tmp_path / "bm25", backend="tantivy")
    index.build(chunks, ids, persist_dir=tmp_path / "bm25")

    # Replace one chunk, add one, drop one.
    chunks2 = [chunks[0], chunks[2], _chunk("def refresh_jwt_token(tok):\n    return tok\n", "src/auth/jwt.py", "refresh_jwt_token")]
    ids2 = ["c0", "c2", "c3"]
    index.sync(chunks2, ids2, persist_dir=tmp_path / "bm25")

    # Search should find new chunk
    hits = index.search("refresh jwt token", chunks2, ids2, top_k=5)
    assert any(ids2[i] == "c3" for i, _ in hits)

    # Dropped chunk should not appear
    hits_db = index.search("database engine", chunks2, ids2, top_k=5)
    assert all(ids2[i] != "c1" for i, _ in hits_db)


@pytest.mark.skipif(not tantivy_available(), reason="tantivy not installed")
def test_tantivy_load_persisted(tmp_path: Path, sample) -> None:
    chunks, ids = sample
    bm25_dir = tmp_path / "bm25"
    idx1 = BM25Index(index_dir=bm25_dir, backend="tantivy")
    idx1.build(chunks, ids, persist_dir=bm25_dir)

    idx2 = BM25Index(index_dir=bm25_dir, backend="tantivy")
    assert idx2.load(bm25_dir) is True
    hits = idx2.search("database connect", chunks, ids, top_k=5)
    assert hits
    assert ids[hits[0][0]] == "c1"


@pytest.mark.skipif(not tantivy_available(), reason="tantivy not installed")
def test_tantivy_search_missing_query_returns_empty(tmp_path: Path, sample) -> None:
    chunks, ids = sample
    index = BM25Index(index_dir=tmp_path / "bm25", backend="tantivy")
    index.build(chunks, ids, persist_dir=tmp_path / "bm25")
    assert index.search("zzzz_no_match_zzzz", chunks, ids, top_k=5) == []


@pytest.mark.skipif(not tantivy_available(), reason="tantivy not installed")
def test_tantivy_empty_build(tmp_path: Path) -> None:
    index = BM25Index(index_dir=tmp_path / "bm25", backend="tantivy")
    index.build([], [], persist_dir=tmp_path / "bm25")
    assert index.search("anything", [], [], top_k=5) == []


@pytest.mark.skipif(not tantivy_available(), reason="tantivy not installed")
def test_tantivy_clear(tmp_path: Path, sample) -> None:
    chunks, ids = sample
    bm25_dir = tmp_path / "bm25"
    index = BM25Index(index_dir=bm25_dir, backend="tantivy")
    index.build(chunks, ids, persist_dir=bm25_dir)
    assert (bm25_dir / "tantivy").exists()
    index.clear()
    assert not (bm25_dir / "tantivy").exists()


def test_backend_is_tantivy(tmp_path: Path) -> None:
    index = BM25Index(index_dir=tmp_path / "bm25")
    assert index.backend == "tantivy"
    assert index.supports_incremental is True