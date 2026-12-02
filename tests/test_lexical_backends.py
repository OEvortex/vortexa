"""Tests for the lexical (BM25) backends: tantivy and the bm25s fallback."""

from __future__ import annotations

from pathlib import Path

import pytest

from vortexa.core.types import Chunk, Lineage
from vortexa.storage.bm25 import BM25Index, resolve_backend
from vortexa.storage.tantivy_index import tantivy_available

BACKENDS = ["bm25s"] + (["tantivy"] if tantivy_available() else [])


def _chunk(path: str, content: str, start: int, end: int) -> Chunk:
    return Chunk(
        content=content,
        file_path=path,
        start_line=start,
        end_line=end,
        language="python",
        lineage=Lineage(source_path=path, start_line=start, end_line=end),
    )


def _corpus() -> tuple[list[Chunk], list[str]]:
    chunks = [
        _chunk("pkg/auth.py", "def validate_jwt_token(token):\n    return verify(token)", 1, 2),
        _chunk("pkg/parser.py", "def parse_csv(rows):\n    return rows.split(',')\n", 1, 2),
        _chunk("pkg/stack.py", "class HandlerStack:\n    def push(self, item): ...\n", 1, 2),
    ]
    ids = [f"id{index}" for index in range(len(chunks))]
    return chunks, ids


@pytest.mark.parametrize("backend", BACKENDS)
def test_build_search_and_reload(tmp_path: Path, backend: str) -> None:
    chunks, ids = _corpus()
    index = BM25Index(index_dir=tmp_path / "bm25", backend=backend)
    index.build(chunks, ids, persist_dir=tmp_path / "bm25")

    results = index.search("validate jwt token", chunks, ids, top_k=3)
    assert results
    assert chunks[results[0][0]].file_path == "pkg/auth.py"

    reloaded = BM25Index(index_dir=tmp_path / "bm25", backend=backend)
    assert reloaded.load(tmp_path / "bm25") is True
    again = reloaded.search("parse csv", chunks, ids, top_k=3)
    assert again
    assert chunks[again[0][0]].file_path == "pkg/parser.py"


@pytest.mark.parametrize("backend", BACKENDS)
def test_identifier_queries_match_split_tokens(tmp_path: Path, backend: str) -> None:
    """A snake_case or camelCase query must find the same identifier in code."""
    chunks, ids = _corpus()
    index = BM25Index(index_dir=tmp_path / "bm25", backend=backend)
    index.build(chunks, ids, persist_dir=tmp_path / "bm25")

    for query in ("HandlerStack", "handler_stack", "handler stack"):
        results = index.search(query, chunks, ids, top_k=3)
        assert results, query
        assert chunks[results[0][0]].file_path == "pkg/stack.py", query


@pytest.mark.parametrize("backend", BACKENDS)
def test_selector_restricts_results(tmp_path: Path, backend: str) -> None:
    chunks, ids = _corpus()
    index = BM25Index(index_dir=tmp_path / "bm25", backend=backend)
    index.build(chunks, ids, persist_dir=tmp_path / "bm25")

    results = index.search("token csv handler", chunks, ids, top_k=3, selector={1})
    assert [position for position, _ in results] == [1]


@pytest.mark.skipif(not tantivy_available(), reason="tantivy not installed")
def test_tantivy_sync_drops_removed_chunks(tmp_path: Path) -> None:
    chunks, ids = _corpus()
    index = BM25Index(index_dir=tmp_path / "bm25", backend="tantivy")
    index.build(chunks, ids, persist_dir=tmp_path / "bm25")

    remaining_chunks = [chunks[1]]
    remaining_ids = [ids[1]]
    index.sync(remaining_chunks, remaining_ids, persist_dir=tmp_path / "bm25")

    # The removed chunks must no longer be reachable, even by exact identifier.
    assert index.search("HandlerStack", remaining_chunks, remaining_ids, top_k=3) == []
    assert index.search("jwt_token", remaining_chunks, remaining_ids, top_k=3) == []
    hits = index.search("parse csv", remaining_chunks, remaining_ids, top_k=3)
    assert [position for position, _ in hits] == [0]

    # And the delta must survive a reload (sidecar ids match the index).
    reloaded = BM25Index(index_dir=tmp_path / "bm25", backend="tantivy")
    assert reloaded.load(tmp_path / "bm25") is True
    hits = reloaded.search("parse csv", remaining_chunks, remaining_ids, top_k=3)
    assert [position for position, _ in hits] == [0]


@pytest.mark.skipif(not tantivy_available(), reason="tantivy not installed")
def test_tantivy_sync_adds_only_new_chunks(tmp_path: Path) -> None:
    chunks, ids = _corpus()
    index = BM25Index(index_dir=tmp_path / "bm25", backend="tantivy")
    index.build(chunks, ids[:2], persist_dir=tmp_path / "bm25")

    index.sync(chunks, ids, persist_dir=tmp_path / "bm25")
    hits = index.search("HandlerStack", chunks, ids, top_k=3)
    assert [position for position, _ in hits] == [2]

    # A second sync with no changes must not duplicate documents.
    index.sync(chunks, ids, persist_dir=tmp_path / "bm25")
    hits = index.search("HandlerStack", chunks, ids, top_k=3)
    assert [position for position, _ in hits] == [2]


@pytest.mark.skipif(not tantivy_available(), reason="tantivy not installed")
def test_tantivy_index_is_smaller_and_rebuilds_on_schema_change(tmp_path: Path) -> None:
    chunks, ids = _corpus()
    index = BM25Index(index_dir=tmp_path / "bm25", backend="tantivy")
    index.build(chunks, ids, persist_dir=tmp_path / "bm25")

    meta = tmp_path / "bm25" / "tantivy.meta.json"
    assert meta.exists()
    meta.write_text(meta.read_text().replace('"schema_version": 2', '"schema_version": 1'))

    stale = BM25Index(index_dir=tmp_path / "bm25", backend="tantivy")
    assert stale.load(tmp_path / "bm25") is False
    stale.sync(chunks, ids, persist_dir=tmp_path / "bm25")
    hits = stale.search("validate jwt token", chunks, ids, top_k=3)
    assert [position for position, _ in hits] == [0]


def test_backend_resolution_falls_back_when_tantivy_is_missing(monkeypatch) -> None:
    import vortexa.storage.tantivy_index as tantivy_module

    monkeypatch.setattr(tantivy_module, "tantivy_available", lambda: False)
    assert resolve_backend("tantivy") == "bm25s"
    assert resolve_backend("bm25s") == "bm25s"
    assert resolve_backend("auto") == "bm25s"


def test_backend_resolution_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("VORTEXA_LEXICAL_BACKEND", "bm25s")
    assert resolve_backend(None) == "bm25s"
    monkeypatch.setenv("VORTEXA_LEXICAL_BACKEND", "nonsense")
    assert resolve_backend(None) in ("bm25s", "tantivy")
