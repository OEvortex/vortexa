"""Lexical (BM25) index for code chunk search.

Backed by Tantivy (:mod:`vortexa.storage.tantivy_index`): a persistent,
memory-mapped Rust index with incremental updates.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from vortexa.core.types import Chunk
from vortexa.storage.tantivy_index import TantivyIndex

logger = logging.getLogger(__name__)


class BM25Index:
    """Sparse lexical index used by the hybrid retriever."""

    def __init__(self, index_dir: Path | None = None, backend: str | None = None) -> None:
        self._index_dir = index_dir
        self._backend_name = "tantivy"
        self._impl = TantivyIndex(index_dir)

    @property
    def backend(self) -> str:
        """Name of the active backend."""
        return "tantivy"

    @property
    def supports_incremental(self) -> bool:
        """True when ``sync`` applies deltas instead of rebuilding the corpus."""
        return True

    def build(
        self,
        chunks: list[Chunk],
        chunk_ids: list[str],
        persist_dir: Path | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> None:
        """Rebuild the index from scratch."""
        self._impl.build(chunks, chunk_ids, persist_dir=persist_dir, progress=progress)

    def sync(
        self,
        chunks: list[Chunk],
        chunk_ids: list[str],
        persist_dir: Path | None = None,
        progress: Callable[[int, int], None] | None = None,
        full: bool = False,
    ) -> None:
        """Apply only the delta between the index and ``chunk_ids``."""
        self._impl.sync(chunks, chunk_ids, persist_dir=persist_dir, progress=progress, full=False)

    def load(self, index_dir: Path) -> bool:
        """Load persisted state; returns True on success."""
        return self._impl.load(index_dir)

    def search(
        self,
        query: str,
        chunks: list[Chunk],
        chunk_ids: list[str],
        top_k: int = 10,
        selector: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        """Return (chunk_index, score) tuples sorted by score descending."""
        return self._impl.search(query, chunks, chunk_ids, top_k, selector=selector)

    def clear(self) -> None:
        """Remove the persisted index from disk."""
        self._impl.clear()
