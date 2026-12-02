"""Core types for the JARVIS codebase indexer."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, TypeAlias

import numpy as np
import numpy.typing as npt

EmbeddingMatrix: TypeAlias = npt.NDArray[np.float32]


class SearchMode(str, Enum):
    """Search strategy."""

    HYBRID = "hybrid"
    SEMANTIC = "semantic"
    BM25 = "bm25"


class Encoder(Protocol):
    """Protocol for embedding models (legacy, use Embedder instead)."""

    @property
    def dim(self) -> int:
        """The dimensionality of the embedding."""
        ...

    def encode(self, texts: Sequence[str], /, **kwargs: Any) -> EmbeddingMatrix:
        """Encode texts into embeddings as a 2D float32 array."""
        ...


@dataclass(frozen=True, slots=True)
class Lineage:
    """Tracks the exact source location of a chunk in the original file."""

    source_path: str
    start_line: int
    end_line: int
    byte_start: int = 0
    byte_end: int = 0


@dataclass(frozen=True, slots=True)
class ChunkConfig:
    """Configuration for code chunking (cocoindex RecursiveSplitter-style)."""

    chunk_size: int = 2048
    min_chunk_size: int | None = None  # Defaults to chunk_size // 2
    chunk_overlap: int = 200
    language: str | None = None

    def __post_init__(self) -> None:
        if self.min_chunk_size is None:
            object.__setattr__(self, "min_chunk_size", self.chunk_size // 2)


class Chunk:
    """A single indexable unit of code with lineage tracking.

    Hand-written instead of a ``@dataclass(frozen=True, slots=True)``: a frozen
    dataclass assigns every field through ``object.__setattr__``, which made
    loading a large index noticeably slower (built 9.5k chunks: 37 ms vs 19 ms).
    Instances are immutable by convention — nothing in vortexa assigns to a
    field — and ``__hash__`` matches the previous dataclass semantics, so chunks
    remain usable as dict keys.
    """

    __slots__ = (
        "content",
        "file_path",
        "start_line",
        "end_line",
        "language",
        "lineage",
        "chunk_hash",
    )

    def __init__(
        self,
        content: str,
        file_path: str,
        start_line: int,
        end_line: int,
        language: str | None = None,
        lineage: Lineage | None = None,
        chunk_hash: str | None = None,
    ) -> None:
        self.content = content
        self.file_path = file_path
        self.start_line = start_line
        self.end_line = end_line
        self.language = language
        self.lineage = lineage
        self.chunk_hash = chunk_hash  # SHA256 for memoization

    @property
    def location(self) -> str:
        """File path and line range as a string."""
        return f"{self.file_path}:{self.start_line}-{self.end_line}"

    def _key(self) -> tuple:
        return (
            self.content,
            self.file_path,
            self.start_line,
            self.end_line,
            self.language,
            self.lineage,
            self.chunk_hash,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Chunk):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __repr__(self) -> str:
        return f"Chunk(file_path={self.file_path!r}, {self.start_line}-{self.end_line})"

    def __reduce__(self):  # pragma: no cover - keeps pickling working
        return (
            Chunk,
            (
                self.content,
                self.file_path,
                self.start_line,
                self.end_line,
                self.language,
                self.lineage,
                self.chunk_hash,
            ),
        )


@dataclass(frozen=True, slots=True)
class SearchResult:
    """A single search result with score and source."""

    chunk: Chunk
    score: float
    source: SearchMode


@dataclass(frozen=True, slots=True)
class IndexStats:
    """Statistics about the current index state."""

    indexed_files: int = 0
    total_chunks: int = 0
    languages: dict[str, int] = field(default_factory=dict)  # files per language
    memo_hits: int = 0  # Chunks that reused an existing vector
    memo_misses: int = 0  # Chunks that needed embedding
    index_time_ms: float = 0  # Elapsed wall-clock time for the index run
    changed_files: int = 0  # Files added or modified in this run
    removed_files: int = 0  # Files deleted in this run
    embedded_chunks: int = 0  # Chunks actually embedded in this run
    up_to_date: bool = False  # True when the run found no changes
    errors: tuple[str, ...] = ()  # Non-fatal per-file read/chunk errors


@dataclass(frozen=True, slots=True)
class GraphContext:
    """Compact structural context for one search-result file."""

    key_symbol: str = ""
    incoming: tuple[str, ...] = ()
    outgoing: tuple[str, ...] = ()
