"""Tantivy-backed lexical (BM25) index for code chunk search.

Tantivy is a Rust search engine (the Lucene equivalent) with MIT-licensed
Python wheels. Unlike ``bm25s``, its index is persistent, memory-mapped, and
supports incremental updates: adding a document or deleting one by term costs
milliseconds, because BM25 statistics are computed per segment at query time
rather than baked into a dense score matrix at index time.

Layout under ``index_dir``::

    tantivy/            tantivy index (segments, term dict, postings)
    tantivy.meta.json   schema/tokenizer fingerprint + chunk count
    tantivy.ids.json    chunk id per document position (source of truth)

Tokenization runs inside Rust: a single regex splits identifiers at
camelCase/PascalCase/acronym boundaries and on non-alphanumerics, then a
lowercase filter runs, so indexing a chunk costs zero Python work.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from collections.abc import Callable
from pathlib import Path

from vortexa.core.types import Chunk
from vortexa.search.tokens import tokenize

logger = logging.getLogger(__name__)

# Bump when the schema or tokenizer changes; forces a rebuild on next sync.
_SCHEMA_VERSION = 2

_INDEX_SUBDIR = "tantivy"
_META_FILE = "tantivy.meta.json"
_IDS_FILE = "tantivy.ids.json"

# Split identifiers into words, entirely in Rust (no lookaround support):
#   "HandlerStack"    -> handler, stack
#   "getHTTPResponse" -> get, httpresponse   (acronym runs stay glued)
#   "my_func_name"    -> my, func, name
# Runs of ">" chars are skipped by the tokenizer.
_TOKEN_PATTERN = r"[A-Z]+[a-z0-9]*|[a-z0-9]+"
_MAX_TOKEN_LEN = 64
# File-path terms are worth more than body terms for code search, matching the
# path up-weighting the bm25s backend did by appending the path to every chunk.
_FIELD_BOOSTS = {"path": 2.0}
_FIELDS = ["body", "path"]
_WRITER_HEAP = 256 * 1024 * 1024

# tantivy's query parser groups the tokens of one query word into a phrase
# query, which misses chunks where the parts are not adjacent, and phrase-first
# behaviour is worse for recall than the OR-of-terms the bm25s backend used.
# Explicit Lucene syntax still goes through the parser.
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_LUCENE_SYNTAX = re.compile(r'["*?()~^]|\b(AND|OR|NOT)\b|(^|\s)[\w.]+:')
_MAX_QUERY_TERMS = 32


def tantivy_available() -> bool:
    """Return True when the optional ``tantivy`` dependency can be imported."""
    try:
        import tantivy  # noqa: F401
    except Exception:  # pragma: no cover - depends on the environment
        return False
    return True


def _require_tantivy():
    try:
        import tantivy
        from tantivy import Filter, TextAnalyzerBuilder, Tokenizer
    except Exception as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError(
            "tantivy is not installed; run `pip install tantivy` "
            "or set VORTEXA_LEXICAL_BACKEND=bm25s"
        ) from exc
    return tantivy, Filter, TextAnalyzerBuilder, Tokenizer


class TantivyIndex:
    """Persistent, incrementally updatable BM25 index for code chunks."""

    name = "tantivy"
    supports_incremental = True

    def __init__(self, index_dir: Path | None = None) -> None:
        """Initialize the index.

        :param index_dir: Base directory (an existing ``bm25`` index dir is fine).
        """
        self._index_dir = Path(index_dir) if index_dir is not None else None
        self._index = None
        self._searcher = None
        self._ids: list[str] = []
        self._positions: dict[str, int] = {}
        self._positions_key: tuple | None = None

    # ------------------------------------------------------------------ paths
    @staticmethod
    def _dirs(index_dir: Path) -> tuple[Path, Path, Path]:
        return (
            index_dir / _INDEX_SUBDIR,
            index_dir / _META_FILE,
            index_dir / _IDS_FILE,
        )

    # ----------------------------------------------------------------- schema
    @staticmethod
    def _analyzer(tantivy, Filter, TextAnalyzerBuilder, Tokenizer):
        return (
            TextAnalyzerBuilder(Tokenizer.regex(_TOKEN_PATTERN))
            .filter(Filter.lowercase())
            .filter(Filter.remove_long(_MAX_TOKEN_LEN))
            .build()
        )

    def _register(self, index) -> None:
        """Register the runtime tokenizers (they are not persisted on disk)."""
        tantivy, Filter, TextAnalyzerBuilder, Tokenizer = _require_tantivy()
        index.register_tokenizer(
            "raw_id", TextAnalyzerBuilder(Tokenizer.raw()).build()
        )
        index.register_tokenizer(
            "code", self._analyzer(tantivy, Filter, TextAnalyzerBuilder, Tokenizer)
        )

    def _create(self, index_dir: Path):
        tantivy, _, _, _ = _require_tantivy()
        index_path, _, _ = self._dirs(index_dir)
        if index_path.exists():
            shutil.rmtree(index_path)
        index_path.mkdir(parents=True, exist_ok=True)

        schema = tantivy.SchemaBuilder()
        schema.add_text_field(
            "cid", stored=True, tokenizer_name="raw_id", index_option="basic"
        )
        schema.add_text_field(
            "body", stored=False, tokenizer_name="code", index_option="position"
        )
        schema.add_text_field(
            "path", stored=False, tokenizer_name="code", index_option="position"
        )
        index = tantivy.Index(schema.build(), path=str(index_path))
        self._register(index)
        return index

    def _open(self, index_dir: Path):
        """Open the on-disk index when it matches the current schema."""
        tantivy, _, _, _ = _require_tantivy()
        index_path, meta_path, ids_path = self._dirs(index_dir)
        if not meta_path.exists() or not ids_path.exists():
            return None
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, ValueError):
            return None
        if meta.get("schema_version") != _SCHEMA_VERSION:
            logger.info("Lexical index schema changed, rebuilding from scratch")
            return None
        if not index_path.exists():
            return None
        try:
            index = tantivy.Index.open(str(index_path))
            self._register(index)
            return index
        except Exception:
            logger.debug("Failed to open tantivy index at %s", index_path, exc_info=True)
            return None

    # -------------------------------------------------------------- persistence
    def _write_sidecars(self, index_dir: Path, ids: list[str]) -> None:
        _, meta_path, ids_path = self._dirs(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(
            json.dumps(
                {
                    "schema_version": _SCHEMA_VERSION,
                    "tokenizer": _TOKEN_PATTERN,
                    "chunks": len(ids),
                }
            )
        )
        ids_path.write_text(json.dumps(ids))

    def _read_ids(self, index_dir: Path) -> list[str]:
        _, _, ids_path = self._dirs(index_dir)
        try:
            return json.loads(ids_path.read_text())
        except (OSError, ValueError):
            return []

    def _drop_legacy_bm25s(self, index_dir: Path) -> None:
        """Remove a leftover bm25s index so both backends never share disk."""
        legacy = index_dir / "bm25_data"
        if legacy.exists():
            shutil.rmtree(legacy)
            logger.info("Removed legacy bm25s index at %s", legacy)

    # ------------------------------------------------------------------- build
    def build(
        self,
        chunks: list[Chunk],
        chunk_ids: list[str],
        persist_dir: Path | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> None:
        """(Re)build the index from scratch.

        :param chunks: Chunks to index.
        :param chunk_ids: Matching chunk ids.
        :param persist_dir: Directory to persist into.
        :param progress: Optional callback receiving (completed, total).
        """
        index_dir = persist_dir or self._index_dir
        if index_dir is None:
            raise ValueError("Either index_dir or persist_dir must be provided")
        index_dir = Path(index_dir)
        total = len(chunks)

        self._drop_legacy_bm25s(index_dir)
        if total == 0:
            self._index = None
            self._searcher = None
            self._ids = []
            self._positions = {}
            self._positions_key = None
            shutil.rmtree(index_dir / _INDEX_SUBDIR, ignore_errors=True)
            (index_dir / _META_FILE).unlink(missing_ok=True)
            (index_dir / _IDS_FILE).unlink(missing_ok=True)
            if progress is not None:
                progress(0, 0)
            self._index_dir = index_dir
            return

        index = self._create(index_dir)
        self._index = index
        self._add_documents(index, chunks, chunk_ids, progress)
        self._ids = list(chunk_ids)
        self._index_dir = index_dir
        self._write_sidecars(index_dir, self._ids)
        self._refresh_searcher()
        self._positions = {}
        self._positions_key = None

    def _open_writer(self, index):
        """Create an index writer, with a clear error when another holds it."""
        tantivy, _, _, _ = _require_tantivy()
        try:
            return index.writer(heap_size=_WRITER_HEAP, num_threads=0)
        except Exception as exc:  # pragma: no cover - depends on lock state
            raise RuntimeError(
                "could not open the tantivy index for writing; another vortexa "
                "process is probably indexing this repository"
            ) from exc

    def _add_documents(
        self,
        index,
        chunks: list[Chunk],
        chunk_ids: list[str],
        progress: Callable[[int, int], None] | None,
    ) -> None:
        """Add documents and commit; leaves the writer closed."""
        tantivy, _, _, _ = _require_tantivy()
        total = len(chunks)
        report_every = max(1, total // 100)
        writer = self._open_writer(index)
        try:
            for position, (chunk, cid) in enumerate(zip(chunks, chunk_ids, strict=False), 1):
                writer.add_document(
                    tantivy.Document(cid=cid, body=[chunk.content], path=[chunk.file_path])
                )
                if progress is not None and (position == total or position % report_every == 0):
                    progress(position, total)
            writer.commit()
        finally:
            writer.wait_merging_threads()

    # -------------------------------------------------------------------- sync
    def sync(
        self,
        chunks: list[Chunk],
        chunk_ids: list[str],
        persist_dir: Path | None = None,
        progress: Callable[[int, int], None] | None = None,
        full: bool = False,
    ) -> None:
        """Bring the index in line with ``chunks``/``chunk_ids``.

        Only documents whose ids are new are added and only ids that vanished
        are deleted, so an incremental run costs O(changed chunks) instead of
        O(repository).
        """
        index_dir = persist_dir or self._index_dir
        if index_dir is None:
            raise ValueError("Either index_dir or persist_dir must be provided")
        index_dir = Path(index_dir)

        if full:
            self.build(chunks, chunk_ids, persist_dir=index_dir, progress=progress)
            return

        index = self._index if self._index is not None else self._open(index_dir)
        known = self._ids if self._ids else self._read_ids(index_dir)

        if known and not index:
            # Sidecar ids without a usable index: rebuild rather than drift.
            self.build(chunks, chunk_ids, persist_dir=index_dir, progress=progress)
            return

        current = set(chunk_ids)
        known_set = set(known)
        added_ids = [cid for cid in chunk_ids if cid not in known_set]
        removed_ids = [cid for cid in known if cid not in current]
        if not added_ids and not removed_ids and index is not None:
            self._index = index
            self._index_dir = index_dir
            self._refresh_searcher()
            if progress is not None:
                progress(len(chunk_ids), len(chunk_ids))
            return

        if index is None:
            self.build(chunks, chunk_ids, persist_dir=index_dir, progress=progress)
            return

        self._index = index
        self._index_dir = index_dir
        self._drop_legacy_bm25s(index_dir)

        position_of = {cid: index_ for index_, cid in enumerate(chunk_ids)}
        added = [
            (chunk, cid)
            for chunk, cid in zip(chunks, chunk_ids, strict=False)
            if cid not in known_set and cid in position_of
        ]
        total = len(added) + len(removed_ids)
        done = 0

        tantivy, _, _, _ = _require_tantivy()
        writer = self._open_writer(index)
        try:
            for cid in removed_ids:
                writer.delete_documents_by_term("cid", cid)
                done += 1
                if progress is not None and done % 50 == 0:
                    progress(done, total)
            for chunk, cid in added:
                writer.add_document(
                    tantivy.Document(cid=cid, body=[chunk.content], path=[chunk.file_path])
                )
                done += 1
                if progress is not None and done % 50 == 0:
                    progress(done, total)
            writer.commit()
        finally:
            writer.wait_merging_threads()

        self._ids = list(chunk_ids)
        self._write_sidecars(index_dir, self._ids)
        self._positions = {}
        self._positions_key = None
        self._refresh_searcher()
        if progress is not None:
            progress(total, total)

    # -------------------------------------------------------------------- load
    def load(self, index_dir: Path) -> bool:
        """Load a persisted index; returns True on success."""
        index_dir = Path(index_dir)
        index = self._open(index_dir)
        if index is None:
            return False
        ids = self._read_ids(index_dir)
        try:
            self._index = index
            self._index_dir = index_dir
            self._ids = ids
            self._positions = {}
            self._positions_key = None
            self._refresh_searcher()
            if self._searcher is not None and self._searcher.num_docs == 0 and ids:
                return False
            return True
        except Exception:
            logger.debug("Failed to load tantivy index from %s", index_dir, exc_info=True)
            return False

    def _refresh_searcher(self) -> None:
        if self._index is None:
            self._searcher = None
            return
        self._index.reload()
        self._searcher = self._index.searcher()

    # ------------------------------------------------------------------ search
    def _positions_for(self, chunk_ids: list[str]) -> dict[str, int]:
        """Cache the chunk-id to position mapping between queries.

        The cache key samples several positions so a same-length list with
        different contents still invalidates it.
        """
        total = len(chunk_ids)
        if total == 0:
            key: tuple = (0,)
        else:
            step = max(total // 4, 1)
            key = (total,) + tuple(chunk_ids[i] for i in range(0, total, step)[:5])
        if key != self._positions_key:
            self._positions = {cid: position for position, cid in enumerate(chunk_ids)}
            self._positions_key = key
        return self._positions

    def _parse_query(self, query: str):
        """Build a tantivy query, preferring OR-of-terms over phrase matching.

        Queries carrying explicit Lucene syntax (quotes, ``field:value``,
        boolean operators, wildcards) are handed to tantivy's parser so those
        features keep working; everything else becomes an OR over the same
        identifier-aware tokens the bm25s backend used.
        """
        index = self._index
        if index is None:
            return None
        if _LUCENE_SYNTAX.search(query):
            normalised = _CAMEL_BOUNDARY.sub(" ", query)
            try:
                return index.parse_query(normalised, _FIELDS, field_boosts=_FIELD_BOOSTS)
            except Exception:
                logger.debug("tantivy query parse failed for %r", query, exc_info=True)
            try:
                lenient = index.parse_query_lenient(
                    normalised, _FIELDS, field_boosts=_FIELD_BOOSTS
                )
                parsed = lenient[0] if isinstance(lenient, tuple) else lenient
                if parsed is not None:
                    return parsed
            except Exception:
                logger.debug("tantivy lenient parse failed for %r", query, exc_info=True)
        return self._term_query(query)

    def _term_query(self, query: str):
        """Fallback query: OR over identifier-aware query terms.

        Used when the Lucene-style parser yields nothing usable, so that
        ``parse_jwt_token`` still matches chunks about parsing JWT tokens.
        """
        index = self._index
        if index is None:
            return None
        tantivy, _, _, _ = _require_tantivy()
        terms = tokenize(query)[:_MAX_QUERY_TERMS]
        if not terms:
            return None
        schema = index.schema
        clauses = []
        for term in terms:
            clauses.append(
                (tantivy.Occur.Should, tantivy.Query.term_query(schema, "body", term))
            )
            clauses.append(
                (
                    tantivy.Occur.Should,
                    tantivy.Query.boost_query(
                        tantivy.Query.term_query(schema, "path", term), _FIELD_BOOSTS["path"]
                    ),
                )
            )
        return tantivy.Query.boolean_query(clauses)

    def search(
        self,
        query: str,
        chunks: list[Chunk],
        chunk_ids: list[str],
        top_k: int = 10,
        selector: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        """Search the index and map hits back to positions in ``chunks``.

        :return: List of (chunk_index, score) sorted by score descending.
        """
        if self._index is None or self._searcher is None or not chunk_ids or top_k <= 0:
            return []
        if not query or not query.strip():
            return []

        parsed = self._parse_query(query)
        if parsed is None:
            return []

        positions = self._positions_for(chunk_ids)
        limit = min(max(top_k * 3, top_k), max(self._searcher.num_docs, 1))
        try:
            hits = self._searcher.search(parsed, limit).hits
        except Exception:
            logger.debug("tantivy search failed for %r", query, exc_info=True)
            return []

        if not hits:
            fallback = self._term_query(query)
            if fallback is not None:
                try:
                    hits = self._searcher.search(fallback, limit).hits
                except Exception:
                    logger.debug("tantivy fallback search failed", exc_info=True)
                    return []
        output: list[tuple[int, float]] = []
        seen: set[int] = set()
        for score, address in hits:
            if score <= 0:
                continue
            try:
                cid = self._searcher.doc(address)["cid"][0]
            except (KeyError, IndexError, ValueError):
                continue
            position = positions.get(cid)
            if position is None or position in seen:
                continue
            if selector is not None and position not in selector:
                continue
            seen.add(position)
            output.append((position, float(score)))
            if len(output) >= top_k:
                break
        return output

    # ------------------------------------------------------------------- clear
    def clear(self) -> None:
        """Remove the persisted index from disk."""
        if self._index_dir is None:
            self._index = None
            self._searcher = None
            self._ids = []
            return
        index_path, meta_path, ids_path = self._dirs(Path(self._index_dir))
        shutil.rmtree(index_path, ignore_errors=True)
        meta_path.unlink(missing_ok=True)
        ids_path.unlink(missing_ok=True)
        self._index = None
        self._searcher = None
        self._ids = []
        self._positions = {}
        self._positions_key = None
