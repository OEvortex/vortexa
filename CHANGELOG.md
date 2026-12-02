# Changelog

## [0.3.9] - Unreleased

### Changed
- **Lexical index now runs on Tantivy** (`tantivy` crate via `tantivy-py`, MIT). The
  keyword half of hybrid search is a persistent, memory-mapped Rust inverted index
  updated by delta: adding or deleting chunks commits in milliseconds instead of
  re-tokenizing the whole repository.
- Identifier tokenization (camelCase/PascalCase/acronym splitting, snake_case
  splitting) now runs inside Rust via a regex tokenizer, so indexing a chunk costs
  no Python work. `enrich_for_bm25` is no longer applied; file paths are indexed in a
  dedicated field boosted 2x instead.
- `bm25s` is kept as an automatic fallback when `tantivy` is unavailable. Select the
  backend explicitly with `VORTEXA_LEXICAL_BACKEND=auto|tantivy|bm25s`.
- `BM25Index.sync()` replaces the unconditional rebuild: it diffs the chunk-id set and
  applies only additions and deletions (full rebuild only for `--force`, a schema
  change, or the `bm25s` fallback).
- **Incremental persistence.** `_save_state()` now writes only the rows that changed:
  chunk rows, chunk-memo rows, file hashes and vector ids for added/removed chunks and
  touched files, instead of deleting and re-serializing the whole index on every run.
  A full rewrite is kept for `--force`, a rejected persisted state, and after a
  chunk removal (row indices shift, so the vector id map is rewritten then).
- **File-stat fast path.** The scan phase stores `(size, mtime_ns)` per file in a
  `file_stats` LMDB database and skips the SHA256 read for files whose stat is
  unchanged, so a large unchanged tree costs `stat()` calls instead of a full read.
  Files modified within 2 s of the previous scan are re-hashed anyway, because a
  preserved mtime (`rsync -a`, `tar -x`) can hide a content change. The watcher's
  change detection uses the same path instead of hashing every file on every poll.
  Indexes written by older versions upgrade transparently on the next run.
- **Faster file walking.** `walk_files` now uses `os.scandir` entries (no extra
  `stat` calls), matches the built-in ignored directories with a set lookup, reads a
  directory's `.gitignore`/`.indexignore` from the listing it already has, and applies
  each spec with a single `check_file` call instead of a Python loop over every
  pattern. Output is unchanged: it was diffed against the previous implementation on
  six real trees and seven synthetic gitignore trees, and against `git ls-files`.
- **Path strings instead of `Path` objects.** New `walk_entries()` yields
  `(relative path, absolute path)` so scans no longer pay for `Path.relative_to()`
  and object construction per file — that alone was 32 ms of a 96 ms scan. The
  watcher uses it too.
- `vortexa status` reports the active `lexical_backend`.
- Added the `msgpack` dependency for chunk-row encoding.

### Fixed
- A repository whose keyword index was missing (fresh clone, backend switch) is now
  repaired on an otherwise no-op `vortexa index` run, instead of silently returning
  semantic-only results until a file changed.

### Performance (46,041 chunks / 74 MB of Python, measured on one laptop)

| | tantivy | bm25s (previous) |
|---|---|---|
| cold keyword index build | 6.1 s | 22.1 s |
| 1-file incremental re-index | 70 ms | 21.5 s |
| index size on disk | 21.3 MB | 41.5 MB |
| lexical query (top-200) | 1.5 ms | 13.1 ms |

### Performance of state persistence (46,041 chunks, 9,819 files)

| `_save_state` | before | after |
|---|---|---|
| full rewrite (now only `--force`) | 1.90 s | 1.90 s |
| incremental, additions only | 1.90 s | **34 ms** |
| incremental, with a deletion | 1.90 s | **106 ms** |

On a 9,578-chunk repository (1,081 files) a one-file edit now takes 133 ms end to end:
1 ms in the keyword index, 58 ms saving state and 49 ms scanning (the scan used to take
435 ms). The remaining scan time is the floor for a correct scan — 19 ms listing
directories and 18 ms of `stat` calls that cannot be skipped, because a directory's
mtime does not change when a file's *content* changes.

Directory walking, warm cache, median of 5 runs (old implementation compared against
this one, identical output on 13 trees):

| tree | before | after |
|---|---|---|
| this repository (35 files) | 16.3 ms | 3.3 ms (4.9x) |
| 1,116 files | 278 ms | 19.3 ms (14.4x) |
| 4,291 files | 954 ms | 47.3 ms (20.1x) |

### Persistence: LMDB stays, the encoding changed

The key/value store was benchmarked against SQLite (WAL), RocksDB, DuckDB and a raw packed
format on 9,578 rows of ~1 KB (write / delta write / full load):

| store | full write | delta write | full load | size |
|---|---|---|---|---|
| **LMDB + msgpack** | **51 ms** | **2.0 ms** | **20 ms** | 5.0 MB |
| LMDB + JSON (previous) | 112 ms | 2.1 ms | 78 ms | 5.0 MB |
| SQLite WAL + msgpack | 129 ms | 1.1 ms | 25 ms | 4.9 MB |
| RocksDB + msgpack | 178 ms | 18 ms | 94 ms | 0.8 MB |
| DuckDB + msgpack | 19.6 s | 117 ms | 88 ms | 2.9 MB |

LMDB wins or ties everywhere, so it stays. What changed is what is stored in it:

- **Chunk rows are msgpack, not JSON** — 4x faster to load (78 → 20 ms) and 2x faster to
  write. Legacy JSON rows are detected per row and migrated to the compact codec by the
  next index run.
- **The `chunk_memo` database is gone.** Its value was the chunk hash, which already
  travels inside every chunk row, so it is derived on load instead of stored (one fewer
  database, ~9.5k fewer writes per full save).
- **Vectors moved from `vectors.npy` to an append-only `vectors.bin`.** `np.save`
  rewrote the whole matrix on every run (10-21 ms for 10 MB, ~50-70 ms for 46k chunks).
  New rows are now appended and an 8-byte counter is updated; the file is only rewritten
  when rows are compacted.
- **Removed vectors become holes instead of shifting rows.** Rows are no longer
  compacted on deletion (which used to force a full matrix rewrite on every edited file);
  holes are compacted once they exceed a quarter of the live rows, and searches already
  skip ids that are not present.

Result on a 9,578-chunk repository: `load()` 316 → **90 ms** (paid by every CLI search,
status and MCP call), the save phase 58 → **~7 ms**, a one-file edit 133 → **89 ms**.

### Loading the index: 90 → 58 ms

With storage settled, the remaining cost was loading the corpus itself. Profiling showed
what it was *not*: chunk content is only ~13 ms, so making content lazy would not have
helped (and the exact-identifier pass in hybrid search reads every chunk's content
anyway). The wins were:

- **`Chunk` is a hand-written slotted class** instead of ``@dataclass(frozen=True,
  slots=True)``. Frozen dataclasses assign each field through ``object.__setattr__``:
  building 9,578 chunks took 37 ms, now 19 ms. Equality and hashing are unchanged, so
  chunks still work as dict keys.
- **Chunk rows moved to an append-only log** (`chunks.log`, msgpack records, one record
  per put and one per delete). Writes stay O(delta); reads are one file open plus a
  single pass of msgpack's C ``Unpacker`` instead of a per-row LMDB cursor and Python
  decode (~38 → ~15 ms). The log self-compacts once dead records pass a quarter of the
  live rows.
- **The vector id map is one file** (`vector_ids.bin`, msgpack array) instead of 9,578
  LMDB keys: 35 → 4 ms to read, and the old ``vector_map`` database is deleted on the
  first save after upgrading.
- **Dropped the O(n) `has_id` validation** on load (a full pass of dict lookups, ~12 ms).

The first run after upgrading rewrites the legacy LMDB chunk rows into the log and drops
the redundant databases, so nothing has to be re-indexed by hand.

### Smaller index: quantized embeddings

Embeddings were stored as float32 (4 bytes per dimension), which made `vectors.bin`
the second largest part of an index. They are now quantized like the LF2/1M models
themselves are:

- **Each row is normalized, scaled by its own max component, and stored as 8/4/2-bit
  codes** with one float32 scale per row (`VORTEXA_VECTOR_BITS`). Per-row scaling matters:
  components of a normalized 256-d embedding are ~0.06, so a fixed [-1, 1] range with
  4 bits would collapse to one or two levels.
- **8 bits is the default**: 4x smaller with 99.3% of the exact top-10 (measured over 200
  queries on a 9,578-chunk index). 4 bits is 7.7x smaller at 94.6%, 2 bits is 15x smaller
  at 76-82% — the hybrid pipeline hides most of that (top-5 agreement with 8-bit: 47/50
  at 4 bits, 31/50 at 2 bits), but it is a real trade.
- Quantized rows load **already normalized**, so queries skip the per-query
  normalization of the whole matrix.
- **The chunk log is compressed with zstd by default** (lossless, 4.5x smaller). Frames
  are concatenated so appends stay O(delta), and reading streams the decompressor into
  the msgpack parser. `VORTEXA_COMPRESS_CHUNKS=none|lz4|zstd` overrides it; an index is
  re-encoded once when the codec changes.

Index size for a 9,578-chunk / 1,116-file tree:

| configuration | vectors | chunk log | total | load |
|---|---|---|---|---|
| before (float32, plain log) | 9.82 MB | 17.1 MB | **32.4 MB** | 63 ms |
| 8-bit vectors only | 2.49 MB | 17.1 MB | **25.0 MB** | 69 ms |
| **default now (8-bit + `zstd` log)** | 2.49 MB | 3.8 MB | **11.7 MB** | 99 ms |
| 8-bit + `lz4` log | 2.49 MB | 6.2 MB | **14.1 MB** | 82 ms |
| 4-bit + `zstd` log | 1.26 MB | 3.8 MB | **10.4 MB** | 99 ms |
| 2-bit + `zstd` log | 0.65 MB | 3.8 MB | **9.8 MB** | 99 ms |

- **Existing indexes migrate in one run** (measured: 32.3 MB -> 11.9 MB in 0.58 s, then
  no-op runs stay no-ops).
- **LMDB files are compacted.** LMDB never shrinks its file, so an index upgraded from
  earlier layouts kept tens of megabytes of freed pages (66 MB in one test); the live
  keys are copied into a fresh environment when the file is more than 6x the live data:
  **66.0 MB → 0.27 MB**.

## [0.3.8] - Unreleased

### Added
- Realtime indexing progress bar on stderr for CLI and MCP, with UI-agnostic progress events (`vortexa.core.progress`, `vortexa.interfaces.progress`).
- `vortexa index` command to build/update the index without running search, with `--force`, `--include-text`, `--quiet`, and `--no-progress`.
- `vortexa status` command to report index readiness/state without building (JSON by default, `--plain` for human-readable output).
- Global index root support and `clean` command for managing indexes.
- MCP tools expanded to `search`, `resolve`, `explain`, `status`, and `reindex` (with progress notifications). `serve` now supports `--root` and `--no-watch`.
- Progress callback API for programmatic indexing (`indexer.index(progress=...)`).
- CLI flags: `--quiet`, `--no-progress`, `--min-score` (zero-score noise removed), `vortexa embed --dim` for Matryoshka truncation, `vortexa embed --file` for reading queries from a file.
- Indexer runtime tests (`tests/test_indexer_runtime.py`).

### Changed
- Enhanced index directory structure and CLI command layout/usability.
- Watcher now uses the same extension set as the index (avoids reindex loops on unindexed files); auto-reindex behavior improved.
- Chunk hashing is now content-only (improves memoization/reuse when line numbers move or code is copied).
- Documentation updated (README, docs/index.md) with progress, status/index commands, and MCP/server usage.

### Fixed
- Various indexing/watcher/MCP robustness improvements.

## [0.3.7] - 2026-10-26

### Fixed
- File walker now applies the repository root's `.gitignore` and `.git/info/exclude`
  when indexing a subdirectory, matching git's ignore semantics. Previously the
  walker only read ignore files inside the indexed root, so a repo-root
  `.gitignore` was silently dropped when indexing a subdirectory.

## [0.3.6] - 2026-10-17

### Changed
- Merged `lf2_model.py`, `lf4_v4_model.py`, and `v4_embedder.py` into a single `src/vortexa/core/model.py`.
- Model loading now prefers the local Hugging Face cache (`local_files_only=True`) before downloading.
- Adopted sgrep-style retrieval improvements: 2048-char chunks, 75/25 relative-score fusion, top-200 candidates, exact-identifier priority, containment dedup.
- Removed `sentence-transformers` dependency for a torch-free install.
- Bumped package version to `0.3.6`.

### Added
- `scripts/` conversion helpers and benchmark utilities (removed from final tree).
- Offline-first model loading for all Vortex embedding models.

## [0.3.5] - 2026-09-24

### Changed
- Made native LF2 checkpoints the default for the `mini` and `nano` aliases in the Python API, CLI, and indexer.
- Added `mini-full` and `nano-full` aliases for the original LF4 checkpoints.
- Kept `-f`/`--fast` as a compatibility flag for explicitly selecting LF2.
- Bumped the package version to `0.3.5`.

### Added
- Added the Agent Skills-compatible `skills/vortexa/SKILL.md` workflow guide.
- Expanded the MCP server from one `search` tool to `search`, `resolve`, and `explain` tools.
- Added feature-level graph context and symbol/file explanation over MCP.

## [0.3.1] - Unreleased

### Added
- `VortexEmbedInference.similarity()` instance method for computing cosine similarity between
  queries and documents (accepts strings, lists, or pre-encoded arrays)

### Fixed
- File walker now applies the repository root's `.gitignore` and `.git/info/exclude`
  when indexing a subdirectory, matching git's ignore semantics.

## [0.3.0] - Unreleased

### Changed
- Migrated default embedding model from `VTXAI/Vortex-Embed-v3-sentence` to `VTXAI/vtx-embed-7M` (Vortex-Embed v4.5)
- Replaced `VortexEmbedderV3` with `VortexEmbedderV4` in `indexer.py` and `context_engine.py`
- Added on-the-fly LF4 4-bit dequantization via `VortexEmbedV4_5` in `lf4_v4_model.py`
- Added Matryoshka embedding support and SIF+PC weighting to the default embedder
- Removed deprecated `VortexEmbedderV3` and `VortexEmbedV3` modules

### Added
- New `VortexEmbedderV4` thread-safe embedder wrapper (`src/vortexa/core/v4_embedder.py`)
- New `VortexEmbedV4_5` model class with LF4 dequantization (`src/vortexa/core/lf4_v4_model.py`)
- `VortexEmbedderV4` auto-creates `VortexEmbedV4_5` when `model_id` is `VTXAI/vtx-embed-7M`
- Model aliases `mini` (`VTXAI/vtx-embed-7M`) and `nano` (`VTXAI/vtx-embed-1M`) for easy CLI use
- `--model` CLI flag to select embedding model (`mini`, `nano`, or any HuggingFace model ID)
- Alternative embedder models still available: `Model2VecEmbedder`, `SentenceTransformerEmbedder`, `LF4Embedder`

### Removed
- Deleted `src/vortexa/core/v3_embedder.py` (superseded by v4_embedder.py)
- Deleted `src/vortexa/core/lf4_v3_model.py` (superseded by lf4_v4_model.py)
- Deleted `src/vortexa/core/lf4_model.py` (old LF4 model for `VTXAI/Vortex-Embed-4.7M`)
- Deleted `Model2VecEmbedder` class (used `AI4free/JARVIS-tool-search-v1`)
- Deleted `LF4Embedder` class (used `VTXAI/Vortex-Embed-4.7M`)
- Removed `model2vec` dependency from `pyproject.toml`
- Old V2-era test files (`v2_test.py`, `v2_line_test.py`, `v2_tune.py`)

### Fixed
- Cleaned up stale `__pycache__` directories
- Verified all imports work correctly with `uv run python`