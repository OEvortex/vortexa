"""Append-only log for chunk rows.

Every chunk row lives in one file as back-to-back msgpack records. That makes
both ends of the lifecycle cheap:

* **write** — a changed file appends a handful of records instead of rewriting
  the corpus (the old LMDB table needed one ``put`` per row and one cursor pass
  per load);
* **read** — ``msgpack.Unpacker`` walks the whole file inside C, so loading
  9.5k chunks costs one file read plus a single native pass instead of ~38 ms
  of per-row Python decoding.

Records are self-describing, so deletions are just another record::

    [cid, path, content, start_line, end_line, language, chunk_hash]   # put
    [cid]                                                              # delete

A later record for the same id wins. When dead records (deletions plus
superseded puts) grow past a quarter of the live rows the log is compacted by
rewriting it from the in-memory chunk list.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from pathlib import Path

import msgpack

from vortexa.core.types import Chunk

logger = logging.getLogger(__name__)

LOG_FILE = "chunks.log"
# Compact once the file holds this many records per live row (see module docs).
_COMPACT_FACTOR = 1.25
_MIN_COMPACT_RECORDS = 1024


class ChunkLog:
    """Append-only storage for chunk rows."""

    def __init__(self, directory: Path | None = None) -> None:
        self._directory = Path(directory) if directory is not None else None
        # Records currently in the file (puts + deletes).
        self._records_on_disk = 0

    @property
    def path(self) -> Path | None:
        return None if self._directory is None else self._directory / LOG_FILE

    def _resolve(self, directory: Path | None) -> Path:
        target = directory if directory is not None else self._directory
        if target is None:
            raise ValueError("Either directory or a configured path is required")
        target = Path(target)
        target.mkdir(parents=True, exist_ok=True)
        self._directory = target
        return target / LOG_FILE

    # ------------------------------------------------------------------- read
    def read(self, directory: Path | None = None) -> list[tuple] | None:
        """Return every live chunk row in log order, or None when absent."""
        path = self._resolve(directory) if directory is not None else self.path
        if path is None or not path.exists():
            return None
        # An id can repeat (rewritten chunk, or deleted and re-added later), and
        # a dict keeps the last record per id in first-insertion order.
        rows: dict[str, tuple] = {}
        records = 0
        try:
            with open(path, "rb") as handle:
                # use_list=False hands back tuples, so no per-record conversion.
                for record in msgpack.Unpacker(handle, raw=False, use_list=False):
                    records += 1
                    if len(record) == 1:
                        rows.pop(record[0], None)
                    else:
                        rows[record[0]] = record
        except (OSError, ValueError):
            logger.debug("Failed to read chunk log at %s", path, exc_info=True)
            return None
        self._records_on_disk = records
        return list(rows.values())

    # ------------------------------------------------------------------ write
    def append(
        self,
        dirty_ids: Iterable[str],
        removed_ids: Iterable[str],
        chunk_ids: Sequence[str],
        chunks: Sequence[Chunk],
    ) -> None:
        """Append rows for *dirty_ids* and tombstones for *removed_ids*."""
        path = self._resolve(None)
        wanted = set(dirty_ids)
        removed = list(removed_ids)

        records: list[tuple] = []
        if wanted:
            for cid, chunk in zip(chunk_ids, chunks, strict=False):
                if cid in wanted:
                    records.append(
                        (
                            cid,
                            chunk.file_path,
                            chunk.content,
                            chunk.start_line,
                            chunk.end_line,
                            chunk.language,
                            chunk.chunk_hash,
                        )
                    )
        records.extend((cid,) for cid in removed)
        if not records:
            return

        packer = msgpack.Packer(use_bin_type=True)
        with open(path, "ab") as handle:
            for record in records:
                handle.write(packer.pack(record))
        self._records_on_disk += len(records)

        live = len(chunk_ids)
        if (
            live
            and self._records_on_disk > _MIN_COMPACT_RECORDS
            and self._records_on_disk > live * _COMPACT_FACTOR
        ):
            self.rewrite(chunk_ids, chunks)

    def rewrite(self, chunk_ids: Sequence[str], chunks: Sequence[Chunk]) -> None:
        """Rewrite the log with exactly the given rows (compaction)."""
        path = self._resolve(None)
        tmp = path.with_suffix(".tmp")
        packer = msgpack.Packer(use_bin_type=True)
        with open(tmp, "wb") as handle:
            for cid, chunk in zip(chunk_ids, chunks, strict=False):
                handle.write(
                    packer.pack(
                        (
                            cid,
                            chunk.file_path,
                            chunk.content,
                            chunk.start_line,
                            chunk.end_line,
                            chunk.language,
                            chunk.chunk_hash,
                        )
                    )
                )
        tmp.replace(path)
        self._records_on_disk = len(chunk_ids)

    def clear(self) -> None:
        """Delete the log file."""
        path = self.path
        if path is not None:
            path.unlink(missing_ok=True)
        self._records_on_disk = 0
