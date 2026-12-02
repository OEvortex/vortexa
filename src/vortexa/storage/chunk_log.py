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
import os
from collections.abc import Iterable, Sequence
from pathlib import Path

import msgpack

from vortexa.core.types import Chunk

logger = logging.getLogger(__name__)

LOG_FILE = "chunks.log"
# Compact once the file holds this many records per live row (see module docs).
_COMPACT_FACTOR = 1.25
_MIN_COMPACT_RECORDS = 1024

# The log is zstd-compressed by default: lossless, and 4.5x smaller (17.1 MB ->
# 3.8 MB on a 9.5k-chunk tree) for ~30 ms of extra load time. Override with
# VORTEXA_COMPRESS_CHUNKS=none|lz4|zstd.
_CODEC_ENV = "VORTEXA_COMPRESS_CHUNKS"
_DEFAULT_CODEC = "zstd"
_LOG_MAGIC = b"VTCL"
_CODECS: dict[int, str | None] = {0: None, 1: "lz4", 2: "zstd"}


def _codec_available(codec: str | None) -> bool:
    if codec is None:
        return True
    try:
        if codec == "lz4":
            import lz4.frame  # noqa: F401
        else:
            import zstandard  # noqa: F401
    except ImportError:
        return False
    return True


def compress_codec() -> str | None:
    """Return the log compression codec to *write* new files with.

    Defaults to zstd; ``VORTEXA_COMPRESS_CHUNKS=none`` turns compression off.
    Falls back to no compression when the codec module is not installed.
    """
    choice = os.environ.get(_CODEC_ENV, _DEFAULT_CODEC).strip().lower()
    if choice in ("none", "off", "0", "false"):
        return None
    codec = choice if choice in ("lz4", "zstd") else _DEFAULT_CODEC
    if not _codec_available(codec):
        logger.debug("%s not installed: storing the chunk log uncompressed", codec)
        return None
    return codec


def _stream(handle: object, codec: str | None) -> object:
    """Wrap a file object in the decompressor for *codec* (or pass it through)."""
    if codec == "lz4":
        import lz4.frame

        return lz4.frame.open(handle)  # type: ignore[arg-type]
    if codec == "zstd":
        import zstandard

        return zstandard.ZstdDecompressor().stream_reader(
            handle, read_across_frames=True  # type: ignore[arg-type]
        )
    return handle


def _compress(payload: bytes, codec: str | None) -> bytes:
    if codec == "lz4":
        import lz4.frame

        return lz4.frame.compress(payload)
    if codec == "zstd":
        import zstandard

        return zstandard.ZstdCompressor(level=3).compress(payload)
    return payload


def _decompress(payload: bytes, codec: str | None) -> bytes:
    if codec == "lz4":
        import lz4.frame

        return lz4.frame.decompress(payload)
    if codec == "zstd":
        import zstandard

        return zstandard.ZstdDecompressor().decompress(payload)
    return payload


class ChunkLog:
    """Append-only storage for chunk rows."""

    def __init__(self, directory: Path | None = None) -> None:
        self._directory = Path(directory) if directory is not None else None
        # Records currently in the file (puts + deletes).
        self._records_on_disk = 0

    @property
    def path(self) -> Path | None:
        return None if self._directory is None else self._directory / LOG_FILE

    @staticmethod
    def stored_codec(path: Path) -> tuple[bool, str | None]:
        """Return ``(has_header, codec)`` for an existing log file."""
        try:
            with open(path, "rb") as handle:
                head = handle.read(len(_LOG_MAGIC) + 1)
        except OSError:
            return (False, None)
        if head[: len(_LOG_MAGIC)] != _LOG_MAGIC:
            return (False, None)  # legacy uncompressed log, no header
        return (True, _CODECS.get(head[-1]))

    def codec_outdated(self, path: Path | None = None) -> bool:
        """True when the file on disk uses a different codec than configured."""
        target = path if path is not None else self.path
        if target is None or not Path(target).exists() or Path(target).stat().st_size == 0:
            return False
        has_header, stored = self.stored_codec(Path(target))
        return not has_header or stored != compress_codec()

    @staticmethod
    def _header(codec: str | None) -> bytes:
        code = next(key for key, value in _CODECS.items() if value == codec)
        return _LOG_MAGIC + bytes([code])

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
                head = handle.read(len(_LOG_MAGIC) + 1)
                codec = None
                if head[: len(_LOG_MAGIC)] == _LOG_MAGIC:
                    codec = _CODECS.get(head[-1])
                else:
                    handle.seek(0)
                # Feed the parser in large blocks: it decodes in C and keeps the
                # partial tail, so the inflated log is never materialized whole.
                source = _stream(handle, codec)
                # use_list=False hands back tuples, so no per-record conversion.
                unpacker = msgpack.Unpacker(raw=False, use_list=False)
                while True:
                    block = source.read(1 << 20)
                    if not block:
                        break
                    unpacker.feed(block)
                    for record in unpacker:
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
        payload = b"".join(packer.pack(record) for record in records)
        if path.exists() and path.stat().st_size > 0:
            # An existing file keeps its own codec: concatenating frames of two
            # different codecs would be unreadable. A full rewrite switches.
            _, codec = self.stored_codec(path)
            with open(path, "ab") as handle:
                handle.write(_compress(payload, codec) if codec else payload)
        else:
            codec = compress_codec()
            with open(path, "ab") as handle:
                handle.write(self._header(codec))
                handle.write(_compress(payload, codec) if codec else payload)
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
        codec = compress_codec()
        packer = msgpack.Packer(use_bin_type=True)
        with open(tmp, "wb") as handle:
            handle.write(self._header(codec))
            payload = b"".join(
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
                for cid, chunk in zip(chunk_ids, chunks, strict=False)
            )
            handle.write(_compress(payload, codec) if codec else payload)
        tmp.replace(path)
        self._records_on_disk = len(chunk_ids)

    def clear(self) -> None:
        """Delete the log file."""
        path = self.path
        if path is not None:
            path.unlink(missing_ok=True)
        self._records_on_disk = 0
