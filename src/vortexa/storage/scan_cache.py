"""Cached directory walk, so a no-op scan costs stats instead of a tree walk.

A walk of a large tree is dominated by ``scandir`` plus one gitignore decision
per entry: 277 ms for 1,782 files in a real repository here, and it grows with
the size of the tree even when nothing changed. Almost all of that work repeats
the previous run's answer.

The cache stores the file list the walk produced, together with everything the
result depends on:

* every visited directory and its modification time — adding, removing or
  renaming an entry updates it, which is exactly what can change a walk;
* every ignore file that was read, with its size and modification time.

Reusing the list is then a stat per directory instead of a ``scandir`` plus
pattern matching per entry, so an unchanged tree costs a few microseconds per
directory. Anything suspicious invalidates the whole cache and the walk runs
again: a changed ignore file, a missing directory, or a modification time
inside the trust window of the previous scan (where the filesystem clock could
still collapse two events into one stamp).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from pathlib import Path

import msgpack

from vortexa.storage.walker import WalkStats

logger = logging.getLogger(__name__)

SCAN_CACHE_FILE = "scan_cache.msgpack"
_VERSION = 1
# Modification times newer than this before the validating run cannot be
# trusted: the write may have landed in the same timestamp tick as the scan.
_TRUST_MARGIN_NS = 2_000_000_000


class ScanCache:
    """Persist and validate one repository's file list."""

    def __init__(self, directory: Path | None = None) -> None:
        self.path = Path(directory) / SCAN_CACHE_FILE if directory is not None else None

    def save(
        self,
        root: Path,
        extensions: Sequence[str],
        files: Sequence[tuple[str, str]],
        stats: WalkStats,
    ) -> None:
        """Write the walk result and the stamps needed to validate it."""
        if self.path is None:
            return
        payload = msgpack.packb(
            (
                _VERSION,
                str(root),
                list(extensions),
                stats.dirs,
                stats.ignore_files,
                files,
            ),
            use_bin_type=True,
        )
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_bytes(payload)
            tmp.replace(self.path)
        except OSError:  # pragma: no cover - a cache miss is not an error
            logger.debug("Could not write the scan cache", exc_info=True)

    def load(self, root: Path, extensions: Sequence[str]) -> list[tuple[str, str]] | None:
        """Return the cached file list, or None when it must be rebuilt."""
        if self.path is None or not self.path.exists():
            return None
        try:
            record = msgpack.unpackb(self.path.read_bytes(), raw=False, use_list=False)
        except (OSError, ValueError):
            logger.debug("Unreadable scan cache", exc_info=True)
            return None
        if len(record) != 6 or record[0] != _VERSION:
            return None
        _, root_str, cached_extensions, dirs, ignore_files, files = record
        if root_str != str(root) or list(cached_extensions) != list(extensions):
            return None

        margin = time.time_ns() - _TRUST_MARGIN_NS
        for path_str, size, mtime_ns in ignore_files:
            try:
                info = Path(path_str).stat()
            except OSError:
                return None
            if info.st_size != size or info.st_mtime_ns != mtime_ns or mtime_ns >= margin:
                return None

        for dir_str, mtime_ns in dirs:
            try:
                current = Path(dir_str).stat().st_mtime_ns
            except OSError:
                return None
            if current != mtime_ns or mtime_ns >= margin:
                return None

        return [(rel, abs_path) for rel, abs_path in files]

    def clear(self) -> None:
        """Delete the cache file, if any."""
        if self.path is not None:
            self.path.unlink(missing_ok=True)
