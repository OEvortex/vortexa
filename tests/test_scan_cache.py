"""Tests for the cached walk and the fast no-op path it enables."""

from __future__ import annotations

import os
import time
from pathlib import Path

from vortexa.core.indexer import CodebaseIndexer
from vortexa.storage.scan_cache import ScanCache
from vortexa.storage.walker import WalkStats, walk_entries

EXTENSIONS = (".py",)


def _age(root: Path, seconds: float = 5.0) -> None:
    """Backdate a tree, so its stamps fall outside the trust window.

    A cache is deliberately distrusted when the filesystem stamps are newer than
    the last scan (a write could share a timestamp tick with it), so tests that
    exercise reuse have to look like an older scan.
    """
    stamp = time.time() - seconds
    for path in sorted(root.rglob("*"), reverse=True):
        os.utime(path, (stamp, stamp))
    os.utime(root, (stamp, stamp))


def _repo(tmp_path: Path, files: int = 5) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    for i in range(files):
        (root / f"m{i}.py").write_text(f"def f{i}():\n    return {i}\n")
    return root


def test_cache_round_trips_the_walk(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    _age(root)
    stats = WalkStats()
    walked = list(walk_entries(root.resolve(), EXTENSIONS, stats))
    cache = ScanCache(tmp_path / "cache")
    cache.save(root.resolve(), EXTENSIONS, walked, stats)

    assert cache.load(root.resolve(), EXTENSIONS) == walked
    assert stats.dirs and stats.dirs[0][0] == str(root.resolve())


def test_cache_rejects_a_changed_extension_set(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    _age(root)
    stats = WalkStats()
    walked = list(walk_entries(root.resolve(), EXTENSIONS, stats))
    cache = ScanCache(tmp_path / "cache")
    cache.save(root.resolve(), EXTENSIONS, walked, stats)
    assert cache.load(root.resolve(), (".py", ".md")) is None


def test_cache_invalidates_when_a_file_is_added(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    _age(root)
    stats = WalkStats()
    walked = list(walk_entries(root.resolve(), EXTENSIONS, stats))
    cache = ScanCache(tmp_path / "cache")
    cache.save(root.resolve(), EXTENSIONS, walked, stats)

    time.sleep(0.01)
    (root / "new.py").write_text("x = 1\n")
    assert cache.load(root.resolve(), EXTENSIONS) is None


def test_cache_invalidates_when_an_ignore_file_changes(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    (root / ".gitignore").write_text("*.md\n")
    _age(root)
    stats = WalkStats()
    walked = list(walk_entries(root.resolve(), EXTENSIONS, stats))
    cache = ScanCache(tmp_path / "cache")
    cache.save(root.resolve(), EXTENSIONS, walked, stats)

    time.sleep(0.01)
    (root / ".gitignore").write_text("*.md\n*.py\n")
    assert cache.load(root.resolve(), EXTENSIONS) is None


def test_quick_no_op_avoids_loading_the_index(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    index_dir = tmp_path / "idx"
    CodebaseIndexer(root=root, index_dir=index_dir).index()

    indexer = CodebaseIndexer(root=root, index_dir=index_dir)
    stats = indexer.index()
    assert stats.up_to_date is True
    assert stats.indexed_files == 5
    assert stats.total_chunks > 0
    # The whole point: no chunk rows were parsed and no matrix was read.
    assert indexer._state_loaded is False


def test_content_edit_is_still_detected(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    index_dir = tmp_path / "idx"
    first = CodebaseIndexer(root=root, index_dir=index_dir)
    first.index()
    before = {chunk.file_path: chunk.content for chunk in first.chunks}

    time.sleep(0.01)
    (root / "m2.py").write_text("def rewritten():\n    return 'brand new body'\n")

    second = CodebaseIndexer(root=root, index_dir=index_dir)
    stats = second.index()
    assert stats.up_to_date is False
    after = {chunk.file_path: chunk.content for chunk in second.chunks}
    assert after["m2.py"] != before["m2.py"]
    assert "brand new body" in after["m2.py"]


def test_added_and_removed_files_are_detected(tmp_path: Path) -> None:
    root = _repo(tmp_path, files=3)
    index_dir = tmp_path / "idx"
    CodebaseIndexer(root=root, index_dir=index_dir).index()

    time.sleep(0.01)
    (root / "m1.py").unlink()
    (root / "fresh.py").write_text("def fresh():\n    return 1\n")

    indexer = CodebaseIndexer(root=root, index_dir=index_dir)
    stats = indexer.index()
    paths = {chunk.file_path for chunk in indexer.chunks}
    assert stats.up_to_date is False
    assert "fresh.py" in paths and "m1.py" not in paths


def test_bits_change_forces_a_reload(tmp_path: Path, monkeypatch) -> None:
    root = _repo(tmp_path, files=3)
    index_dir = tmp_path / "idx"
    monkeypatch.setenv("VORTEXA_VECTOR_BITS", "8")
    CodebaseIndexer(root=root, index_dir=index_dir).index()

    monkeypatch.setenv("VORTEXA_VECTOR_BITS", "4")
    indexer = CodebaseIndexer(root=root, index_dir=index_dir)
    indexer.index()
    assert (index_dir / "vectors.bin").read_bytes()[:4] == b"VTV4"
