"""File-stat fast path: unchanged files must not be re-read on every run."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

import numpy as np

import vortexa.core.indexer as indexer_module
from vortexa.core.indexer import CodebaseIndexer
from vortexa.interfaces.watcher import IndexWatcher


class FakeEmbedder:
    """Small deterministic embedder so tests never download a model."""

    dim = 32

    @property
    def memo_key(self) -> tuple:
        return ("FakeEmbedder",)

    def embed(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", text.lower()):
                vectors[row, hash(token) % self.dim] += 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-12)


def _write_repo(root: Path) -> None:
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "auth.py").write_text("def validate_jwt(token):\n    return token\n")
    (root / "pkg" / "parser.py").write_text("def parse_csv(path):\n    return path\n")
    (root / "pkg" / "cache.py").write_text("def cache_lookup(key):\n    return key\n")


def _indexer(root: Path, index_dir: Path) -> CodebaseIndexer:
    return CodebaseIndexer(root=root, model=FakeEmbedder(), index_dir=index_dir)


def _age_files(root: Path, timestamp: float | None = None) -> float:
    """Push file mtimes into the past so the trust window allows reuse."""
    old = time.time() - 60 if timestamp is None else timestamp
    for path in root.rglob("*.py"):
        os.utime(path, (old, old))
    return old


def test_unchanged_files_are_not_hashed_again(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "repo"
    _write_repo(root)
    old = _age_files(root)
    index_dir = tmp_path / "index"

    indexer = _indexer(root, index_dir)
    indexer.index()

    hashed: list[str] = []
    real_hash = indexer_module._file_hash

    def spy(path: Path) -> str:
        hashed.append(path.name)
        return real_hash(path)

    monkeypatch.setattr(indexer_module, "_file_hash", spy)

    # Modify one file so the run is not a no-op, then re-index.
    target = root / "pkg" / "parser.py"
    target.write_text("def parse_csv(path):\n    return path.strip()\n")
    os.utime(target, (old, old))
    indexer.index()
    monkeypatch.undo()

    assert hashed == ["parser.py"], hashed
    assert indexer.file_stats
    assert all(isinstance(key, tuple) and len(key) == 2 for key in indexer.file_stats.values())


def test_same_size_content_change_is_detected(tmp_path: Path) -> None:
    """A rewrite that keeps the size but changes the bytes must still re-index."""
    root = tmp_path / "repo"
    _write_repo(root)
    index_dir = tmp_path / "index"

    indexer = _indexer(root, index_dir)
    indexer.index()

    target = root / "pkg" / "auth.py"
    before = target.read_text()
    after = before.replace("validate_jwt", "validate_jwx")  # same length
    assert len(after) == len(before)
    target.write_text(after)

    stats = indexer.index()
    assert stats.changed_files == 1
    assert "pkg/auth.py" in {chunk.file_path for chunk in indexer.chunks}
    assert any("validate_jwx" in chunk.content for chunk in indexer.chunks)
    assert not any("validate_jwt" in chunk.content for chunk in indexer.chunks)


def test_recently_touched_files_are_rehashed(tmp_path: Path) -> None:
    """Freshly written files are not trusted, since mtimes can be restored."""
    root = tmp_path / "repo"
    _write_repo(root)
    index_dir = tmp_path / "index"

    indexer = _indexer(root, index_dir)
    indexer.index()

    # Immediately after a scan the stat matches but is inside the trust window.
    rel = "pkg/auth.py"
    stat_key = indexer.file_stats[rel]
    assert indexer.trusts_file_stat(rel, stat_key) is False

    # Once the file is old enough (and its stat has been recorded) it is trusted.
    old = _age_files(root)
    indexer.index()
    aged = (root / rel).stat()
    assert aged.st_mtime < old + 1
    assert indexer.trusts_file_stat(rel, (aged.st_size, aged.st_mtime_ns)) is True


def test_stats_survive_reload(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _write_repo(root)
    _age_files(root)
    index_dir = tmp_path / "index"
    _indexer(root, index_dir).index()

    reloaded = _indexer(root, index_dir)
    assert reloaded.load() is True
    assert reloaded._scan_wall_ns > 0
    rel = "pkg/cache.py"
    aged = (root / rel).stat()
    assert reloaded.trusts_file_stat(rel, (aged.st_size, aged.st_mtime_ns)) is True


def test_watcher_uses_stat_fast_path(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "repo"
    _write_repo(root)
    _age_files(root)
    index_dir = tmp_path / "index"
    indexer = _indexer(root, index_dir)
    indexer.index()

    hashed: list[str] = []
    real_hash = IndexWatcher._file_hash

    def spy(path: Path) -> str:
        hashed.append(path.name)
        return real_hash(path)

    monkeypatch.setattr(IndexWatcher, "_file_hash", staticmethod(spy))
    watcher = IndexWatcher(indexer)
    assert watcher._detect_changes() == set()
    assert hashed == []

    (root / "pkg" / "cache.py").write_text("def cache_lookup(k):\n    return None\n")
    assert watcher._detect_changes() == {"pkg/cache.py"}
    assert hashed == ["cache.py"]
