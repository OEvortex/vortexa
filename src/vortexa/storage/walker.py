"""File discovery with .gitignore support.

The walker is on the hot path of every index run, so it is written to avoid
per-file work wherever the outcome is already known:

* directory entries come from ``os.scandir`` (no extra ``stat`` calls),
* the built-in ignored directory names are matched with a set lookup,
* ignore files are applied with one ``check_file`` call per spec instead of a
  Python loop over every pattern, and
* the "does a non-ignoring pattern with a file suffix match?" rule is only
  evaluated for files whose extension is not already wanted.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pathspec import GitIgnoreSpec


@dataclass
class IgnoreSpec:
    base: Path
    spec: GitIgnoreSpec
    base_str: str = field(default="")
    # (pattern, names-a-file) for every "!pattern" line. Only these can make
    # the walker yield a file whose extension is not wanted.
    negations: tuple[tuple[object, bool], ...] = field(default=())

    def __post_init__(self) -> None:
        if not self.base_str:
            self.base_str = self.base.as_posix()
        if not self.negations:
            self.negations = tuple(
                (
                    pattern,
                    bool(
                        isinstance(pattern.pattern, str)
                        and os.path.splitext(pattern.pattern.rstrip("/"))[1]
                    ),
                )
                for pattern in self.spec.patterns
                if pattern.include is False
            )


_DEFAULT_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git/",
        ".hg/",
        ".svn/",
        "__pycache__/",
        "node_modules/",
        ".venv/",
        "venv/",
        ".tox/",
        ".mypy_cache/",
        ".pytest_cache/",
        ".ruff_cache/",
        ".cache/",
        ".semble/",
        ".next/",
        "dist/",
        "build/",
        ".eggs/",
    }
)

# Default patterns that name a directory can be handled with a basename set
# lookup; anything else still has to go through pathspec.
_DEFAULT_DIR_NAMES: frozenset[str] = frozenset(
    pattern.rstrip("/") for pattern in _DEFAULT_IGNORED_DIRS if pattern.endswith("/")
)
_DEFAULT_OTHER_PATTERNS: tuple[str, ...] = tuple(
    sorted(pattern for pattern in _DEFAULT_IGNORED_DIRS if not pattern.endswith("/"))
)


_IGNORE_FILES: tuple[str, ...] = (".gitignore", ".indexignore")


def _load_ignore_for_dir(directory: Path) -> GitIgnoreSpec | None:
    """Load gitignore and .indexignore for a directory."""
    lines: list[str] = []
    for name in _IGNORE_FILES:
        ignore_file = directory / name
        try:
            if ignore_file.is_file():
                lines.extend(
                    ignore_file.read_text(encoding="utf-8", errors="ignore").splitlines()
                )
        except OSError:
            continue
    return _spec_from_lines(lines)


def _load_ignore_from_entries(entries: Sequence[os.DirEntry]) -> GitIgnoreSpec | None:
    """Load a directory's ignore file from an existing ``scandir`` listing.

    The entries are already sorted by name, so ``.gitignore`` is read before
    ``.indexignore`` just like :func:`_load_ignore_for_dir`. Using the listing
    avoids two extra ``stat`` calls per directory.
    """
    lines: list[str] = []
    for entry in entries:
        if entry.name not in _IGNORE_FILES:
            continue
        try:
            if entry.is_file():
                with open(entry.path, encoding="utf-8", errors="ignore") as handle:
                    lines.extend(handle.read().splitlines())
        except OSError:
            continue
    return _spec_from_lines(lines)


def _spec_from_lines(lines: list[str]) -> GitIgnoreSpec | None:
    if lines:
        return GitIgnoreSpec.from_lines(lines)
    return None


def _find_repo_root(root: Path) -> Path | None:
    """Walk upward from *root* looking for a directory containing ``.git``.

    Returns the git repository root, or ``None`` when *root* is not inside a
    git repository.
    """
    current = root
    while True:
        if (current / ".git").exists():
            return current
        if current.parent == current:
            return None
        current = current.parent


def _ancestor_specs(root: Path, repo_root: Path) -> list[IgnoreSpec]:
    """Build ignore specs for ignore files between the repo root and *root*.

    Git applies a repository's root ``.gitignore`` to every subdirectory, so
    indexing a subdirectory must still honour the ancestor ignore patterns.
    Specs are ordered outermost first: closer-to-root files come later and
    therefore take precedence, matching git's last-match-wins semantics.
    """
    specs: list[IgnoreSpec] = []

    info_exclude = repo_root / ".git" / "info" / "exclude"
    try:
        if info_exclude.is_file():
            lines = info_exclude.read_text(encoding="utf-8", errors="ignore").splitlines()
            if lines:
                specs.append(IgnoreSpec(base=repo_root, spec=GitIgnoreSpec.from_lines(lines)))
    except OSError:
        pass

    directories: list[Path] = []
    current = repo_root
    while current != root:
        directories.append(current)
        if current.parent == current:
            break
        current = current.parent
    directories.reverse()

    for directory in directories:
        spec = _load_ignore_for_dir(directory)
        if spec is not None:
            specs.append(IgnoreSpec(base=directory, spec=spec))
    return specs


def _relative_posix(path_str: str, base_str: str) -> str | None:
    """Return *path_str* relative to *base_str* without building Path objects."""
    if path_str == base_str:
        return ""
    prefix = base_str if base_str.endswith("/") else base_str + "/"
    if path_str.startswith(prefix):
        return path_str[len(prefix) :]
    return None


def _can_reinclude_default_dirs(specs: Sequence[IgnoreSpec]) -> bool:
    """True when a negation pattern in *specs* could un-ignore a default dir."""
    if not _DEFAULT_DIR_NAMES:
        return False
    negations = [
        pattern
        for ignore_spec in specs
        for pattern in ignore_spec.spec.patterns
        # In a GitIgnoreSpec, include=False marks a negation ("!pattern").
        if pattern.include is False
    ]
    for pattern in negations:
        for name in _DEFAULT_DIR_NAMES:
            if pattern.match_file(name) is not None:
                return True
            if pattern.match_file(name + "/") is not None:
                return True
    return False


@dataclass
class WalkStats:
    """What the walk touched, so a later run can tell whether it changed.

    Every visited directory is recorded with its modification time: adding,
    removing or renaming an entry updates it, which is exactly the set of events
    that can change the result of a walk. Together with the ignore files that
    were read, this is enough to reuse a cached file list instead of walking
    the tree again.
    """

    dirs: list[tuple[str, int]] = field(default_factory=list)
    ignore_files: list[tuple[str, int, int]] = field(default_factory=list)


def walk_files(root: Path, extensions: Sequence[str]) -> Iterator[Path]:
    """Yield files under root matching extensions, skipping ignored paths.

    Directories matching DEFAULT_IGNORED_DIRS are always skipped.
    If the root contains a .gitignore, its patterns are also honoured.
    When *root* sits inside a git repository, the repository root's
    ``.gitignore`` and ``.git/info/exclude`` apply to it as well, so indexing a
    subdirectory respects the same ignore rules as git.

    :param root: Root directory to walk.
    :param extensions: List of file extensions to match.
    :yield: Path to each file under root matching the criteria.
    """
    for _relative, path_str in walk_entries(root, extensions):
        yield Path(path_str)


def walk_entries(
    root: Path,
    extensions: Sequence[str],
    stats: WalkStats | None = None,
) -> Iterator[tuple[str, str]]:
    """Yield ``(path relative to root, absolute path)`` for every matching file.

    Both values are POSIX strings: callers that only need to report or open the
    file can skip building (and relativising) ``Path`` objects, which is the
    single most expensive part of a scan on large trees.

    :param root: Root directory to walk.
    :param extensions: List of file extensions to match.
    :param stats: Optional recorder for the directories and ignore files the
        walk read, used to validate a cached scan later.
    :yield: ``(relative path, absolute path)`` for each file.
    """
    root = root.resolve()
    root_str = root.as_posix()
    extensions_set = frozenset(extension.lower() for extension in extensions)

    user_specs: list[IgnoreSpec] = []
    repo_root = _find_repo_root(root)
    if repo_root is not None:
        user_specs.extend(_ancestor_specs(root, repo_root))

    # When no negation can re-include a default directory, its membership test
    # becomes a set lookup on the entry name instead of a pattern match.
    skip_default_dirs = not _can_reinclude_default_dirs(user_specs)
    default_patterns = _DEFAULT_OTHER_PATTERNS
    if not skip_default_dirs:
        default_patterns = tuple(sorted(_DEFAULT_IGNORED_DIRS))

    specs: list[IgnoreSpec] = []
    if default_patterns:
        specs.append(
            IgnoreSpec(
                base=root,
                spec=GitIgnoreSpec.from_lines(default_patterns, backend="simple"),
            )
        )
    specs.extend(user_specs)

    recorder = stats if stats is not None else WalkStats()
    yield from _walk(root_str, "", specs, extensions_set, skip_default_dirs, recorder)


def _is_ignored(path_str: str, is_dir: bool, specs: Sequence[IgnoreSpec]) -> bool:
    """Apply every ignore spec to a path, last match winning (git semantics)."""
    if is_dir:
        return _is_ignored_dir(path_str, specs)

    ignored = False
    for ignore_spec in specs:
        relative = _relative_posix(path_str, ignore_spec.base_str)
        if relative is None:
            continue
        result = ignore_spec.spec.check_file(relative)
        if result.include is not None:
            ignored = bool(result.include)
    return ignored


def _is_ignored_dir(path_str: str, specs: Sequence[IgnoreSpec]) -> bool:
    """Directory variant of :func:`_is_ignored`.

    pathspec's ``check_file`` applies directory-specific matching that differs
    from the per-pattern result for patterns like ``*`` combined with
    ``!*.*``, so directories are matched pattern by pattern to keep git's
    last-match-wins rule.
    """
    ignored = False
    for ignore_spec in specs:
        relative = _relative_posix(path_str, ignore_spec.base_str)
        if relative is None:
            continue
        relative_str = f"{relative}/"
        for pattern in ignore_spec.spec.patterns:
            if pattern.include is None:
                continue
            if pattern.match_file(relative_str) is not None:
                ignored = pattern.include
    return ignored


def _has_file_pattern(path_str: str, specs: Sequence[IgnoreSpec]) -> bool:
    """The legacy "found" rule: the last matching pattern names a file.

    A negated pattern that carries a file suffix (``!sub/keep.py``) makes the
    walker yield the file even when its extension is not in ``extensions``.
    Only negations can be the last match here — a matching include pattern
    would have ignored the file — so the per-pattern scan is limited to them,
    and it is skipped entirely for specs without negations.
    """
    found = False
    for ignore_spec in specs:
        if not ignore_spec.negations:
            continue
        relative = _relative_posix(path_str, ignore_spec.base_str)
        if relative is None:
            continue
        for pattern, has_suffix in ignore_spec.negations:
            if pattern.match_file(relative) is not None:
                found = has_suffix
    return found


def _walk(
    directory_str: str,
    relative_prefix: str,
    inherited_specs: list[IgnoreSpec],
    extensions: frozenset[str],
    skip_default_dirs: bool,
    stats: WalkStats,
) -> Iterator[tuple[str, str]]:
    """Recursive function for walking files under a directory.

    Works on POSIX strings so no ``Path`` objects are built per entry.
    """
    try:
        entries = sorted(os.scandir(directory_str), key=lambda entry: entry.name)
        stamp = os.stat(directory_str).st_mtime_ns
    except (OSError, ValueError):
        return
    stats.dirs.append((directory_str, stamp))

    spec = _load_ignore_from_entries(entries)
    if spec is not None:
        for ignore_name in _IGNORE_FILES:
            ignore_path = f"{directory_str}/{ignore_name}"
            try:
                info = os.stat(ignore_path)
            except OSError:
                continue
            stats.ignore_files.append((ignore_path, info.st_size, info.st_mtime_ns))
    if spec is not None:
        inherited_specs = [
            *inherited_specs,
            IgnoreSpec(base=Path(directory_str), spec=spec),
        ]
        # A nested .gitignore may re-include a default-ignored directory.
        if skip_default_dirs and _can_reinclude_default_dirs(
            [IgnoreSpec(Path(directory_str), spec)]
        ):
            skip_default_dirs = False

    for entry in entries:
        try:
            if entry.is_symlink():
                continue
            is_dir = entry.is_dir(follow_symlinks=False)
        except OSError:
            continue

        name = entry.name
        if is_dir and skip_default_dirs and name in _DEFAULT_DIR_NAMES:
            continue

        path_str = f"{directory_str}/{name}"
        if _is_ignored(path_str, is_dir, inherited_specs):
            continue

        relative = f"{relative_prefix}/{name}" if relative_prefix else name
        if is_dir:
            yield from _walk(
                entry.path, relative, inherited_specs, extensions, skip_default_dirs, stats
            )
            continue

        try:
            if not entry.is_file(follow_symlinks=False):
                continue
        except OSError:
            continue

        suffix = os.path.splitext(name)[1].lower()
        if suffix in extensions or _has_file_pattern(path_str, inherited_specs):
            yield relative, entry.path
