"""Find Python files to index, apply excludes, and derive module names."""

from __future__ import annotations

import fnmatch
import logging
import os
from pathlib import Path, PurePosixPath

logger = logging.getLogger(__name__)


def discover_python_files(paths: list[Path], exclude: list[str]) -> list[Path]:
    """Recursively collect `.py` files from files/directories while pruning excluded subtrees."""
    plain_excludes, glob_excludes = _split_exclude_patterns(exclude)
    found: set[Path] = set()
    for raw_path in paths:
        path = raw_path.resolve()
        if path.is_file() and path.suffix == ".py":
            found.add(path)
        elif path.is_dir():
            for raw_root, dirnames, filenames in os.walk(path):
                root_dir = Path(raw_root)
                dirnames[:] = [
                    d
                    for d in dirnames
                    if not _is_dir_excluded(root_dir / d, path, plain_excludes, glob_excludes)
                ]
                for filename in filenames:
                    if not filename.endswith(".py"):
                        continue
                    py_file = root_dir / filename
                    if not _is_file_excluded(py_file, path, plain_excludes, glob_excludes):
                        found.add(py_file.resolve())
    return sorted(found)


def _split_exclude_patterns(exclude: list[str]) -> tuple[set[str], list[str]]:
    """Split exclude entries into exact component names and path/glob patterns."""
    plain: set[str] = set()
    globs: list[str] = []
    for raw in exclude:
        pat = raw.strip().rstrip("/")
        if not pat:
            continue
        if any(ch in pat for ch in ("/", "*", "?", "[")):
            globs.append(pat)
        else:
            plain.add(pat)
    return (plain, globs)


def _is_dir_excluded(
    dir_path: Path,
    base: Path,
    plain_excludes: set[str],
    glob_excludes: list[str],
) -> bool:
    """Return True if a directory should be pruned during recursive discovery."""
    name = dir_path.name
    if name in plain_excludes or (name.startswith(".") and name not in {".", ".."}):
        return True
    rel_posix = _relative_posix(dir_path, base)
    return _matches_glob_patterns(rel_posix, glob_excludes, is_dir=True)


def _is_file_excluded(
    file_path: Path,
    base: Path,
    plain_excludes: set[str],
    glob_excludes: list[str],
) -> bool:
    """Return True if a file matches any exact name or path/glob exclude pattern."""
    if file_path.name in plain_excludes:
        return True
    if not glob_excludes:
        return False
    rel_posix = _relative_posix(file_path, base)
    return _matches_glob_patterns(rel_posix, glob_excludes, is_dir=False)


def _relative_posix(path: Path, base: Path) -> str:
    """Return a POSIX-style path relative to `base` (or full POSIX path if outside `base`)."""
    try:
        return path.relative_to(base).as_posix()
    except ValueError:
        return path.as_posix()


def _matches_glob_patterns(rel_posix: str, glob_excludes: list[str], *, is_dir: bool) -> bool:
    """Return True if `rel_posix` matches any glob or relative-path exclude pattern."""
    pure = PurePosixPath(rel_posix)
    for pat in glob_excludes:
        if pat.endswith("/**"):
            prefix = pat[:-3].rstrip("/")
            if rel_posix == prefix or rel_posix.startswith(prefix + "/"):
                return True
        if fnmatch.fnmatch(rel_posix, pat) or pure.match(pat):
            return True
        if is_dir and (rel_posix == pat or fnmatch.fnmatch(f"{rel_posix}/", pat)):
            return True
    return False


def read_source(path: Path, overrides: dict[Path, str] | None) -> str | None:
    """Read source text from overrides or disk."""
    resolved = path.resolve()
    if overrides is not None:
        if resolved in overrides:
            return overrides[resolved]
        if path in overrides:
            return overrides[path]
    try:
        return resolved.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("Skipping unreadable file %s: %s", path, exc)
        return None


def is_test_path(path: Path) -> bool:
    """Return True if a file path appears to be a test module."""
    name = path.name
    if name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py":
        return True
    return any(part in {"tests", "test"} for part in path.parts)


def compute_module_name(path: Path, project_root: Path) -> str:
    """Compute a dotted Python module name relative to project_root (stripping src/)."""
    resolved = path.resolve()
    root = project_root.resolve()
    try:
        rel = resolved.relative_to(root)
    except ValueError:
        rel = Path(resolved.name)

    parts = list(rel.parts)
    if parts and parts[0] == "src" and len(parts) > 1:
        parts = parts[1:]
    if parts and parts[-1] == "__init__.py":
        parts = parts[:-1]
    elif parts:
        parts[-1] = Path(parts[-1]).stem
    return ".".join(parts) if parts else resolved.stem
