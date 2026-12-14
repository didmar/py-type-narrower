"""Shared helpers for running rules on code snippets."""

from pathlib import Path

from py_type_narrower.config import NarrowerConfig
from py_type_narrower.indexer import index_files
from py_type_narrower.models import NarrowingCandidate
from py_type_narrower.rules import run_rules


def analyze_snippet(
    tmp_path: Path, code: str, config: NarrowerConfig | None = None
) -> list[NarrowingCandidate]:
    """Run Tier 1 rules (or `config`) on `code` written to `sample.py`."""
    file_path = tmp_path / "sample.py"
    file_path.write_text(code, encoding="utf-8")
    cfg = config or NarrowerConfig(max_tier=1)
    index = index_files([file_path], project_root=tmp_path)
    return run_rules(index, cfg)


def run_on_code(
    tmp_path: Path,
    code: str,
    *,
    max_tier: int = 2,
    max_literals: int = 8,
    closed_world: bool = False,
) -> list[NarrowingCandidate]:
    """Run rules up to `max_tier` on `code` written to `mod.py`."""
    mod = tmp_path / "mod.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cfg = NarrowerConfig(max_tier=max_tier, max_literals=max_literals, closed_world=closed_world)
    return run_rules(index, cfg)
