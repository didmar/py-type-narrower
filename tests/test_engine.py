from pathlib import Path

from py_type_narrower.config import NarrowerConfig
from py_type_narrower.engine import RunOptions, analyze_paths
from py_type_narrower.models import RuleCode


def test_multipass_fixpoint_propagates_literal_narrowing(tmp_path: Path) -> None:
    mod = tmp_path / "pipeline.py"
    mod.write_text(
        """
def _inner(mode: str) -> int:
    return len(mode)

def _outer(mode: str) -> int:
    return _inner(mode)

def main() -> None:
    _outer("fast")
    _outer("safe")
    _outer("fast")
""",
        encoding="utf-8",
    )
    cfg = NarrowerConfig(max_tier=2, max_passes=3, closed_world=True)
    result = analyze_paths(
        [mod],
        project_root=tmp_path,
        config=cfg,
        options=RunOptions(apply_fixes=True, unsafe_fixes=True),
    )
    assert result.passes_run >= 2
    rewritten = mod.read_text(encoding="utf-8")
    assert 'def _outer(mode: Literal["fast", "safe"]) -> int:' in rewritten
    assert 'def _inner(mode: Literal["fast", "safe"]) -> int:' in rewritten


def test_tier2_indexes_project_root_while_reporting_only_target_paths(tmp_path: Path) -> None:
    target = tmp_path / "target.py"
    target.write_text(
        """
def render(mode: str, label: str | None = None) -> int:
    return len(mode) + (len(label) if label else 0)
""",
        encoding="utf-8",
    )
    caller = tmp_path / "caller.py"
    caller.write_text(
        """
from target import render

def _caller_only_issue(x: str) -> str | None:
    return x

def run() -> None:
    render("fast", None)
    render("safe", "ok")
    render("fast", "ok")
""",
        encoding="utf-8",
    )

    cfg = NarrowerConfig(max_tier=2, closed_world=True)
    result = analyze_paths([target], project_root=tmp_path, config=cfg)

    # Only target.py candidates are reported (not caller.py's _caller_only_issue)
    assert all(c.file.resolve() == target.resolve() for c in result.candidates)
    # Cross-file callers in caller.py power NT201 for `mode`...
    nt201 = [c for c in result.candidates if c.code == RuleCode.NT201]
    assert len(nt201) == 1
    assert nt201[0].target_name == "mode"
    assert nt201[0].suggested_type == 'Literal["fast", "safe"]'
    # ...and prevent a false NT202 for `label` because caller.py passes None!
    assert not [c for c in result.candidates if c.code == RuleCode.NT202]
