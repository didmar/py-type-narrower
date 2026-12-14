"""Property: `fix` output always parses, and a second `fix` run changes nothing."""

from __future__ import annotations

import ast
import tempfile
from pathlib import Path

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from py_type_narrower.config import NarrowerConfig
from py_type_narrower.engine import RunOptions, analyze_paths

# One trigger per rule family; `{n}` keeps names unique when snippets are combined.
_SNIPPETS: dict[str, str] = {
    "NT101": """
def _mode{n}(mode: str) -> int:
    if mode == "fast":
        return 1
    elif mode == "slow":
        return 2
    else:
        raise ValueError(mode)
""",
    "NT102": """
def _inc{n}(x: int) -> int | None:
    return x + 1
""",
    "NT103": """
def _color{n}(flag: bool) -> str:
    if flag:
        return "red"
    return "blue"
""",
    "NT104": """
class _Holder{n}:
    def __init__(self) -> None:
        self._state: str = "idle"

    def start(self) -> None:
        self._state = "running"
""",
    "NT105": """
def _num{n}(flag: bool) -> int | str | None:
    if flag:
        return 1
    return None
""",
    "NT106": """
def _pair{n}(a: int) -> tuple[object, ...]:
    return ((a, a), "tag")
""",
    "NT108": """
from typing import Any

def _label{n}(name: str) -> Any:
    return f"label:{{name}}"
""",
    "NT109": """
def _counts{n}() -> dict[str, int]:
    return {{"ok": 1, "err": 0}}
""",
    "NT110": """
def _guard{n}(x: object) -> str:
    if not isinstance(x, (int, str)):
        raise TypeError(type(x))
    return str(x)
""",
    "NT111": """
from typing import Any

def _ids{n}() -> list[Any]:
    return [1, 2, 3]
""",
    "NT112": """
def _fail{n}(msg: str) -> None:
    raise RuntimeError(msg)
""",
    "NT201": """
def _env{n}(env: str) -> str:
    return env

_env{n}("prod")
_env{n}("dev")
""",
    "NT202": """
def _len{n}(s: str | None) -> int:
    return len(s or "")

_len{n}("a")
""",
    "NT205": """
def _flag{n}(*, verbose: bool) -> bool:
    return verbose

_flag{n}(verbose=True)
_flag{n}(verbose=True)
""",
    "NT207": """
from typing import Any

class _Item{n}: ...

def _take{n}(val: Any) -> None: ...

_take{n}(_Item{n}())
""",
}


def _fix(path: Path, config: NarrowerConfig) -> str:
    analyze_paths(
        [path],
        project_root=path.parent,
        config=config,
        options=RunOptions(apply_fixes=True, unsafe_fixes=True),
    )
    return path.read_text(encoding="utf-8")


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    picks=st.lists(st.sampled_from(sorted(_SNIPPETS)), min_size=1, max_size=6),
    closed_world=st.booleans(),
)
def test_fix_output_parses_and_is_idempotent(picks: list[str], *, closed_world: bool) -> None:
    source = "".join(_SNIPPETS[rule].format(n=i) for i, rule in enumerate(picks))
    # Narrowings chain (NT202 `str | None` -> `str`, then NT201 -> `Literal`), so run to a fixpoint.
    config = NarrowerConfig(max_tier=2, closed_world=closed_world, verify=False, max_passes=5)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "mod.py"
        path.write_text(source, encoding="utf-8")

        first = _fix(path, config)
        ast.parse(first)
        second = _fix(path, config)

    assert second == first, f"second fix changed the output for {picks}"


def test_every_snippet_triggers_a_fix() -> None:
    """Guard against snippets silently going stale and the property testing nothing."""
    config = NarrowerConfig(max_tier=2, closed_world=True, verify=False)
    with tempfile.TemporaryDirectory() as tmp:
        stale = []
        for rule, template in _SNIPPETS.items():
            path = Path(tmp) / f"{rule.lower()}.py"
            source = template.format(n=0)
            path.write_text(source, encoding="utf-8")
            if _fix(path, config) == source:
                stale.append(rule)
    assert stale == []
