from pathlib import Path

from py_type_narrower.config import NarrowerConfig
from py_type_narrower.indexer import index_files
from py_type_narrower.models import RuleCode
from py_type_narrower.rules import run_rules
from py_type_narrower.rules.type_strings import all_type_tokens_visible


def test_builtin_and_visible_tokens_are_visible() -> None:
    assert all_type_tokens_visible("dict[str, Foo] | None", {"Foo"})


def test_unknown_token_is_not_visible() -> None:
    assert not all_type_tokens_visible("list[Bar]", {"Foo"})


def test_type_string_without_identifiers_is_not_visible() -> None:
    assert not all_type_tokens_visible("", set())
    assert not all_type_tokens_visible("...", set())


def test_nt105_and_nt204_handle_any_union_vars_and_default_none_hooks(tmp_path: Path) -> None:
    code = """from typing import Any

def default_hook() -> str | None:
    return None

def returns_any(val: Any, flag: bool) -> str | int:
    if flag:
        return "ok"
    return val

def _take_union(x: int | None) -> int:
    return x or 0

def caller(opt: int | None, dyn: Any) -> None:
    _take_union(None)
    _take_union(opt)
    returns_any(dyn, True)
"""
    mod = tmp_path / "edge.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=2))
    assert [c for c in cands if c.code in {RuleCode.NT105, RuleCode.NT204}] == []


def test_nt204_and_nt105_respect_type_aliases_numeric_tower_and_never_narrow_to_none(
    tmp_path: Path,
) -> None:
    code = """from typing import Literal

AlignMethod = Literal["top", "middle", "bottom"]

class Base:
    pass

class Sub(Base):
    pass

def _align(vertical: AlignMethod | None = None) -> str:
    return str(vertical)

def _progress(completed: float | None = None) -> float:
    return float(completed or 0)

def _only_none(opt: str | None = None) -> str:
    return opt or ""

def _ret_subclass(flag: bool) -> Base | int:
    if flag:
        return Sub()
    return 1

def caller() -> None:
    _align(None)
    _align("middle")
    _progress(None)
    _progress(42)
    _only_none(None)
    _only_none()
"""
    mod = tmp_path / "aliases.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=2, closed_world=True))
    assert [c for c in cands if c.code in {RuleCode.NT105, RuleCode.NT204}] == []
