from pathlib import Path

from py_type_narrower.config import NarrowerConfig
from py_type_narrower.indexer import index_files
from py_type_narrower.models import RuleCode
from py_type_narrower.rewriter import rewrite_module_source
from py_type_narrower.rules import run_rules
from tests.helpers import run_on_code


def test_nt203_dataclass_and_namedtuple_field_narrowing(tmp_path: Path) -> None:
    code = """from dataclasses import dataclass
from typing import NamedTuple

@dataclass
class Violation:
    code: str
    lineno: int
    note: str | None = None

class Event(NamedTuple):
    kind: str
    payload: int

def produce() -> None:
    Violation("TDP001", 10, "msg")
    Violation(code="TDP001", lineno=20, note="other")
    Event("click", 1)
    Event("scroll", 2)
"""
    mod = tmp_path / "types_mod.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=2, closed_world=True))
    nt203 = {
        (c.symbol.rsplit(".", maxsplit=1)[-1], c.target_name): c
        for c in cands
        if c.code == RuleCode.NT203
    }

    assert ("Violation", "code") in nt203
    assert nt203[("Violation", "code")].suggested_type == 'Literal["TDP001"]'
    assert nt203[("Violation", "code")].is_single_constant is True

    assert ("Violation", "note") in nt203
    assert nt203[("Violation", "note")].suggested_type == "str"
    assert nt203[("Violation", "note")].drop_none_default is True

    assert ("Event", "kind") in nt203
    assert nt203[("Event", "kind")].suggested_type == 'Literal["click", "scroll"]'

    rewritten = rewrite_module_source(code, list(nt203.values()))
    assert '    code: Literal["TDP001"]\n' in rewritten
    assert "    note: str\n" in rewritten
    assert '    kind: Literal["click", "scroll"]\n' in rewritten
    assert "from typing import NamedTuple, Literal" in rewritten


def test_nt203_respects_attribute_reassignment_and_subclasses(tmp_path: Path) -> None:
    code = """from dataclasses import dataclass

@dataclass
class Base:
    tag: str

@dataclass
class Child(Base):
    extra: int

@dataclass
class Mutable:
    mode: str

def run(dynamic: str) -> None:
    Base("a")
    Base("a")
    m = Mutable("fast")
    m.mode = dynamic
"""
    mod = tmp_path / "mut.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=2, closed_world=True))
    assert [c for c in cands if c.code == RuleCode.NT203] == []


def test_nt203_extends_to_attrs_pydantic_and_typeddict(tmp_path: Path) -> None:
    code = """from typing import NotRequired, TypedDict

import attrs
from pydantic import BaseModel, Field

@attrs.define
class JobSpec:
    kind: str
    note: str | None = None

class ApiConfig(BaseModel):
    env: str
    token: str | None = Field(default=None)

class Payload(TypedDict):
    action: str
    version: NotRequired[int]
    extra: NotRequired[str]

def make_payload() -> Payload:
    return {"action": "create", "version": 1, "extra": "x"}

def produce() -> None:
    JobSpec("sync", "ok")
    JobSpec("async", "done")
    ApiConfig(env="prod", token="abc")
    ApiConfig(env="staging", token="def")
    p: Payload = {"action": "update", "version": 2}
    _ = p
"""
    mod = tmp_path / "models_ext.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=2, closed_world=True))
    nt203 = {
        (c.symbol.rsplit(".", maxsplit=1)[-1], c.target_name): c
        for c in cands
        if c.code == RuleCode.NT203
    }

    assert nt203[("JobSpec", "kind")].suggested_type == 'Literal["async", "sync"]'
    assert nt203[("JobSpec", "note")].suggested_type == "str"
    assert nt203[("ApiConfig", "env")].suggested_type == 'Literal["prod", "staging"]'
    assert nt203[("ApiConfig", "token")].suggested_type == "str"
    assert nt203[("ApiConfig", "token")].drop_none_default is True
    assert nt203[("Payload", "action")].suggested_type == 'Literal["create", "update"]'
    assert nt203[("Payload", "version")].suggested_type == "int"
    # `extra` was omitted in `p`, so it must stay NotRequired[str]
    assert ("Payload", "extra") not in nt203

    rewritten = rewrite_module_source(code, list(nt203.values()))
    assert '    kind: Literal["async", "sync"]\n' in rewritten
    assert "    note: str\n" in rewritten
    assert '    env: Literal["prod", "staging"]\n' in rewritten
    assert "    token: str\n" in rewritten
    assert '    action: Literal["create", "update"]\n' in rewritten
    assert "    version: int\n" in rewritten
    assert "    extra: NotRequired[str]\n" in rewritten


def test_hard_negative_class_attr_does_not_leak_into_module_scope(tmp_path: Path) -> None:
    code = """from dataclasses import dataclass

@dataclass
class _Block:
    after: int = 0

def _compute() -> tuple[int, int]:
    return (1, 2)

def make_block() -> _Block:
    before, after = _compute()
    return _Block(after=after)
"""
    cands = run_on_code(tmp_path, code, max_tier=2)
    assert [c for c in cands if c.code == RuleCode.NT203] == []
