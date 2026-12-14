from pathlib import Path

from py_type_narrower.config import NarrowerConfig
from py_type_narrower.indexer import index_files
from py_type_narrower.models import RuleCode, TargetKind, Tier
from py_type_narrower.rewriter import rewrite_module_source
from py_type_narrower.rules import run_rules
from tests.helpers import run_on_code


def test_nt104_always_initialized_class_attributes_and_rewriter(tmp_path: Path) -> None:
    code = """class Client:
    pass

class Service:
    client: Client | None = None
    optional_cache: dict[str, int] | None = None

    def __init__(self, endpoint: str) -> None:
        self.client = Client()
        self.endpoint: str | None = endpoint
        self.optional_cache = None

    def reset(self) -> None:
        self.optional_cache = {}
"""
    mod = tmp_path / "svc.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=1))
    nt104 = {c.target_name: c for c in cands if c.code == RuleCode.NT104}

    assert set(nt104.keys()) == {"client", "endpoint"}
    assert nt104["client"].suggested_type == "Client"
    assert nt104["client"].target_kind == TargetKind.ATTRIBUTE
    assert nt104["client"].drop_none_default is True
    assert nt104["endpoint"].suggested_type == "str"
    assert nt104["endpoint"].tier == Tier.LOCAL

    rewritten = rewrite_module_source(code, list(nt104.values()))
    assert "    client: Client\n" in rewritten
    assert "        self.endpoint: str = endpoint\n" in rewritten
    # Unchanged optional_cache
    assert "    optional_cache: dict[str, int] | None = None\n" in rewritten


def test_nt104_skips_if_set_to_none_in_another_method_or_deleted(tmp_path: Path) -> None:
    code = """class Runner:
    def __init__(self) -> None:
        self.a: int | None = 1
        self.b: int | None = 2

    def clear(self) -> None:
        self.a = None
        del self.b
"""
    mod = tmp_path / "runner.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=1))
    assert [c for c in cands if c.code == RuleCode.NT104] == []


def test_nt104_extends_to_literal_and_union_class_attributes(tmp_path: Path) -> None:
    code = """class Job:
    def __init__(self, fast: bool = False) -> None:
        self.state: str = "idle"
        self.mode: str = "fast" if fast else "safe"
        self._kind: str = "batch"
        self.title: str = ""
        self.result: int | str | bytes = 0

    def start(self) -> None:
        self.state = "running"

    def finish(self) -> None:
        self.state = "done"
        self.result = "ok"
"""
    mod = tmp_path / "job.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=1))
    nt104 = {c.target_name: c for c in cands if c.code == RuleCode.NT104}

    # Public multi-state FSM (`state`), ternary literal (`mode`), private literal (`_kind`), and
    # unused-branch union (`result`) are narrowed; public single-sentinel `title: str = ""` is skipped.
    assert set(nt104.keys()) == {"state", "mode", "_kind", "result"}
    assert nt104["state"].suggested_type == 'Literal["done", "idle", "running"]'
    assert nt104["mode"].suggested_type == 'Literal["fast", "safe"]'
    assert nt104["_kind"].suggested_type == 'Literal["batch"]'
    assert nt104["result"].suggested_type == "int | str"

    rewritten = rewrite_module_source(code, list(nt104.values()))
    assert '        self.state: Literal["done", "idle", "running"] = "idle"' in rewritten
    assert '        self.mode: Literal["fast", "safe"] = "fast" if fast else "safe"' in rewritten
    assert '        self._kind: Literal["batch"] = "batch"' in rewritten
    assert "        self.result: int | str = 0" in rewritten
    assert '        self.title: str = ""' in rewritten


def test_hard_negative_generic_base_subclass_and_single_int_sentinel(tmp_path: Path) -> None:
    code = """from decimal import Decimal
from typing import Generic, TypeVar

T = TypeVar("T")

class ApproxScalar(Generic[T]):
    DEFAULT_TOL: float | Decimal = 1e-12

    def __init__(self, expected: T) -> None:
        self.expected = expected

class ApproxDecimal(ApproxScalar[Decimal]):
    DEFAULT_TOL = Decimal("1e-12")

class TreeNode:
    def __init__(self) -> None:
        self._line: int = -1
"""
    cands = run_on_code(tmp_path, code, max_tier=1)
    assert [c for c in cands if c.code == RuleCode.NT104] == []
