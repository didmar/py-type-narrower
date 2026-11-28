from pathlib import Path

from py_type_narrower.cli import main
from py_type_narrower.config import NarrowerConfig
from py_type_narrower.engine import RunOptions, analyze_paths
from py_type_narrower.indexer import index_files
from py_type_narrower.models import RuleCode, TargetKind, Tier
from py_type_narrower.rewriter import rewrite_module_source
from py_type_narrower.rules import run_rules
from py_type_narrower.verifier import TyAdapter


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


def test_nt105_unused_union_return_and_no_overlap_with_nt102(tmp_path: Path) -> None:
    code = """def parse_value(flag: bool) -> int | str | bytes:
    if flag:
        return 1
    return "one"

def parse_optional(flag: bool) -> int | str | None:
    if flag:
        return 1
    return None

def only_none_unused(flag: bool) -> int | None:
    if flag:
        return 1
    return 2
"""
    mod = tmp_path / "parser.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=1))
    by_fn = {c.symbol.rsplit(".", maxsplit=1)[-1]: c for c in cands}

    assert by_fn["parse_value"].code == RuleCode.NT105
    assert by_fn["parse_value"].suggested_type == "int | str"

    assert by_fn["parse_optional"].code == RuleCode.NT105
    assert by_fn["parse_optional"].suggested_type == "int | None"

    # When ONLY None is unused, NT102 fires (not NT105)
    assert by_fn["only_none_unused"].code == RuleCode.NT102
    assert by_fn["only_none_unused"].suggested_type == "int"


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


def test_nt204_unused_union_param(tmp_path: Path) -> None:
    code = """def _encode(data: int | str | bytes) -> int:
    return len(str(data))

def main(x: int) -> None:
    _encode(1)
    _encode("hello")
    _encode(x)
"""
    mod = tmp_path / "enc.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=2))
    nt204 = [c for c in cands if c.code == RuleCode.NT204]

    assert len(nt204) == 1
    assert nt204[0].target_name == "data"
    assert nt204[0].suggested_type == "int | str"
    assert nt204[0].score >= 75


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


def test_nt205_constant_bool_param(tmp_path: Path) -> None:
    code = """def _deploy(dry_run: bool = False, verbose: bool = False) -> int:
    return int(dry_run) + int(verbose)

def main() -> None:
    _deploy(False, True)
    _deploy(dry_run=False, verbose=False)
    _deploy()
"""
    mod = tmp_path / "deploy.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=2))
    nt205 = {c.target_name: c for c in cands if c.code == RuleCode.NT205}

    assert set(nt205.keys()) == {"dry_run"}
    assert nt205["dry_run"].suggested_type == "Literal[False]"
    assert nt205["dry_run"].is_single_constant is True

    rewritten = rewrite_module_source(code, list(nt205.values()))
    assert (
        "def _deploy(dry_run: Literal[False] = False, verbose: bool = False) -> int:" in rewritten
    )
    assert "from typing import Literal" in rewritten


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


def test_tier2_rules_always_include_non_none_default_values(tmp_path: Path) -> None:
    code = """def _emit(err: bool = False, mode: str = "fast", tag: str | int = "") -> str:
    return f"{err}:{mode}:{tag}"

def main() -> None:
    _emit(True, "slow", 1)
    _emit(True, "slow", 2)
"""
    mod = tmp_path / "defaults.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=2))

    # `err: bool = False` called only with True cannot narrow to Literal[True].
    assert [c for c in cands if c.code == RuleCode.NT205] == []
    # `tag: str | int = ""` called only with int still needs `str` for its `""` default.
    assert [c for c in cands if c.code == RuleCode.NT204] == []
    # `mode: str = "fast"` called with "slow" must keep "fast" in the suggested Literal.
    nt201 = [c for c in cands if c.code == RuleCode.NT201]
    assert len(nt201) == 1
    assert nt201[0].suggested_type == 'Literal["fast", "slow"]'


def test_nt106_fixed_tuple_returns(tmp_path: Path) -> None:
    code = """from typing import Any

def coords(x: int, y: int) -> tuple[int, ...]:
    return (x, y)

def labeled(flag: bool) -> tuple[str | int, ...]:
    if flag:
        return ("a", 1)
    return ("b", 2)

def pair_any() -> tuple[Any, ...]:
    return ("ok", 42)

def variable_len(flag: bool) -> tuple[int, ...]:
    if flag:
        return (1, 2)
    return (1, 2, 3)

def starred(xs: list[int]) -> tuple[int, ...]:
    return (*xs, 1)

def empty() -> tuple[int, ...]:
    return ()
"""
    mod = tmp_path / "tuples.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=1))
    nt106 = {c.symbol.rsplit(".", maxsplit=1)[-1]: c for c in cands if c.code == RuleCode.NT106}

    assert set(nt106.keys()) == {"coords", "labeled", "pair_any"}
    assert nt106["coords"].suggested_type == "tuple[int, int]"
    assert nt106["labeled"].suggested_type == "tuple[str, int]"
    assert nt106["pair_any"].suggested_type == "tuple[str, int]"

    rewritten = rewrite_module_source(code, list(nt106.values()))
    assert "def coords(x: int, y: int) -> tuple[int, int]:" in rewritten
    assert "def labeled(flag: bool) -> tuple[str, int]:" in rewritten
    assert "def pair_any() -> tuple[str, int]:" in rewritten


def test_nt107_container_and_generator_non_none_returns(tmp_path: Path) -> None:
    code = """from collections.abc import Generator, Iterator

def gen_ints(n: int) -> Iterator[int | None]:
    for i in range(n):
        yield i + 1

def gen_with_send() -> Generator[str | None, None, None]:
    yield "ok"

def gen_yields_none(flag: bool) -> Iterator[int | None]:
    if flag:
        yield None
    yield 1

def gen_yield_from(xs: list[int | None]) -> Iterator[int | None]:
    yield from xs

def filtered_list(xs: list[str | None]) -> list[str | None]:
    return [x for x in xs if x is not None]

def list_with_none(flag: bool) -> list[int | None]:
    return [1, None] if flag else [2]

def dict_non_none(flag: bool) -> dict[str, int | None]:
    if flag:
        return {"a": 1, "b": 2}
    return {}

def empty_only() -> list[int | None]:
    return []
"""
    mod = tmp_path / "containers.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=1))
    nt107 = {c.symbol.rsplit(".", maxsplit=1)[-1]: c for c in cands if c.code == RuleCode.NT107}

    assert set(nt107.keys()) == {"gen_ints", "gen_with_send", "filtered_list", "dict_non_none"}
    assert nt107["gen_ints"].suggested_type == "Iterator[int]"
    assert nt107["gen_with_send"].suggested_type == "Generator[str, None, None]"
    assert nt107["filtered_list"].suggested_type == "list[str]"
    assert nt107["dict_non_none"].suggested_type == "dict[str, int]"

    rewritten = rewrite_module_source(code, list(nt107.values()))
    assert "def gen_ints(n: int) -> Iterator[int]:" in rewritten
    assert "def gen_with_send() -> Generator[str, None, None]:" in rewritten
    assert "def filtered_list(xs: list[str | None]) -> list[str]:" in rewritten
    assert "def dict_non_none(flag: bool) -> dict[str, int]:" in rewritten


def test_nt108_concrete_any_and_object_returns(tmp_path: Path) -> None:
    code = """from typing import Any

class Widget:
    pass

def make_widget(flag: bool) -> Any:
    if flag:
        return Widget()
    return None

def compute_label(name: str) -> object:
    return f"label:{name}"

def returns_unknown(fn: Any) -> Any:
    return fn()

def returns_typed_list() -> Any:
    return [1, 2, 3]

def returns_empty_list() -> Any:
    return []

def returns_only_none() -> Any:
    return None
"""
    mod = tmp_path / "any_ret.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=1))
    nt108 = {c.symbol.rsplit(".", maxsplit=1)[-1]: c for c in cands if c.code == RuleCode.NT108}

    assert set(nt108.keys()) == {"make_widget", "compute_label", "returns_typed_list"}
    assert nt108["make_widget"].suggested_type == "Widget | None"
    assert nt108["compute_label"].suggested_type == "str"
    assert nt108["returns_typed_list"].suggested_type == "list[int]"

    rewritten = rewrite_module_source(code, list(nt108.values()))
    assert "def make_widget(flag: bool) -> Widget | None:" in rewritten
    assert "def compute_label(name: str) -> str:" in rewritten
    assert "def returns_typed_list() -> list[int]:" in rewritten


def test_nt109_structured_dict_returns_typeddict_and_literal_keys(tmp_path: Path) -> None:
    code = """from typing import Any, NotRequired, TypedDict

class UserRecord(TypedDict):
    id: int
    name: str
    email: NotRequired[str]

def build_user(flag: bool) -> dict[str, Any]:
    if flag:
        return {"id": 1, "name": "Ada", "email": "ada@example.com"}
    return {"id": 2, "name": "Grace"}

def build_counts() -> dict[str, int]:
    return {"ok": 1, "err": 0}

def build_ad_hoc(flag: bool) -> dict[str, Any]:
    if flag:
        return {"host": "localhost", "port": 8080, "tls": True}
    return {"host": "localhost", "port": 80}

def dynamic_dict(k: str) -> dict[str, int]:
    return {k: 1}
"""
    mod = tmp_path / "records.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=1))
    nt109 = {c.symbol.rsplit(".", maxsplit=1)[-1]: c for c in cands if c.code == RuleCode.NT109}

    assert set(nt109.keys()) == {"build_user", "build_counts", "build_ad_hoc"}

    # Matches existing in-scope TypedDict -> auto-fixable!
    assert nt109["build_user"].suggested_type == "UserRecord"
    assert nt109["build_user"].is_fixable is True

    # Homogeneous concrete dict[str, int] -> dict[Literal[...], int], auto-fixable!
    assert nt109["build_counts"].suggested_type == 'dict[Literal["err", "ok"], int]'
    assert nt109["build_counts"].is_fixable is True
    assert nt109["build_counts"].needs_literal_import is True

    # Broad dict[str, Any] with no matching TypedDict -> advisory schema (not auto-rewritten)
    assert (
        nt109["build_ad_hoc"].suggested_type
        == "TypedDict({'host': str, 'port': int, 'tls': NotRequired[bool]})"
    )
    assert nt109["build_ad_hoc"].is_fixable is False

    rewritten = rewrite_module_source(code, list(nt109.values()))
    assert "def build_user(flag: bool) -> UserRecord:" in rewritten
    assert 'def build_counts() -> dict[Literal["err", "ok"], int]:' in rewritten
    # Advisory candidate is preserved verbatim by the rewriter
    assert "def build_ad_hoc(flag: bool) -> dict[str, Any]:" in rewritten


def test_nt206_callsite_structured_dict_param(tmp_path: Path) -> None:
    code = """from typing import Any, TypedDict

class MetricEvent(TypedDict):
    name: str
    value: int

def _record_metric(payload: dict[str, Any]) -> None:
    _ = payload

def _track_scores(scores: dict[str, int]) -> None:
    _ = scores

def _log_extra(meta: dict[str, Any]) -> None:
    _ = meta

def caller() -> None:
    _record_metric({"name": "cpu", "value": 90})
    _record_metric({"name": "mem", "value": 45})
    _track_scores({"a": 1, "b": 2})
    _track_scores({"a": 3, "b": 4})
    _log_extra({"env": "prod", "retries": 2})
    _log_extra({"env": "dev", "retries": 0})
"""
    mod = tmp_path / "metrics.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=2, closed_world=True))
    nt206 = {c.symbol.rsplit(".", maxsplit=1)[-1]: c for c in cands if c.code == RuleCode.NT206}

    assert set(nt206.keys()) == {"_record_metric", "_track_scores", "_log_extra"}
    assert nt206["_record_metric"].suggested_type == "MetricEvent"
    assert nt206["_record_metric"].is_fixable is True
    assert nt206["_track_scores"].suggested_type == 'dict[Literal["a", "b"], int]'
    assert nt206["_track_scores"].is_fixable is True
    assert nt206["_log_extra"].suggested_type == "TypedDict({'env': str, 'retries': int})"
    assert nt206["_log_extra"].is_fixable is False

    rewritten = rewrite_module_source(code, list(nt206.values()))
    assert "def _record_metric(payload: MetricEvent) -> None:" in rewritten
    assert 'def _track_scores(scores: dict[Literal["a", "b"], int]) -> None:' in rewritten
    assert "def _log_extra(meta: dict[str, Any]) -> None:" in rewritten


def test_strenum_and_intenum_narrowing_across_nt101_nt103_nt201(tmp_path: Path) -> None:
    code = """from enum import IntEnum, StrEnum

class Status(StrEnum):
    OK = "ok"
    ERR = "err"

class Level(IntEnum):
    LOW = 1
    HIGH = 2

def parse_status(raw: str) -> Status:
    return Status(raw)

def safe_parse_status(raw: str) -> Status | None:
    try:
        return Status(raw)
    except ValueError:
        return None

def pick_status(flag: bool) -> str:
    if flag:
        return Status.OK
    return Status.ERR

def pick_level(flag: bool) -> int:
    return Level.HIGH if flag else Level.LOW

def _record(status: str) -> int:
    return len(status)

def caller() -> None:
    _record(Status.OK)
    _record(Status.ERR)
"""
    mod = tmp_path / "enums.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=2, closed_world=True))
    by_fn_code = {(c.symbol.rsplit(".", maxsplit=1)[-1], c.code): c for c in cands}

    assert ("parse_status", RuleCode.NT101) in by_fn_code
    assert by_fn_code[("parse_status", RuleCode.NT101)].suggested_type == 'Literal["err", "ok"]'
    assert ("safe_parse_status", RuleCode.NT101) not in by_fn_code

    assert ("pick_status", RuleCode.NT103) in by_fn_code
    assert by_fn_code[("pick_status", RuleCode.NT103)].suggested_type == "Status"
    assert by_fn_code[("pick_status", RuleCode.NT103)].needs_literal_import is False

    assert ("pick_level", RuleCode.NT103) in by_fn_code
    assert by_fn_code[("pick_level", RuleCode.NT103)].suggested_type == "Level"

    assert ("_record", RuleCode.NT201) in by_fn_code
    assert by_fn_code[("_record", RuleCode.NT201)].suggested_type == "Status"
    assert by_fn_code[("_record", RuleCode.NT201)].needs_literal_import is False

    rewritten = rewrite_module_source(code, cands)
    assert 'def parse_status(raw: Literal["err", "ok"]) -> Status:' in rewritten
    assert "def pick_status(flag: bool) -> Status:" in rewritten
    assert "def pick_level(flag: bool) -> Level:" in rewritten
    assert "def _record(status: Status) -> int:" in rewritten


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


def test_nt109_infers_parameterized_list_and_self_attr_types(tmp_path: Path) -> None:
    code = """from typing import Any

class Completer:
    prog_name: str

    def __init__(self, prog_name: str, retries: int) -> None:
        self.prog_name = prog_name
        self.retries = retries

    @property
    def tag(self) -> str:
        return "v1"

    def source_vars(self) -> dict[str, Any]:
        return {
            "prog_name": self.prog_name,
            "retries": self.retries,
            "tag": self.tag,
            "formatter": ["black", "-"],
            "ports": {80, 443},
        }
"""
    mod = tmp_path / "comp.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=1))
    nt109 = [c for c in cands if c.code == RuleCode.NT109]
    assert len(nt109) == 1
    assert (
        nt109[0].suggested_type
        == "TypedDict({'formatter': list[str], 'ports': set[int], 'prog_name': str, 'retries': int, 'tag': str})"
    )


def test_scaffold_typeddict_class_functional_and_ty_verification(tmp_path: Path) -> None:
    code = """from typing import Any

def _default_config(flag: bool) -> dict[str, Any]:
    if flag:
        return {
            "formatter": ["black", "-"],
            "items": [],
            "repo_root": ".",
            "tls": True,
        }
    return {
        "formatter": ["ruff"],
        "items": [],
        "repo_root": ".",
    }

def build_headers() -> dict[str, Any]:
    return {"Content-Type": "application/json", "X-Count": 1}

class Skills:
    def settings(self, enabled: bool) -> dict[str, Any]:
        return {"directoryRead": True} if enabled else {}
"""
    mod = tmp_path / "scaffold_demo.py"
    mod.write_text(code, encoding="utf-8")

    cfg = NarrowerConfig(max_tier=1, scaffold_typeddict=True, verify=TyAdapter().is_available())
    result = analyze_paths(
        [mod],
        project_root=tmp_path,
        config=cfg,
        options=RunOptions(apply_fixes=True),
    )

    assert result.rejected == []
    assert len(result.applied) == 3

    rewritten = mod.read_text(encoding="utf-8")
    assert "TypedDict" in rewritten
    assert "NotRequired" in rewritten
    assert "class _DefaultConfigDict(TypedDict):" in rewritten
    assert "    formatter: list[str]" in rewritten
    assert "    items: list[Any]" in rewritten
    assert "    tls: NotRequired[bool]" in rewritten
    assert "def _default_config(flag: bool) -> _DefaultConfigDict:" in rewritten

    assert "BuildHeadersDict = TypedDict(" in rewritten
    assert "'Content-Type': str," in rewritten
    assert "def build_headers() -> BuildHeadersDict:" in rewritten

    assert "class SkillsSettingsDict(TypedDict, total=False):" in rewritten
    assert "    directoryRead: bool" in rewritten
    assert "    def settings(self, enabled: bool) -> SkillsSettingsDict:" in rewritten

    # Re-running after scaffolding should produce zero new NT109 findings!
    recheck = analyze_paths([mod], project_root=tmp_path, config=cfg)
    assert [c for c in recheck.candidates if c.code == RuleCode.NT109] == []


def test_scaffold_typeddict_for_nt206_param_and_cli_flag(tmp_path: Path, capsys) -> None:
    mod = tmp_path / "param_scaffold.py"
    mod.write_text(
        """from typing import Any

def _log_extra(meta: dict[str, Any]) -> None:
    _ = meta

def caller() -> None:
    _log_extra({"env": "prod", "retries": 2})
    _log_extra({"env": "dev"})
""",
        encoding="utf-8",
    )

    rc = main(
        [
            "fix",
            str(mod),
            "--closed-world",
            "--unsafe-fixes",
            "--scaffold-typeddict",
            "--verify",
            "--verifier",
            "ty",
        ]
    )
    _ = capsys.readouterr()
    assert rc == 0
    rewritten = mod.read_text(encoding="utf-8")
    assert "class _LogExtraMetaDict(TypedDict):" in rewritten
    assert "    env: str" in rewritten
    assert "    retries: NotRequired[int]" in rewritten
    assert "def _log_extra(meta: _LogExtraMetaDict) -> None:" in rewritten


def test_literal_style_enum_and_strenum_intenum_toggles(tmp_path: Path) -> None:
    code = """from dataclasses import dataclass

def choose_mode(mode: str) -> int:
    if mode not in ("fast", "safe"):
        raise ValueError(mode)
    return 1 if mode == "fast" else 2

def choose_code(code: int) -> str:
    if code not in (200, 404):
        raise ValueError(code)
    return "ok" if code == 200 else "miss"

def get_env(prod: bool) -> str:
    if prod:
        return "prod"
    return "dev"

def get_rank(top: bool) -> int:
    if top:
        return 1
    return 2

class Worker:
    def __init__(self) -> None:
        self.state: str = "idle"
        self.priority: int = 1

    def run(self) -> None:
        self.state = "busy"
        self.priority = 2

@dataclass
class Job:
    kind: str
    retries: int

def _dispatch(tag: str, level: int, dry_run: bool, line: int) -> None:
    _ = (tag, level, dry_run, line)

def caller() -> None:
    Job("batch", 1)
    Job("stream", 2)
    _dispatch("a", 10, True, 0)
    _dispatch("b", 20, True, 0)
"""
    mod = tmp_path / "enum_style.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)

    # Default enum mode: StrEnum for str, IntEnum for int.
    cands_both = run_rules(
        index,
        NarrowerConfig(
            max_tier=2, closed_world=True, literal_style="enum", use_strenum=True, use_intenum=True
        ),
    )
    by_key = {(c.symbol.rsplit(".", maxsplit=1)[-1], c.target_name, c.code): c for c in cands_both}

    assert (
        by_key[("choose_mode", "mode", RuleCode.NT101)].suggested_type == 'StrEnum("fast", "safe")'
    )
    assert by_key[("choose_mode", "mode", RuleCode.NT101)].is_fixable is False
    assert (
        "consider defining a `StrEnum`" in by_key[("choose_mode", "mode", RuleCode.NT101)].message
    )

    assert by_key[("choose_code", "code", RuleCode.NT101)].suggested_type == "IntEnum(200, 404)"
    assert by_key[("choose_code", "code", RuleCode.NT101)].is_fixable is False
    assert (
        "consider defining an `IntEnum`" in by_key[("choose_code", "code", RuleCode.NT101)].message
    )

    assert by_key[("get_env", None, RuleCode.NT103)].suggested_type == 'StrEnum("dev", "prod")'
    assert by_key[("get_env", None, RuleCode.NT103)].is_fixable is False
    assert by_key[("get_rank", None, RuleCode.NT103)].suggested_type == "IntEnum(1, 2)"
    assert by_key[("get_rank", None, RuleCode.NT103)].is_fixable is False

    assert by_key[("Worker", "state", RuleCode.NT104)].suggested_type == 'StrEnum("busy", "idle")'
    assert by_key[("Worker", "state", RuleCode.NT104)].is_fixable is False
    assert by_key[("Worker", "priority", RuleCode.NT104)].suggested_type == "IntEnum(1, 2)"
    assert by_key[("Worker", "priority", RuleCode.NT104)].is_fixable is False

    assert by_key[("_dispatch", "tag", RuleCode.NT201)].suggested_type == 'StrEnum("a", "b")'
    assert by_key[("_dispatch", "tag", RuleCode.NT201)].is_fixable is False
    assert by_key[("_dispatch", "level", RuleCode.NT201)].suggested_type == "IntEnum(10, 20)"
    assert by_key[("_dispatch", "level", RuleCode.NT201)].is_fixable is False

    assert by_key[("Job", "kind", RuleCode.NT203)].suggested_type == 'StrEnum("batch", "stream")'
    assert by_key[("Job", "kind", RuleCode.NT203)].is_fixable is False
    assert by_key[("Job", "retries", RuleCode.NT203)].suggested_type == "IntEnum(1, 2)"
    assert by_key[("Job", "retries", RuleCode.NT203)].is_fixable is False

    # NT205 constant bool is unaffected by literal_style="enum".
    assert by_key[("_dispatch", "dry_run", RuleCode.NT205)].suggested_type == "Literal[True]"
    assert by_key[("_dispatch", "dry_run", RuleCode.NT205)].is_fixable is True

    # Single-constant int/str under literal_style="enum" stays advisory without suggesting a new enum.
    single_line = by_key[("_dispatch", "line", RuleCode.NT201)]
    assert single_line.suggested_type == "Literal[0]"
    assert single_line.is_fixable is False
    assert "consider defining" not in single_line.message
    assert "only receives 0 across 2 call(s)" in single_line.message

    # Advisory enum candidates must not modify source during rewrite.
    non_bool_cands = [c for c in cands_both if c.code != RuleCode.NT205]
    assert all(c.needs_literal_import is False for c in non_bool_cands)
    assert rewrite_module_source(code, non_bool_cands) == code

    # Asymmetric toggle: StrEnum for str, plain Enum for int.
    cands_str_only = run_rules(
        index,
        NarrowerConfig(
            max_tier=2,
            closed_world=True,
            literal_style="enum",
            use_strenum=True,
            use_intenum=False,
        ),
    )
    by_str_only = {
        (c.symbol.rsplit(".", maxsplit=1)[-1], c.target_name, c.code): c for c in cands_str_only
    }
    assert (
        by_str_only[("choose_mode", "mode", RuleCode.NT101)].suggested_type
        == 'StrEnum("fast", "safe")'
    )
    assert by_str_only[("choose_code", "code", RuleCode.NT101)].suggested_type == "Enum(200, 404)"
    assert (
        "consider defining an `Enum`"
        in by_str_only[("choose_code", "code", RuleCode.NT101)].message
    )

    # Asymmetric toggle: plain Enum for str, IntEnum for int.
    cands_int_only = run_rules(
        index,
        NarrowerConfig(
            max_tier=2,
            closed_world=True,
            literal_style="enum",
            use_strenum=False,
            use_intenum=True,
        ),
    )
    by_int_only = {
        (c.symbol.rsplit(".", maxsplit=1)[-1], c.target_name, c.code): c for c in cands_int_only
    }
    assert (
        by_int_only[("choose_mode", "mode", RuleCode.NT101)].suggested_type
        == 'Enum("fast", "safe")'
    )
    assert (
        by_int_only[("choose_code", "code", RuleCode.NT101)].suggested_type == "IntEnum(200, 404)"
    )


def test_literal_style_enum_matches_existing_enums_and_respects_preference(tmp_path: Path) -> None:
    (tmp_path / "shared_enums.py").write_text(
        """from enum import Enum, IntEnum, StrEnum

class ModeStr(StrEnum):
    FAST = "fast"
    SAFE = "safe"

class ModePlain(Enum):
    FAST = "fast"
    SAFE = "safe"

class HttpCode(Enum):
    OK = 200
    MISSING = 404

class DupA(StrEnum):
    X = "x"
    Y = "y"

class DupB(StrEnum):
    X = "x"
    Y = "y"
""",
        encoding="utf-8",
    )
    mod = tmp_path / "consumer.py"
    mod.write_text(
        """from enum import StrEnum
from shared_enums import DupA, DupB, HttpCode, ModePlain, ModeStr

class LocalStatus(StrEnum):
    OK = "ok"
    ERR = "err"

def parse_status(raw: str) -> LocalStatus:
    return LocalStatus(raw)

def get_mode(flag: bool) -> str:
    if flag:
        return "fast"
    return "safe"

def get_http(ok: bool) -> int:
    if ok:
        return 200
    return 404

def get_dup(flag: bool) -> str:
    if flag:
        return "x"
    return "y"
""",
        encoding="utf-8",
    )
    index = index_files([tmp_path / "shared_enums.py", mod], project_root=tmp_path)

    # use_strenum=True prefers ModeStr over ModePlain; falls back to plain HttpCode when no IntEnum exists.
    cands_typed = run_rules(
        index,
        NarrowerConfig(max_tier=1, literal_style="enum", use_strenum=True, use_intenum=True),
        target_files={mod},
    )
    by_fn = {c.symbol.rsplit(".", maxsplit=1)[-1]: c for c in cands_typed}

    assert by_fn["parse_status"].suggested_type == "LocalStatus"
    assert by_fn["parse_status"].is_fixable is False
    assert "consider using existing enum `LocalStatus`" in by_fn["parse_status"].message

    assert by_fn["get_mode"].suggested_type == "ModeStr"
    assert by_fn["get_http"].suggested_type == "HttpCode"
    # Ambiguous DupA vs DupB falls back to defining a new StrEnum.
    assert by_fn["get_dup"].suggested_type == 'StrEnum("x", "y")'

    # use_strenum=False prefers ModePlain over ModeStr.
    cands_plain = run_rules(
        index,
        NarrowerConfig(max_tier=1, literal_style="enum", use_strenum=False, use_intenum=False),
        target_files={mod},
    )
    by_fn_plain = {c.symbol.rsplit(".", maxsplit=1)[-1]: c for c in cands_plain}
    assert by_fn_plain["get_mode"].suggested_type == "ModePlain"
    assert by_fn_plain["get_http"].suggested_type == "HttpCode"
    assert by_fn_plain["parse_status"].suggested_type == "LocalStatus"


def test_strenum_and_intenum_member_narrowing_in_nt104_and_nt203(tmp_path: Path) -> None:
    code = """from dataclasses import dataclass
from enum import IntEnum, StrEnum

class Status(StrEnum):
    IDLE = "idle"
    RUNNING = "running"

class Priority(IntEnum):
    LOW = 1
    HIGH = 2

class Runner:
    def __init__(self, urgent: bool) -> None:
        self.status: str = Status.IDLE
        self.priority: int = Priority.HIGH if urgent else Priority.LOW

    def start(self) -> None:
        self.status = Status.RUNNING

@dataclass
class Task:
    status: str
    priority: int

def caller() -> None:
    Task(Status.IDLE, Priority.LOW)
    Task(Status.RUNNING, Priority.HIGH)
"""
    mod = tmp_path / "enum_attrs.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)

    for style in ("literal", "enum"):
        cands = run_rules(
            index,
            NarrowerConfig(max_tier=2, closed_world=True, literal_style=style),
        )
        by_target = {
            (c.symbol.rsplit(".", maxsplit=1)[-1], c.target_name, c.code): c for c in cands
        }
        assert by_target[("Runner", "status", RuleCode.NT104)].suggested_type == "Status"
        assert by_target[("Runner", "status", RuleCode.NT104)].is_fixable is True
        assert by_target[("Runner", "priority", RuleCode.NT104)].suggested_type == "Priority"
        assert by_target[("Runner", "priority", RuleCode.NT104)].is_fixable is True

        assert by_target[("Task", "status", RuleCode.NT203)].suggested_type == "Status"
        assert by_target[("Task", "status", RuleCode.NT203)].is_fixable is True
        assert by_target[("Task", "priority", RuleCode.NT203)].suggested_type == "Priority"
        assert by_target[("Task", "priority", RuleCode.NT203)].is_fixable is True

        rewritten = rewrite_module_source(code, cands)
        assert "self.status: Status = Status.IDLE" in rewritten
        assert "self.priority: Priority = Priority.HIGH if urgent else Priority.LOW" in rewritten
        assert "    status: Status\n" in rewritten
        assert "    priority: Priority\n" in rewritten


def test_matches_existing_in_scope_literal_type_aliases(tmp_path: Path) -> None:
    (tmp_path / "types_mod.py").write_text(
        """from typing import Literal, TypeAlias

LogLevel: TypeAlias = Literal["error", "info", "warn"]
HttpCode = Literal[200, 404]
DupA: TypeAlias = Literal["x", "y"]
DupB: TypeAlias = Literal["x", "y"]
""",
        encoding="utf-8",
    )
    mod = tmp_path / "app.py"
    mod.write_text(
        """from typing import Literal
from types_mod import DupA, DupB, HttpCode, LogLevel

type LocalMode = Literal["fast", "safe"]

def log(level: str) -> int:
    if level not in ("info", "warn", "error"):
        raise ValueError(level)
    return len(level)

def get_mode(flag: bool) -> str:
    return "fast" if flag else "safe"

def get_code(ok: bool) -> int:
    return 200 if ok else 404

def get_dup(flag: bool) -> str:
    return "x" if flag else "y"
""",
        encoding="utf-8",
    )
    index = index_files([tmp_path / "types_mod.py", mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=1), target_files={mod})
    by_fn = {c.symbol.rsplit(".", maxsplit=1)[-1]: c for c in cands}

    assert by_fn["log"].suggested_type == "LogLevel"
    assert by_fn["log"].needs_literal_import is False
    assert by_fn["log"].is_fixable is True

    assert by_fn["get_mode"].suggested_type == "LocalMode"
    assert by_fn["get_mode"].needs_literal_import is False

    assert by_fn["get_code"].suggested_type == "HttpCode"
    assert by_fn["get_code"].needs_literal_import is False

    # Ambiguous DupA vs DupB falls back to inline Literal["x", "y"].
    assert by_fn["get_dup"].suggested_type == 'Literal["x", "y"]'
    assert by_fn["get_dup"].needs_literal_import is True

    rewritten = rewrite_module_source(mod.read_text(encoding="utf-8"), cands)
    assert "def log(level: LogLevel) -> int:" in rewritten
    assert "def get_mode(flag: bool) -> LocalMode:" in rewritten
    assert "def get_code(ok: bool) -> HttpCode:" in rewritten
    assert 'def get_dup(flag: bool) -> Literal["x", "y"]:' in rewritten


def test_extract_literal_alias_for_reused_and_large_literals(tmp_path: Path) -> None:
    code = """def f1(mode: str) -> int:
    if mode not in ("fast", "safe"):
        raise ValueError(mode)
    return len(mode)

def f2(mode: str) -> int:
    if mode not in ("fast", "safe"):
        raise ValueError(mode)
    return len(mode)

def dispatch(op: str) -> int:
    if op not in ("a", "b", "c", "d"):
        raise ValueError(op)
    return len(op)

def single_small(flag: bool) -> str:
    return "yes" if flag else "no"
"""
    mod = tmp_path / "aliases.py"
    mod.write_text(code, encoding="utf-8")

    cfg = NarrowerConfig(max_tier=1, extract_literal_alias=True, verify=TyAdapter().is_available())
    result = analyze_paths(
        [mod],
        project_root=tmp_path,
        config=cfg,
        options=RunOptions(apply_fixes=True),
    )
    assert result.rejected == []
    rewritten = mod.read_text(encoding="utf-8")
    assert "from typing import Literal, TypeAlias" in rewritten
    # Reused 2-value literal extracted once and shared by f1 and f2.
    assert 'Mode: TypeAlias = Literal["fast", "safe"]' in rewritten
    assert "def f1(mode: Mode) -> int:" in rewritten
    assert "def f2(mode: Mode) -> int:" in rewritten
    # Large (>=4 values) literal extracted.
    assert 'Op: TypeAlias = Literal["a", "b", "c", "d"]' in rewritten
    assert "def dispatch(op: Op) -> int:" in rewritten
    # Single small 2-value literal stays inline.
    assert 'def single_small(flag: bool) -> Literal["no", "yes"]:' in rewritten


def test_scaffold_enum_for_nt103_and_private_nt104_with_ty_verification(tmp_path: Path) -> None:
    code = """from enum import StrEnum

class ExistingEnv(StrEnum):
    DEV = "dev"
    PROD = "prod"

def get_env(prod: bool) -> str:
    return "prod" if prod else "dev"

def pick_mode(fast: bool) -> str:
    if fast:
        return "fast"
    return "safe"

def pick_code(ok: bool) -> int:
    return 200 if ok else 404

class Worker:
    def __init__(self) -> None:
        self._state: str = "idle"
        self.public_state: str = "idle"

    def start(self) -> None:
        self._state = "running"
        self.public_state = "running"
"""
    mod = tmp_path / "enum_scaf.py"
    mod.write_text(code, encoding="utf-8")

    cfg = NarrowerConfig(
        max_tier=1,
        literal_style="enum",
        use_strenum=True,
        use_intenum=True,
        scaffold_enum=True,
        verify=TyAdapter().is_available(),
    )
    result = analyze_paths(
        [mod],
        project_root=tmp_path,
        config=cfg,
        options=RunOptions(apply_fixes=True),
    )
    assert result.rejected == []
    rewritten = mod.read_text(encoding="utf-8")

    # Reuses ExistingEnv without defining a duplicate class.
    assert "def get_env(prod: bool) -> ExistingEnv:" in rewritten
    assert "return ExistingEnv.PROD if prod else ExistingEnv.DEV" in rewritten

    # Scaffolds new StrEnum and IntEnum for NT103 returns and rewrites local return literals.
    assert "from enum import StrEnum, IntEnum" in rewritten or "IntEnum" in rewritten
    assert "class PickMode(StrEnum):" in rewritten
    assert "def pick_mode(fast: bool) -> PickMode:" in rewritten
    assert "return PickMode.FAST" in rewritten
    assert "return PickMode.SAFE" in rewritten

    assert "class PickCode(IntEnum):" in rewritten
    assert "def pick_code(ok: bool) -> PickCode:" in rewritten
    assert "return PickCode.V_200 if ok else PickCode.V_404" in rewritten

    # Scaffolds StrEnum for private attribute `_state`, while leaving public attribute advisory.
    assert "class WorkerState(StrEnum):" in rewritten
    assert "self._state: WorkerState = WorkerState.IDLE" in rewritten
    assert "self._state = WorkerState.RUNNING" in rewritten
    assert 'self.public_state: str = "idle"' in rewritten

    # With use_intenum=False, plain Enum is NOT auto-scaffolded (stays advisory).
    mod2 = tmp_path / "plain_enum.py"
    mod2.write_text(
        "def pick_code(ok: bool) -> int:\n    return 200 if ok else 404\n", encoding="utf-8"
    )
    res_plain = analyze_paths(
        [mod2],
        project_root=tmp_path,
        config=NarrowerConfig(
            max_tier=1, literal_style="enum", use_intenum=False, scaffold_enum=True
        ),
        options=RunOptions(apply_fixes=True),
    )
    assert len(res_plain.candidates) == 1
    assert res_plain.candidates[0].is_fixable is False
    assert res_plain.applied == []


def test_nt110_isinstance_and_match_guarded_any_object_params(tmp_path: Path) -> None:
    code = """from typing import Any

class Box:
    pass

def neg_guard(x: object) -> str:
    if not isinstance(x, (int, str)):
        raise TypeError(type(x))
    return str(x)

def if_elif_guard(x: Any) -> str:
    if isinstance(x, int):
        return str(x)
    elif isinstance(x, Box):
        return "box"
    else:
        raise TypeError(type(x))

def seq_guard(x: object) -> str:
    if isinstance(x, float | int):
        return str(x)
    if isinstance(x, str):
        return x
    raise TypeError(type(x))

def match_guard(x: Any) -> int:
    match x:
        case int() | float():
            return 1
        case str():
            return 2
        case _:
            raise TypeError(type(x))

def unguarded_dynamic(x: object, expected: type) -> bool:
    if not isinstance(x, expected):
        raise TypeError(type(x))
    return True

def called_badly(x: object) -> str:
    if not isinstance(x, (int, str)):
        raise TypeError(type(x))
    return str(x)

def caller(raw: object) -> None:
    called_badly(raw)
"""
    mod = tmp_path / "nt110.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=1))
    nt110 = {c.symbol.rsplit(".", maxsplit=1)[-1]: c for c in cands if c.code == RuleCode.NT110}

    assert set(nt110.keys()) == {"neg_guard", "if_elif_guard", "seq_guard", "match_guard"}
    assert nt110["neg_guard"].suggested_type == "int | str"
    assert nt110["if_elif_guard"].suggested_type == "Box | int"
    assert nt110["seq_guard"].suggested_type == "float | int | str"
    assert nt110["match_guard"].suggested_type == "float | int | str"

    rewritten = rewrite_module_source(code, list(nt110.values()))
    assert "def neg_guard(x: int | str) -> str:" in rewritten
    assert "def if_elif_guard(x: Box | int) -> str:" in rewritten
    assert "def seq_guard(x: float | int | str) -> str:" in rewritten
    assert "def match_guard(x: float | int | str) -> int:" in rewritten


def test_nt111_container_and_generator_any_returns(tmp_path: Path) -> None:
    code = """from collections.abc import Iterator
from typing import Any

def get_ids() -> list[Any]:
    return [1, 2, 3]

def get_tags() -> set[object]:
    return {"a", "b"}

def get_lengths(items: list[str]) -> dict[str, Any]:
    return {s: len(s) for s in items}

def gen_scores(flag: bool) -> Iterator[Any]:
    if flag:
        yield 1
    yield 2.5

def empty_list() -> list[Any]:
    return []

def fixed_dict() -> dict[str, Any]:
    return {"a": 1, "b": "two"}
"""
    mod = tmp_path / "nt111.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=1))
    by_fn = {c.symbol.rsplit(".", maxsplit=1)[-1]: c for c in cands}

    assert by_fn["get_ids"].code == RuleCode.NT111
    assert by_fn["get_ids"].suggested_type == "list[int]"
    assert by_fn["get_tags"].code == RuleCode.NT111
    assert by_fn["get_tags"].suggested_type == "set[str]"
    assert by_fn["get_lengths"].code == RuleCode.NT111
    assert by_fn["get_lengths"].suggested_type == "dict[str, int]"
    assert by_fn["gen_scores"].code == RuleCode.NT111
    assert by_fn["gen_scores"].suggested_type == "Iterator[float | int]"
    assert "empty_list" not in by_fn
    # Fixed-key dict[str, Any] still prioritizes NT109 TypedDict over NT111!
    assert by_fn["fixed_dict"].code == RuleCode.NT109

    rewritten = rewrite_module_source(code, cands)
    assert "def get_ids() -> list[int]:" in rewritten
    assert "def get_tags() -> set[str]:" in rewritten
    assert "def get_lengths(items: list[str]) -> dict[str, int]:" in rewritten
    assert "def gen_scores(flag: bool) -> Iterator[float | int]:" in rewritten


def test_nt112_unconditionally_raising_functions_narrow_to_never(tmp_path: Path) -> None:
    code = """from typing import Any

def fail(msg: str) -> None:
    raise RuntimeError(msg)

def abort_branch(flag: bool) -> Any:
    if flag:
        raise ValueError("a")
    else:
        raise KeyError("b")

def not_impl() -> None:
    raise NotImplementedError("override me")

def maybe_fail(flag: bool) -> None:
    if flag:
        raise RuntimeError("boom")
"""
    mod = tmp_path / "nt112.py"
    mod.write_text(code, encoding="utf-8")

    cfg = NarrowerConfig(max_tier=1, verify=TyAdapter().is_available())
    result = analyze_paths(
        [mod],
        project_root=tmp_path,
        config=cfg,
        options=RunOptions(apply_fixes=True),
    )
    assert result.rejected == []
    nt112_fns = {
        c.symbol.rsplit(".", maxsplit=1)[-1] for c in result.candidates if c.code == RuleCode.NT112
    }
    assert nt112_fns == {"fail", "abort_branch"}

    rewritten = mod.read_text(encoding="utf-8")
    assert "from typing import Any, NoReturn" in rewritten
    assert "def fail(msg: str) -> NoReturn:" in rewritten
    assert "def abort_branch(flag: bool) -> NoReturn:" in rewritten
    assert "def not_impl() -> None:" in rewritten
    assert "def maybe_fail(flag: bool) -> None:" in rewritten


def test_nt207_callsite_any_and_object_params_and_fields(tmp_path: Path) -> None:
    (tmp_path / "hidden.py").write_text("class Secret:\n    pass\n", encoding="utf-8")
    mod = tmp_path / "nt207.py"
    mod.write_text(
        """from dataclasses import dataclass
from typing import Any

class Item:
    pass

@dataclass
class Box:
    payload: Any

def _process(val: Any, opt: object = None) -> int:
    _ = (val, opt)
    return 1

def _unimported(val: Any) -> None:
    _ = val

def caller() -> None:
    _process(Item(), "a")
    _process(Item(), "b")
    Box(Item())
    Box(Item())
""",
        encoding="utf-8",
    )
    caller2 = tmp_path / "caller2.py"
    caller2.write_text(
        """from hidden import Secret
from nt207 import _unimported

def run() -> None:
    _unimported(Secret())
    _unimported(Secret())
""",
        encoding="utf-8",
    )

    index = index_files([tmp_path / "hidden.py", mod, caller2], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=2, closed_world=True), target_files={mod})
    nt207 = {
        (c.symbol.rsplit(".", maxsplit=1)[-1], c.target_name): c
        for c in cands
        if c.code == RuleCode.NT207
    }

    assert nt207[("_process", "val")].suggested_type == "Item"
    assert nt207[("_process", "opt")].suggested_type == "str | None"
    assert nt207[("Box", "payload")].suggested_type == "Item"
    # `Secret` is not imported in `nt207.py`, so `_unimported` must NOT be narrowed to `Secret`!
    assert ("_unimported", "val") not in nt207

    rewritten = rewrite_module_source(mod.read_text(encoding="utf-8"), list(nt207.values()))
    assert "    payload: Item\n" in rewritten
    assert "def _process(val: Item, opt: str | None = None) -> int:" in rewritten
