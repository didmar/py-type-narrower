from pathlib import Path

from py_type_narrower.config import NarrowerConfig
from py_type_narrower.indexer import index_files
from py_type_narrower.models import RuleCode
from py_type_narrower.rules import run_rules
from tests.helpers import run_on_code


def test_nt201_method_calls_on_self_and_typed_instance(tmp_path: Path) -> None:
    mod = tmp_path / "client.py"
    mod.write_text(
        """
class Client:
    def _request(self, method: str) -> int:
        return len(method)

    def get(self) -> int:
        return self._request("GET")

    def post(self) -> int:
        return self._request("POST")

def run(c: Client) -> None:
    c._request("GET")
""",
        encoding="utf-8",
    )
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=2))
    nt201 = [c for c in cands if c.code == RuleCode.NT201]
    assert len(nt201) == 1
    assert nt201[0].suggested_type == 'Literal["GET", "POST"]'


def test_indexer_resolves_inherited_method_calls_on_subclasses(tmp_path: Path) -> None:
    mod = tmp_path / "capture.py"
    mod.write_text(
        """class CaptureBase:
    def _assert_state(self, op: str) -> None:
        assert op

    def start(self) -> None:
        self._assert_state("start")

    def done(self) -> None:
        self._assert_state("done")

class SysCapture(CaptureBase):
    def snap(self) -> None:
        self._assert_state("snap")
""",
        encoding="utf-8",
    )
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=2, closed_world=True))
    nt201 = [c for c in cands if c.code == RuleCode.NT201 and c.target_name == "op"]
    assert len(nt201) == 1
    assert nt201[0].suggested_type == 'Literal["done", "snap", "start"]'


def test_tier2_resolves_optional_and_generic_method_receivers(tmp_path: Path) -> None:
    mod = tmp_path / "hooks.py"
    mod.write_text(
        """class HookManager:
    def try_emit(self, event: str) -> None:
        _ = event

def run(hooks: HookManager | None = None) -> None:
    hooks = hooks or HookManager()
    hooks.try_emit("pre_lock")
    hooks.try_emit("post_lock")

def run_other(hooks: HookManager) -> None:
    hooks.try_emit("pre_install")
""",
        encoding="utf-8",
    )
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=2, closed_world=True))
    nt201 = [c for c in cands if c.code == RuleCode.NT201 and c.target_name == "event"]
    assert len(nt201) == 1
    assert nt201[0].suggested_type == 'Literal["post_lock", "pre_install", "pre_lock"]'


def test_cross_file_return_type_propagation_for_call_args_and_factories(tmp_path: Path) -> None:
    helpers = tmp_path / "helpers.py"
    helpers.write_text(
        """from typing import Literal, TypeVar

T = TypeVar("T")

class User:
    pass

class Emitter:
    def emit(self, topic: str) -> None:
        _ = topic

def get_mode() -> Literal["fast", "safe"]:
    return "fast"

def get_user() -> User:
    return User()

def make_emitter() -> Emitter:
    return Emitter()

def identity(x: T) -> T:
    return x
""",
        encoding="utf-8",
    )
    consumer = tmp_path / "consumer.py"
    consumer.write_text(
        """from helpers import User, get_mode, get_user, identity, make_emitter

def _run(mode: str, user: User | None, tag: User | int | str, raw: int | None) -> None:
    _ = (mode, user, tag, raw)

def caller(maybe: int | None) -> None:
    m = get_mode()
    _run(get_mode(), get_user(), get_user(), identity(maybe))
    _run(m, get_user(), 42, identity(maybe))
    em = make_emitter()
    em.emit("started")
    em.emit("stopped")
""",
        encoding="utf-8",
    )

    index = index_files([helpers, consumer], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=2, closed_world=True))
    by_target = {(c.symbol.rsplit(".", maxsplit=1)[-1], c.target_name, c.code): c for c in cands}

    assert by_target[("_run", "mode", RuleCode.NT201)].suggested_type == 'Literal["fast", "safe"]'
    assert by_target[("_run", "user", RuleCode.NT202)].suggested_type == "User"
    assert by_target[("_run", "tag", RuleCode.NT204)].suggested_type == "User | int"
    # TypeVar `identity(maybe)` must NOT falsely narrow `raw: int | None`!
    assert ("_run", "raw", RuleCode.NT202) not in by_target
    # Factory return `em = make_emitter()` resolves `em.emit(...)`!
    assert by_target[("emit", "topic", RuleCode.NT201)].suggested_type == (
        'Literal["started", "stopped"]'
    )


def test_generic_subscript_class_and_classmethod_calls_are_indexed(tmp_path: Path) -> None:
    code = """from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")

@dataclass
class CallInfo(Generic[T]):
    value: str | None = None

    @classmethod
    def from_call(cls, reraise: type[Exception] | tuple[type[Exception], ...] | None = None) -> "CallInfo[T]":
        _ = reraise
        return cls()

def caller() -> None:
    CallInfo.from_call((ValueError,))
    CallInfo.from_call((KeyError,))
    CallInfo[None].from_call()
    CallInfo[int]("ok")
    CallInfo[str](None)
"""
    cands = run_on_code(tmp_path, code, max_tier=2, closed_world=True)
    # `CallInfo[None].from_call()` omits `reraise`, so `None` must remain in the union!
    nt204 = [c for c in cands if c.code == RuleCode.NT204 and c.target_name == "reraise"]
    assert len(nt204) == 1
    assert nt204[0].suggested_type == "tuple[type[Exception], ...] | None"
    assert nt204[0].drop_none_default is False
    # `CallInfo[str](None)` passes None to `value`, so NT203 must NOT drop `None`!
    assert not any(c.code == RuleCode.NT203 and c.target_name == "value" for c in cands)


def test_functools_partial_bound_arguments_are_indexed(tmp_path: Path) -> None:
    code = """from functools import partial

class Style:
    @classmethod
    def null(cls) -> "Style":
        return cls()

class Console:
    def get_style(self, name: str, default: Style | str | None = None) -> Style:
        _ = (name, default)
        return Style()

def use_console(console: Console) -> None:
    console.get_style("bold", default="none")
    console.get_style("dim", default="none")
    fn = partial(console.get_style, default=Style.null())
    _ = fn
"""
    cands = run_on_code(tmp_path, code, max_tier=2, closed_world=True)
    # `partial(console.get_style, default=Style.null())` binds `Style`, so NT204 must NOT drop `Style`!
    assert not any(
        c.code == RuleCode.NT204 and c.target_name == "default" and "Style" not in c.suggested_type
        for c in cands
    )
