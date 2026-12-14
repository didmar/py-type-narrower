from pathlib import Path

from py_type_narrower.config import NarrowerConfig
from py_type_narrower.indexer import index_files
from py_type_narrower.models import RuleCode
from py_type_narrower.rewriter import rewrite_module_source
from py_type_narrower.rules import run_rules
from tests.helpers import run_on_code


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


def test_hard_negative_prose_and_overlong_string_literals_skipped(tmp_path: Path) -> None:
    code = """def _banner() -> str:
    return "Project plugins need to be moved from .pdm-plugins to the cache directory."

def _ask(question: str) -> str:
    return question

def _report(message: str) -> str:
    return message

def caller() -> None:
    _ask("Project name")
    _ask("Python requires('*' to allow any)")
    _report("matches a .gitignore file content")
    _report("matches the --exclude regular expression")
"""
    cands = run_on_code(tmp_path, code, max_tier=2)
    assert [c for c in cands if c.code in {RuleCode.NT103, RuleCode.NT201}] == []


def test_max_literals_cap_suppresses_nt101_nt103_and_nt201(tmp_path: Path) -> None:
    code = """
def guarded(mode: str) -> int:
    if mode in ("a", "b", "c", "d"):
        return len(mode)
    raise ValueError(mode)

def ret_lit(x: int) -> str:
    if x == 1:
        return "a"
    if x == 2:
        return "b"
    if x == 3:
        return "c"
    return "d"

def _called(tag: str) -> int:
    return len(tag)

def run() -> None:
    _called("a")
    _called("b")
    _called("c")
    _called("d")
"""
    cands = run_on_code(tmp_path, code, max_tier=2, max_literals=3)
    assert {c.code for c in cands} - {RuleCode.NT101, RuleCode.NT103, RuleCode.NT201} == set()
    assert cands == []


def test_nt201_and_nt203_score_explicit_calls_not_omitted_defaults(tmp_path: Path) -> None:
    mod = tmp_path / "defaults.py"
    mod.write_text(
        """from dataclasses import dataclass

def _emit(mode: str = "a") -> None:
    _ = mode

@dataclass
class Cfg:
    version: int = 1

def caller() -> None:
    _emit()
    _emit()
    _emit()
    _emit()
    _emit("b")
    Cfg()
    Cfg()
    Cfg()
    Cfg()
    Cfg(version=2)
""",
        encoding="utf-8",
    )
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=2, closed_world=True))
    by_code = {c.code: c for c in cands}

    # Both have 1 explicit call + 4 omitted defaults: default stays in Literal[...] for soundness,
    # but scoring uses explicit_calls=1 (< min_call_sites=2), so it gets -25 instead of +15.
    assert by_code[RuleCode.NT201].suggested_type == 'Literal["a", "b"]'
    assert by_code[RuleCode.NT201].score == 45
    assert any("fewer than 2 call sites" in ev.detail for ev in by_code[RuleCode.NT201].evidence)

    assert by_code[RuleCode.NT203].suggested_type == "Literal[1, 2]"
    assert by_code[RuleCode.NT203].score == 45
    assert any("fewer than 2 call sites" in ev.detail for ev in by_code[RuleCode.NT203].evidence)
