from pathlib import Path

from py_type_narrower.config import NarrowerConfig
from py_type_narrower.engine import RunOptions, analyze_paths
from py_type_narrower.verifier import TyAdapter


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
