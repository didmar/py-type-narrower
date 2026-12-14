import json
import subprocess
from pathlib import Path

import pytest

from py_type_narrower import verifier
from py_type_narrower.config import NarrowerConfig
from py_type_narrower.indexer import index_files
from py_type_narrower.models import CheckerDiagnostic, RuleCode, VerificationStatus
from py_type_narrower.rules import run_rules
from py_type_narrower.verifier import (
    CustomCommandAdapter,
    MypyAdapter,
    PyrightAdapter,
    TyAdapter,
    _parse_mypy_output,
    _parse_pyright_json,
    _parse_ty_output,
    resolve_verifier,
    verify_candidates,
)


class _FakeAdapter:
    """Deterministic fake type checker that flags a specific forbidden annotation."""

    name = "fake"

    def __init__(self, forbidden_substring: str) -> None:
        self._forbidden = forbidden_substring

    def is_available(self) -> bool:
        return True

    def check(self, workdir: Path, python_exe: Path | None = None) -> set[CheckerDiagnostic]:
        _ = python_exe
        diags: set[CheckerDiagnostic] = set()
        for py_file in workdir.rglob("*.py"):
            text = py_file.read_text(encoding="utf-8")
            if self._forbidden in text:
                diags.add(
                    CheckerDiagnostic(
                        file=str(py_file.relative_to(workdir)),
                        line=1,
                        col=1,
                        severity="error",
                        rule="invalid-argument-type",
                        message=f"Forbidden edit detected: {self._forbidden}",
                    )
                )
        return diags


def test_parse_ty_mypy_pyright_outputs(tmp_path: Path) -> None:
    ty_out = "pkg/a.py:12:5: error[invalid-argument-type] Argument of type `str` is not assignable"
    ty_diags = _parse_ty_output(ty_out, tmp_path)
    assert len(ty_diags) == 1
    diag = next(iter(ty_diags))
    assert (diag.file, diag.line, diag.col, diag.rule) == (
        "pkg/a.py",
        12,
        5,
        "invalid-argument-type",
    )

    mypy_out = "pkg/a.py:8:3: error: Incompatible types [arg-type]"
    mypy_diags = _parse_mypy_output(mypy_out, tmp_path)
    assert len(mypy_diags) == 1
    mdiag = next(iter(mypy_diags))
    assert (mdiag.file, mdiag.line, mdiag.col, mdiag.rule) == ("pkg/a.py", 8, 3, "arg-type")

    pyright_payload = json.dumps(
        {
            "generalDiagnostics": [
                {
                    "file": str(tmp_path / "pkg/a.py"),
                    "severity": "error",
                    "rule": "reportArgumentType",
                    "message": "Type str cannot be assigned",
                    "range": {"start": {"line": 4, "character": 9}},
                }
            ]
        }
    )
    pr_diags = _parse_pyright_json(pyright_payload, tmp_path)
    assert len(pr_diags) == 1
    pdiag = next(iter(pr_diags))
    assert (pdiag.file, pdiag.line, pdiag.col, pdiag.rule) == (
        "pkg/a.py",
        5,
        10,
        "reportArgumentType",
    )


def test_bisect_verify_isolates_bad_candidate(tmp_path: Path) -> None:
    mod = tmp_path / "mod.py"
    mod.write_text(
        """
def safe_fn(flag: bool) -> str | None:
    if flag:
        return "a"
    return "b"

def guarded_fn(mode: str) -> int:
    if mode == "fast":
        return 1
    elif mode == "slow":
        return 2
    else:
        raise ValueError(mode)
""",
        encoding="utf-8",
    )
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=1))
    assert len(cands) == 3

    adapter = _FakeAdapter('Literal["fast", "slow"]')
    verified, rejected = verify_candidates(cands, index.files, tmp_path, adapter)

    assert {c.code for c in verified} == {RuleCode.NT102, RuleCode.NT103}
    assert all(c.verification == VerificationStatus.VERIFIED for c in verified)

    assert len(rejected) == 1
    assert rejected[0].code == RuleCode.NT101
    assert rejected[0].verification == VerificationStatus.REJECTED
    assert rejected[0].blocking_diagnostics


def test_real_ty_soundness_verification(tmp_path: Path) -> None:
    adapter = TyAdapter()
    if not adapter.is_available():
        pytest.skip("ty is not installed in PATH")

    mod = tmp_path / "app.py"
    original = """def safe_return(flag: bool) -> str | None:
    if flag:
        return "yes"
    return "no"

def guarded(mode: str) -> int:
    if mode == "a":
        return 1
    elif mode == "b":
        return 2
    else:
        raise ValueError(mode)

def dynamic_caller(raw: str) -> int:
    # Call through an alias so static call-site checks cannot see it; ty must reject NT101!
    fn = guarded
    return fn(raw)
"""
    mod.write_text(original, encoding="utf-8")

    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=1))
    assert {c.code for c in cands} == {RuleCode.NT101, RuleCode.NT102, RuleCode.NT103}

    verified, rejected = verify_candidates(cands, index.files, tmp_path, adapter)

    # `safe_return` (NT102) and `guarded`'s return type (NT103) are both sound!
    assert {c.code for c in verified} == {RuleCode.NT102, RuleCode.NT103}
    # `guarded`'s param narrowing (NT101) breaks `dynamic_caller(raw: str)` and MUST be rejected by ty!
    assert [c.code for c in rejected] == [RuleCode.NT101]
    assert rejected[0].blocking_diagnostics
    # Real working file must remain completely untouched.
    assert mod.read_text(encoding="utf-8") == original


def test_resolve_verifier_errors_and_custom(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown verifier"):
        resolve_verifier("nonexistent", tmp_path)

    with pytest.raises(ValueError, match="requires `--verify-command`"):
        resolve_verifier("custom", tmp_path)

    custom = resolve_verifier("custom", tmp_path, custom_command="true")
    assert isinstance(custom, CustomCommandAdapter)
    assert custom.check(tmp_path) == set()


def test_ty_baseline_matches_materialized_package_subdirs(tmp_path: Path) -> None:
    """Pre-existing errors in a package subdir must be in baseline, not treated as new errors."""
    adapter = TyAdapter()
    if not adapter.is_available():
        pytest.skip("ty is not installed in PATH")

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "broken.py").write_text('x: int = "pre-existing-error"\n', encoding="utf-8")
    good = pkg / "good.py"
    good.write_text(
        """def _status(ok: bool) -> str:
    if ok:
        return "ok"
    return "err"
""",
        encoding="utf-8",
    )

    index = index_files([pkg / "__init__.py", pkg / "broken.py", good], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=1))
    assert [c.code for c in cands] == [RuleCode.NT103]

    verified, rejected = verify_candidates(cands, index.files, tmp_path, adapter)
    assert [c.code for c in verified] == [RuleCode.NT103]
    assert rejected == []


def test_verifier_tolerates_preexisting_error_shifted_by_literal_import(tmp_path: Path) -> None:
    """Inserting `from typing import Literal` shifts line numbers; pre-existing errors stay baseline."""
    adapter = TyAdapter()
    if not adapter.is_available():
        pytest.skip("ty is not installed in PATH")

    mod = tmp_path / "shifted.py"
    mod.write_text(
        """import nonexistent_third_party_pkg_xyz

def _status(ok: bool) -> str:
    if ok:
        return "ok"
    return "err"
""",
        encoding="utf-8",
    )

    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=1))
    assert [c.code for c in cands] == [RuleCode.NT103]
    assert cands[0].needs_literal_import is True

    verified, rejected = verify_candidates(cands, index.files, tmp_path, adapter)
    assert [c.code for c in verified] == [RuleCode.NT103]
    assert rejected == []


class _FakeRun:
    """Stand-in for `subprocess.run` that records argv and returns canned output."""

    def __init__(self, stdout: str = "", stderr: str = "", returncode: int = 1) -> None:
        self.calls: list[list[str]] = []
        self._result = (stdout, stderr, returncode)

    def __call__(self, cmd: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(cmd))
        stdout, stderr, returncode = self._result
        return subprocess.CompletedProcess(cmd, returncode, stdout, stderr)


def _only_on_path(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    monkeypatch.setattr(verifier.shutil, "which", lambda n: f"/bin/{n}" if n in names else None)


def test_adapters_pass_python_exe_and_parse_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    py = Path("/venv/bin/python")
    ty_run = _FakeRun(stdout="mod.py:3:5: error[invalid-return-type] Bad return\n")
    monkeypatch.setattr(verifier.subprocess, "run", ty_run)
    ty_diags = TyAdapter().check(tmp_path, python_exe=py)
    assert ty_run.calls[0][-2:] == ["--python", str(py)]
    assert {(d.file, d.line, d.rule) for d in ty_diags} == {("mod.py", 3, "invalid-return-type")}

    mypy_run = _FakeRun(stdout="mod.py:2:1: error: Incompatible types  [assignment]\n")
    monkeypatch.setattr(verifier.subprocess, "run", mypy_run)
    mypy_diags = MypyAdapter().check(tmp_path, python_exe=py)
    assert mypy_run.calls[0][-3:] == ["--python-executable", str(py), "."]
    assert {(d.file, d.line, d.rule) for d in mypy_diags} == {("mod.py", 2, "assignment")}

    payload = {
        "generalDiagnostics": [
            "not-a-dict",
            {
                "file": str(tmp_path / "mod.py"),
                "severity": "error",
                "rule": "reportArgumentType",
                "message": "Bad arg",
                "range": {"start": {"line": 4, "character": 0}},
            },
        ]
    }
    pyright_run = _FakeRun(stdout=json.dumps(payload))
    monkeypatch.setattr(verifier.subprocess, "run", pyright_run)
    adapter = PyrightAdapter("basedpyright")
    pyright_diags = adapter.check(tmp_path, python_exe=py)
    assert pyright_run.calls[0] == ["basedpyright", "--outputjson", "--pythonpath", str(py)]
    assert {(d.file, d.line, d.col) for d in pyright_diags} == {("mod.py", 5, 1)}
    assert adapter.name == "basedpyright"


def test_pyright_unparseable_json_yields_no_diagnostics(tmp_path: Path) -> None:
    assert _parse_pyright_json("not json {", tmp_path) == set()


def test_custom_adapter_failure_output_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = CustomCommandAdapter("my-checker --strict")

    monkeypatch.setattr(
        verifier.subprocess, "run", _FakeRun(stdout="mod.py:1:1: error[x] typed failure\n")
    )
    assert {d.file for d in adapter.check(tmp_path)} == {"mod.py"}

    monkeypatch.setattr(
        verifier.subprocess, "run", _FakeRun(stdout="something broke\n\n", stderr="  details  ")
    )
    raw = adapter.check(tmp_path)
    assert {(d.file, d.message) for d in raw} == {
        ("<custom>", "something broke"),
        ("<custom>", "details"),
    }

    _only_on_path(monkeypatch)
    assert not adapter.is_available()
    assert not CustomCommandAdapter("").is_available()


def test_resolve_verifier_requested_checker_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _only_on_path(monkeypatch)
    with pytest.raises(RuntimeError, match="`mypy` was not found"):
        resolve_verifier("mypy", tmp_path)
    _only_on_path(monkeypatch, "pyright")
    assert resolve_verifier(" Pyright ", tmp_path).name == "pyright"


def test_auto_verifier_detection_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert isinstance(
        resolve_verifier("auto", tmp_path, custom_command="true"), CustomCommandAdapter
    )

    _only_on_path(monkeypatch, "ty", "mypy")
    assert resolve_verifier("auto", tmp_path).name == "ty"

    (tmp_path / "pyproject.toml").write_text("[tool.mypy]\nstrict = true\n", encoding="utf-8")
    assert resolve_verifier("auto", tmp_path).name == "mypy"

    (tmp_path / "pyproject.toml").write_text("tool = 3\n", encoding="utf-8")
    assert resolve_verifier("auto", tmp_path).name == "ty"

    (tmp_path / "pyproject.toml").write_text("[tool.mypy\n", encoding="utf-8")
    assert resolve_verifier("auto", tmp_path).name == "ty"

    _only_on_path(monkeypatch)
    with pytest.raises(RuntimeError, match="No supported type checker"):
        resolve_verifier("auto", tmp_path)
