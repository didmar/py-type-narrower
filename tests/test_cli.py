import json
import shutil
import subprocess
from pathlib import Path

import pytest

from py_type_narrower.cli import main
from py_type_narrower.config import load_config
from py_type_narrower.indexer import discover_python_files
from py_type_narrower.models import RuleCode


def test_cli_check_diff_fix_and_formats(tmp_path: Path, capsys) -> None:
    mod = tmp_path / "demo.py"
    mod.write_text(
        """
def choose(mode: str) -> int:
    if mode == "a":
        return 1
    elif mode == "b":
        return 2
    else:
        raise ValueError(mode)
""",
        encoding="utf-8",
    )

    # check returns exit code 1 when candidates exist
    rc = main(["check", str(mod), "--tier", "1", "-v"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "NT101" in out
    assert "evidence" in out

    # JSON output
    rc_json = main(["check", str(mod), "--tier", "1", "--format", "json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc_json == 1
    assert payload["candidates"][0]["code"] == "NT101"

    # SARIF output
    rc_sarif = main(["check", str(mod), "--tier", "1", "--format", "sarif"])
    sarif = json.loads(capsys.readouterr().out)
    assert rc_sarif == 1
    assert sarif["version"] == "2.1.0"
    assert sarif["runs"][0]["results"][0]["ruleId"] == "NT101"

    # diff subcommand
    rc_diff = main(["diff", str(mod), "--tier", "1"])
    diff_out = capsys.readouterr().out
    assert rc_diff == 1
    assert '+def choose(mode: Literal["a", "b"]) -> Literal[1, 2]:' in diff_out

    # fix subcommand rewrites file and exits 0
    rc_fix = main(["fix", str(mod), "--tier", "1", "--verify", "--verifier", "ty"])
    fix_out = capsys.readouterr().out
    assert rc_fix == 0
    assert "applied 2" in fix_out
    assert 'def choose(mode: Literal["a", "b"]) -> Literal[1, 2]:' in mod.read_text(
        encoding="utf-8"
    )

    # Subsequent check is clean (exit code 0)
    rc_clean = main(["check", str(mod), "--tier", "1"])
    _ = capsys.readouterr()
    assert rc_clean == 0


def test_glob_excludes_and_no_project_index_cli(tmp_path: Path, capsys) -> None:
    (tmp_path / "src").mkdir()
    keep = tmp_path / "src" / "keep.py"
    keep.write_text("def f(mode: str) -> int:\n    return len(mode)\n", encoding="utf-8")
    gen = tmp_path / "src" / "foo_pb2.py"
    gen.write_text("x = 1\n", encoding="utf-8")
    bench_dir = tmp_path / "tests" / "benchmarks" / "corpus"
    bench_dir.mkdir(parents=True)
    (bench_dir / "heavy.py").write_text("y = 2\n", encoding="utf-8")
    caller = tmp_path / "caller.py"
    caller.write_text(
        'from src.keep import f\ndef run() -> None:\n    f("a")\n    f("b")\n',
        encoding="utf-8",
    )

    discovered = discover_python_files(
        [tmp_path],
        exclude=["tests/benchmarks/**", "*_pb2.py"],
    )
    assert discovered == sorted([caller.resolve(), keep.resolve()])

    # With --no-project-index, checking only src/keep.py ignores caller.py outside paths.
    rc = main(["check", str(keep), "--closed-world", "--no-project-index"])
    _ = capsys.readouterr()
    assert rc == 0


def test_cli_changed_and_diff_base_flags(tmp_path: Path, capsys) -> None:
    git_exe = shutil.which("git")
    if git_exe is None:
        pytest.skip("git is not installed")

    def run_git(*git_args: str) -> None:
        subprocess.run(  # noqa: S603
            [git_exe, *git_args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        )

    run_git("init", "-b", "main")
    run_git("config", "user.email", "test@example.com")
    run_git("config", "user.name", "Test")

    unchanged = tmp_path / "unchanged.py"
    unchanged.write_text(
        """def _old_issue(x: str) -> str | None:
    return x
""",
        encoding="utf-8",
    )
    caller = tmp_path / "caller.py"
    caller.write_text(
        """from changed import render

def run() -> None:
    render("fast")
    render("safe")
""",
        encoding="utf-8",
    )
    changed = tmp_path / "changed.py"
    changed.write_text(
        """def render(mode: str) -> int:
    return len(mode)
""",
        encoding="utf-8",
    )
    run_git("add", ".")
    run_git("commit", "-m", "initial")

    # Clean tree: --changed finds 0 files and exits 0.
    rc_clean = main(["check", str(tmp_path), "--changed", "--closed-world"])
    _ = capsys.readouterr()
    assert rc_clean == 0

    # Edit only `changed.py`: --changed reports `changed.py` (with callers from `caller.py`)
    # while skipping pre-existing issues in `unchanged.py`!
    changed.write_text(
        """def render(mode: str) -> int:
    # modified
    return len(mode)
""",
        encoding="utf-8",
    )
    rc_changed = main(["check", str(tmp_path), "--changed", "--closed-world", "--format", "json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc_changed == 1
    assert len(payload["candidates"]) == 1
    assert payload["candidates"][0]["file"] == "changed.py"
    assert payload["candidates"][0]["code"] == "NT201"
    assert payload["candidates"][0]["suggested_type"] == 'Literal["fast", "safe"]'

    # Commit the edit on a feature branch and test `--diff-base main`!
    run_git("checkout", "-b", "feat")
    run_git("add", "changed.py")
    run_git("commit", "-m", "modify changed.py")
    rc_base = main(
        ["check", str(tmp_path), "--diff-base", "main", "--closed-world", "--format", "json"]
    )
    payload_base = json.loads(capsys.readouterr().out)
    assert rc_base == 1
    assert [c["file"] for c in payload_base["candidates"]] == ["changed.py"]


def test_literal_style_config_and_cli_flags(tmp_path: Path, capsys) -> None:
    (tmp_path / "pyproject.toml").write_text(
        """
[tool.py-type-narrower]
literal-style = "enum"
use-strenum = false
use-intenum = false
""",
        encoding="utf-8",
    )
    cfg = load_config(tmp_path)
    assert cfg.literal_style == "enum"
    assert cfg.use_strenum is False
    assert cfg.use_intenum is False

    # Invalid literal-style falls back to "literal".
    bad_dir = tmp_path / "bad_cfg"
    bad_dir.mkdir()
    (bad_dir / "pyproject.toml").write_text(
        '[tool.py-type-narrower]\nliteral-style = "bogus"\n',
        encoding="utf-8",
    )
    assert load_config(bad_dir).literal_style == "literal"

    mod = tmp_path / "demo.py"
    mod.write_text(
        """def get_mode(flag: bool) -> str:
    if flag:
        return "fast"
    return "safe"

def get_code(flag: bool) -> int:
    if flag:
        return 1
    return 2

def get_name() -> str | None:
    return "ok"
""",
        encoding="utf-8",
    )

    # Reads pyproject.toml (enum + plain Enum for both str and int).
    rc = main(["check", str(mod), "--tier", "1", "--format", "json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 1
    by_sym = {c["symbol"].rsplit(".", maxsplit=1)[-1]: c for c in payload["candidates"]}
    assert by_sym["get_mode"]["suggested_type"] == 'Enum("fast", "safe")'
    assert by_sym["get_mode"]["is_fixable"] is False
    assert by_sym["get_code"]["suggested_type"] == "Enum(1, 2)"
    assert by_sym["get_code"]["is_fixable"] is False
    assert by_sym["get_name"]["suggested_type"] == "str"
    assert by_sym["get_name"]["is_fixable"] is True

    # CLI flags override pyproject.toml back to StrEnum + IntEnum.
    rc_override = main(
        [
            "check",
            str(mod),
            "--tier",
            "1",
            "--literal-style",
            "enum",
            "--use-strenum",
            "--use-intenum",
            "--format",
            "json",
        ]
    )
    payload_override = json.loads(capsys.readouterr().out)
    assert rc_override == 1
    by_sym_override = {
        c["symbol"].rsplit(".", maxsplit=1)[-1]: c for c in payload_override["candidates"]
    }
    assert by_sym_override["get_mode"]["suggested_type"] == 'StrEnum("fast", "safe")'
    assert by_sym_override["get_code"]["suggested_type"] == "IntEnum(1, 2)"

    # `--no-use-intenum` overrides only int back to plain Enum.
    rc_mixed = main(
        [
            "check",
            str(mod),
            "--tier",
            "1",
            "--use-strenum",
            "--no-use-intenum",
            "--format",
            "json",
        ]
    )
    payload_mixed = json.loads(capsys.readouterr().out)
    assert rc_mixed == 1
    by_sym_mixed = {c["symbol"].rsplit(".", maxsplit=1)[-1]: c for c in payload_mixed["candidates"]}
    assert by_sym_mixed["get_mode"]["suggested_type"] == 'StrEnum("fast", "safe")'
    assert by_sym_mixed["get_code"]["suggested_type"] == "Enum(1, 2)"

    # `fix` applies fixable NT102 but leaves advisory enum NT103 candidates untouched.
    rc_fix = main(["fix", str(mod), "--tier", "1"])
    _ = capsys.readouterr()
    assert rc_fix == 0
    rewritten = mod.read_text(encoding="utf-8")
    assert "def get_mode(flag: bool) -> str:" in rewritten
    assert "def get_code(flag: bool) -> int:" in rewritten
    assert "def get_name() -> str:" in rewritten


def test_per_file_ignores_and_exit_zero(tmp_path: Path, capsys) -> None:
    (tmp_path / "pyproject.toml").write_text(
        """
[tool.py-type-narrower]
max-tier = 1

[tool.py-type-narrower.per-file-ignores]
"scripts/*" = ["NT103"]
"special.py" = ["NT102"]
""",
        encoding="utf-8",
    )
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    script_mod = scripts_dir / "tool.py"
    script_mod.write_text(
        """def get_mode(flag: bool) -> str:
    return "a" if flag else "b"

def get_name() -> str | None:
    return "ok"
""",
        encoding="utf-8",
    )
    special_mod = tmp_path / "special.py"
    special_mod.write_text(
        """def get_name() -> str | None:
    return "ok"
""",
        encoding="utf-8",
    )

    cfg = load_config(tmp_path)
    assert cfg.per_file_ignores == {
        "scripts/*": {RuleCode.NT103},
        "special.py": {RuleCode.NT102},
    }

    # `scripts/tool.py` suppresses NT103 (keeps NT102); `special.py` suppresses NT102.
    rc = main(["check", str(scripts_dir), str(special_mod), "--format", "json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert [(c["file"], c["code"]) for c in payload["candidates"]] == [("scripts/tool.py", "NT102")]

    # `--exit-zero` returns 0 even when candidates are found.
    rc_zero = main(["check", str(scripts_dir), "--exit-zero"])
    out_zero = capsys.readouterr().out
    assert rc_zero == 0
    assert "NT102" in out_zero

    rc_diff_zero = main(["diff", str(scripts_dir), "--exit-zero"])
    _ = capsys.readouterr()
    assert rc_diff_zero == 0
