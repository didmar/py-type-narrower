import ast
from pathlib import Path

from py_type_narrower.flake8_plugin import TypeNarrowerChecker


def test_flake8_plugin_reports_tier1_rules(tmp_path: Path) -> None:
    source = """def choose(mode: str) -> int:
    if mode == "x":
        return 1
    else:
        raise ValueError(mode)
"""
    mod = tmp_path / "f8.py"
    mod.write_text(source, encoding="utf-8")
    checker = TypeNarrowerChecker(
        tree=ast.parse(source),
        filename=str(mod),
        lines=source.splitlines(keepends=True),
    )
    findings = list(checker.run())
    assert len(findings) == 2
    codes = {msg.split()[0] for _line, _col, msg, _cls in findings}
    assert codes == {"NT101", "NT103"}
    assert all(line == 1 and cls is TypeNarrowerChecker for line, _col, _msg, cls in findings)
