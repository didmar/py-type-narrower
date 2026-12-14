from pathlib import Path

from py_type_narrower.indexer import index_files
from tests.helpers import run_on_code


def test_ast_position_lookup_handles_async_unicode_and_no_type_check(tmp_path: Path) -> None:
    code = """from typing import no_type_check

@no_type_check
def a(mode: str) -> int:
    return 0

async def a(résumé: str, mode: str) -> str | None:
    if mode not in ("x", "y"):
        raise ValueError(mode)
    return résumé

class Box:
    def __init__(self, val: str) -> None:
        self.item: str | None = val
"""
    mod = tmp_path / "positions.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)

    fn = index.functions["positions.a"]
    assert (fn.line, fn.col) == (7, 10)
    assert fn.return_line == 7
    mode_param = next(p for p in fn.parameters if p.name == "mode")
    assert (mode_param.line, mode_param.col) == (7, 25)

    cls = index.classes["positions.Box"]
    assert (cls.line, cls.col) == (12, 6)
    assert len(cls.attr_facts) == 1
    assert (cls.attr_facts[0].line, cls.attr_facts[0].col) == (14, 8)


def test_hard_negative_no_type_check_skipped(tmp_path: Path) -> None:
    code = """from typing import no_type_check

@no_type_check
def _ignored_fn(flag: bool) -> str | None:
    if flag:
        return "a"
    return "b"

@no_type_check
class _IgnoredCls:
    def status(self, ok: bool) -> str:
        return "ok" if ok else "err"
"""
    cands = run_on_code(tmp_path, code, max_tier=2)
    assert cands == []
