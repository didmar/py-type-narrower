from pathlib import Path

import libcst as cst

from py_type_narrower.indexer import discover_python_files, index_files


def test_indexer_skips_hidden_dirs_and_libcst_logic_errors(tmp_path: Path, monkeypatch) -> None:
    hidden = tmp_path / ".corpus" / "repo"
    hidden.mkdir(parents=True)
    (hidden / "bad.py").write_text("x = 1\n", encoding="utf-8")
    good = tmp_path / "good.py"
    good.write_text("def f() -> int:\n    return 1\n", encoding="utf-8")

    discovered = discover_python_files([tmp_path], exclude=[])
    assert discovered == [good.resolve()]

    # Simulate LibCST raising CSTLogicError on a malformed fixture file
    bad_file = tmp_path / "malformed.py"
    bad_file.write_text("x = 1\n", encoding="utf-8")
    real_parse = cst.parse_module

    def flaky_parse(source: str) -> cst.Module:
        if source == "x = 1\n":
            msg = "simulated logic error"
            raise cst.CSTLogicError(msg)
        return real_parse(source)

    monkeypatch.setattr(cst, "parse_module", flaky_parse)
    index = index_files([good, bad_file], project_root=tmp_path)
    assert good.resolve() in index.files
    assert bad_file.resolve() not in index.files
