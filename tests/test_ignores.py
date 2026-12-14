from pathlib import Path

from hypothesis import given
from hypothesis import strategies as st

from py_type_narrower.config import NarrowerConfig
from py_type_narrower.engine import analyze_paths
from py_type_narrower.ignores import is_ignored, parse_file_ignores


@given(text=st.text(max_size=200))
def test_parse_file_ignores_never_crashes(text: str) -> None:
    parsed = parse_file_ignores(text)
    assert isinstance(parsed, dict)


@given(
    code=st.sampled_from(["NT101", "NT102", "NT103", "NT201", "NT202"]),
    other=st.sampled_from(["NT101", "NT102", "NT103", "NT201", "NT202"]),
    lowercase=st.booleans(),
)
def test_inline_ignore_specificity_and_case_insensitivity(
    code: str,
    other: str,
    *,
    lowercase: bool,
) -> None:
    rendered_code = code.lower() if lowercase else code
    src = f"def f(x: str) -> int:  # type-narrow: ignore[{rendered_code}]\n    return 1\n"
    ignores = parse_file_ignores(src)
    assert is_ignored(ignores, 1, code) is True
    assert is_ignored(ignores, 1, other) is (code == other)


def test_inline_ignores_suppress_specific_or_all_rules(tmp_path: Path) -> None:
    mod = tmp_path / "ignored.py"
    mod.write_text(
        """
def a(mode: str) -> int:  # type-narrow: ignore[NT101, NT103]
    if mode == "x":
        return 1
    else:
        raise ValueError(mode)

# type-narrow: ignore
def b(flag: bool) -> str | None:
    if flag:
        return "yes"
    return "no"
""",
        encoding="utf-8",
    )
    result = analyze_paths([mod], project_root=tmp_path, config=NarrowerConfig(max_tier=1))
    assert result.candidates == []
