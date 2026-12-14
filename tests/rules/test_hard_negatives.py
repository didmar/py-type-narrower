from pathlib import Path

import pytest

from tests.helpers import run_on_code


@pytest.mark.parametrize(
    ("case_name", "code"),
    [
        (
            "generator_return_optional",
            """
from collections.abc import Iterator

def gen(flag: bool) -> Iterator[int] | None:
    if flag:
        yield 1
    yield 2
""",
        ),
        (
            "abstract_method_param_and_return",
            """
from abc import ABC, abstractmethod

class Base(ABC):
    @abstractmethod
    def run(self, mode: str) -> str | None:
        if mode == "a":
            return "ok"
        else:
            raise ValueError(mode)
""",
        ),
        (
            "explicit_override_decorator",
            """
from typing import override

class Sub:
    @override
    def run(self, mode: str) -> int:
        if mode == "a":
            return len(mode)
        else:
            raise ValueError(mode)
""",
        ),
        (
            "star_args_call_prevents_nt201_and_nt202",
            """
def _helper(mode: str, limit: int | None) -> int:
    return len(mode) + (limit or 0)

def caller(args: tuple[str, int | None]) -> None:
    _helper("a", 1)
    _helper(*args)
""",
        ),
        (
            "kwargs_call_prevents_nt201_and_nt202",
            """
def _helper(mode: str, limit: int | None) -> int:
    return len(mode) + (limit or 0)

def caller(kw: dict[str, object]) -> None:
    _helper("a", 1)
    _helper(**kw)
""",
        ),
        (
            "bool_passed_to_int_not_treated_as_int_literal",
            """
def _count(n: int) -> int:
    return n + 1

def caller() -> None:
    _count(True)
    _count(False)
""",
        ),
        (
            "omitted_none_default_blocks_nt202",
            """
def _fetch(timeout: int | None = None) -> int:
    return timeout or 0

def caller() -> None:
    _fetch(10)
    _fetch()
""",
        ),
        (
            "reassigned_local_variable_blocks_nt201",
            """
def _use(mode: str) -> int:
    return len(mode)

def caller(flag: bool, dynamic: str) -> None:
    m = "fast"
    if flag:
        m = dynamic
    _use(m)
""",
        ),
        (
            "match_without_raising_wildcard_blocks_nt101",
            """
def handle(mode: str) -> int:
    match mode:
        case "a":
            return 1
        case "b":
            return 2
    return len(mode)
""",
        ),
        (
            "if_elif_without_else_raise_blocks_nt101",
            """
def handle(mode: str) -> int:
    if mode == "a":
        return 1
    elif mode == "b":
        return 2
    return len(mode)
""",
        ),
        (
            "non_none_return_with_possible_none_branch_blocks_nt102",
            """
def maybe(x: int | None) -> int | None:
    return x
""",
        ),
        (
            "try_except_with_fallthrough_blocks_nt102",
            """
def risky(flag: bool) -> str | None:
    try:
        if flag:
            return "ok"
    except ValueError:
        return "err"
""",
        ),
    ],
)
def test_hard_negatives_never_fire(tmp_path: Path, case_name: str, code: str) -> None:
    cands = run_on_code(tmp_path, code)
    assert cands == [], f"Unexpected candidates for {case_name}: {cands}"
