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


# Rule-scoped hard negatives: `code` must not fire, other rules may (e.g. NT103 on a body).
@pytest.mark.parametrize(
    ("code", "source", "closed_world"),
    [
        pytest.param(
            "NT110",
            """from typing import Any
def f(x: Any) -> int:
    if isinstance(x, int):
        return 1
    return 0
""",
            False,
            id="nt110_guard_falls_through",
        ),
        pytest.param(
            "NT110",
            """import logging
def f(x: object) -> int:
    if not isinstance(x, int):
        logging.warning("bad")
    return 1
""",
            False,
            id="nt110_guard_logs_instead_of_raising",
        ),
        pytest.param(
            "NT110",
            """from typing import Any
def f(x: Any) -> int:
    try:
        if not isinstance(x, int):
            raise TypeError
    except TypeError:
        pass
    return 1
""",
            False,
            id="nt110_raise_swallowed_by_except",
        ),
        pytest.param(
            "NT110",
            """from typing import Any
class Base:
    def f(self, x: Any) -> int:
        return 0
class Child(Base):
    def f(self, x: Any) -> int:
        if not isinstance(x, int):
            raise TypeError
        return x
""",
            False,
            id="nt110_overriding_method",
        ),
        pytest.param(
            "NT110",
            """from typing import Any
def f(x: Any) -> int:
    x = int(x)
    if not isinstance(x, int):
        raise TypeError
    return x
""",
            False,
            id="nt110_param_reassigned_before_guard",
        ),
        pytest.param(
            "NT110",
            """import functools
from typing import Any
@functools.singledispatch
def f(x: Any) -> int:
    if not isinstance(x, int):
        raise TypeError
    return x
""",
            False,
            id="nt110_singledispatch_base",
        ),
        pytest.param(
            "NT110",
            """from functools import singledispatch
from typing import Any
@singledispatch
def f(x: object) -> int:
    return 0
@f.register
def _(x: Any) -> int:
    if not isinstance(x, (int, str)):
        raise TypeError
    return 1
""",
            False,
            id="nt110_singledispatch_register_impl",
        ),
        pytest.param(
            "NT112",
            """from contextlib import suppress
def f() -> None:
    with suppress(Exception):
        raise ValueError
""",
            False,
            id="nt112_raise_inside_suppress",
        ),
        pytest.param(
            "NT112",
            """def f() -> None:
    try:
        raise ValueError
    except ValueError:
        pass
""",
            False,
            id="nt112_raise_caught_locally",
        ),
        pytest.param(
            "NT112",
            """def g() -> None: ...
def f() -> None:
    try:
        g()
    except ValueError:
        raise
""",
            False,
            id="nt112_reraise_only_in_except",
        ),
        pytest.param(
            "NT112",
            """from collections.abc import Iterator
def f() -> Iterator[int]:
    raise RuntimeError
    yield 1
""",
            False,
            id="nt112_generator",
        ),
        pytest.param(
            "NT112",
            """from typing import NoReturn
def f() -> NoReturn:
    raise RuntimeError
""",
            False,
            id="nt112_already_noreturn",
        ),
        pytest.param(
            "NT112",
            """class A:
    @property
    def f(self) -> int:
        raise AttributeError
""",
            False,
            id="nt112_property",
        ),
        pytest.param(
            "NT112",
            """class Base:
    def f(self) -> None:
        raise RuntimeError("x")
class Child(Base):
    def f(self) -> None:
        print(1)
""",
            False,
            id="nt112_base_method_with_returning_override",
        ),
        pytest.param(
            "NT106",
            """def g() -> tuple[int, int]:
    return (1, 2)
def f() -> tuple[int, ...]:
    return g()
""",
            False,
            id="nt106_returns_call_result",
        ),
        pytest.param(
            "NT106",
            """def f(n: int) -> tuple[int, ...]:
    return tuple(i for i in range(n))
""",
            False,
            id="nt106_tuple_from_generator",
        ),
        pytest.param(
            "NT108",
            """from typing import Any
def f(x: Any) -> Any:
    return x
""",
            False,
            id="nt108_returns_any_param",
        ),
        pytest.param(
            "NT108",
            """from typing import Any
def g():
    return 1
def f() -> Any:
    return g()
""",
            False,
            id="nt108_returns_unannotated_call",
        ),
        pytest.param(
            "NT108",
            """from typing import Any
def f(flag: bool, g: Any) -> Any:
    if flag:
        return 1
    return g()
""",
            False,
            id="nt108_one_branch_unknown",
        ),
        pytest.param(
            "NT108",
            """from abc import ABC, abstractmethod
from typing import Any
class B(ABC):
    @abstractmethod
    def f(self) -> Any:
        return 1
""",
            False,
            id="nt108_abstract_method",
        ),
        pytest.param(
            "NT207",
            """from typing import Any
class Item: ...
def _process(val: Any) -> None: ...
_process(Item())
_process(**{"val": 1})
""",
            False,
            id="nt207_kwargs_splat_call",
        ),
        pytest.param(
            "NT207",
            """from typing import Any
class Item: ...
def _process(val: Any) -> None: ...
def caller(x: Any) -> None:
    _process(Item())
    _process(x)
""",
            False,
            id="nt207_one_caller_passes_any",
        ),
        pytest.param(
            "NT207",
            """from typing import Any
class Item: ...
class B:
    def _p(self, val: Any) -> None: ...
class C(B):
    def _p(self, val: Any) -> None: ...
C()._p(Item())
""",
            False,
            id="nt207_overriding_method",
        ),
        pytest.param(
            "NT207",
            """import functools
from typing import Any
class Item: ...
@functools.singledispatch
def _process(val: Any) -> None: ...
_process(Item())
""",
            False,
            id="nt207_singledispatch_base",
        ),
        pytest.param(
            "NT206",
            """from typing import Any
def _f(d: dict[str, Any]) -> None: ...
def c(k: str) -> None:
    _f({k: 1})
""",
            True,
            id="nt206_dynamic_key_at_call_site",
        ),
        pytest.param(
            "NT206",
            """def _f(d: dict[str, int]) -> None: ...
x = {"a": 1}
_f(x)
""",
            True,
            id="nt206_dict_passed_via_variable",
        ),
        pytest.param(
            "NT206",
            """def _f(d: dict[str, int]) -> int:
    return d["zzz"]
_f({"a": 1})
_f({"a": 2})
""",
            True,
            id="nt206_body_reads_unseen_key",
        ),
        pytest.param(
            "NT206",
            """def _f(d: dict[str, int]) -> int | None:
    return d.get("zzz")
_f({"a": 1})
""",
            True,
            id="nt206_body_gets_unseen_key",
        ),
        pytest.param(
            "NT206",
            """from typing import Any
def _f(d: dict[str, Any]) -> None:
    d["zzz"] = 3
_f({"a": 1, "b": "x"})
""",
            True,
            id="nt206_body_writes_unseen_key",
        ),
        pytest.param(
            "NT206",
            """def _f(d: dict[str, int], k: str) -> int:
    return d[k]
_f({"a": 1}, "a")
""",
            True,
            id="nt206_body_uses_dynamic_key",
        ),
        pytest.param(
            "NT206",
            """def _f(d: dict[str, int]) -> None:
    d.update(other=1)
_f({"a": 1})
""",
            True,
            id="nt206_body_updates_dict",
        ),
    ],
)
def test_rule_scoped_hard_negatives(
    tmp_path: Path, code: str, source: str, *, closed_world: bool
) -> None:
    cands = run_on_code(tmp_path, source, closed_world=closed_world)
    fired = [c for c in cands if c.code == code]
    assert fired == [], f"{code} fired unexpectedly: {fired}"
