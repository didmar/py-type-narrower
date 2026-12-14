from pathlib import Path

from py_type_narrower.models import RuleCode
from tests.helpers import analyze_snippet, run_on_code


def test_nt101_skips_override_and_protocol(tmp_path: Path) -> None:
    code = """
from typing import Protocol

class Base:
    def run(self, mode: str) -> int:
        return len(mode)

class Child(Base):
    def run(self, mode: str) -> int:
        if mode == "a":
            return 1
        else:
            raise ValueError(mode)

class Runner(Protocol):
    def go(self, mode: str) -> int:
        if mode == "a":
            return 1
        else:
            raise ValueError(mode)
"""
    cands = analyze_snippet(tmp_path, code)
    nt101 = [c for c in cands if c.code == RuleCode.NT101]
    assert nt101 == []


def test_data_model_dunders_skipped_but_api_dunders_analyzed(tmp_path: Path) -> None:
    code = """
class Widget:
    def __repr__(self) -> str:
        return "Widget"

    def __str__(self) -> str:
        return "Widget"

    def __len__(self) -> int:
        return 1

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool | None:
        return False

    def __call__(self, flag: bool) -> str | None:
        if flag:
            return "yes"
        return "no"

    def __getitem__(self, key: str) -> int:
        if key == "x":
            return 1
        elif key == "y":
            return 2
        else:
            raise KeyError(key)
"""
    cands = analyze_snippet(tmp_path, code)
    by_method = {(c.symbol.rsplit(".", maxsplit=1)[-1], c.code) for c in cands}
    assert ("__repr__", RuleCode.NT103) not in by_method
    assert ("__str__", RuleCode.NT103) not in by_method
    assert ("__len__", RuleCode.NT103) not in by_method
    assert ("__exit__", RuleCode.NT102) not in by_method
    assert ("__call__", RuleCode.NT102) in by_method
    assert ("__getitem__", RuleCode.NT101) in by_method


def test_hard_negative_overrides_and_external_base_subclasses(tmp_path: Path) -> None:
    code = """import ast
from abc import ABC, abstractmethod
from typing import IO

class Splitter(ABC):
    @abstractmethod
    def get_icon(self) -> str: ...

class RowSplitter(Splitter):
    def get_icon(self) -> str:
        return "row"

class NullFile(IO[str]):
    def read(self, n: int = 1) -> str:
        return ""

    def fileno(self) -> int:
        return -1

class MyVisitor(ast.NodeVisitor):
    def visit_Assign(self, node: ast.Assign | ast.AnnAssign) -> None:
        pass

    def _internal(self, mode: str) -> int:
        return len(mode)

def run(v: MyVisitor, ann: ast.AnnAssign) -> None:
    v.visit_Assign(ann)
    v._internal("fast")
    v._internal("slow")
"""
    cands = run_on_code(tmp_path, code, max_tier=2)
    # Overrides (`RowSplitter.get_icon`) and external-base public methods (`NullFile.*`, `visit_Assign`) skipped.
    assert [c for c in cands if c.code == RuleCode.NT103] == []
    assert [c for c in cands if c.symbol.endswith("visit_Assign")] == []
    # Private helpers on external-base subclasses are still analyzed normally.
    assert any(c.symbol.endswith("_internal") and c.code == RuleCode.NT201 for c in cands)


def test_hard_negative_base_class_overridden_and_hook_returns_skipped(tmp_path: Path) -> None:
    code = """class BaseNode:
    def check_action(self) -> bool | None:
        return True

    def render(self) -> str:
        return ""

    def _gutter_width(self) -> int:
        return 0

    def leave_node(self, node: int) -> int | str:
        return node

    def _private_non_overridden(self, flag: bool) -> str | None:
        return "a" if flag else "b"

class SubNode(BaseNode):
    def check_action(self) -> bool | None:
        return None

    def render(self) -> str:
        return "sub"

    def _gutter_width(self) -> int:
        return 2
"""
    cands = run_on_code(tmp_path, code, max_tier=1)
    by_sym = {(c.symbol.rsplit(".", maxsplit=1)[-1], c.code) for c in cands}
    # Overridden base methods and open-world public base hooks must not have return types narrowed.
    assert ("check_action", RuleCode.NT102) not in by_sym
    assert ("render", RuleCode.NT103) not in by_sym
    assert ("_gutter_width", RuleCode.NT103) not in by_sym
    assert ("leave_node", RuleCode.NT105) not in by_sym
    # Private non-overridden helper on the base class is still narrowed cleanly.
    assert ("_private_non_overridden", RuleCode.NT102) in by_sym


def test_hard_negative_getattr_dunders_skipped(tmp_path: Path) -> None:
    code = """def __getattr__(name: str) -> str:
    if name == "__version__":
        return "1.0"
    raise AttributeError(name)

class ReadOnlyList:
    def __getattr__(self, key: str) -> object:
        if key in ("append", "clear"):
            raise RuntimeError(key)
        raise AttributeError(key)
"""
    cands = run_on_code(tmp_path, code, max_tier=2)
    assert cands == []


def test_hard_negative_variance_aware_override_and_external_subclass_guards(
    tmp_path: Path,
) -> None:
    code = """from collections.abc import Iterator, Mapping, Sequence
from typing import Any, override

from external_lib import ShellComplete

class BashComplete(ShellComplete):
    # Contravariant param narrowing (NT101) on public external-subclass method -> SKIP
    def handle(self, mode: str) -> int:
        if mode == "fast":
            return 1
        raise ValueError(mode)

    # Invariant mutable dict return (NT109) on public external-subclass method -> SKIP
    def source_vars(self) -> dict[str, Any]:
        return {"prog_name": "app", "shell": "bash"}

    # Invariant mutable list return (NT107) on public external-subclass method -> SKIP
    def items(self) -> list[int | None]:
        return [1, 2]

    # Covariant Mapping / Iterator / Sequence returns on external subclass -> SAFE!
    def readonly_vars(self) -> Mapping[str, Any]:
        return {"prog_name": "app"}

    def stream(self) -> Iterator[int | None]:
        yield 1

    def seq(self) -> Sequence[int | None]:
        return [1, 2]

    # Private helper on external subclass -> SAFE!
    def _internal_dict(self) -> dict[str, Any]:
        return {"k": 1}

    # Explicit @override even on a private method -> SKIP contravariant / invariant!
    @override
    def _hook(self, kind: str) -> dict[str, Any]:
        if kind == "a":
            return {"k": 1}
        raise ValueError(kind)
"""
    cands = run_on_code(tmp_path, code, max_tier=1)
    found = {(c.symbol.rsplit(".", maxsplit=1)[-1], c.code) for c in cands}

    # Skipped because contravariant param or invariant mutable return on external/override method
    assert ("handle", RuleCode.NT101) not in found
    assert ("source_vars", RuleCode.NT109) not in found
    assert ("items", RuleCode.NT107) not in found
    assert ("_hook", RuleCode.NT101) not in found
    assert ("_hook", RuleCode.NT109) not in found

    # Allowed because covariant return or private non-override helper
    assert ("readonly_vars", RuleCode.NT109) in found
    assert ("stream", RuleCode.NT107) in found
    assert ("seq", RuleCode.NT107) in found
    assert ("_internal_dict", RuleCode.NT109) in found
