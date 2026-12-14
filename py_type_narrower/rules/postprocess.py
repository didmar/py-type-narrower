"""Post-passes over candidates: enum scaffolds and Literal alias extraction."""

from __future__ import annotations

import keyword
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import libcst as cst

from py_type_narrower.body_analysis import filter_literals_by_kind
from py_type_narrower.models import (
    EnumScaffold,
    EvidenceItem,
    LiteralAliasScaffold,
    NarrowingCandidate,
    RuleCode,
    TargetKind,
)
from py_type_narrower.rules.literal_targets import (
    find_in_scope_enums,
    preferred_enum_base,
)
from py_type_narrower.rules.type_strings import to_pascal_case

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal as TypingLiteral

    from py_type_narrower.config import NarrowerConfig
    from py_type_narrower.cst_utils import ExtractedLiteral
    from py_type_narrower.indexer import CodebaseIndex


_ENUM_MEMBER_BAD_RE = re.compile(r"[^A-Za-z0-9]+")


def apply_enum_scaffolds(
    candidates: list[NarrowingCandidate],
    index: CodebaseIndex,
    config: NarrowerConfig,
) -> None:
    """Attach StrEnum/IntEnum scaffolds to local NT103 returns and private NT104 attributes."""
    taken_by_module: dict[str, set[str]] = {}
    for cand in candidates:
        if cand.is_fixable or cand.is_single_constant:
            continue
        if cand.code == RuleCode.NT103 and cand.target_kind == TargetKind.RETURN:
            _try_attach_nt103_enum_scaffold(cand, index, config, taken_by_module)
        elif (
            cand.code == RuleCode.NT104
            and cand.target_kind == TargetKind.ATTRIBUTE
            and not cand.is_public
            and cand.target_name is not None
        ):
            _try_attach_nt104_enum_scaffold(cand, index, config, taken_by_module)


@dataclass(frozen=True)
class _EnumScaffoldRequest:
    """Inputs for building a StrEnum/IntEnum scaffold for one NT103/NT104 candidate."""

    module_name: str
    primitive_kind: TypingLiteral["str", "int"]
    preferred_base: TypingLiteral["Enum", "IntEnum", "StrEnum"]
    matching: set[ExtractedLiteral]
    base_label: str
    anchor_symbol: str
    attr_name: str | None = None


def _try_attach_nt103_enum_scaffold(
    cand: NarrowingCandidate,
    index: CodebaseIndex,
    config: NarrowerConfig,
    taken_by_module: dict[str, set[str]],
) -> None:
    """Turn an advisory NT103 enum candidate into a fixable StrEnum/IntEnum scaffold."""
    func = index.functions.get(cand.symbol)
    if func is None or func.return_primitive_kind is None:
        return
    preferred_base = preferred_enum_base(func.return_primitive_kind, config)
    if preferred_base not in {"StrEnum", "IntEnum"}:
        return
    matching = set(
        filter_literals_by_kind(
            func.body_facts.returns.returned_literals, func.return_primitive_kind
        )
    )
    anchor_symbol = _top_level_symbol_for_candidate(cand, func.module_name)
    scaffold = _build_enum_scaffold(
        _EnumScaffoldRequest(
            module_name=func.module_name,
            primitive_kind=func.return_primitive_kind,
            preferred_base=preferred_base,
            matching=matching,
            base_label=func.name,
            anchor_symbol=anchor_symbol,
        ),
        index,
        taken_by_module,
    )
    if scaffold is None:
        return
    cand.suggested_type = scaffold.class_name
    cand.is_fixable = True
    cand.enum_scaffold = scaffold


def _try_attach_nt104_enum_scaffold(
    cand: NarrowingCandidate,
    index: CodebaseIndex,
    config: NarrowerConfig,
    taken_by_module: dict[str, set[str]],
) -> None:
    """Turn an advisory private NT104 enum candidate into a fixable StrEnum/IntEnum scaffold."""
    cls = index.classes.get(cand.symbol)
    if cls is None or cand.target_name is None:
        return
    fact = next((f for f in cls.attr_facts if f.name == cand.target_name), None)
    if fact is None or fact.kind != "literal" or fact.primitive_kind is None:
        return
    preferred_base = preferred_enum_base(fact.primitive_kind, config)
    if preferred_base not in {"StrEnum", "IntEnum"}:
        return
    matching = set(filter_literals_by_kind(set(fact.observed_literals), fact.primitive_kind))
    anchor_symbol = _top_level_symbol_for_candidate(cand, cls.module_name)
    scaffold = _build_enum_scaffold(
        _EnumScaffoldRequest(
            module_name=cls.module_name,
            primitive_kind=fact.primitive_kind,
            preferred_base=preferred_base,
            matching=matching,
            base_label=f"{cls.name}_{fact.name}",
            anchor_symbol=anchor_symbol,
            attr_name=fact.name,
        ),
        index,
        taken_by_module,
    )
    if scaffold is None:
        return
    cand.suggested_type = scaffold.class_name
    cand.is_fixable = True
    cand.enum_scaffold = scaffold


_LITERAL_ALIAS_RULES: frozenset[RuleCode] = frozenset(
    {RuleCode.NT101, RuleCode.NT103, RuleCode.NT104, RuleCode.NT201, RuleCode.NT203}
)
_MIN_EXTRACTED_ALIAS_REUSE = 2


def _build_enum_scaffold(
    req: _EnumScaffoldRequest,
    index: CodebaseIndex,
    taken_by_module: dict[str, set[str]],
) -> EnumScaffold | None:
    """Build an EnumScaffold reusing an existing StrEnum/IntEnum or creating a new one."""
    if len(req.matching) < _MIN_EXTRACTED_ALIAS_REUSE:
        return None
    in_scope = find_in_scope_enums(req.module_name, index)
    existing_matches = [
        (name, cls)
        for name, cls in sorted(in_scope.items())
        if cls.enum_kind == req.primitive_kind
        and cls.enum_values == req.matching
        and cls.enum_member_pairs
    ]
    if len(existing_matches) == 1:
        enum_name, enum_cls = existing_matches[0]
        members = tuple(
            (m, v.value)
            for m, v in enum_cls.enum_member_pairs
            if isinstance(v.value, (str, int)) and not isinstance(v.value, bool)
        )
        return EnumScaffold(
            class_name=enum_name,
            base_class=req.preferred_base,
            members=members,
            anchor_symbol=req.anchor_symbol,
            define_class=False,
            attr_name=req.attr_name,
        )

    members_built = _derive_enum_member_pairs(req.matching)
    if members_built is None:
        return None
    taken = taken_by_module.setdefault(
        req.module_name, _collect_module_taken_names(req.module_name, index)
    )
    base_pascal = to_pascal_case(req.base_label) or "Value"
    class_name = base_pascal if base_pascal not in taken else f"{base_pascal}Enum"
    if class_name in taken:
        idx = 2
        while f"{base_pascal}Enum{idx}" in taken:
            idx += 1
        class_name = f"{base_pascal}Enum{idx}"
    taken.add(class_name)
    return EnumScaffold(
        class_name=class_name,
        base_class=req.preferred_base,
        members=members_built,
        anchor_symbol=req.anchor_symbol,
        define_class=True,
        attr_name=req.attr_name,
    )


def _derive_enum_member_pairs(
    matching: set[ExtractedLiteral],
) -> tuple[tuple[str, str | int], ...] | None:
    """Map sorted str/int literals to unique valid UPPER_SNAKE_CASE enum member names."""
    pairs: list[tuple[str, str | int]] = []
    seen_names: set[str] = set()
    sorted_lits = sorted(matching, key=lambda lit: (lit.kind, str(lit.value)))
    for lit in sorted_lits:
        if isinstance(lit.value, bool) or not isinstance(lit.value, (str, int)):
            return None
        member = _literal_to_enum_member_name(lit.value)
        if member is None or member in seen_names:
            return None
        seen_names.add(member)
        pairs.append((member, lit.value))
    return tuple(pairs)


def _literal_to_enum_member_name(val: str | int) -> str | None:
    """Convert one str or int literal into a valid UPPER_SNAKE_CASE enum member identifier."""
    if isinstance(val, int):
        return f"NEG_{abs(val)}" if val < 0 else f"V_{val}"
    cleaned = _ENUM_MEMBER_BAD_RE.sub("_", val.strip()).strip("_").upper()
    if not cleaned:
        return None
    if cleaned[0].isdigit():
        cleaned = f"V_{cleaned}"
    if keyword.iskeyword(cleaned.lower()) or not cleaned.isidentifier():
        return None
    return cleaned


_MIN_EXTRACTED_ALIAS_VALUES = 4


def apply_literal_alias_extractions(
    candidates: list[NarrowingCandidate],
    index: CodebaseIndex,
) -> None:
    """Extract reused (>=2 uses) or large (>=4 values) inline `Literal[...]` into TypeAliases."""
    groups: dict[tuple[Path, str], list[NarrowingCandidate]] = {}
    for cand in candidates:
        if (
            cand.is_fixable
            and cand.needs_literal_import
            and cand.code in _LITERAL_ALIAS_RULES
            and cand.suggested_type.startswith("Literal[")
            and cand.suggested_type.endswith("]")
        ):
            groups.setdefault((cand.file, cand.suggested_type), []).append(cand)

    taken_by_module: dict[str, set[str]] = {}
    for (file_path, lit_type), group in groups.items():
        if (
            len(group) < _MIN_EXTRACTED_ALIAS_REUSE
            and _count_literal_items(lit_type) < _MIN_EXTRACTED_ALIAS_VALUES
        ):
            continue
        group_sorted = sorted(group, key=lambda c: (c.line, c.col))
        module_name = _module_name_for_file(file_path, index)
        taken = taken_by_module.setdefault(
            module_name, _collect_module_taken_names(module_name, index)
        )
        alias_name = _make_literal_alias_name(group_sorted, taken)
        taken.add(alias_name)
        anchor_symbol = _top_level_symbol_for_candidate(group_sorted[0], module_name)
        scaffold = LiteralAliasScaffold(
            alias_name=alias_name,
            literal_type=lit_type,
            anchor_symbol=anchor_symbol,
        )
        for cand in group_sorted:
            cand.suggested_type = alias_name
            cand.literal_alias_scaffold = scaffold
            cand.evidence.append(
                EvidenceItem(
                    kind="extract_literal_alias",
                    detail=f"Extracted `{alias_name}: TypeAlias = {lit_type}`",
                )
            )


def _count_literal_items(lit_type: str) -> int:
    """Count top-level literal elements inside a `Literal[...]` string."""
    try:
        expr = cst.parse_expression(lit_type)
    except cst.ParserSyntaxError:
        return 0
    return len(expr.slice) if isinstance(expr, cst.Subscript) else 0


def _module_name_for_file(file_path: Path, index: CodebaseIndex) -> str:
    """Look up the module name associated with `file_path` in `index`."""
    resolved = file_path.resolve()
    for fn in index.functions.values():
        if fn.file.resolve() == resolved:
            return fn.module_name
    for cls in index.classes.values():
        if cls.file.resolve() == resolved:
            return cls.module_name
    return file_path.stem


def _collect_module_taken_names(module_name: str, index: CodebaseIndex) -> set[str]:
    """Collect class, function, import, and alias names already used in `module_name`."""
    taken: set[str] = set(index.module_imports.get(module_name, ()))
    taken.update(index.module_literal_aliases.get(module_name, ()))
    taken.update(index.module_typevars.get(module_name, ()))
    for cls in index.classes.values():
        if cls.module_name == module_name:
            taken.add(cls.name)
    for fn in index.functions.values():
        if fn.module_name == module_name and not fn.is_method:
            taken.add(fn.name)
    return taken


def _make_literal_alias_name(group: list[NarrowingCandidate], taken: set[str]) -> str:
    """Choose a clean, collision-free PascalCase TypeAlias name for a literal group."""
    target_names = {c.target_name for c in group if c.target_name}
    if len(target_names) == 1:
        base = to_pascal_case(next(iter(target_names)))
    else:
        first_sym = group[0].symbol.rsplit(".", maxsplit=1)[-1]
        base = to_pascal_case(first_sym)
    if not base:
        base = "Literal"
    candidates = [f"{base}Literal" if base in taken else base, f"{base}Literal", f"{base}Type"]
    for name in candidates:
        if name not in taken:
            return name
    idx = 2
    while f"{base}Literal{idx}" in taken:
        idx += 1
    return f"{base}Literal{idx}"


def _top_level_symbol_for_candidate(cand: NarrowingCandidate, module_name: str) -> str:
    """Extract the top-level class or function name from `cand.symbol`."""
    prefix = f"{module_name}."
    rel = cand.symbol.removeprefix(prefix)
    return rel.split(".", maxsplit=1)[0]
