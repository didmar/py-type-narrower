"""Narrowing rule implementations (Tier 1 local rules and Tier 2 whole-repo rules)."""

from __future__ import annotations

import fnmatch
import keyword
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

import libcst as cst

from py_type_narrower.body_analysis import filter_literals_by_kind
from py_type_narrower.cst_utils import (
    DictAnnotationSpec,
    ExtractedLiteral,
    extract_any_container_return,
    extract_optional_container_return,
    extract_required_inner,
    extract_str_key_dict_annotation,
    extract_union_members,
    extract_variadic_tuple_element,
    format_literal_type,
    format_literal_values,
    format_union_type,
    matches_union_member,
)
from py_type_narrower.ignores import is_ignored
from py_type_narrower.models import (
    EnumScaffold,
    EvidenceItem,
    LiteralAliasScaffold,
    NarrowingCandidate,
    RuleCode,
    TargetKind,
    Tier,
    TypedDictScaffold,
)
from py_type_narrower.scorer import (
    CallSiteScoreContext,
    ConstantBoolScoreContext,
    OptionalParamScoreContext,
    score_tier1_always_initialized_attr,
    score_tier1_concrete_any_return,
    score_tier1_container_non_none,
    score_tier1_fixed_tuple_return,
    score_tier1_guarded_param,
    score_tier1_literal_return,
    score_tier1_structured_dict_return,
    score_tier1_unused_optional_return,
    score_tier1_unused_union_return,
    score_tier2_callsite_literal,
    score_tier2_constant_bool_param,
    score_tier2_unused_optional_param,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import Literal as TypingLiteral

    from py_type_narrower.body_analysis import ParamGuardInfo, ReturnSummary
    from py_type_narrower.class_analysis import ClassAttrFact
    from py_type_narrower.config import NarrowerConfig
    from py_type_narrower.indexer import (
        ClassInfo,
        CodebaseIndex,
        FieldInfo,
        FunctionInfo,
        ObservedArg,
        ParamCallStats,
        ParamInfo,
    )

    Tier1FunctionRule = Callable[[FunctionInfo, "_RuleEvalContext"], list[NarrowingCandidate]]
    Tier2ParamRule = Callable[
        [FunctionInfo, ParamInfo, ParamCallStats, "_RuleEvalContext"],
        NarrowingCandidate | None,
    ]

# Python data-model protocol methods whose signatures are fixed by the runtime/typeshed.
# User-defined API dunders like __init__, __call__, and __getitem__ are intentionally excluded.
DATA_MODEL_DUNDER_METHODS: frozenset[str] = frozenset(
    {
        "__repr__",
        "__str__",
        "__bytes__",
        "__format__",
        "__exit__",
        "__aexit__",
        "__bool__",
        "__len__",
        "__length_hint__",
        "__hash__",
        "__index__",
        "__int__",
        "__float__",
        "__complex__",
        "__eq__",
        "__ne__",
        "__lt__",
        "__le__",
        "__gt__",
        "__ge__",
        "__contains__",
        "__dir__",
        "__getattr__",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
        "__sizeof__",
        "__fspath__",
    }
)

# PEP 562 module-level protocol hooks with fixed runtime signatures.
MODULE_DUNDER_FUNCTIONS: frozenset[str] = frozenset({"__getattr__", "__dir__"})


@dataclass(frozen=True)
class _RuleEvalContext:
    """Shared read-only evaluation context threaded across rule evaluators."""

    index: CodebaseIndex
    config: NarrowerConfig
    active: set[RuleCode]
    resolved_targets: set[Path] | None = None


def run_rules(
    index: CodebaseIndex,
    config: NarrowerConfig,
    *,
    target_files: set[Path] | None = None,
) -> list[NarrowingCandidate]:
    """Evaluate all enabled narrowing rules against a CodebaseIndex.

    When `target_files` is provided, only definitions inside those files are reported,
    while the full index still supplies cross-file call sites and class hierarchies.
    """
    resolved_targets = {p.resolve() for p in target_files} if target_files is not None else None
    ctx = _RuleEvalContext(
        index=index,
        config=config,
        active=config.active_rules(),
        resolved_targets=resolved_targets,
    )
    candidates: list[NarrowingCandidate] = []

    for func in sorted(index.functions.values(), key=lambda f: (str(f.file), f.line, f.col)):
        if resolved_targets is not None and func.file.resolve() not in resolved_targets:
            continue
        if func.is_test_file and not config.include_test_files:
            continue
        _evaluate_function_rules(func, ctx, candidates)

    for cls in sorted(index.classes.values(), key=lambda c: (str(c.file), c.line, c.col)):
        if resolved_targets is not None and cls.file.resolve() not in resolved_targets:
            continue
        if cls.is_test_file and not config.include_test_files:
            continue
        _evaluate_class_rules(cls, ctx, candidates)

    filtered = _filter_ignored_and_scored(candidates, index, config)
    if config.extract_literal_alias and config.literal_style == "literal":
        _apply_literal_alias_extractions(filtered, index)
    if config.scaffold_enum and config.literal_style == "enum":
        _apply_enum_scaffolds(filtered, index, config)
    return filtered


_ENUM_MEMBER_BAD_RE = re.compile(r"[^A-Za-z0-9]+")


def _apply_enum_scaffolds(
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
    preferred_base = _preferred_enum_base(func.return_primitive_kind, config)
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
    preferred_base = _preferred_enum_base(fact.primitive_kind, config)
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
    in_scope = _in_scope_enums(req.module_name, index)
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
    base_pascal = _to_pascal_case(req.base_label) or "Value"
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


def _apply_literal_alias_extractions(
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
        base = _to_pascal_case(next(iter(target_names)))
    else:
        first_sym = group[0].symbol.rsplit(".", maxsplit=1)[-1]
        base = _to_pascal_case(first_sym)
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


def _evaluate_function_rules(
    func: FunctionInfo,
    ctx: _RuleEvalContext,
    out: list[NarrowingCandidate],
) -> None:
    """Run Tier 1 and Tier 2 rules on a single FunctionInfo."""
    if ctx.config.max_tier >= Tier.LOCAL:
        _run_tier1_function_rules(func, ctx, out)
    if ctx.config.max_tier >= Tier.WHOLE_REPO:
        _run_tier2_function_rules(func, ctx, out)


def _evaluate_class_rules(
    cls: ClassInfo,
    ctx: _RuleEvalContext,
    out: list[NarrowingCandidate],
) -> None:
    """Run Tier 1 (NT104) and Tier 2 (NT203) rules on a single ClassInfo."""
    if ctx.config.max_tier >= Tier.LOCAL and RuleCode.NT104 in ctx.active:
        out.extend(_rule_nt104_always_initialized_attrs(cls, ctx))
    if ctx.config.max_tier >= Tier.WHOLE_REPO and (
        RuleCode.NT203 in ctx.active or RuleCode.NT207 in ctx.active
    ):
        out.extend(_rule_nt203_structured_fields(cls, ctx))


def _run_tier1_function_rules(
    func: FunctionInfo,
    ctx: _RuleEvalContext,
    out: list[NarrowingCandidate],
) -> None:
    """Evaluate local high-confidence function rules in priority order."""
    rules: tuple[tuple[RuleCode, Tier1FunctionRule], ...] = (
        (RuleCode.NT101, _rule_nt101_guarded_params),
        (RuleCode.NT110, _rule_nt110_guarded_any_params),
        (RuleCode.NT105, _rule_nt105_unused_union_return),
        (RuleCode.NT102, _rule_nt102_unused_optional_return),
        (RuleCode.NT103, _rule_nt103_literal_return),
        (RuleCode.NT106, _rule_nt106_fixed_tuple_return),
        (RuleCode.NT107, _rule_nt107_container_non_none_return),
        (RuleCode.NT108, _rule_nt108_concrete_any_return),
        (RuleCode.NT109, _rule_nt109_structured_dict_return),
        (RuleCode.NT111, _rule_nt111_container_any_return),
        (RuleCode.NT112, _rule_nt112_never_return),
    )
    seen_targets: set[tuple[TargetKind, str | None]] = set()
    for code, rule_fn in rules:
        if code not in ctx.active:
            continue
        for cand in rule_fn(func, ctx):
            target = (cand.target_kind, cand.target_name)
            if target not in seen_targets:
                seen_targets.add(target)
                out.append(cand)


def _run_tier2_function_rules(
    func: FunctionInfo,
    ctx: _RuleEvalContext,
    out: list[NarrowingCandidate],
) -> None:
    """Evaluate whole-repo call-site function rules (NT201, NT204, NT202, NT205, NT206)."""
    if _skip_param_narrowing_for_hierarchy(func):
        return
    tier1_params = {
        c.target_name
        for c in out
        if c.symbol == func.qualname and c.code in {RuleCode.NT101, RuleCode.NT110}
    }
    for param in _non_receiver_params(func):
        if param.name in tier1_params:
            continue
        guarded = _extract_nt101_matching_literals(func, param, ctx.index)
        if guarded is not None and _has_incompatible_nt101_caller(func, param, guarded[0], ctx):
            continue
        stats = ctx.index.call_stats.get((func.qualname, param.name))
        if stats is None or not stats.observations or stats.has_dynamic_star_call:
            continue
        cand = _evaluate_param_tier2(func, param, stats, ctx)
        if cand is not None:
            out.append(cand)


def _evaluate_param_tier2(
    func: FunctionInfo,
    param: ParamInfo,
    stats: ParamCallStats,
    ctx: _RuleEvalContext,
) -> NarrowingCandidate | None:
    """Evaluate Tier 2 parameter rules in priority order (NT201, NT204, NT202, NT205, NT206)."""
    rules: tuple[tuple[RuleCode, Tier2ParamRule], ...] = (
        (RuleCode.NT201, _rule_nt201_callsite_literal),
        (RuleCode.NT204, _rule_nt204_unused_union_param),
        (RuleCode.NT202, _rule_nt202_unused_optional_param),
        (RuleCode.NT205, _rule_nt205_constant_bool_param),
        (RuleCode.NT206, _rule_nt206_callsite_structured_dict),
        (RuleCode.NT207, _rule_nt207_callsite_any_param),
    )
    for code, rule_fn in rules:
        if code not in ctx.active:
            continue
        cand = rule_fn(func, param, stats, ctx)
        if cand is not None:
            return cand
    return None


_MAX_NT110_UNION_MEMBERS = 6


def _rule_nt101_guarded_params(
    func: FunctionInfo,
    ctx: _RuleEvalContext,
) -> list[NarrowingCandidate]:
    """NT101: Parameter typed str/int is exhaustively guarded to specific literals in body."""
    if _skip_param_narrowing_for_hierarchy(func):
        return []

    results: list[NarrowingCandidate] = []
    for param in _non_receiver_params(func):
        if param.primitive_kind is None:
            continue
        extracted = _extract_nt101_matching_literals(func, param, ctx.index)
        if extracted is None:
            continue
        matching, reasons = extracted
        if len(matching) > ctx.config.max_literals:
            continue
        if _has_incompatible_nt101_caller(func, param, matching, ctx):
            continue

        resolution = _resolve_literal_target(
            matching=matching,
            primitive_kind=param.primitive_kind,
            module_name=func.module_name,
            ctx=ctx,
        )
        evidence = [
            EvidenceItem(kind="body_guard", detail=reason, file=func.file, line=func.line)
            for reason in reasons
        ]
        if resolution.evidence_item is not None:
            evidence.append(resolution.evidence_item)
        results.append(
            NarrowingCandidate(
                code=RuleCode.NT101,
                tier=Tier.LOCAL,
                file=func.file,
                line=param.line,
                col=param.col,
                symbol=func.qualname,
                target_kind=TargetKind.PARAMETER,
                target_name=param.name,
                current_type=param.annotation_str or param.primitive_kind or "str",
                suggested_type=resolution.suggested_type,
                needs_literal_import=resolution.needs_literal_import,
                message=(
                    f"Parameter `{param.name}` in `{func.name}` is guarded to "
                    f"{resolution.display_values} in the function body{resolution.advisory_suffix}"
                ),
                evidence=evidence,
                score=score_tier1_guarded_param(is_private=func.is_private),
                is_public=not func.is_private,
                is_single_constant=len(matching) == 1,
                is_fixable=resolution.is_fixable,
            )
        )
    return results


def _has_incompatible_nt101_caller(
    func: FunctionInfo,
    param: ParamInfo,
    matching: set[ExtractedLiteral],
    ctx: _RuleEvalContext,
    visiting: frozenset[tuple[str, str]] = frozenset(),
) -> bool:
    """Return True if any indexed caller passes a non-literal or out-of-set argument to `param`.

    Intentionally includes callers from test files (`obs.is_test_caller`), consistent with
    NT201-NT206: `is_test_path` is only a path heuristic and many repos type-check `tests/`,
    so ignoring test callers would make Tier 1 auto-fixes unsound without `--verify`. Users
    who do not type-check tests can exclude them via `--exclude tests`.
    """
    stats = ctx.index.call_stats.get((func.qualname, param.name))
    if stats is None:
        return False
    if stats.has_dynamic_star_call:
        return True
    current_key = (func.qualname, param.name)
    next_visiting = visiting | {current_key}
    return any(
        not _is_compatible_nt101_observation(obs, current_key, matching, ctx, next_visiting)
        for obs in stats.observations
    )


def _is_compatible_nt101_observation(
    obs: ObservedArg,
    current_key: tuple[str, str],
    matching: set[ExtractedLiteral],
    ctx: _RuleEvalContext,
    visiting: frozenset[tuple[str, str]],
) -> bool:
    """Return True if a single call-site observation is compatible with NT101 `matching`."""
    if not obs.is_unknown and not obs.is_none and obs.literals:
        return all(lit in matching for lit in obs.literals)
    if obs.is_none or obs.forwarded_from is None:
        return False
    if obs.forwarded_from == current_key:
        return True
    return _is_compatible_forwarded_nt101_param(obs.forwarded_from, matching, ctx, visiting)


def _is_compatible_forwarded_nt101_param(
    caller_key: tuple[str, str],
    matching: set[ExtractedLiteral],
    ctx: _RuleEvalContext,
    visiting: frozenset[tuple[str, str]],
) -> bool:
    """Return True if `caller_key` is itself NT101-narrowable to a subset of `matching`."""
    resolved = _resolve_narrowable_nt101_caller_param(caller_key, ctx)
    if resolved is None:
        return False
    caller_fn, caller_param = resolved
    extracted = _extract_nt101_matching_literals(caller_fn, caller_param, ctx.index)
    if extracted is None:
        return False
    caller_matching, _reasons = extracted
    if len(caller_matching) > ctx.config.max_literals or not caller_matching.issubset(matching):
        return False
    if caller_key in visiting:
        return True
    return not _has_incompatible_nt101_caller(
        caller_fn, caller_param, caller_matching, ctx, visiting
    )


def _resolve_narrowable_nt101_caller_param(
    caller_key: tuple[str, str],
    ctx: _RuleEvalContext,
) -> tuple[FunctionInfo, ParamInfo] | None:
    """Return `(caller_fn, caller_param)` if `caller_key` is eligible for NT101 narrowing."""
    if RuleCode.NT101 not in ctx.active:
        return None
    caller_qual, caller_param_name = caller_key
    caller_fn = ctx.index.functions.get(caller_qual)
    if (
        caller_fn is None
        or _skip_param_narrowing_for_hierarchy(caller_fn)
        or (
            ctx.resolved_targets is not None
            and caller_fn.file.resolve() not in ctx.resolved_targets
        )
        or (caller_fn.is_test_file and not ctx.config.include_test_files)
        or score_tier1_guarded_param(is_private=caller_fn.is_private) < ctx.config.min_confidence
    ):
        return None
    caller_param = next(
        (p for p in _non_receiver_params(caller_fn) if p.name == caller_param_name),
        None,
    )
    if caller_param is None:
        return None
    file_ignores = ctx.index.ignores.get(caller_fn.file, {})
    if is_ignored(file_ignores, caller_param.line, RuleCode.NT101.value):
        return None
    return (caller_fn, caller_param)


def _extract_nt101_matching_literals(
    func: FunctionInfo,
    param: ParamInfo,
    index: CodebaseIndex,
) -> tuple[set[ExtractedLiteral], list[str]] | None:
    """Return `(matching_literals, reasons)` if `param` has a strict body guard, else None."""
    if param.primitive_kind is None:
        return None
    guard = func.body_facts.param_guards.get(param.name)
    if guard is None:
        return None
    matching, reasons = _collect_guarded_literals_for_param(func, param, guard, index)
    if not matching:
        return None
    if param.has_default and param.default_literal is not None:
        if param.default_literal.kind != param.primitive_kind:
            return None
        matching = matching | {param.default_literal}
    return (matching, reasons)


def _collect_guarded_literals_for_param(
    func: FunctionInfo,
    param: ParamInfo,
    guard: ParamGuardInfo,
    index: CodebaseIndex,
) -> tuple[set[ExtractedLiteral], list[str]]:
    """Combine explicit body-guard literals with values from in-scope StrEnum/IntEnum coercions."""
    if param.primitive_kind is None:
        return (set(), [])
    matching = set(filter_literals_by_kind(guard.strict_literals, param.primitive_kind))
    reasons = list(guard.strict_evidence)
    if matching:
        return (matching, reasons)

    in_scope_enums = _in_scope_enums(func.module_name, index)
    for callee in sorted(guard.coerced_enum_names):
        enum_cls = in_scope_enums.get(callee)
        if (
            enum_cls is not None
            and enum_cls.enum_kind == param.primitive_kind
            and enum_cls.enum_values
        ):
            matching.update(enum_cls.enum_values)
            reasons.append(f"Coerced via `{callee}({param.name})`")
    return (matching, reasons)


def _rule_nt102_unused_optional_return(
    func: FunctionInfo,
    ctx: _RuleEvalContext,
) -> list[NarrowingCandidate]:
    """NT102: Return type `T | None` never returns `None` along any path."""
    if (
        func.return_optional_inner is None
        or func.return_annotation_str is None
        or _skip_return_narrowing_for_protocol(func, ctx.config)
    ):
        return []
    ret = func.body_facts.returns
    if ret.is_stub or ret.is_generator or not ret.has_returns:
        return []
    if ret.returns_none or ret.can_fallthrough or not ret.all_returns_non_none:
        return []

    return [
        NarrowingCandidate(
            code=RuleCode.NT102,
            tier=Tier.LOCAL,
            file=func.file,
            line=func.return_line,
            col=func.return_col,
            symbol=func.qualname,
            target_kind=TargetKind.RETURN,
            target_name=None,
            current_type=func.return_annotation_str,
            suggested_type=func.return_optional_inner,
            needs_literal_import=False,
            message=(
                f"Return type of `{func.name}` is `{func.return_annotation_str}`, "
                f"but all return paths are non-None; narrow to `{func.return_optional_inner}`"
            ),
            evidence=[
                EvidenceItem(
                    kind="return_analysis",
                    detail="All return statements return non-None values and control flow cannot fall through",
                    file=func.file,
                    line=func.line,
                )
            ],
            score=score_tier1_unused_optional_return(is_private=func.is_private),
            is_public=not func.is_private,
        )
    ]


def _rule_nt103_literal_return(
    func: FunctionInfo,
    ctx: _RuleEvalContext,
) -> list[NarrowingCandidate]:
    """NT103: Return type `str`/`int` only returns constant literals or members of an Enum."""
    ret = func.body_facts.returns
    if (
        func.return_primitive_kind is None
        or func.return_annotation_str is None
        or func.is_override
        or _skip_return_narrowing_for_protocol(func, ctx.config)
        or ret.is_stub
        or ret.is_generator
        or not ret.has_returns
        or ret.can_fallthrough
    ):
        return []

    enum_cand = _try_enum_member_return_candidate(func, ctx)
    if enum_cand is not None:
        return [enum_cand]

    if ret.has_non_literal_return or not ret.returned_literals:
        return []

    matching = filter_literals_by_kind(ret.returned_literals, func.return_primitive_kind)
    if (
        len(matching) != len(ret.returned_literals)
        or not matching
        or len(matching) > ctx.config.max_literals
        or _has_prose_or_overlong_literal(matching)
        or (len(matching) == 1 and func.in_external_subclass and not func.is_private)
        or _suppress_nt103_by_caller_usage(func, ctx)
    ):
        return []

    resolution = _resolve_literal_target(
        matching=matching,
        primitive_kind=func.return_primitive_kind,
        module_name=func.module_name,
        ctx=ctx,
    )
    evidence = [
        EvidenceItem(
            kind="return_literals",
            detail=f"Every return statement yields a constant in {resolution.display_values}",
            file=func.file,
            line=func.line,
        )
    ]
    if resolution.evidence_item is not None:
        evidence.append(resolution.evidence_item)
    return [
        NarrowingCandidate(
            code=RuleCode.NT103,
            tier=Tier.LOCAL,
            file=func.file,
            line=func.return_line,
            col=func.return_col,
            symbol=func.qualname,
            target_kind=TargetKind.RETURN,
            target_name=None,
            current_type=func.return_annotation_str,
            suggested_type=resolution.suggested_type,
            needs_literal_import=resolution.needs_literal_import,
            message=(
                f"Return type of `{func.name}` is `{func.return_annotation_str}`, "
                f"but it only returns {resolution.display_values}{resolution.advisory_suffix}"
            ),
            evidence=evidence,
            score=score_tier1_literal_return(
                is_private=func.is_private, closed_world=ctx.config.closed_world
            ),
            is_public=not func.is_private,
            is_single_constant=len(matching) == 1,
            is_fixable=resolution.is_fixable,
        )
    ]


def _suppress_nt103_by_caller_usage(
    func: FunctionInfo,
    ctx: _RuleEvalContext,
) -> bool:
    """Suppress NT103 when callers use an int return as a numeric scalar or only feed open sinks."""
    if func.return_primitive_kind is None:
        return False
    use_stats = ctx.index.return_use_stats.get(func.qualname)
    if use_stats is None or use_stats.total_calls == 0:
        return False
    if func.return_primitive_kind == "int" and use_stats.used_as_numeric_scalar:
        return True
    return (
        not use_stats.used_in_categorical_check
        and not use_stats.escapes_via_return
        and bool(use_stats.sinks)
        and use_stats.sink_call_count >= use_stats.total_calls
        and all(
            _is_sink_open_domain(sink, func.return_primitive_kind, ctx) for sink in use_stats.sinks
        )
    )


def _is_sink_open_domain(
    sink: tuple[TypingLiteral["param", "field"], str, str],
    primitive_kind: TypingLiteral["str", "int"],
    ctx: _RuleEvalContext,
) -> bool:
    """Return True if an indexed param/field sink receives dynamic values or > max_literals."""
    sink_stats = _lookup_matching_sink_stats(sink, primitive_kind, ctx.index)
    if sink_stats is None:
        return False
    if sink_stats.has_dynamic_star_call:
        return True
    sink_literals: set[ExtractedLiteral] = set()
    for obs in sink_stats.observations:
        if obs.is_test_caller:
            continue
        obs_lits = _resolve_sink_observation_literals(obs, primitive_kind, ctx.index)
        if obs_lits is None:
            return True
        sink_literals.update(obs_lits)
    return len(sink_literals) > ctx.config.max_literals


def _lookup_matching_sink_stats(
    sink: tuple[TypingLiteral["param", "field"], str, str],
    primitive_kind: TypingLiteral["str", "int"],
    index: CodebaseIndex,
) -> ParamCallStats | None:
    """Return ParamCallStats if the sink exists and is annotated with `primitive_kind`."""
    sink_kind, owner_qual, slot_name = sink
    if sink_kind == "param":
        callee = index.functions.get(owner_qual)
        if callee is None:
            return None
        param = next((p for p in callee.parameters if p.name == slot_name), None)
        if param is None or param.primitive_kind != primitive_kind:
            return None
        return index.call_stats.get((owner_qual, slot_name))
    cls = index.classes.get(owner_qual)
    if cls is None:
        return None
    fld = next((f for f in cls.fields if f.name == slot_name), None)
    if fld is None or fld.primitive_kind != primitive_kind:
        return None
    return index.field_stats.get((owner_qual, slot_name))


def _resolve_sink_observation_literals(
    obs: ObservedArg,
    primitive_kind: TypingLiteral["str", "int"],
    index: CodebaseIndex,
) -> set[ExtractedLiteral] | None:
    """Return observed literals for one sink argument, or None if the argument is dynamic."""
    if obs.source_func is not None:
        src_fn = index.functions.get(obs.source_func)
        if src_fn is None:
            return None
        ret = src_fn.body_facts.returns
        if ret.has_non_literal_return or not ret.returned_literals:
            return None
        matching = filter_literals_by_kind(ret.returned_literals, primitive_kind)
        return set(matching) if len(matching) == len(ret.returned_literals) else None
    if obs.is_unknown or obs.is_none or not obs.literals:
        return None
    matching = filter_literals_by_kind(set(obs.literals), primitive_kind)
    return set(matching) if len(matching) == len(obs.literals) else None


def _try_enum_member_return_candidate(
    func: FunctionInfo,
    ctx: _RuleEvalContext,
) -> NarrowingCandidate | None:
    """Narrow `-> str` / `-> int` to an in-scope StrEnum/IntEnum when all returns are its members."""
    ret = func.body_facts.returns
    if (
        not ret.all_returns_enum_attr
        or not ret.returned_enum_attrs
        or func.return_annotation_str is None
    ):
        return None
    cls_names = {cls_name for cls_name, _member in ret.returned_enum_attrs}
    if len(cls_names) != 1:
        return None
    enum_name = next(iter(cls_names))
    enum_cls = _in_scope_enums(func.module_name, ctx.index).get(enum_name)
    if enum_cls is None or enum_cls.enum_kind != func.return_primitive_kind:
        return None
    if not all(member in enum_cls.enum_members for _cls, member in ret.returned_enum_attrs):
        return None
    if len(ret.returned_enum_attrs) == 1 and func.in_external_subclass and not func.is_private:
        return None

    return NarrowingCandidate(
        code=RuleCode.NT103,
        tier=Tier.LOCAL,
        file=func.file,
        line=func.return_line,
        col=func.return_col,
        symbol=func.qualname,
        target_kind=TargetKind.RETURN,
        target_name=None,
        current_type=func.return_annotation_str,
        suggested_type=enum_name,
        needs_literal_import=False,
        message=(
            f"Return type of `{func.name}` is `{func.return_annotation_str}`, "
            f"but every return yields a `{enum_name}` enum member"
        ),
        evidence=[
            EvidenceItem(
                kind="return_enum_members",
                detail=f"All return statements yield members of `{enum_name}`",
                file=func.file,
                line=func.line,
            )
        ],
        score=score_tier1_literal_return(
            is_private=func.is_private, closed_world=ctx.config.closed_world
        ),
        is_public=not func.is_private,
    )


def _rule_nt104_always_initialized_attrs(
    cls: ClassInfo,
    ctx: _RuleEvalContext,
) -> list[NarrowingCandidate]:
    """NT104: Class attributes narrowable via class-local Optional, Literal, Enum, or Union analysis."""
    has_subclasses = _class_has_subclasses(cls, ctx.index)
    results: list[NarrowingCandidate] = []
    for fact in cls.attr_facts:
        cand = _evaluate_single_attr_fact(cls, fact, ctx, has_subclasses=has_subclasses)
        if cand is not None:
            results.append(cand)
    return results


def _evaluate_single_attr_fact(
    cls: ClassInfo,
    fact: ClassAttrFact,
    ctx: _RuleEvalContext,
    *,
    has_subclasses: bool,
) -> NarrowingCandidate | None:
    """Turn a ClassAttrFact (optional, enum_attr, literal, or union) into an NT104 candidate if eligible."""
    if fact.kind == "optional" and fact.optional_inner is not None:
        loc_note = "in `__init__`" if fact.declared_in_init else "on class body and `__init__`"
        return NarrowingCandidate(
            code=RuleCode.NT104,
            tier=Tier.LOCAL,
            file=cls.file,
            line=fact.line,
            col=fact.col,
            symbol=cls.qualname,
            target_kind=TargetKind.ATTRIBUTE,
            target_name=fact.name,
            current_type=fact.annotation_str,
            suggested_type=fact.optional_inner,
            needs_literal_import=False,
            message=(
                f"Attribute `{cls.name}.{fact.name}` is `{fact.annotation_str}`, "
                f"but is always initialized non-None in `__init__` and never assigned None; "
                f"narrow to `{fact.optional_inner}`"
            ),
            evidence=[
                EvidenceItem(
                    kind="class_attr_analysis",
                    detail=f"Always assigned non-None {loc_note} and never mutated to None",
                    file=cls.file,
                    line=fact.line,
                )
            ],
            score=score_tier1_always_initialized_attr(is_private=cls.is_private),
            is_public=not cls.is_private,
            drop_none_default=fact.has_none_default,
        )
    if has_subclasses:
        return None
    if fact.kind == "enum_attr":
        return _nt104_enum_attr_candidate(cls, fact, ctx)
    if fact.kind == "literal":
        return _nt104_literal_attr_candidate(cls, fact, ctx)
    if fact.kind == "union":
        return _nt104_union_attr_candidate(cls, fact)
    return None


def _nt104_enum_attr_candidate(
    cls: ClassInfo,
    fact: ClassAttrFact,
    ctx: _RuleEvalContext,
) -> NarrowingCandidate | None:
    """Build an NT104 candidate when a str/int class attribute is only assigned StrEnum/IntEnum members."""
    if fact.primitive_kind is None or not fact.observed_enum_attrs:
        return None
    cls_names = {cls_name for cls_name, _member in fact.observed_enum_attrs}
    if len(cls_names) != 1:
        return None
    enum_name = next(iter(cls_names))
    enum_cls = _in_scope_enums(cls.module_name, ctx.index).get(enum_name)
    if enum_cls is None or enum_cls.enum_kind != fact.primitive_kind:
        return None
    if not all(member in enum_cls.enum_members for _cls, member in fact.observed_enum_attrs):
        return None
    is_attr_private = fact.name.startswith("_") or cls.is_private
    return NarrowingCandidate(
        code=RuleCode.NT104,
        tier=Tier.LOCAL,
        file=cls.file,
        line=fact.line,
        col=fact.col,
        symbol=cls.qualname,
        target_kind=TargetKind.ATTRIBUTE,
        target_name=fact.name,
        current_type=fact.annotation_str,
        suggested_type=enum_name,
        needs_literal_import=False,
        message=(
            f"Attribute `{cls.name}.{fact.name}` is `{fact.annotation_str}`, "
            f"but is only assigned `{enum_name}` enum members across class methods"
        ),
        evidence=[
            EvidenceItem(
                kind="class_attr_enum_members",
                detail=f"All assignments to `self.{fact.name}` use members of `{enum_name}`",
                file=cls.file,
                line=fact.line,
            )
        ],
        score=score_tier1_always_initialized_attr(is_private=is_attr_private),
        is_public=not is_attr_private,
    )


def _nt104_literal_attr_candidate(
    cls: ClassInfo,
    fact: ClassAttrFact,
    ctx: _RuleEvalContext,
) -> NarrowingCandidate | None:
    """Build an NT104 candidate for a class attribute only assigned constant str/int literals."""
    if fact.primitive_kind is None:
        return None
    config = ctx.config
    matching = filter_literals_by_kind(set(fact.observed_literals), fact.primitive_kind)
    if (
        len(matching) != len(fact.observed_literals)
        or not matching
        or len(matching) > config.max_literals
        or _has_prose_or_overlong_literal(matching)
    ):
        return None
    # Avoid narrowing a single-constant `int` attribute (often a sentinel like `-1`/`0` mutated by
    # friend classes), or a public mutable attribute initialized to a single sentinel in open-world.
    is_attr_private = fact.name.startswith("_") or cls.is_private
    if len(matching) == 1 and (
        fact.primitive_kind == "int" or (not is_attr_private and not config.closed_world)
    ):
        return None

    resolution = _resolve_literal_target(
        matching=matching,
        primitive_kind=fact.primitive_kind,
        module_name=cls.module_name,
        ctx=ctx,
    )
    evidence = [
        EvidenceItem(
            kind="class_attr_literals",
            detail=f"All assignments to `self.{fact.name}` use literals in {resolution.display_values}",
            file=cls.file,
            line=fact.line,
        )
    ]
    if resolution.evidence_item is not None:
        evidence.append(resolution.evidence_item)
    return NarrowingCandidate(
        code=RuleCode.NT104,
        tier=Tier.LOCAL,
        file=cls.file,
        line=fact.line,
        col=fact.col,
        symbol=cls.qualname,
        target_kind=TargetKind.ATTRIBUTE,
        target_name=fact.name,
        current_type=fact.annotation_str,
        suggested_type=resolution.suggested_type,
        needs_literal_import=resolution.needs_literal_import,
        message=(
            f"Attribute `{cls.name}.{fact.name}` is `{fact.annotation_str}`, "
            f"but is only assigned {resolution.display_values} across class methods"
            f"{resolution.advisory_suffix}"
        ),
        evidence=evidence,
        score=score_tier1_always_initialized_attr(is_private=is_attr_private),
        is_public=not is_attr_private,
        is_single_constant=len(matching) == 1,
        is_fixable=resolution.is_fixable,
    )


def _nt104_union_attr_candidate(
    cls: ClassInfo,
    fact: ClassAttrFact,
) -> NarrowingCandidate | None:
    """Build an NT104 candidate for a union class attribute with unused non-None branch(es)."""
    used, unused = _partition_union_members(fact.union_members, set(fact.observed_types))
    if not used or not unused or unused == ["None"] or used == ["None"]:
        return None
    suggested = format_union_type(used)
    drops_none = "None" in unused and fact.has_none_default
    return NarrowingCandidate(
        code=RuleCode.NT104,
        tier=Tier.LOCAL,
        file=cls.file,
        line=fact.line,
        col=fact.col,
        symbol=cls.qualname,
        target_kind=TargetKind.ATTRIBUTE,
        target_name=fact.name,
        current_type=fact.annotation_str,
        suggested_type=suggested,
        needs_literal_import=False,
        message=(
            f"Attribute `{cls.name}.{fact.name}` is `{fact.annotation_str}`, "
            f"but branch(es) {', '.join(unused)} are never assigned; narrow to `{suggested}`"
        ),
        evidence=[
            EvidenceItem(
                kind="class_attr_union",
                detail=f"Observed assigned types: {', '.join(sorted(fact.observed_types))}",
                file=cls.file,
                line=fact.line,
            )
        ],
        score=score_tier1_always_initialized_attr(
            is_private=fact.name.startswith("_") or cls.is_private
        ),
        is_public=not (fact.name.startswith("_") or cls.is_private),
        drop_none_default=drops_none,
    )


def _rule_nt105_unused_union_return(
    func: FunctionInfo,
    ctx: _RuleEvalContext,
) -> list[NarrowingCandidate]:
    """NT105: Return union `A | B | C` has unused non-None branch(es)."""
    members = func.return_union_members
    ret = func.body_facts.returns
    if (
        members is None
        or func.return_annotation_str is None
        or _skip_return_narrowing_for_protocol(func, ctx.config)
        or ret.is_stub
        or ret.is_generator
        or not ret.has_returns
        or ret.has_unknown_return_type
    ):
        return []

    observed = set(ret.returned_types)
    if ret.can_fallthrough:
        observed.add("None")

    used, unused = _partition_union_members(members, observed)
    if not used or not unused or unused == ["None"] or used == ["None"]:
        return []

    suggested = format_union_type(used)
    return [
        NarrowingCandidate(
            code=RuleCode.NT105,
            tier=Tier.LOCAL,
            file=func.file,
            line=func.return_line,
            col=func.return_col,
            symbol=func.qualname,
            target_kind=TargetKind.RETURN,
            target_name=None,
            current_type=func.return_annotation_str,
            suggested_type=suggested,
            needs_literal_import=False,
            message=(
                f"Return type of `{func.name}` is `{func.return_annotation_str}`, "
                f"but branch(es) {', '.join(unused)} are never returned; narrow to `{suggested}`"
            ),
            evidence=[
                EvidenceItem(
                    kind="return_types",
                    detail=f"Observed return types: {', '.join(sorted(observed))}",
                    file=func.file,
                    line=func.line,
                )
            ],
            score=score_tier1_unused_union_return(is_private=func.is_private),
            is_public=not func.is_private,
        )
    ]


_MAX_FIXED_TUPLE_LEN = 6
_ANY_OR_OBJECT_TYPES: frozenset[str] = frozenset({"Any", "typing.Any", "object", "builtins.object"})


def _rule_nt106_fixed_tuple_return(
    func: FunctionInfo,
    ctx: _RuleEvalContext,
) -> list[NarrowingCandidate]:
    """NT106: Variadic `tuple[T, ...]` return always yields a fixed-length tuple literal."""
    if func.return_annotation_str is None or _skip_return_narrowing_for_protocol(func, ctx.config):
        return []
    parsed = extract_variadic_tuple_element(func.return_annotation_str)
    if parsed is None:
        return []
    outer_name, elem_type_str = parsed
    ret = func.body_facts.returns
    if (
        ret.is_stub
        or ret.is_generator
        or not ret.has_returns
        or ret.can_fallthrough
        or not ret.all_returns_fixed_tuple
        or ret.fixed_tuple_len is None
        or not (1 <= ret.fixed_tuple_len <= _MAX_FIXED_TUPLE_LEN)
    ):
        return []

    slot_types = _resolve_fixed_tuple_slot_types(
        elem_type_str,
        ret.fixed_tuple_len,
        ret.fixed_tuple_slot_types,
        ret.fixed_tuple_slot_unknown,
    )
    suggested = f"{outer_name}[{', '.join(slot_types)}]"
    return [
        NarrowingCandidate(
            code=RuleCode.NT106,
            tier=Tier.LOCAL,
            file=func.file,
            line=func.return_line,
            col=func.return_col,
            symbol=func.qualname,
            target_kind=TargetKind.RETURN,
            target_name=None,
            current_type=func.return_annotation_str,
            suggested_type=suggested,
            needs_literal_import=False,
            message=(
                f"Return type of `{func.name}` is `{func.return_annotation_str}`, "
                f"but every return yields a {ret.fixed_tuple_len}-tuple; narrow to `{suggested}`"
            ),
            evidence=[
                EvidenceItem(
                    kind="fixed_tuple_return",
                    detail=f"All return paths yield a {ret.fixed_tuple_len}-element tuple literal",
                    file=func.file,
                    line=func.line,
                )
            ],
            score=score_tier1_fixed_tuple_return(is_private=func.is_private),
            is_public=not func.is_private,
        )
    ]


def _resolve_fixed_tuple_slot_types(
    elem_type_str: str,
    tuple_len: int,
    slot_types: list[set[str]],
    slot_unknown: list[bool],
) -> list[str]:
    """Compute per-slot types for a fixed-length tuple narrowed from `tuple[elem_type_str, ...]`."""
    union_members = _parse_union_members(elem_type_str)
    is_broad = elem_type_str.strip() in _ANY_OR_OBJECT_TYPES
    resolved: list[str] = []
    for idx in range(tuple_len):
        obs = slot_types[idx]
        unknown = slot_unknown[idx]
        if union_members is not None and not unknown and obs:
            used, _unused = _partition_union_members(union_members, obs)
            resolved.append(format_union_type(used) if used else elem_type_str)
        elif is_broad and not unknown and obs:
            resolved.append(format_union_type(sorted(obs)))
        else:
            resolved.append(elem_type_str)
    return resolved


def _rule_nt107_container_non_none_return(
    func: FunctionInfo,
    ctx: _RuleEvalContext,
) -> list[NarrowingCandidate]:
    """NT107: Container/generator return `list[T | None]` / `Iterator[T | None]` never yields None."""
    if func.return_annotation_str is None:
        return []
    spec = extract_optional_container_return(func.return_annotation_str)
    if spec is None or _skip_return_narrowing_for_protocol(
        func, ctx.config, invariant=spec.is_mutable
    ):
        return []
    ret = func.body_facts.returns
    if ret.is_stub:
        return []

    detail = _match_container_non_none_detail(spec.kind, ret)
    if detail is None:
        return []

    return [
        NarrowingCandidate(
            code=RuleCode.NT107,
            tier=Tier.LOCAL,
            file=func.file,
            line=func.return_line,
            col=func.return_col,
            symbol=func.qualname,
            target_kind=TargetKind.RETURN,
            target_name=None,
            current_type=func.return_annotation_str,
            suggested_type=spec.narrowed_annotation,
            needs_literal_import=False,
            message=(
                f"Return type of `{func.name}` is `{func.return_annotation_str}`, "
                f"but {detail}; narrow to `{spec.narrowed_annotation}`"
            ),
            evidence=[
                EvidenceItem(
                    kind="container_non_none",
                    detail=detail,
                    file=func.file,
                    line=func.line,
                )
            ],
            score=score_tier1_container_non_none(is_private=func.is_private),
            is_public=not func.is_private,
        )
    ]


def _match_container_non_none_detail(kind: str, ret: ReturnSummary) -> str | None:
    """Return an evidence detail string if ReturnSummary proves no None element/yield."""
    if kind in {"generator", "iterable"} and ret.is_generator:
        return (
            "every `yield` expression is provably non-None"
            if (ret.has_yields and ret.all_yields_non_none)
            else None
        )
    if ret.is_generator or not ret.has_returns or ret.can_fallthrough:
        return None
    if (
        kind in {"seq", "iterable"}
        and ret.all_returns_non_none_seq
        and ret.has_non_empty_seq_element
    ):
        return "every returned element is provably non-None"
    if kind == "dict" and ret.all_returns_non_none_dict and ret.has_non_empty_dict_entry:
        return "every returned dictionary value is provably non-None"
    return None


_BARE_GENERIC_CONTAINERS: frozenset[str] = frozenset({"list", "dict", "set", "frozenset", "tuple"})


def _rule_nt110_guarded_any_params(
    func: FunctionInfo,
    ctx: _RuleEvalContext,
) -> list[NarrowingCandidate]:
    """NT110: Parameter typed `Any`/`object` is exhaustively guarded by `isinstance` or `match`."""
    if _skip_param_narrowing_for_hierarchy(func):
        return []

    results: list[NarrowingCandidate] = []
    for param in _non_receiver_params(func):
        if param.annotation_str not in _ANY_OR_OBJECT_TYPES:
            continue
        guard = func.body_facts.param_guards.get(param.name)
        if guard is None or not guard.strict_types:
            continue
        guarded_types = set(guard.strict_types)
        if param.has_default:
            if param.default_type is None:
                continue
            guarded_types.add(param.default_type)
        if (
            not guarded_types
            or guarded_types == {"None"}
            or len(guarded_types) > _MAX_NT110_UNION_MEMBERS
            or any(
                t in _ANY_OR_OBJECT_TYPES or t in _BARE_GENERIC_CONTAINERS for t in guarded_types
            )
            or _has_incompatible_nt110_caller(func, param, guarded_types, ctx)
        ):
            continue
        ordered = sorted(t for t in guarded_types if t != "None")
        if "None" in guarded_types:
            ordered.append("None")
        suggested = format_union_type(ordered)
        evidence = [
            EvidenceItem(kind="type_guard", detail=reason, file=func.file, line=func.line)
            for reason in guard.strict_type_evidence
        ]
        results.append(
            NarrowingCandidate(
                code=RuleCode.NT110,
                tier=Tier.LOCAL,
                file=func.file,
                line=param.line,
                col=param.col,
                symbol=func.qualname,
                target_kind=TargetKind.PARAMETER,
                target_name=param.name,
                current_type=param.annotation_str,
                suggested_type=suggested,
                needs_literal_import=False,
                message=(
                    f"Parameter `{param.name}` in `{func.name}` is `{param.annotation_str}`, "
                    f"but is exhaustively type-guarded to `{suggested}` in the function body"
                ),
                evidence=evidence,
                score=score_tier1_guarded_param(is_private=func.is_private),
                is_public=not func.is_private,
            )
        )
    return results


def _has_incompatible_nt110_caller(
    func: FunctionInfo,
    param: ParamInfo,
    guarded_types: set[str],
    ctx: _RuleEvalContext,
) -> bool:
    """Return True if any indexed caller passes a dynamic/out-of-set argument to `param`."""
    stats = ctx.index.call_stats.get((func.qualname, param.name))
    if stats is None:
        return False
    if stats.has_dynamic_star_call:
        return True
    for obs in stats.observations:
        if obs.observed_type is None:
            return True
        if not any(matches_union_member(obs.observed_type, member) for member in guarded_types):
            return True
    return False


_MAX_ANY_RETURN_UNION_MEMBERS = 3


def _rule_nt112_never_return(
    func: FunctionInfo,
    ctx: _RuleEvalContext,
) -> list[NarrowingCandidate]:
    """NT112: Function typed `-> None` / `Any` / `object` that unconditionally raises narrows to `NoReturn`."""
    if (
        func.name == "__init__"
        or func.return_annotation_str is None
        or func.return_annotation_str.strip() not in (*_ANY_OR_OBJECT_TYPES, "None")
        or _skip_return_narrowing_for_protocol(func, ctx.config)
    ):
        return []
    ret = func.body_facts.returns
    if ret.is_stub or ret.is_generator or ret.has_returns or not ret.always_raises:
        return []

    return [
        NarrowingCandidate(
            code=RuleCode.NT112,
            tier=Tier.LOCAL,
            file=func.file,
            line=func.return_line,
            col=func.return_col,
            symbol=func.qualname,
            target_kind=TargetKind.RETURN,
            target_name=None,
            current_type=func.return_annotation_str,
            suggested_type="NoReturn",
            needs_literal_import=False,
            needs_no_return_import=True,
            message=(
                f"Return type of `{func.name}` is `{func.return_annotation_str}`, "
                "but every path raises an exception; narrow to `NoReturn`"
            ),
            evidence=[
                EvidenceItem(
                    kind="always_raises",
                    detail="All control-flow paths unconditionally raise without returning",
                    file=func.file,
                    line=func.line,
                )
            ],
            score=score_tier1_unused_optional_return(is_private=func.is_private),
            is_public=not func.is_private,
        )
    ]


def _rule_nt111_container_any_return(
    func: FunctionInfo,
    ctx: _RuleEvalContext,
) -> list[NarrowingCandidate]:
    """NT111: Container/generator return with `Any`/`object` element narrows to concrete type(s)."""
    if func.return_annotation_str is None:
        return []
    spec = extract_any_container_return(func.return_annotation_str)
    if spec is None or _skip_return_narrowing_for_protocol(
        func, ctx.config, invariant=spec.is_mutable
    ):
        return []
    ret = func.body_facts.returns
    if ret.is_stub:
        return []

    elem_types = _collect_container_any_elem_types(spec.kind, ret)
    if (
        not elem_types
        or elem_types == {"None"}
        or len(elem_types) > _MAX_ANY_RETURN_UNION_MEMBERS
        or any(
            t in _BARE_GENERIC_CONTAINERS or t in _ANY_OR_OBJECT_TYPES or t.startswith(("'", '"'))
            for t in elem_types
        )
        or _has_unbound_typevar(elem_types, func, ctx.index)
    ):
        return []

    ordered = sorted(t for t in elem_types if t != "None")
    if "None" in elem_types:
        ordered.append("None")
    elem_str = format_union_type(ordered)
    suggested = spec.template.format(elem=elem_str)
    return [
        NarrowingCandidate(
            code=RuleCode.NT111,
            tier=Tier.LOCAL,
            file=func.file,
            line=func.return_line,
            col=func.return_col,
            symbol=func.qualname,
            target_kind=TargetKind.RETURN,
            target_name=None,
            current_type=func.return_annotation_str,
            suggested_type=suggested,
            needs_literal_import=False,
            message=(
                f"Return type of `{func.name}` is `{func.return_annotation_str}`, "
                f"but all observed elements have type `{elem_str}`; narrow to `{suggested}`"
            ),
            evidence=[
                EvidenceItem(
                    kind="container_any_elements",
                    detail=f"Observed concrete element types: {', '.join(ordered)}",
                    file=func.file,
                    line=func.line,
                )
            ],
            score=score_tier1_concrete_any_return(is_private=func.is_private),
            is_public=not func.is_private,
        )
    ]


def _collect_container_any_elem_types(kind: str, ret: ReturnSummary) -> set[str] | None:
    """Return observed concrete element/value/yield types if every path is statically typed."""
    if kind in {"generator", "iterable"} and ret.is_generator:
        return set(ret.yield_types) if (ret.has_yields and ret.all_yields_typed) else None
    if ret.is_generator or not ret.has_returns or ret.can_fallthrough:
        return None
    if kind in {"seq", "iterable"}:
        return set(ret.seq_elem_types) if ret.all_returns_typed_seq else None
    if kind == "dict":
        return set(ret.dict_val_types) if ret.all_returns_typed_dict else None
    return None


def _rule_nt108_concrete_any_return(
    func: FunctionInfo,
    ctx: _RuleEvalContext,
) -> list[NarrowingCandidate]:
    """NT108: Return type `Any` / `object` only returns concrete inferable type(s)."""
    if (
        func.return_annotation_str is None
        or func.return_annotation_str.strip() not in _ANY_OR_OBJECT_TYPES
        or _skip_return_narrowing_for_protocol(func, ctx.config)
    ):
        return []
    ret = func.body_facts.returns
    if ret.is_stub or ret.is_generator or not ret.has_returns or ret.has_unknown_return_type:
        return []

    observed = set(ret.returned_types)
    if ret.can_fallthrough:
        observed.add("None")
    if (
        not observed
        or observed == {"None"}
        or len(observed) > _MAX_ANY_RETURN_UNION_MEMBERS
        or any(t in _BARE_GENERIC_CONTAINERS or t in _ANY_OR_OBJECT_TYPES for t in observed)
        or _has_unbound_typevar(observed, func, ctx.index)
    ):
        return []

    ordered = sorted(t for t in observed if t != "None")
    if "None" in observed:
        ordered.append("None")
    suggested = format_union_type(ordered)
    return [
        NarrowingCandidate(
            code=RuleCode.NT108,
            tier=Tier.LOCAL,
            file=func.file,
            line=func.return_line,
            col=func.return_col,
            symbol=func.qualname,
            target_kind=TargetKind.RETURN,
            target_name=None,
            current_type=func.return_annotation_str,
            suggested_type=suggested,
            needs_literal_import=False,
            message=(
                f"Return type of `{func.name}` is `{func.return_annotation_str}`, "
                f"but all return paths produce `{suggested}`"
            ),
            evidence=[
                EvidenceItem(
                    kind="concrete_return_types",
                    detail=f"Observed concrete return types: {', '.join(ordered)}",
                    file=func.file,
                    line=func.line,
                )
            ],
            score=score_tier1_concrete_any_return(is_private=func.is_private),
            is_public=not func.is_private,
        )
    ]


@dataclass(frozen=True)
class _DictShape:
    """Observed constant-string-key shape aggregated across dict literals."""

    sample_count: int
    key_presence: dict[str, int]
    key_types: dict[str, set[str]]
    key_unknown: set[str]


@dataclass(frozen=True)
class _DictNarrowingResolution:
    """Resolved target type and metadata for a structured dict narrowing."""

    suggested_type: str
    is_fixable: bool
    needs_literal_import: bool
    matched_existing_td: bool
    detail: str
    scaffold: TypedDictScaffold | None = None


_MAX_TYPEDDICT_KEYS = 12
_BARE_CONTAINER_DEFAULTS: dict[str, str] = {
    "list": "list[Any]",
    "dict": "dict[str, Any]",
    "set": "set[Any]",
    "frozenset": "frozenset[Any]",
    "tuple": "tuple[Any, ...]",
}
_BUILTIN_TYPE_NAMES: frozenset[str] = frozenset(
    {
        "str",
        "int",
        "float",
        "bool",
        "bytes",
        "complex",
        "None",
        "Any",
        "object",
        "list",
        "dict",
        "set",
        "frozenset",
        "tuple",
    }
)
_IDENT_TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")


def _rule_nt109_structured_dict_return(
    func: FunctionInfo,
    ctx: _RuleEvalContext,
) -> list[NarrowingCandidate]:
    """NT109: Structured dict return narrows to an existing TypedDict, dict[Literal, V], or TypedDict schema."""
    if func.return_annotation_str is None:
        return []
    dict_spec = extract_str_key_dict_annotation(func.return_annotation_str)
    if dict_spec is None or _skip_return_narrowing_for_protocol(
        func, ctx.config, invariant=dict_spec.is_mutable
    ):
        return []
    ret = func.body_facts.returns
    if (
        ret.is_stub
        or ret.is_generator
        or not ret.has_returns
        or ret.can_fallthrough
        or not ret.all_returns_const_str_dict
        or ret.dict_return_count == 0
        or not ret.dict_key_presence
    ):
        return []

    shape = _DictShape(
        sample_count=ret.dict_return_count,
        key_presence=ret.dict_key_presence,
        key_types=ret.dict_key_types,
        key_unknown=ret.dict_key_unknown,
    )
    resolution = _resolve_structured_dict_narrowing(
        dict_spec=dict_spec,
        shape=shape,
        func=func,
        param_name=None,
        ctx=ctx,
    )
    if resolution is None:
        return []

    return [
        NarrowingCandidate(
            code=RuleCode.NT109,
            tier=Tier.LOCAL,
            file=func.file,
            line=func.return_line,
            col=func.return_col,
            symbol=func.qualname,
            target_kind=TargetKind.RETURN,
            target_name=None,
            current_type=func.return_annotation_str,
            suggested_type=resolution.suggested_type,
            needs_literal_import=resolution.needs_literal_import,
            message=(
                f"Return type of `{func.name}` is `{func.return_annotation_str}`, "
                f"but all returns have fixed keys; narrow to `{resolution.suggested_type}`"
            ),
            evidence=[
                EvidenceItem(
                    kind="structured_dict_return",
                    detail=resolution.detail,
                    file=func.file,
                    line=func.line,
                )
            ],
            score=score_tier1_structured_dict_return(
                is_private=func.is_private,
                matched_existing=resolution.matched_existing_td,
            ),
            is_public=not func.is_private,
            is_fixable=resolution.is_fixable,
            typeddict_scaffold=resolution.scaffold,
        )
    ]


def _rule_nt206_callsite_structured_dict(
    func: FunctionInfo,
    param: ParamInfo,
    stats: ParamCallStats,
    ctx: _RuleEvalContext,
) -> NarrowingCandidate | None:
    """NT206: Call-site structured dict parameter narrows to TypedDict or dict[Literal, V]."""
    dict_spec = extract_str_key_dict_annotation(param.annotation_str)
    if dict_spec is None or param.annotation_str is None or param.has_default:
        return None
    if any(obs.dict_literal_keys is None for obs in stats.observations):
        return None

    shape = _aggregate_callsite_dict_shape(stats)
    if shape is None:
        return None

    resolution = _resolve_structured_dict_narrowing(
        dict_spec=dict_spec,
        shape=shape,
        func=func,
        param_name=param.name,
        ctx=ctx,
    )
    if resolution is None:
        return None

    score, notes = score_tier2_unused_optional_param(
        OptionalParamScoreContext(
            is_private=func.is_private,
            closed_world=ctx.config.closed_world,
            call_count=len(stats.observations),
            min_call_sites=ctx.config.min_call_sites,
            only_test_callers=all(o.is_test_caller for o in stats.observations),
            has_none_default=False,
        )
    )
    evidence = [
        EvidenceItem(
            kind="callsite_structured_dict",
            detail=f"{len(stats.observations)} call(s); {resolution.detail}",
            file=func.file,
            line=param.line,
        ),
        *[EvidenceItem(kind="score_factor", detail=note) for note in notes],
    ]
    return NarrowingCandidate(
        code=RuleCode.NT206,
        tier=Tier.WHOLE_REPO,
        file=func.file,
        line=param.line,
        col=param.col,
        symbol=func.qualname,
        target_kind=TargetKind.PARAMETER,
        target_name=param.name,
        current_type=param.annotation_str,
        suggested_type=resolution.suggested_type,
        needs_literal_import=resolution.needs_literal_import,
        message=(
            f"Parameter `{param.name}` in `{func.name}` is `{param.annotation_str}`, "
            f"but all {len(stats.observations)} call(s) pass structured dict literals; "
            f"narrow to `{resolution.suggested_type}`"
        ),
        evidence=evidence,
        score=score,
        is_public=not func.is_private,
        is_fixable=resolution.is_fixable,
        typeddict_scaffold=resolution.scaffold,
    )


def _aggregate_callsite_dict_shape(stats: ParamCallStats) -> _DictShape | None:
    """Aggregate constant-string-key dict observations across call sites."""
    key_presence: dict[str, int] = {}
    key_types: dict[str, set[str]] = {}
    key_unknown: set[str] = set()
    for obs in stats.observations:
        entries = obs.dict_literal_keys
        if entries is None:
            return None
        seen: set[str] = set()
        for key, val_type in entries:
            seen.add(key)
            if val_type is None:
                key_unknown.add(key)
            else:
                key_types.setdefault(key, set()).add(val_type)
        for key in seen:
            key_presence[key] = key_presence.get(key, 0) + 1
    if not key_presence:
        return None
    return _DictShape(
        sample_count=len(stats.observations),
        key_presence=key_presence,
        key_types=key_types,
        key_unknown=key_unknown,
    )


def _resolve_structured_dict_narrowing(
    *,
    dict_spec: DictAnnotationSpec,
    shape: _DictShape,
    func: FunctionInfo,
    param_name: str | None,
    ctx: _RuleEvalContext,
) -> _DictNarrowingResolution | None:
    """Choose best narrowing: existing in-scope TypedDict, dict[Literal, V], or TypedDict schema/scaffold."""
    max_literals = ctx.config.max_literals
    key_count = len(shape.key_presence)
    if key_count == 0 or key_count > max(max_literals, _MAX_TYPEDDICT_KEYS):
        return None

    matched_td = _find_matching_typeddict(shape, func.module_name, ctx.index)
    if matched_td is not None:
        keys_str = ", ".join(repr(k) for k in sorted(shape.key_presence))
        return _DictNarrowingResolution(
            suggested_type=matched_td,
            is_fixable=True,
            needs_literal_import=False,
            matched_existing_td=True,
            detail=f"Matches existing TypedDict `{matched_td}` for keys {{{keys_str}}}",
        )

    if (
        not dict_spec.is_broad_value
        and dict_spec.value_type is not None
        and key_count <= max_literals
    ):
        key_lits = [ExtractedLiteral(kind="str", value=k) for k in sorted(shape.key_presence)]
        lit_str = format_literal_type(key_lits)
        suggested = f"{dict_spec.outer}[{lit_str}, {dict_spec.value_type}]"
        return _DictNarrowingResolution(
            suggested_type=suggested,
            is_fixable=True,
            needs_literal_import=True,
            matched_existing_td=False,
            detail=f"All dict keys belong to {lit_str}",
        )

    if dict_spec.is_broad_value:
        schema = _format_typeddict_suggestion(shape)
        if ctx.config.scaffold_typeddict:
            scaffold = _build_typeddict_scaffold(shape, func, param_name, ctx.index)
            return _DictNarrowingResolution(
                suggested_type=scaffold.class_name,
                is_fixable=True,
                needs_literal_import=False,
                matched_existing_td=False,
                detail=f"Scaffold TypedDict `{scaffold.class_name}` with fields: {schema}",
                scaffold=scaffold,
            )
        return _DictNarrowingResolution(
            suggested_type=schema,
            is_fixable=False,
            needs_literal_import=False,
            matched_existing_td=False,
            detail=f"Consider defining a TypedDict with fields: {schema}",
        )
    return None


def _build_typeddict_scaffold(
    shape: _DictShape,
    func: FunctionInfo,
    param_name: str | None,
    index: CodebaseIndex,
) -> TypedDictScaffold:
    """Construct a module-level TypedDictScaffold specification from an observed _DictShape."""
    visible_names = _module_visible_type_names(func.module_name, index)
    fields: list[tuple[str, str, bool]] = []
    for key in sorted(shape.key_presence):
        val_str = _resolve_scaffold_field_type(key, shape, visible_names)
        is_required = shape.key_presence[key] >= shape.sample_count
        fields.append((key, val_str, is_required))

    all_optional = all(not is_req for _, _, is_req in fields)
    total = not all_optional
    needs_not_required = total and any(not is_req for _, _, is_req in fields)
    needs_any = any("Any" in _IDENT_TOKEN_RE.findall(val_str) for _, val_str, _ in fields)
    use_functional = any(not key.isidentifier() or keyword.iskeyword(key) for key, _, _ in fields)
    class_name = _make_scaffold_class_name(func, param_name, index)
    anchor_symbol = (
        func.class_name.split(".", maxsplit=1)[0]
        if (func.is_method and func.class_name is not None)
        else func.name
    )
    return TypedDictScaffold(
        class_name=class_name,
        fields=tuple(fields),
        anchor_symbol=anchor_symbol,
        use_functional_syntax=use_functional,
        total=total,
        needs_not_required_import=needs_not_required,
        needs_any_import=needs_any,
    )


def _resolve_scaffold_field_type(
    key: str,
    shape: _DictShape,
    visible_names: set[str],
) -> str:
    """Resolve a concrete, module-visible type string for a scaffolded TypedDict field."""
    if key in shape.key_unknown or not shape.key_types.get(key):
        return "Any"
    normalized: set[str] = set()
    for raw in shape.key_types[key]:
        mapped = _BARE_CONTAINER_DEFAULTS.get(raw.strip(), raw.strip())
        if _all_type_tokens_visible(mapped, visible_names):
            normalized.add(mapped)
        else:
            return "Any"
    ordered = sorted(t for t in normalized if t != "None")
    if "None" in normalized:
        ordered.append("None")
    return format_union_type(ordered)


def _all_type_tokens_visible(type_str: str, visible_names: set[str]) -> bool:
    """Return True if every identifier in `type_str` is a builtin or visible in the module."""
    tokens = _IDENT_TOKEN_RE.findall(type_str)
    return all(tok in _BUILTIN_TYPE_NAMES or tok in visible_names for tok in tokens)


def _make_scaffold_class_name(
    func: FunctionInfo,
    param_name: str | None,
    index: CodebaseIndex,
) -> str:
    """Generate a collision-free PascalCase TypedDict class name for a function or parameter."""
    raw_parts: list[str] = []
    if func.class_name is not None:
        raw_parts.extend(func.class_name.split("."))
    raw_parts.append(func.name)
    if param_name is not None:
        raw_parts.append(param_name)

    camel = "".join(_to_pascal_case(part) for part in raw_parts) or "Record"
    prefix = "_" if (func.is_private or func.name.startswith("_")) else ""
    base_name = f"{prefix}{camel}Dict"

    used = _module_visible_type_names(func.module_name, index)
    for fn in index.functions.values():
        if fn.module_name == func.module_name and not fn.is_method:
            used.add(fn.name)
    if base_name not in used:
        return base_name
    suffix = 2
    while f"{base_name}{suffix}" in used:
        suffix += 1
    return f"{base_name}{suffix}"


def _to_pascal_case(raw: str) -> str:
    """Convert snake_case or mixed identifiers to PascalCase while preserving internal capitals."""
    chunks = [chunk for chunk in raw.strip("_").split("_") if chunk]
    return "".join(chunk[0].upper() + chunk[1:] for chunk in chunks)


def _find_matching_typeddict(
    shape: _DictShape,
    module_name: str,
    index: CodebaseIndex,
) -> str | None:
    """Return the unique in-scope TypedDict name matching `shape`, or None if 0 or >1 match."""
    in_scope: dict[str, ClassInfo] = {
        cls.name: cls
        for cls in index.classes.values()
        if cls.module_name == module_name and cls.is_typeddict
    }
    for local_name, target_qual in index.module_imports.get(module_name, {}).items():
        target_cls = index.classes.get(target_qual)
        if target_cls is not None and target_cls.is_typeddict:
            in_scope[local_name] = target_cls

    matches = [
        name for name, td_cls in sorted(in_scope.items()) if _typeddict_matches_shape(td_cls, shape)
    ]
    return matches[0] if len(matches) == 1 else None


def _typeddict_matches_shape(td_cls: ClassInfo, shape: _DictShape) -> bool:
    """Return True if every observed key and value type satisfies `td_cls`'s TypedDict contract."""
    if not td_cls.fields:
        return False
    field_map = {f.name: f for f in td_cls.fields}
    if not set(shape.key_presence.keys()).issubset(field_map.keys()):
        return False
    for f in td_cls.fields:
        if not f.is_not_required and shape.key_presence.get(f.name, 0) != shape.sample_count:
            return False
    return all(_typeddict_field_accepts_shape(field_map[key], shape) for key in shape.key_presence)


def _typeddict_field_accepts_shape(field_info: FieldInfo, shape: _DictShape) -> bool:
    """Return True if all observed value types for `field_info.name` match the declared field type."""
    declared = _unwrap_typeddict_field_type(field_info)
    if declared in _ANY_OR_OBJECT_TYPES:
        return True
    if field_info.name in shape.key_unknown:
        return False
    observed = shape.key_types.get(field_info.name, set())
    if not observed:
        return False
    members = _parse_union_members(declared) or (declared,)
    union_has_bool = any(m.strip() in {"bool", "builtins.bool"} for m in members)
    union_has_int = any(m.strip() in {"int", "builtins.int"} for m in members)
    return all(
        any(
            matches_union_member(
                obs,
                member,
                union_has_bool=union_has_bool,
                union_has_int=union_has_int,
            )
            for member in members
        )
        for obs in observed
    )


def _parse_union_members(type_str: str) -> tuple[str, ...] | None:
    """Parse a type string as a top-level union if possible."""
    try:
        expr = cst.parse_expression(type_str)
    except cst.ParserSyntaxError:
        return None
    return extract_union_members(cst.Annotation(annotation=expr))


def _unwrap_typeddict_field_type(field_info: FieldInfo) -> str:
    """Strip NotRequired[...] / Required[...] wrapper from a TypedDict field annotation."""
    if field_info.not_required_inner is not None:
        return field_info.not_required_inner
    try:
        expr = cst.parse_expression(field_info.annotation_str)
    except cst.ParserSyntaxError:
        return field_info.annotation_str
    req_inner = extract_required_inner(cst.Annotation(annotation=expr))
    return req_inner if req_inner is not None else field_info.annotation_str


def _format_typeddict_suggestion(shape: _DictShape) -> str:
    """Format a compact TypedDict schema preview showing required and NotRequired fields."""
    parts: list[str] = []
    for key in sorted(shape.key_presence):
        if key in shape.key_unknown or not shape.key_types.get(key):
            val_str = "Any"
        else:
            obs = shape.key_types[key]
            ordered = sorted(t for t in obs if t != "None")
            if "None" in obs:
                ordered.append("None")
            val_str = format_union_type(ordered)
        if shape.key_presence[key] < shape.sample_count:
            val_str = f"NotRequired[{val_str}]"
        parts.append(f"{key!r}: {val_str}")
    return f"TypedDict({{{', '.join(parts)}}})"


def _rule_nt201_callsite_literal(
    func: FunctionInfo,
    param: ParamInfo,
    stats: ParamCallStats,
    ctx: _RuleEvalContext,
) -> NarrowingCandidate | None:
    """NT201: Call-site `str`/`int` parameter only receives literals or members of an Enum."""
    if param.primitive_kind is None or param.annotation_str is None:
        return None

    enum_cand = _try_callsite_enum_candidate(func, param, stats, ctx)
    if enum_cand is not None:
        return enum_cand

    collected_counts = _collect_literal_counts(
        stats=stats,
        expected_kind=param.primitive_kind,
        has_default=param.has_default,
        default_literal=param.default_literal,
    )
    if collected_counts is None:
        return None

    unique_lits = set(collected_counts.keys())
    if (
        not unique_lits
        or len(unique_lits) > ctx.config.max_literals
        or _has_prose_or_overlong_literal(unique_lits)
    ):
        return None

    explicit_calls = len(stats.observations)
    total_calls = explicit_calls + stats.omitted_count
    only_test = all(obs.is_test_caller for obs in stats.observations)
    guard = func.body_facts.param_guards.get(param.name)
    has_body_corr = bool(guard is not None and (guard.soft_literals & unique_lits))

    score, notes = score_tier2_callsite_literal(
        CallSiteScoreContext(
            is_private=func.is_private,
            closed_world=ctx.config.closed_world,
            call_count=explicit_calls,
            unique_value_count=len(unique_lits),
            min_call_sites=ctx.config.min_call_sites,
            only_test_callers=only_test,
            has_body_corroboration=has_body_corr,
            param_name=param.name,
        )
    )

    resolution = _resolve_literal_target(
        matching=unique_lits,
        primitive_kind=param.primitive_kind,
        module_name=func.module_name,
        ctx=ctx,
    )
    is_single = len(unique_lits) == 1
    single_hint = " (single constant across all callers)" if is_single else ""
    evidence = _build_callsite_literal_evidence(collected_counts, total_calls, notes)
    if resolution.evidence_item is not None:
        evidence.append(resolution.evidence_item)

    return NarrowingCandidate(
        code=RuleCode.NT201,
        tier=Tier.WHOLE_REPO,
        file=func.file,
        line=param.line,
        col=param.col,
        symbol=func.qualname,
        target_kind=TargetKind.PARAMETER,
        target_name=param.name,
        current_type=param.annotation_str,
        suggested_type=resolution.suggested_type,
        needs_literal_import=resolution.needs_literal_import,
        message=(
            f"Parameter `{param.name}` in `{func.name}` only receives "
            f"{resolution.display_values} across {total_calls} call(s){single_hint}"
            f"{resolution.advisory_suffix}"
        ),
        evidence=evidence,
        score=score,
        is_public=not func.is_private,
        is_single_constant=is_single,
        is_fixable=resolution.is_fixable,
    )


def _try_callsite_enum_candidate(
    func: FunctionInfo,
    param: ParamInfo,
    stats: ParamCallStats,
    ctx: _RuleEvalContext,
) -> NarrowingCandidate | None:
    """Narrow `param: str/int` to an in-scope StrEnum/IntEnum when all callers pass its members."""
    if param.annotation_str is None or param.has_default:
        return None
    enum_quals = {obs.enum_qualname for obs in stats.observations}
    if len(enum_quals) != 1 or None in enum_quals:
        return None
    target_qual = next(iter(enum_quals))
    in_scope = _in_scope_enums(func.module_name, ctx.index)
    visible_matches = [
        name
        for name, cls in sorted(in_scope.items())
        if cls.qualname == target_qual and cls.enum_kind == param.primitive_kind
    ]
    if len(visible_matches) != 1:
        return None
    enum_name = visible_matches[0]
    total_calls = len(stats.observations) + stats.omitted_count
    score, notes = score_tier2_unused_optional_param(
        OptionalParamScoreContext(
            is_private=func.is_private,
            closed_world=ctx.config.closed_world,
            call_count=total_calls,
            min_call_sites=ctx.config.min_call_sites,
            only_test_callers=all(o.is_test_caller for o in stats.observations),
            has_none_default=False,
        )
    )
    return NarrowingCandidate(
        code=RuleCode.NT201,
        tier=Tier.WHOLE_REPO,
        file=func.file,
        line=param.line,
        col=param.col,
        symbol=func.qualname,
        target_kind=TargetKind.PARAMETER,
        target_name=param.name,
        current_type=param.annotation_str,
        suggested_type=enum_name,
        needs_literal_import=False,
        message=(
            f"Parameter `{param.name}` in `{func.name}` only receives `{enum_name}` "
            f"enum values across {total_calls} call(s)"
        ),
        evidence=[
            EvidenceItem(
                kind="callsite_enum",
                detail=f"All {total_calls} call(s) pass `{enum_name}` enum values",
            ),
            *(EvidenceItem(kind="score_factor", detail=note) for note in notes),
        ],
        score=score,
        is_public=not func.is_private,
    )


@dataclass(frozen=True)
class _LiteralTargetResolution:
    """Resolved target type, fixability, and message suffix for a closed str/int literal set."""

    suggested_type: str
    display_values: str
    is_fixable: bool
    needs_literal_import: bool
    advisory_suffix: str = ""
    evidence_item: EvidenceItem | None = None


def _rule_nt202_unused_optional_param(
    func: FunctionInfo,
    param: ParamInfo,
    stats: ParamCallStats,
    ctx: _RuleEvalContext,
) -> NarrowingCandidate | None:
    """NT202: Parameter typed `T | None` never receives `None` across callers."""
    if param.optional_inner is None or param.annotation_str is None:
        return None
    if param.default_is_none and stats.omitted_count > 0:
        return None
    if _cannot_drop_param_none_default(func, param):
        return None
    if any(obs.is_none or not obs.is_non_none for obs in stats.observations):
        return None

    call_count = len(stats.observations)
    only_test = all(obs.is_test_caller for obs in stats.observations)
    score, notes = score_tier2_unused_optional_param(
        OptionalParamScoreContext(
            is_private=func.is_private,
            closed_world=ctx.config.closed_world,
            call_count=call_count,
            min_call_sites=ctx.config.min_call_sites,
            only_test_callers=only_test,
            has_none_default=param.default_is_none,
        )
    )

    evidence = [
        EvidenceItem(
            kind="call_sites",
            detail=f"Observed {call_count} call site(s), all passing provably non-None values",
        ),
        *(EvidenceItem(kind="score_factor", detail=note) for note in notes),
    ]
    return NarrowingCandidate(
        code=RuleCode.NT202,
        tier=Tier.WHOLE_REPO,
        file=func.file,
        line=param.line,
        col=param.col,
        symbol=func.qualname,
        target_kind=TargetKind.PARAMETER,
        target_name=param.name,
        current_type=param.annotation_str,
        suggested_type=param.optional_inner,
        needs_literal_import=False,
        message=(
            f"Parameter `{param.name}` in `{func.name}` is `{param.annotation_str}`, "
            f"but None is never passed across {call_count} call(s); "
            f"narrow to `{param.optional_inner}`"
        ),
        evidence=evidence,
        score=score,
        is_public=not func.is_private,
        drop_none_default=param.default_is_none,
    )


def _rule_nt203_structured_fields(
    cls: ClassInfo,
    ctx: _RuleEvalContext,
) -> list[NarrowingCandidate]:
    """NT203: Dataclass / NamedTuple / attrs / Pydantic / TypedDict field narrowing."""
    if not cls.is_structured_model or cls.is_protocol_or_abc or not cls.fields:
        return []
    if _class_has_subclasses(cls, ctx.index):
        return []

    checkers = []
    if RuleCode.NT203 in ctx.active:
        checkers.extend((_check_field_not_required, _check_field_literal, _check_field_optional))
    if RuleCode.NT207 in ctx.active:
        checkers.append(_check_field_any)
    results: list[NarrowingCandidate] = []
    for fld in cls.fields:
        stats = ctx.index.field_stats.get((cls.qualname, fld.name))
        if stats is None or not stats.observations or stats.has_dynamic_star_call:
            continue
        for checker in checkers:
            cand = checker(cls, fld, stats, ctx)
            if cand is not None:
                results.append(cand)
                break
    return results


def _check_field_not_required(
    cls: ClassInfo,
    fld: FieldInfo,
    stats: ParamCallStats,
    ctx: _RuleEvalContext,
) -> NarrowingCandidate | None:
    """Check if a TypedDict `NotRequired[T]` field is always supplied across instantiations."""
    config = ctx.config
    if not cls.is_typeddict or fld.not_required_inner is None or stats.omitted_count > 0:
        return None
    call_count = len(stats.observations)
    only_test = all(obs.is_test_caller for obs in stats.observations)
    score, notes = score_tier2_unused_optional_param(
        OptionalParamScoreContext(
            is_private=cls.is_private,
            closed_world=config.closed_world,
            call_count=call_count,
            min_call_sites=config.min_call_sites,
            only_test_callers=only_test,
            has_none_default=False,
        )
    )
    return NarrowingCandidate(
        code=RuleCode.NT203,
        tier=Tier.WHOLE_REPO,
        file=cls.file,
        line=fld.line,
        col=fld.col,
        symbol=cls.qualname,
        target_kind=TargetKind.ATTRIBUTE,
        target_name=fld.name,
        current_type=fld.annotation_str,
        suggested_type=fld.not_required_inner,
        needs_literal_import=False,
        message=(
            f"TypedDict field `{cls.name}.{fld.name}` is `{fld.annotation_str}`, "
            f"but is always provided across {call_count} instantiation(s); "
            f"narrow to `{fld.not_required_inner}`"
        ),
        evidence=[
            EvidenceItem(
                kind="call_sites",
                detail=f"Observed {call_count} instantiation(s), never omitted",
            ),
            *(EvidenceItem(kind="score_factor", detail=note) for note in notes),
        ],
        score=score,
        is_public=not cls.is_private,
    )


def _check_field_literal(
    cls: ClassInfo,
    fld: FieldInfo,
    stats: ParamCallStats,
    ctx: _RuleEvalContext,
) -> NarrowingCandidate | None:
    """Check if a dataclass/NamedTuple str/int field only receives literals or Enum members."""
    if fld.primitive_kind is None:
        return None
    enum_cand = _try_field_enum_candidate(cls, fld, stats, ctx)
    if enum_cand is not None:
        return enum_cand
    config = ctx.config
    counts = _collect_literal_counts(
        stats=stats,
        expected_kind=fld.primitive_kind,
        has_default=fld.has_default,
        default_literal=fld.default_literal,
    )
    if counts is None:
        return None
    unique_lits = set(counts.keys())
    if (
        not unique_lits
        or len(unique_lits) > config.max_literals
        or _has_prose_or_overlong_literal(unique_lits)
    ):
        return None

    explicit_calls = len(stats.observations)
    total_calls = explicit_calls + stats.omitted_count
    only_test = all(obs.is_test_caller for obs in stats.observations)
    score, notes = score_tier2_callsite_literal(
        CallSiteScoreContext(
            is_private=cls.is_private,
            closed_world=config.closed_world,
            call_count=explicit_calls,
            unique_value_count=len(unique_lits),
            min_call_sites=config.min_call_sites,
            only_test_callers=only_test,
            has_body_corroboration=False,
            param_name=fld.name,
        )
    )
    resolution = _resolve_literal_target(
        matching=unique_lits,
        primitive_kind=fld.primitive_kind,
        module_name=cls.module_name,
        ctx=ctx,
    )
    is_single = len(unique_lits) == 1
    single_hint = " (single constant across all instantiations)" if is_single else ""
    evidence = _build_callsite_literal_evidence(counts, total_calls, notes)
    if resolution.evidence_item is not None:
        evidence.append(resolution.evidence_item)
    return NarrowingCandidate(
        code=RuleCode.NT203,
        tier=Tier.WHOLE_REPO,
        file=cls.file,
        line=fld.line,
        col=fld.col,
        symbol=cls.qualname,
        target_kind=TargetKind.ATTRIBUTE,
        target_name=fld.name,
        current_type=fld.annotation_str,
        suggested_type=resolution.suggested_type,
        needs_literal_import=resolution.needs_literal_import,
        message=(
            f"Field `{cls.name}.{fld.name}` only receives "
            f"{resolution.display_values} across {total_calls} instantiation(s){single_hint}"
            f"{resolution.advisory_suffix}"
        ),
        evidence=evidence,
        score=score,
        is_public=not cls.is_private,
        is_single_constant=is_single,
        is_fixable=resolution.is_fixable,
    )


def _resolve_literal_target(
    *,
    matching: set[ExtractedLiteral],
    primitive_kind: TypingLiteral["str", "int"],
    module_name: str,
    ctx: _RuleEvalContext,
) -> _LiteralTargetResolution:
    """Resolve closed str/int literal values according to `literal_style`, `use_strenum`, and `use_intenum`."""
    if ctx.config.literal_style == "literal":
        suggested = format_literal_type(matching)
        matched_alias = _find_matching_literal_alias(module_name, matching, ctx.index)
        if matched_alias is not None:
            return _LiteralTargetResolution(
                suggested_type=matched_alias,
                display_values=f"`{matched_alias}` ({suggested})",
                is_fixable=True,
                needs_literal_import=False,
                evidence_item=EvidenceItem(
                    kind="literal_alias",
                    detail=f"Matches existing in-scope Literal alias `{matched_alias}`",
                ),
            )
        return _LiteralTargetResolution(
            suggested_type=suggested,
            display_values=suggested,
            is_fixable=True,
            needs_literal_import=True,
        )

    values_str = format_literal_values(matching)
    preferred_base = _preferred_enum_base(primitive_kind, ctx.config)
    matched_enum = _find_matching_in_scope_enum(
        module_name=module_name,
        primitive_kind=primitive_kind,
        matching=matching,
        index=ctx.index,
        preferred_base=preferred_base,
    )
    if matched_enum is not None:
        return _LiteralTargetResolution(
            suggested_type=matched_enum,
            display_values=f"({values_str})",
            is_fixable=False,
            needs_literal_import=False,
            advisory_suffix=f"; consider using existing enum `{matched_enum}`",
            evidence_item=EvidenceItem(
                kind="enum_style",
                detail=f"Matches existing in-scope enum `{matched_enum}` for ({values_str})",
            ),
        )

    if len(matching) == 1:
        return _LiteralTargetResolution(
            suggested_type=format_literal_type(matching),
            display_values=values_str,
            is_fixable=False,
            needs_literal_import=False,
            evidence_item=EvidenceItem(
                kind="enum_style",
                detail="Single constant value; not suggesting a new enum under `literal-style = enum`",
            ),
        )

    article = "an" if preferred_base[0] in {"A", "E", "I", "O", "U"} else "a"
    return _LiteralTargetResolution(
        suggested_type=f"{preferred_base}({values_str})",
        display_values=f"({values_str})",
        is_fixable=False,
        needs_literal_import=False,
        advisory_suffix=f"; consider defining {article} `{preferred_base}`",
        evidence_item=EvidenceItem(
            kind="enum_style",
            detail=f"`literal-style = enum` prefers `{preferred_base}` over `Literal[...]`",
        ),
    )


def _find_matching_literal_alias(
    module_name: str,
    matching: set[ExtractedLiteral],
    index: CodebaseIndex,
) -> str | None:
    """Return a unique in-scope `Literal[...]` alias name whose value set equals `matching`."""
    aliases = index.module_literal_aliases.get(module_name, {})
    target = frozenset(matching)
    matches = [name for name, vals in sorted(aliases.items()) if vals == target]
    return matches[0] if len(matches) == 1 else None


def _preferred_enum_base(
    primitive_kind: TypingLiteral["str", "int"],
    config: NarrowerConfig,
) -> TypingLiteral["Enum", "IntEnum", "StrEnum"]:
    """Return the preferred enum base class name ('StrEnum', 'IntEnum', or 'Enum')."""
    if primitive_kind == "str":
        return "StrEnum" if config.use_strenum else "Enum"
    return "IntEnum" if config.use_intenum else "Enum"


def _find_matching_in_scope_enum(
    *,
    module_name: str,
    primitive_kind: TypingLiteral["str", "int"],
    matching: set[ExtractedLiteral],
    index: CodebaseIndex,
    preferred_base: TypingLiteral["Enum", "IntEnum", "StrEnum"],
) -> str | None:
    """Return a unique in-scope enum name whose member values exactly match `matching`."""
    in_scope = _in_scope_all_enums(module_name, index)
    typed_matches = [
        name
        for name, cls in sorted(in_scope.items())
        if cls.enum_kind == primitive_kind and cls.enum_values == matching
    ]
    plain_matches = [
        name
        for name, cls in sorted(in_scope.items())
        if cls.plain_enum_kind == primitive_kind and cls.enum_values == matching
    ]
    primary, fallback = (
        (plain_matches, typed_matches)
        if preferred_base == "Enum"
        else (typed_matches, plain_matches)
    )
    if len(primary) == 1:
        return primary[0]
    if not primary and len(fallback) == 1:
        return fallback[0]
    return None


def _in_scope_all_enums(module_name: str, index: CodebaseIndex) -> dict[str, ClassInfo]:
    """Return mapping of visible local name -> any str/int Enum ClassInfo for `module_name`."""
    in_scope: dict[str, ClassInfo] = {
        cls.name: cls
        for cls in index.classes.values()
        if cls.module_name == module_name
        and (cls.enum_kind is not None or cls.plain_enum_kind is not None)
    }
    for local_name, target_qual in index.module_imports.get(module_name, {}).items():
        target_cls = index.classes.get(target_qual)
        if target_cls is not None and (
            target_cls.enum_kind is not None or target_cls.plain_enum_kind is not None
        ):
            in_scope[local_name] = target_cls
    return in_scope


def _try_field_enum_candidate(
    cls: ClassInfo,
    fld: FieldInfo,
    stats: ParamCallStats,
    ctx: _RuleEvalContext,
) -> NarrowingCandidate | None:
    """Narrow a str/int structured field to an in-scope StrEnum/IntEnum when all writes use its members."""
    if fld.has_default:
        return None
    enum_quals = {obs.enum_qualname for obs in stats.observations}
    if len(enum_quals) != 1 or None in enum_quals:
        return None
    target_qual = next(iter(enum_quals))
    in_scope = _in_scope_enums(cls.module_name, ctx.index)
    visible_matches = [
        name
        for name, enum_cls in sorted(in_scope.items())
        if enum_cls.qualname == target_qual and enum_cls.enum_kind == fld.primitive_kind
    ]
    if len(visible_matches) != 1:
        return None
    enum_name = visible_matches[0]
    total_calls = len(stats.observations) + stats.omitted_count
    score, notes = score_tier2_unused_optional_param(
        OptionalParamScoreContext(
            is_private=cls.is_private,
            closed_world=ctx.config.closed_world,
            call_count=total_calls,
            min_call_sites=ctx.config.min_call_sites,
            only_test_callers=all(o.is_test_caller for o in stats.observations),
            has_none_default=False,
        )
    )
    return NarrowingCandidate(
        code=RuleCode.NT203,
        tier=Tier.WHOLE_REPO,
        file=cls.file,
        line=fld.line,
        col=fld.col,
        symbol=cls.qualname,
        target_kind=TargetKind.ATTRIBUTE,
        target_name=fld.name,
        current_type=fld.annotation_str,
        suggested_type=enum_name,
        needs_literal_import=False,
        message=(
            f"Field `{cls.name}.{fld.name}` only receives `{enum_name}` "
            f"enum values across {total_calls} instantiation(s)"
        ),
        evidence=[
            EvidenceItem(
                kind="field_enum",
                detail=f"All {total_calls} instantiation(s)/write(s) pass `{enum_name}` enum values",
            ),
            *(EvidenceItem(kind="score_factor", detail=note) for note in notes),
        ],
        score=score,
        is_public=not cls.is_private,
    )


def _in_scope_enums(module_name: str, index: CodebaseIndex) -> dict[str, ClassInfo]:
    """Return mapping of visible local name -> StrEnum/IntEnum ClassInfo for `module_name`."""
    in_scope: dict[str, ClassInfo] = {
        cls.name: cls
        for cls in index.classes.values()
        if cls.module_name == module_name and cls.enum_kind is not None
    }
    for local_name, target_qual in index.module_imports.get(module_name, {}).items():
        target_cls = index.classes.get(target_qual)
        if target_cls is not None and target_cls.enum_kind is not None:
            in_scope[local_name] = target_cls
    return in_scope


def _check_field_optional(
    cls: ClassInfo,
    fld: FieldInfo,
    stats: ParamCallStats,
    ctx: _RuleEvalContext,
) -> NarrowingCandidate | None:
    """Check if a dataclass/NamedTuple `T | None` field never receives None."""
    config = ctx.config
    if fld.optional_inner is None:
        return None
    if fld.default_is_none and stats.omitted_count > 0:
        return None
    if _cannot_drop_field_none_default(cls, fld):
        return None
    if any(obs.is_none or not obs.is_non_none for obs in stats.observations):
        return None

    call_count = len(stats.observations)
    only_test = all(obs.is_test_caller for obs in stats.observations)
    score, notes = score_tier2_unused_optional_param(
        OptionalParamScoreContext(
            is_private=cls.is_private,
            closed_world=config.closed_world,
            call_count=call_count,
            min_call_sites=config.min_call_sites,
            only_test_callers=only_test,
            has_none_default=fld.default_is_none,
        )
    )
    return NarrowingCandidate(
        code=RuleCode.NT203,
        tier=Tier.WHOLE_REPO,
        file=cls.file,
        line=fld.line,
        col=fld.col,
        symbol=cls.qualname,
        target_kind=TargetKind.ATTRIBUTE,
        target_name=fld.name,
        current_type=fld.annotation_str,
        suggested_type=fld.optional_inner,
        needs_literal_import=False,
        message=(
            f"Field `{cls.name}.{fld.name}` is `{fld.annotation_str}`, "
            f"but None is never passed across {call_count} instantiation(s); "
            f"narrow to `{fld.optional_inner}`"
        ),
        evidence=[
            EvidenceItem(
                kind="call_sites",
                detail=f"Observed {call_count} instantiation(s), all passing non-None values",
            ),
            *(EvidenceItem(kind="score_factor", detail=note) for note in notes),
        ],
        score=score,
        is_public=not cls.is_private,
        drop_none_default=fld.default_is_none,
    )


def _rule_nt207_callsite_any_param(
    func: FunctionInfo,
    param: ParamInfo,
    stats: ParamCallStats,
    ctx: _RuleEvalContext,
) -> NarrowingCandidate | None:
    """NT207: Call-site `Any` / `object` parameter only receives concrete visible type(s)."""
    if param.annotation_str is None or param.annotation_str.strip() not in _ANY_OR_OBJECT_TYPES:
        return None
    observed = _collect_concrete_callsite_types(
        stats=stats,
        has_default=param.has_default,
        default_type=param.default_type,
        module_name=func.module_name,
        index=ctx.index,
    )
    if observed is None or _has_unbound_typevar(observed, func, ctx.index):
        return None

    ordered = sorted(t for t in observed if t != "None")
    if "None" in observed:
        ordered.append("None")
    suggested = format_union_type(ordered)
    explicit_calls = len(stats.observations)
    only_test = all(obs.is_test_caller for obs in stats.observations)
    score, notes = score_tier2_unused_optional_param(
        OptionalParamScoreContext(
            is_private=func.is_private,
            closed_world=ctx.config.closed_world,
            call_count=explicit_calls,
            min_call_sites=ctx.config.min_call_sites,
            only_test_callers=only_test,
            has_none_default=False,
        )
    )
    return NarrowingCandidate(
        code=RuleCode.NT207,
        tier=Tier.WHOLE_REPO,
        file=func.file,
        line=param.line,
        col=param.col,
        symbol=func.qualname,
        target_kind=TargetKind.PARAMETER,
        target_name=param.name,
        current_type=param.annotation_str,
        suggested_type=suggested,
        needs_literal_import=False,
        message=(
            f"Parameter `{param.name}` in `{func.name}` is `{param.annotation_str}`, "
            f"but callers only pass `{suggested}` across {explicit_calls} call(s)"
        ),
        evidence=[
            EvidenceItem(
                kind="call_sites",
                detail=f"Observed {explicit_calls} call(s) with types: {', '.join(ordered)}",
            ),
            *(EvidenceItem(kind="score_factor", detail=note) for note in notes),
        ],
        score=score,
        is_public=not func.is_private,
    )


def _has_unbound_typevar(
    observed_types: set[str],
    func: FunctionInfo,
    index: CodebaseIndex,
) -> bool:
    """Return True if any observed type references a TypeVar not bound on `func` or its class."""
    mod_tvs = index.module_typevars.get(func.module_name)
    if not mod_tvs:
        return False
    bound: set[str] = set()
    for p in func.parameters:
        if p.annotation_str:
            bound.update(_IDENT_TOKEN_RE.findall(p.annotation_str))
    if func.class_name is not None:
        cls_info = index.classes.get(f"{func.module_name}.{func.class_name}")
        if cls_info is not None:
            bound.update(cls_info.base_type_args)
    unbound = mod_tvs - bound
    if not unbound:
        return False
    return any(token in unbound for typ in observed_types for token in _IDENT_TOKEN_RE.findall(typ))


def _check_field_any(
    cls: ClassInfo,
    fld: FieldInfo,
    stats: ParamCallStats,
    ctx: _RuleEvalContext,
) -> NarrowingCandidate | None:
    """NT207: Structured model field typed `Any` / `object` only receives concrete visible type(s)."""
    if fld.annotation_str.strip() not in _ANY_OR_OBJECT_TYPES:
        return None
    default_type: str | None = None
    if fld.default_is_none:
        default_type = "None"
    elif fld.default_literal is not None:
        default_type = fld.default_literal.kind
    observed = _collect_concrete_callsite_types(
        stats=stats,
        has_default=fld.has_default,
        default_type=default_type,
        module_name=cls.module_name,
        index=ctx.index,
    )
    if observed is None:
        return None

    ordered = sorted(t for t in observed if t != "None")
    if "None" in observed:
        ordered.append("None")
    suggested = format_union_type(ordered)
    explicit_calls = len(stats.observations)
    only_test = all(obs.is_test_caller for obs in stats.observations)
    score, notes = score_tier2_unused_optional_param(
        OptionalParamScoreContext(
            is_private=cls.is_private,
            closed_world=ctx.config.closed_world,
            call_count=explicit_calls,
            min_call_sites=ctx.config.min_call_sites,
            only_test_callers=only_test,
            has_none_default=False,
        )
    )
    return NarrowingCandidate(
        code=RuleCode.NT207,
        tier=Tier.WHOLE_REPO,
        file=cls.file,
        line=fld.line,
        col=fld.col,
        symbol=cls.qualname,
        target_kind=TargetKind.ATTRIBUTE,
        target_name=fld.name,
        current_type=fld.annotation_str,
        suggested_type=suggested,
        needs_literal_import=False,
        message=(
            f"Field `{cls.name}.{fld.name}` is `{fld.annotation_str}`, "
            f"but instantiations only pass `{suggested}` across {explicit_calls} call(s)"
        ),
        evidence=[
            EvidenceItem(
                kind="call_sites",
                detail=f"Observed {explicit_calls} instantiation(s) with types: {', '.join(ordered)}",
            ),
            *(EvidenceItem(kind="score_factor", detail=note) for note in notes),
        ],
        score=score,
        is_public=not cls.is_private,
    )


def _collect_concrete_callsite_types(
    *,
    stats: ParamCallStats,
    has_default: bool,
    default_type: str | None,
    module_name: str,
    index: CodebaseIndex,
) -> set[str] | None:
    """Collect concrete, module-visible observed types across call sites for NT207."""
    visible = _module_visible_type_names(module_name, index)
    observed: set[str] = set()
    for obs in stats.observations:
        typ = obs.observed_type
        if (
            typ is None
            or typ in _ANY_OR_OBJECT_TYPES
            or typ in _BARE_GENERIC_CONTAINERS
            or typ.startswith(("'", '"'))
            or _contains_broad_type_token(typ)
            or not _all_type_tokens_visible(typ, visible)
        ):
            return None
        observed.add(typ)
    if has_default or stats.omitted_count > 0:
        if (
            default_type is None
            or default_type in _ANY_OR_OBJECT_TYPES
            or default_type in _BARE_GENERIC_CONTAINERS
            or default_type.startswith(("'", '"'))
            or _contains_broad_type_token(default_type)
            or not _all_type_tokens_visible(default_type, visible)
        ):
            return None
        observed.add(default_type)
    if not observed or observed == {"None"} or len(observed) > _MAX_ANY_RETURN_UNION_MEMBERS:
        return None
    return observed


def _contains_broad_type_token(type_str: str) -> bool:
    """Return True if `type_str` contains `Any` or `object` anywhere inside it."""
    return any(tok in {"Any", "object"} for tok in _IDENT_TOKEN_RE.findall(type_str))


def _module_visible_type_names(module_name: str, index: CodebaseIndex) -> set[str]:
    """Collect class names and imported symbols visible at top level in `module_name`."""
    names: set[str] = set(index.module_imports.get(module_name, {}).keys())
    for cls in index.classes.values():
        if cls.module_name == module_name:
            names.add(cls.name)
    return names


def _all_type_tokens_visible(type_str: str, visible_names: set[str]) -> bool:
    """Return True if every identifier token in `type_str` is a builtin or in-scope symbol."""
    tokens = _IDENT_TOKEN_RE.findall(type_str)
    return bool(tokens) and all(
        tok in _BUILTIN_TYPE_NAMES or tok in visible_names for tok in tokens
    )


def _rule_nt204_unused_union_param(
    func: FunctionInfo,
    param: ParamInfo,
    stats: ParamCallStats,
    ctx: _RuleEvalContext,
) -> NarrowingCandidate | None:
    """NT204: Parameter union `A | B | C` has unused non-None branch(es) across callers."""
    members = param.union_members
    if members is None or param.annotation_str is None:
        return None

    observed_types: set[str] = set()
    for obs in stats.observations:
        if obs.observed_type is None or obs.observed_type in {
            "Any",
            "typing.Any",
            "object",
            "builtins.object",
        }:
            return None
        observed_types.add(obs.observed_type)

    if stats.omitted_count > 0 or (param.has_default and not param.default_is_none):
        if param.default_type is None:
            return None
        observed_types.add(param.default_type)

    used, unused = _partition_union_members(members, observed_types)
    if not used or not unused or unused == ["None"] or used == ["None"]:
        return None

    call_count = len(stats.observations) + stats.omitted_count
    only_test = all(obs.is_test_caller for obs in stats.observations)
    drops_none = "None" in unused and param.default_is_none
    if drops_none and _cannot_drop_param_none_default(func, param):
        return None
    score, notes = score_tier2_unused_optional_param(
        OptionalParamScoreContext(
            is_private=func.is_private,
            closed_world=ctx.config.closed_world,
            call_count=call_count,
            min_call_sites=ctx.config.min_call_sites,
            only_test_callers=only_test,
            has_none_default=drops_none,
        )
    )
    suggested = format_union_type(used)
    return NarrowingCandidate(
        code=RuleCode.NT204,
        tier=Tier.WHOLE_REPO,
        file=func.file,
        line=param.line,
        col=param.col,
        symbol=func.qualname,
        target_kind=TargetKind.PARAMETER,
        target_name=param.name,
        current_type=param.annotation_str,
        suggested_type=suggested,
        needs_literal_import=False,
        message=(
            f"Parameter `{param.name}` in `{func.name}` is `{param.annotation_str}`, "
            f"but branch(es) {', '.join(unused)} are never passed across {call_count} call(s); "
            f"narrow to `{suggested}`"
        ),
        evidence=[
            EvidenceItem(
                kind="call_sites",
                detail=f"Observed {call_count} call(s) with types: {', '.join(sorted(observed_types))}",
            ),
            *(EvidenceItem(kind="score_factor", detail=note) for note in notes),
        ],
        score=score,
        is_public=not func.is_private,
        drop_none_default=drops_none,
    )


def _rule_nt205_constant_bool_param(
    func: FunctionInfo,
    param: ParamInfo,
    stats: ParamCallStats,
    ctx: _RuleEvalContext,
) -> NarrowingCandidate | None:
    """NT205: Boolean parameter always receives a single constant (True or False)."""
    if not param.is_bool or param.annotation_str is None:
        return None

    counts = _collect_literal_counts(
        stats=stats,
        expected_kind="bool",
        has_default=param.has_default,
        default_literal=param.default_literal,
    )
    if counts is None or len(counts) != 1:
        return None

    only_lit = next(iter(counts.keys()))
    total_calls = len(stats.observations) + stats.omitted_count
    only_test = all(obs.is_test_caller for obs in stats.observations)
    score, notes = score_tier2_constant_bool_param(
        ConstantBoolScoreContext(
            is_private=func.is_private,
            closed_world=ctx.config.closed_world,
            call_count=total_calls,
            min_call_sites=ctx.config.min_call_sites,
            only_test_callers=only_test,
            has_default=param.has_default,
        )
    )
    suggested = format_literal_type([only_lit])
    return NarrowingCandidate(
        code=RuleCode.NT205,
        tier=Tier.WHOLE_REPO,
        file=func.file,
        line=param.line,
        col=param.col,
        symbol=func.qualname,
        target_kind=TargetKind.PARAMETER,
        target_name=param.name,
        current_type=param.annotation_str,
        suggested_type=suggested,
        needs_literal_import=True,
        message=(
            f"Boolean parameter `{param.name}` in `{func.name}` always receives "
            f"{only_lit.value!r} across {total_calls} call(s); narrow to {suggested}"
        ),
        evidence=_build_callsite_literal_evidence(counts, total_calls, notes),
        score=score,
        is_public=not func.is_private,
        is_single_constant=True,
    )


def _collect_literal_counts(
    *,
    stats: ParamCallStats,
    expected_kind: str,
    has_default: bool,
    default_literal: ExtractedLiteral | None,
) -> Counter[ExtractedLiteral] | None:
    """Aggregate literal counts across observations and parameter/field defaults."""
    counts: Counter[ExtractedLiteral] = Counter()
    for obs in stats.observations:
        if obs.is_unknown or obs.is_none or not obs.literals:
            return None
        for lit in obs.literals:
            if lit.kind != expected_kind:
                return None
            counts[lit] += 1

    if has_default:
        if default_literal is None or default_literal.kind != expected_kind:
            return None
        if stats.omitted_count > 0:
            counts[default_literal] += stats.omitted_count
        else:
            counts.setdefault(default_literal, 0)
    return counts


def _partition_union_members(
    members: tuple[str, ...],
    observed_types: set[str],
) -> tuple[list[str], list[str]]:
    """Split union members into `(used, unused)` based on observed type names.

    Returns `(list(members), [])` (no narrowing) if any observed type cannot be
    matched to at least one declared member, which indicates an unresolved type
    alias, protocol, or subclass relationship.
    """
    expanded_observed = _expand_observed_union_types(observed_types)
    union_has_bool = any(m.strip() in {"bool", "builtins.bool"} for m in members)
    union_has_int = any(m.strip() in {"int", "builtins.int"} for m in members)

    for obs in expanded_observed:
        if not any(
            matches_union_member(
                obs,
                member,
                union_has_bool=union_has_bool,
                union_has_int=union_has_int,
            )
            for member in members
        ):
            return (list(members), [])

    used: list[str] = []
    unused: list[str] = []
    for member in members:
        if any(
            matches_union_member(
                obs,
                member,
                union_has_bool=union_has_bool,
                union_has_int=union_has_int,
            )
            for obs in expanded_observed
        ):
            used.append(member)
        else:
            unused.append(member)
    return (used, unused)


def _expand_observed_union_types(observed_types: set[str]) -> set[str]:
    """Flatten any union type strings in `observed_types` into their constituent members."""
    expanded: set[str] = set()
    for obs in observed_types:
        try:
            ann = cst.Annotation(annotation=cst.parse_expression(obs))
        except cst.ParserSyntaxError:
            expanded.add(obs)
            continue
        sub_members = extract_union_members(ann)
        if sub_members is not None:
            expanded.update(sub_members)
        else:
            expanded.add(obs)
    return expanded


_MAX_LITERAL_STR_LEN = 40
_PROSE_WORD_THRESHOLD = 3


def _has_prose_or_overlong_literal(literals: set[ExtractedLiteral]) -> bool:
    """Return True if any string literal looks like UI prose or exceeds the token length cap."""
    return any(
        lit.kind == "str"
        and isinstance(lit.value, str)
        and (
            len(lit.value) > _MAX_LITERAL_STR_LEN
            or len(lit.value.strip().split()) >= _PROSE_WORD_THRESHOLD
        )
        for lit in literals
    )


def _cannot_drop_param_none_default(func: FunctionInfo, param: ParamInfo) -> bool:
    """Return True if dropping `= None` on `param` would violate Python default ordering."""
    if not param.default_is_none or param.kind == "kwonly":
        return False
    for prev in func.parameters:
        if prev is param:
            break
        if prev.kind in {"posonly", "regular"} and prev.has_default:
            return True
    return False


def _cannot_drop_field_none_default(cls: ClassInfo, fld: FieldInfo) -> bool:
    """Return True if dropping `= None` on dataclass/NamedTuple `fld` breaks field ordering."""
    if not fld.default_is_none or fld.is_kw_only:
        return False
    for prev in cls.fields:
        if prev is fld:
            break
        if not prev.is_kw_only and prev.has_default:
            return True
    return False


def _class_has_subclasses(cls: ClassInfo, index: CodebaseIndex) -> bool:
    """Return True if any indexed class inherits from `cls`."""
    for other in index.classes.values():
        if other.qualname == cls.qualname:
            continue
        for base in other.bases:
            if base in {cls.name, cls.qualname} or base.rsplit(".", maxsplit=1)[-1] == cls.name:
                return True
    return False


def _skip_param_narrowing_for_hierarchy(func: FunctionInfo) -> bool:
    """Skip contravariant parameter narrowing on overrides, external subclasses, ABCs, or dunders."""
    return (
        _may_override_base_contract(func)
        or func.is_abstract
        or func.in_protocol_or_abc
        or _is_data_model_dunder(func)
    )


def _skip_return_narrowing_for_protocol(
    func: FunctionInfo,
    config: NarrowerConfig,
    *,
    invariant: bool = False,
) -> bool:
    """Skip return narrowing on protocol/ABC/base hooks, and on overrides when `invariant=True`."""
    return (
        func.is_abstract
        or func.in_protocol_or_abc
        or func.is_overridden
        or (func.in_base_class and not func.is_private and not config.closed_world)
        or (invariant and _may_override_base_contract(func))
        or _is_data_model_dunder(func)
    )


def _may_override_base_contract(func: FunctionInfo) -> bool:
    """Return True if `func` overrides an indexed base method or is a public external-subclass method."""
    return func.is_override or (
        func.in_external_subclass and not func.is_private and func.name != "__init__"
    )


def _is_data_model_dunder(func: FunctionInfo) -> bool:
    """Return True if func is a fixed Python data-model method or PEP 562 module hook."""
    if func.is_method:
        return func.name in DATA_MODEL_DUNDER_METHODS
    return func.name in MODULE_DUNDER_FUNCTIONS


def _non_receiver_params(func: FunctionInfo) -> list[ParamInfo]:
    """Return parameters excluding `self`/`cls` on bound methods."""
    if func.is_method and not func.is_staticmethod and func.parameters:
        return func.parameters[1:]
    return func.parameters


def _build_callsite_literal_evidence(
    counts: Counter[ExtractedLiteral],
    total_calls: int,
    notes: list[str],
) -> list[EvidenceItem]:
    """Format human-readable value distribution and score factor evidence."""
    dist_parts = [
        f"{lit.value!r} ({count}x)" if count > 0 else f"{lit.value!r} (default)"
        for lit, count in counts.most_common()
    ]
    items = [
        EvidenceItem(
            kind="call_sites",
            detail=f"Observed {total_calls} call(s): {', '.join(dist_parts)}",
        )
    ]
    items.extend(EvidenceItem(kind="score_factor", detail=note) for note in notes)
    return items


def _filter_ignored_and_scored(
    candidates: list[NarrowingCandidate],
    index: CodebaseIndex,
    config: NarrowerConfig,
) -> list[NarrowingCandidate]:
    """Filter out suppressed findings, per-file ignores, and candidates below min_confidence."""
    kept: list[NarrowingCandidate] = []
    for cand in candidates:
        file_ignores = index.ignores.get(cand.file, {})
        if is_ignored(file_ignores, cand.line, cand.code.value):
            continue
        if _is_per_file_ignored(cand, index.project_root, config.per_file_ignores):
            continue
        if cand.score < config.min_confidence:
            continue
        kept.append(cand)
    return kept


def _is_per_file_ignored(
    cand: NarrowingCandidate,
    project_root: Path | None,
    per_file_ignores: dict[str, set[RuleCode]],
) -> bool:
    """Return True if `cand.code` is suppressed for `cand.file` by `[per-file-ignores]`."""
    if not per_file_ignores:
        return False
    resolved = cand.file.resolve()
    rel_posix = resolved.as_posix()
    if project_root is not None:
        try:
            rel_posix = resolved.relative_to(project_root.resolve()).as_posix()
        except ValueError:
            rel_posix = resolved.as_posix()
    rel_path = PurePosixPath(rel_posix)
    for pattern, ignored_codes in per_file_ignores.items():
        if cand.code not in ignored_codes:
            continue
        if fnmatch.fnmatch(rel_posix, pattern) or rel_path.match(pattern):
            return True
    return False
