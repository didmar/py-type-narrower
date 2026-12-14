"""Run the enabled rules over the codebase index and filter the resulting candidates."""

from __future__ import annotations

import fnmatch
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from py_type_narrower.ignores import is_ignored
from py_type_narrower.models import (
    NarrowingCandidate,
    RuleCode,
    TargetKind,
    Tier,
)
from py_type_narrower.rules.attrs import rule_nt104_always_initialized_attrs
from py_type_narrower.rules.context import RuleEvalContext
from py_type_narrower.rules.fields import rule_nt203_structured_fields
from py_type_narrower.rules.guards import (
    non_receiver_params,
    skip_param_narrowing_for_hierarchy,
)
from py_type_narrower.rules.params import (
    extract_nt101_matching_literals,
    has_incompatible_nt101_caller,
    rule_nt101_guarded_params,
    rule_nt110_guarded_any_params,
    rule_nt201_callsite_literal,
    rule_nt202_unused_optional_param,
    rule_nt204_unused_union_param,
    rule_nt205_constant_bool_param,
    rule_nt206_callsite_structured_dict,
    rule_nt207_callsite_any_param,
)
from py_type_narrower.rules.postprocess import apply_enum_scaffolds, apply_literal_alias_extractions
from py_type_narrower.rules.returns import (
    rule_nt102_unused_optional_return,
    rule_nt103_literal_return,
    rule_nt105_unused_union_return,
    rule_nt106_fixed_tuple_return,
    rule_nt107_container_non_none_return,
    rule_nt108_concrete_any_return,
    rule_nt109_structured_dict_return,
    rule_nt111_container_any_return,
    rule_nt112_never_return,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from py_type_narrower.config import NarrowerConfig
    from py_type_narrower.indexer import (
        ClassInfo,
        CodebaseIndex,
        FunctionInfo,
        ParamCallStats,
        ParamInfo,
    )

    Tier1FunctionRule = Callable[[FunctionInfo, "RuleEvalContext"], list[NarrowingCandidate]]
    Tier2ParamRule = Callable[
        [FunctionInfo, ParamInfo, ParamCallStats, "RuleEvalContext"],
        NarrowingCandidate | None,
    ]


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
    ctx = RuleEvalContext(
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
        apply_literal_alias_extractions(filtered, index)
    if config.scaffold_enum and config.literal_style == "enum":
        apply_enum_scaffolds(filtered, index, config)
    return filtered


def _evaluate_function_rules(
    func: FunctionInfo,
    ctx: RuleEvalContext,
    out: list[NarrowingCandidate],
) -> None:
    """Run Tier 1 and Tier 2 rules on a single FunctionInfo."""
    if ctx.config.max_tier >= Tier.LOCAL:
        _run_tier1_function_rules(func, ctx, out)
    if ctx.config.max_tier >= Tier.WHOLE_REPO:
        _run_tier2_function_rules(func, ctx, out)


def _evaluate_class_rules(
    cls: ClassInfo,
    ctx: RuleEvalContext,
    out: list[NarrowingCandidate],
) -> None:
    """Run Tier 1 (NT104) and Tier 2 (NT203) rules on a single ClassInfo."""
    if ctx.config.max_tier >= Tier.LOCAL and RuleCode.NT104 in ctx.active:
        out.extend(rule_nt104_always_initialized_attrs(cls, ctx))
    if ctx.config.max_tier >= Tier.WHOLE_REPO and (
        RuleCode.NT203 in ctx.active or RuleCode.NT207 in ctx.active
    ):
        out.extend(rule_nt203_structured_fields(cls, ctx))


def _run_tier1_function_rules(
    func: FunctionInfo,
    ctx: RuleEvalContext,
    out: list[NarrowingCandidate],
) -> None:
    """Evaluate local high-confidence function rules in priority order."""
    rules: tuple[tuple[RuleCode, Tier1FunctionRule], ...] = (
        (RuleCode.NT101, rule_nt101_guarded_params),
        (RuleCode.NT110, rule_nt110_guarded_any_params),
        (RuleCode.NT105, rule_nt105_unused_union_return),
        (RuleCode.NT102, rule_nt102_unused_optional_return),
        (RuleCode.NT103, rule_nt103_literal_return),
        (RuleCode.NT106, rule_nt106_fixed_tuple_return),
        (RuleCode.NT107, rule_nt107_container_non_none_return),
        (RuleCode.NT108, rule_nt108_concrete_any_return),
        (RuleCode.NT109, rule_nt109_structured_dict_return),
        (RuleCode.NT111, rule_nt111_container_any_return),
        (RuleCode.NT112, rule_nt112_never_return),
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
    ctx: RuleEvalContext,
    out: list[NarrowingCandidate],
) -> None:
    """Evaluate whole-repo call-site function rules (NT201, NT204, NT202, NT205, NT206)."""
    if skip_param_narrowing_for_hierarchy(func):
        return
    tier1_params = {
        c.target_name
        for c in out
        if c.symbol == func.qualname and c.code in {RuleCode.NT101, RuleCode.NT110}
    }
    for param in non_receiver_params(func):
        if param.name in tier1_params:
            continue
        guarded = extract_nt101_matching_literals(func, param, ctx.index)
        if guarded is not None and has_incompatible_nt101_caller(func, param, guarded[0], ctx):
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
    ctx: RuleEvalContext,
) -> NarrowingCandidate | None:
    """Evaluate Tier 2 parameter rules in priority order (NT201, NT204, NT202, NT205, NT206)."""
    rules: tuple[tuple[RuleCode, Tier2ParamRule], ...] = (
        (RuleCode.NT201, rule_nt201_callsite_literal),
        (RuleCode.NT204, rule_nt204_unused_union_param),
        (RuleCode.NT202, rule_nt202_unused_optional_param),
        (RuleCode.NT205, rule_nt205_constant_bool_param),
        (RuleCode.NT206, rule_nt206_callsite_structured_dict),
        (RuleCode.NT207, rule_nt207_callsite_any_param),
    )
    for code, rule_fn in rules:
        if code not in ctx.active:
            continue
        cand = rule_fn(func, param, stats, ctx)
        if cand is not None:
            return cand
    return None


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
