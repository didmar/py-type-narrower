"""Parameter rules: NT101, NT110 (local) and NT201, NT202, NT204-NT207 (call sites)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from py_type_narrower.body_analysis import filter_literals_by_kind
from py_type_narrower.cst_utils import (
    ExtractedLiteral,
    extract_str_key_dict_annotation,
    format_literal_type,
    format_union_type,
    matches_union_member,
)
from py_type_narrower.ignores import is_ignored
from py_type_narrower.models import (
    EvidenceItem,
    NarrowingCandidate,
    RuleCode,
    TargetKind,
    Tier,
)
from py_type_narrower.rules.guards import (
    cannot_drop_param_none_default,
    non_receiver_params,
    skip_param_narrowing_for_hierarchy,
)
from py_type_narrower.rules.literal_targets import (
    build_callsite_literal_evidence,
    collect_literal_counts,
    find_in_scope_enums,
    has_prose_or_overlong_literal,
    resolve_literal_target,
)
from py_type_narrower.rules.type_strings import (
    ANY_OR_OBJECT_TYPES,
    BARE_GENERIC_CONTAINERS,
    collect_concrete_callsite_types,
    has_unbound_typevar,
    partition_union_members,
)
from py_type_narrower.rules.typeddict import (
    aggregate_callsite_dict_shape,
    resolve_structured_dict_narrowing,
)
from py_type_narrower.scorer import (
    CallSiteScoreContext,
    ConstantBoolScoreContext,
    OptionalParamScoreContext,
    score_tier1_guarded_param,
    score_tier2_callsite_literal,
    score_tier2_constant_bool_param,
    score_tier2_unused_optional_param,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from py_type_narrower.body_analysis import ParamGuardInfo
    from py_type_narrower.indexer import (
        CodebaseIndex,
        FunctionInfo,
        ObservedArg,
        ParamCallStats,
        ParamInfo,
    )
    from py_type_narrower.rules.context import RuleEvalContext


_MAX_NT110_UNION_MEMBERS = 6


def rule_nt101_guarded_params(
    func: FunctionInfo,
    ctx: RuleEvalContext,
) -> list[NarrowingCandidate]:
    """NT101: Parameter typed str/int is exhaustively guarded to specific literals in body."""
    if skip_param_narrowing_for_hierarchy(func):
        return []

    results: list[NarrowingCandidate] = []
    for param in non_receiver_params(func):
        if param.primitive_kind is None:
            continue
        extracted = extract_nt101_matching_literals(func, param, ctx.index)
        if extracted is None:
            continue
        matching, reasons = extracted
        if len(matching) > ctx.config.max_literals:
            continue
        if has_incompatible_nt101_caller(func, param, matching, ctx):
            continue

        resolution = resolve_literal_target(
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


def has_incompatible_nt101_caller(
    func: FunctionInfo,
    param: ParamInfo,
    matching: set[ExtractedLiteral],
    ctx: RuleEvalContext,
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
    ctx: RuleEvalContext,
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
    ctx: RuleEvalContext,
    visiting: frozenset[tuple[str, str]],
) -> bool:
    """Return True if `caller_key` is itself NT101-narrowable to a subset of `matching`."""
    resolved = _resolve_narrowable_nt101_caller_param(caller_key, ctx)
    if resolved is None:
        return False
    caller_fn, caller_param = resolved
    extracted = extract_nt101_matching_literals(caller_fn, caller_param, ctx.index)
    if extracted is None:
        return False
    caller_matching, _reasons = extracted
    if len(caller_matching) > ctx.config.max_literals or not caller_matching.issubset(matching):
        return False
    if caller_key in visiting:
        return True
    return not has_incompatible_nt101_caller(
        caller_fn, caller_param, caller_matching, ctx, visiting
    )


def _resolve_narrowable_nt101_caller_param(
    caller_key: tuple[str, str],
    ctx: RuleEvalContext,
) -> tuple[FunctionInfo, ParamInfo] | None:
    """Return `(caller_fn, caller_param)` if `caller_key` is eligible for NT101 narrowing."""
    if RuleCode.NT101 not in ctx.active:
        return None
    caller_qual, caller_param_name = caller_key
    caller_fn = ctx.index.functions.get(caller_qual)
    if (
        caller_fn is None
        or skip_param_narrowing_for_hierarchy(caller_fn)
        or (
            ctx.resolved_targets is not None
            and caller_fn.file.resolve() not in ctx.resolved_targets
        )
        or (caller_fn.is_test_file and not ctx.config.include_test_files)
        or score_tier1_guarded_param(is_private=caller_fn.is_private) < ctx.config.min_confidence
    ):
        return None
    caller_param = next(
        (p for p in non_receiver_params(caller_fn) if p.name == caller_param_name),
        None,
    )
    if caller_param is None:
        return None
    file_ignores = ctx.index.ignores.get(caller_fn.file, {})
    if is_ignored(file_ignores, caller_param.line, RuleCode.NT101.value):
        return None
    return (caller_fn, caller_param)


def extract_nt101_matching_literals(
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

    in_scope_enums = find_in_scope_enums(func.module_name, index)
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


def rule_nt110_guarded_any_params(
    func: FunctionInfo,
    ctx: RuleEvalContext,
) -> list[NarrowingCandidate]:
    """NT110: Parameter typed `Any`/`object` is exhaustively guarded by `isinstance` or `match`."""
    if skip_param_narrowing_for_hierarchy(func):
        return []

    results: list[NarrowingCandidate] = []
    for param in non_receiver_params(func):
        if param.annotation_str not in ANY_OR_OBJECT_TYPES:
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
            or any(t in ANY_OR_OBJECT_TYPES or t in BARE_GENERIC_CONTAINERS for t in guarded_types)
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
    ctx: RuleEvalContext,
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


def rule_nt206_callsite_structured_dict(
    func: FunctionInfo,
    param: ParamInfo,
    stats: ParamCallStats,
    ctx: RuleEvalContext,
) -> NarrowingCandidate | None:
    """NT206: Call-site structured dict parameter narrows to TypedDict or dict[Literal, V]."""
    dict_spec = extract_str_key_dict_annotation(param.annotation_str)
    if dict_spec is None or param.annotation_str is None or param.has_default:
        return None
    if any(obs.dict_literal_keys is None for obs in stats.observations):
        return None

    shape = aggregate_callsite_dict_shape(stats)
    if shape is None or not _body_keys_covered(func, param.name, shape.key_presence.keys()):
        return None

    resolution = resolve_structured_dict_narrowing(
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


def rule_nt201_callsite_literal(
    func: FunctionInfo,
    param: ParamInfo,
    stats: ParamCallStats,
    ctx: RuleEvalContext,
) -> NarrowingCandidate | None:
    """NT201: Call-site `str`/`int` parameter only receives literals or members of an Enum."""
    if param.primitive_kind is None or param.annotation_str is None:
        return None

    enum_cand = _try_callsite_enum_candidate(func, param, stats, ctx)
    if enum_cand is not None:
        return enum_cand

    collected_counts = collect_literal_counts(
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
        or has_prose_or_overlong_literal(unique_lits)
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

    resolution = resolve_literal_target(
        matching=unique_lits,
        primitive_kind=param.primitive_kind,
        module_name=func.module_name,
        ctx=ctx,
    )
    is_single = len(unique_lits) == 1
    single_hint = " (single constant across all callers)" if is_single else ""
    evidence = build_callsite_literal_evidence(collected_counts, total_calls, notes)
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
    ctx: RuleEvalContext,
) -> NarrowingCandidate | None:
    """Narrow `param: str/int` to an in-scope StrEnum/IntEnum when all callers pass its members."""
    if param.annotation_str is None or param.has_default:
        return None
    enum_quals = {obs.enum_qualname for obs in stats.observations}
    if len(enum_quals) != 1 or None in enum_quals:
        return None
    target_qual = next(iter(enum_quals))
    in_scope = find_in_scope_enums(func.module_name, ctx.index)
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


def rule_nt202_unused_optional_param(
    func: FunctionInfo,
    param: ParamInfo,
    stats: ParamCallStats,
    ctx: RuleEvalContext,
) -> NarrowingCandidate | None:
    """NT202: Parameter typed `T | None` never receives `None` across callers."""
    if param.optional_inner is None or param.annotation_str is None:
        return None
    if param.default_is_none and stats.omitted_count > 0:
        return None
    if cannot_drop_param_none_default(func, param):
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


def rule_nt207_callsite_any_param(
    func: FunctionInfo,
    param: ParamInfo,
    stats: ParamCallStats,
    ctx: RuleEvalContext,
) -> NarrowingCandidate | None:
    """NT207: Call-site `Any` / `object` parameter only receives concrete visible type(s)."""
    if param.annotation_str is None or param.annotation_str.strip() not in ANY_OR_OBJECT_TYPES:
        return None
    observed = collect_concrete_callsite_types(
        stats=stats,
        has_default=param.has_default,
        default_type=param.default_type,
        module_name=func.module_name,
        index=ctx.index,
    )
    if observed is None or has_unbound_typevar(observed, func, ctx.index):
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


def rule_nt204_unused_union_param(
    func: FunctionInfo,
    param: ParamInfo,
    stats: ParamCallStats,
    ctx: RuleEvalContext,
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

    used, unused = partition_union_members(members, observed_types)
    if not used or not unused or unused == ["None"] or used == ["None"]:
        return None

    call_count = len(stats.observations) + stats.omitted_count
    only_test = all(obs.is_test_caller for obs in stats.observations)
    drops_none = "None" in unused and param.default_is_none
    if drops_none and cannot_drop_param_none_default(func, param):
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


def rule_nt205_constant_bool_param(
    func: FunctionInfo,
    param: ParamInfo,
    stats: ParamCallStats,
    ctx: RuleEvalContext,
) -> NarrowingCandidate | None:
    """NT205: Boolean parameter always receives a single constant (True or False)."""
    if not param.is_bool or param.annotation_str is None:
        return None

    counts = collect_literal_counts(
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
        evidence=build_callsite_literal_evidence(counts, total_calls, notes),
        score=score,
        is_public=not func.is_private,
        is_single_constant=True,
    )


def _body_keys_covered(func: FunctionInfo, param_name: str, observed: Iterable[str]) -> bool:
    """Return True unless the body uses a dynamic key, or a constant key no caller passes."""
    if param_name not in func.body_facts.param_dict_keys:
        return True
    body_keys = func.body_facts.param_dict_keys[param_name]
    return body_keys is not None and body_keys <= set(observed)
