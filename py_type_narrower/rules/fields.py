"""Class-field rule NT203 (dataclass, attrs and TypedDict fields)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from py_type_narrower.cst_utils import format_union_type
from py_type_narrower.models import (
    EvidenceItem,
    NarrowingCandidate,
    RuleCode,
    TargetKind,
    Tier,
)
from py_type_narrower.rules.guards import (
    cannot_drop_field_none_default,
    class_has_subclasses,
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
    collect_concrete_callsite_types,
)
from py_type_narrower.scorer import (
    CallSiteScoreContext,
    OptionalParamScoreContext,
    score_tier2_callsite_literal,
    score_tier2_unused_optional_param,
)

if TYPE_CHECKING:
    from py_type_narrower.indexer import (
        ClassInfo,
        FieldInfo,
        ParamCallStats,
    )
    from py_type_narrower.rules.context import RuleEvalContext


def rule_nt203_structured_fields(
    cls: ClassInfo,
    ctx: RuleEvalContext,
) -> list[NarrowingCandidate]:
    """NT203: Dataclass / NamedTuple / attrs / Pydantic / TypedDict field narrowing."""
    if not cls.is_structured_model or cls.is_protocol_or_abc or not cls.fields:
        return []
    if class_has_subclasses(cls, ctx.index):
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
    ctx: RuleEvalContext,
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
    ctx: RuleEvalContext,
) -> NarrowingCandidate | None:
    """Check if a dataclass/NamedTuple str/int field only receives literals or Enum members."""
    if fld.primitive_kind is None:
        return None
    enum_cand = _try_field_enum_candidate(cls, fld, stats, ctx)
    if enum_cand is not None:
        return enum_cand
    config = ctx.config
    counts = collect_literal_counts(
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
        or has_prose_or_overlong_literal(unique_lits)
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
    resolution = resolve_literal_target(
        matching=unique_lits,
        primitive_kind=fld.primitive_kind,
        module_name=cls.module_name,
        ctx=ctx,
    )
    is_single = len(unique_lits) == 1
    single_hint = " (single constant across all instantiations)" if is_single else ""
    evidence = build_callsite_literal_evidence(counts, total_calls, notes)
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


def _try_field_enum_candidate(
    cls: ClassInfo,
    fld: FieldInfo,
    stats: ParamCallStats,
    ctx: RuleEvalContext,
) -> NarrowingCandidate | None:
    """Narrow a str/int structured field to an in-scope StrEnum/IntEnum when all writes use its members."""
    if fld.has_default:
        return None
    enum_quals = {obs.enum_qualname for obs in stats.observations}
    if len(enum_quals) != 1 or None in enum_quals:
        return None
    target_qual = next(iter(enum_quals))
    in_scope = find_in_scope_enums(cls.module_name, ctx.index)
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


def _check_field_optional(
    cls: ClassInfo,
    fld: FieldInfo,
    stats: ParamCallStats,
    ctx: RuleEvalContext,
) -> NarrowingCandidate | None:
    """Check if a dataclass/NamedTuple `T | None` field never receives None."""
    config = ctx.config
    if fld.optional_inner is None:
        return None
    if fld.default_is_none and stats.omitted_count > 0:
        return None
    if cannot_drop_field_none_default(cls, fld):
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


def _check_field_any(
    cls: ClassInfo,
    fld: FieldInfo,
    stats: ParamCallStats,
    ctx: RuleEvalContext,
) -> NarrowingCandidate | None:
    """NT207: Structured model field typed `Any` / `object` only receives concrete visible type(s)."""
    if fld.annotation_str.strip() not in ANY_OR_OBJECT_TYPES:
        return None
    default_type: str | None = None
    if fld.default_is_none:
        default_type = "None"
    elif fld.default_literal is not None:
        default_type = fld.default_literal.kind
    observed = collect_concrete_callsite_types(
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
