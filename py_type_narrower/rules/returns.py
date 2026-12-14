"""Return-annotation rules: NT102, NT103, NT105-NT109, NT111, NT112."""

from __future__ import annotations

from typing import TYPE_CHECKING

from py_type_narrower.body_analysis import filter_literals_by_kind
from py_type_narrower.cst_utils import (
    ExtractedLiteral,
    extract_any_container_return,
    extract_optional_container_return,
    extract_str_key_dict_annotation,
    extract_variadic_tuple_element,
    format_union_type,
)
from py_type_narrower.models import (
    EvidenceItem,
    NarrowingCandidate,
    RuleCode,
    TargetKind,
    Tier,
)
from py_type_narrower.rules.guards import skip_return_narrowing_for_protocol
from py_type_narrower.rules.literal_targets import (
    find_in_scope_enums,
    has_prose_or_overlong_literal,
    resolve_literal_target,
)
from py_type_narrower.rules.type_strings import (
    ANY_OR_OBJECT_TYPES,
    BARE_GENERIC_CONTAINERS,
    MAX_ANY_RETURN_UNION_MEMBERS,
    has_unbound_typevar,
    parse_union_members,
    partition_union_members,
)
from py_type_narrower.rules.typeddict import (
    DictShape,
    resolve_structured_dict_narrowing,
)
from py_type_narrower.scorer import (
    score_tier1_concrete_any_return,
    score_tier1_container_non_none,
    score_tier1_fixed_tuple_return,
    score_tier1_literal_return,
    score_tier1_structured_dict_return,
    score_tier1_unused_optional_return,
    score_tier1_unused_union_return,
)

if TYPE_CHECKING:
    from typing import Literal as TypingLiteral

    from py_type_narrower.body_analysis import ReturnSummary
    from py_type_narrower.indexer import (
        CodebaseIndex,
        FunctionInfo,
        ObservedArg,
        ParamCallStats,
    )
    from py_type_narrower.rules.context import RuleEvalContext


def rule_nt102_unused_optional_return(
    func: FunctionInfo,
    ctx: RuleEvalContext,
) -> list[NarrowingCandidate]:
    """NT102: Return type `T | None` never returns `None` along any path."""
    if (
        func.return_optional_inner is None
        or func.return_annotation_str is None
        or skip_return_narrowing_for_protocol(func, ctx.config)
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


def rule_nt103_literal_return(
    func: FunctionInfo,
    ctx: RuleEvalContext,
) -> list[NarrowingCandidate]:
    """NT103: Return type `str`/`int` only returns constant literals or members of an Enum."""
    ret = func.body_facts.returns
    if (
        func.return_primitive_kind is None
        or func.return_annotation_str is None
        or func.is_override
        or skip_return_narrowing_for_protocol(func, ctx.config)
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
        or has_prose_or_overlong_literal(matching)
        or (len(matching) == 1 and func.in_external_subclass and not func.is_private)
        or _suppress_nt103_by_caller_usage(func, ctx)
    ):
        return []

    resolution = resolve_literal_target(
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
    ctx: RuleEvalContext,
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
    ctx: RuleEvalContext,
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
    ctx: RuleEvalContext,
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
    enum_cls = find_in_scope_enums(func.module_name, ctx.index).get(enum_name)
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


def rule_nt105_unused_union_return(
    func: FunctionInfo,
    ctx: RuleEvalContext,
) -> list[NarrowingCandidate]:
    """NT105: Return union `A | B | C` has unused non-None branch(es)."""
    members = func.return_union_members
    ret = func.body_facts.returns
    if (
        members is None
        or func.return_annotation_str is None
        or skip_return_narrowing_for_protocol(func, ctx.config)
        or ret.is_stub
        or ret.is_generator
        or not ret.has_returns
        or ret.has_unknown_return_type
    ):
        return []

    observed = set(ret.returned_types)
    if ret.can_fallthrough:
        observed.add("None")

    used, unused = partition_union_members(members, observed)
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


def rule_nt106_fixed_tuple_return(
    func: FunctionInfo,
    ctx: RuleEvalContext,
) -> list[NarrowingCandidate]:
    """NT106: Variadic `tuple[T, ...]` return always yields a fixed-length tuple literal."""
    if func.return_annotation_str is None or skip_return_narrowing_for_protocol(func, ctx.config):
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
    union_members = parse_union_members(elem_type_str)
    is_broad = elem_type_str.strip() in ANY_OR_OBJECT_TYPES
    resolved: list[str] = []
    for idx in range(tuple_len):
        obs = slot_types[idx]
        unknown = slot_unknown[idx]
        if union_members is not None and not unknown and obs:
            used, _unused = partition_union_members(union_members, obs)
            resolved.append(format_union_type(used) if used else elem_type_str)
        elif is_broad and not unknown and obs and not obs & BARE_GENERIC_CONTAINERS:
            # A bare container would swap `object` for an implicit `tuple[Any, ...]`: keep it.
            resolved.append(format_union_type(sorted(obs)))
        else:
            resolved.append(elem_type_str)
    return resolved


def rule_nt107_container_non_none_return(
    func: FunctionInfo,
    ctx: RuleEvalContext,
) -> list[NarrowingCandidate]:
    """NT107: Container/generator return `list[T | None]` / `Iterator[T | None]` never yields None."""
    if func.return_annotation_str is None:
        return []
    spec = extract_optional_container_return(func.return_annotation_str)
    if spec is None or skip_return_narrowing_for_protocol(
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


def rule_nt112_never_return(
    func: FunctionInfo,
    ctx: RuleEvalContext,
) -> list[NarrowingCandidate]:
    """NT112: Function typed `-> None` / `Any` / `object` that unconditionally raises narrows to `NoReturn`."""
    if (
        func.name == "__init__"
        or func.return_annotation_str is None
        or func.return_annotation_str.strip() not in (*ANY_OR_OBJECT_TYPES, "None")
        or skip_return_narrowing_for_protocol(func, ctx.config)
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


def rule_nt111_container_any_return(
    func: FunctionInfo,
    ctx: RuleEvalContext,
) -> list[NarrowingCandidate]:
    """NT111: Container/generator return with `Any`/`object` element narrows to concrete type(s)."""
    if func.return_annotation_str is None:
        return []
    spec = extract_any_container_return(func.return_annotation_str)
    if spec is None or skip_return_narrowing_for_protocol(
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
        or len(elem_types) > MAX_ANY_RETURN_UNION_MEMBERS
        or any(
            t in BARE_GENERIC_CONTAINERS or t in ANY_OR_OBJECT_TYPES or t.startswith(("'", '"'))
            for t in elem_types
        )
        or has_unbound_typevar(elem_types, func, ctx.index)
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


def rule_nt108_concrete_any_return(
    func: FunctionInfo,
    ctx: RuleEvalContext,
) -> list[NarrowingCandidate]:
    """NT108: Return type `Any` / `object` only returns concrete inferable type(s)."""
    if (
        func.return_annotation_str is None
        or func.return_annotation_str.strip() not in ANY_OR_OBJECT_TYPES
        or skip_return_narrowing_for_protocol(func, ctx.config)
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
        or len(observed) > MAX_ANY_RETURN_UNION_MEMBERS
        or any(t in BARE_GENERIC_CONTAINERS or t in ANY_OR_OBJECT_TYPES for t in observed)
        or has_unbound_typevar(observed, func, ctx.index)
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


def rule_nt109_structured_dict_return(
    func: FunctionInfo,
    ctx: RuleEvalContext,
) -> list[NarrowingCandidate]:
    """NT109: Structured dict return narrows to an existing TypedDict, dict[Literal, V], or TypedDict schema."""
    if func.return_annotation_str is None:
        return []
    dict_spec = extract_str_key_dict_annotation(func.return_annotation_str)
    if dict_spec is None or skip_return_narrowing_for_protocol(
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

    shape = DictShape(
        sample_count=ret.dict_return_count,
        key_presence=ret.dict_key_presence,
        key_types=ret.dict_key_types,
        key_unknown=ret.dict_key_unknown,
    )
    resolution = resolve_structured_dict_narrowing(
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
