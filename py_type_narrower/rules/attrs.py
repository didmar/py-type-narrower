"""Instance-attribute rule NT104."""

from __future__ import annotations

from typing import TYPE_CHECKING

from py_type_narrower.body_analysis import filter_literals_by_kind
from py_type_narrower.cst_utils import format_union_type
from py_type_narrower.models import (
    EvidenceItem,
    NarrowingCandidate,
    RuleCode,
    TargetKind,
    Tier,
)
from py_type_narrower.rules.guards import class_has_subclasses
from py_type_narrower.rules.literal_targets import (
    find_in_scope_enums,
    has_prose_or_overlong_literal,
    resolve_literal_target,
)
from py_type_narrower.rules.type_strings import partition_union_members
from py_type_narrower.scorer import score_tier1_always_initialized_attr

if TYPE_CHECKING:
    from py_type_narrower.class_analysis import ClassAttrFact
    from py_type_narrower.indexer import ClassInfo
    from py_type_narrower.rules.context import RuleEvalContext


def rule_nt104_always_initialized_attrs(
    cls: ClassInfo,
    ctx: RuleEvalContext,
) -> list[NarrowingCandidate]:
    """NT104: Class attributes narrowable via class-local Optional, Literal, Enum, or Union analysis."""
    has_subclasses = class_has_subclasses(cls, ctx.index)
    results: list[NarrowingCandidate] = []
    for fact in cls.attr_facts:
        cand = _evaluate_single_attr_fact(cls, fact, ctx, has_subclasses=has_subclasses)
        if cand is not None:
            results.append(cand)
    return results


def _evaluate_single_attr_fact(
    cls: ClassInfo,
    fact: ClassAttrFact,
    ctx: RuleEvalContext,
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
    ctx: RuleEvalContext,
) -> NarrowingCandidate | None:
    """Build an NT104 candidate when a str/int class attribute is only assigned StrEnum/IntEnum members."""
    if fact.primitive_kind is None or not fact.observed_enum_attrs:
        return None
    cls_names = {cls_name for cls_name, _member in fact.observed_enum_attrs}
    if len(cls_names) != 1:
        return None
    enum_name = next(iter(cls_names))
    enum_cls = find_in_scope_enums(cls.module_name, ctx.index).get(enum_name)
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
    ctx: RuleEvalContext,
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
        or has_prose_or_overlong_literal(matching)
    ):
        return None
    # Avoid narrowing a single-constant `int` attribute (often a sentinel like `-1`/`0` mutated by
    # friend classes), or a public mutable attribute initialized to a single sentinel in open-world.
    is_attr_private = fact.name.startswith("_") or cls.is_private
    if len(matching) == 1 and (
        fact.primitive_kind == "int" or (not is_attr_private and not config.closed_world)
    ):
        return None

    resolution = resolve_literal_target(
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
    used, unused = partition_union_members(fact.union_members, set(fact.observed_types))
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
