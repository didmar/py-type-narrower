"""Resolve observed literals to a Literal, an existing Literal alias or an enum."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from py_type_narrower.cst_utils import (
    ExtractedLiteral,
    format_literal_type,
    format_literal_values,
)
from py_type_narrower.models import EvidenceItem

if TYPE_CHECKING:
    from typing import Literal as TypingLiteral

    from py_type_narrower.config import NarrowerConfig
    from py_type_narrower.indexer import (
        ClassInfo,
        CodebaseIndex,
        ParamCallStats,
    )
    from py_type_narrower.rules.context import RuleEvalContext


@dataclass(frozen=True)
class _LiteralTargetResolution:
    """Resolved target type, fixability, and message suffix for a closed str/int literal set."""

    suggested_type: str
    display_values: str
    is_fixable: bool
    needs_literal_import: bool
    advisory_suffix: str = ""
    evidence_item: EvidenceItem | None = None


def resolve_literal_target(
    *,
    matching: set[ExtractedLiteral],
    primitive_kind: TypingLiteral["str", "int"],
    module_name: str,
    ctx: RuleEvalContext,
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
    preferred_base = preferred_enum_base(primitive_kind, ctx.config)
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


def preferred_enum_base(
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


def find_in_scope_enums(module_name: str, index: CodebaseIndex) -> dict[str, ClassInfo]:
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


def collect_literal_counts(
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


_MAX_LITERAL_STR_LEN = 40
_PROSE_WORD_THRESHOLD = 3


def has_prose_or_overlong_literal(literals: set[ExtractedLiteral]) -> bool:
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


def build_callsite_literal_evidence(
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
