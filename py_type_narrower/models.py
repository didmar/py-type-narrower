"""Core domain models for type narrowing analysis and verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


class Tier(IntEnum):
    """Confidence tier of a narrowing rule."""

    LOCAL = 1
    WHOLE_REPO = 2


class RuleCode(StrEnum):
    """Identifiers for type-narrowing rules (descriptions live in `registry.RULES`)."""

    NT101 = "NT101"
    NT102 = "NT102"
    NT103 = "NT103"
    NT104 = "NT104"
    NT105 = "NT105"
    NT106 = "NT106"
    NT107 = "NT107"
    NT108 = "NT108"
    NT109 = "NT109"
    NT110 = "NT110"
    NT111 = "NT111"
    NT112 = "NT112"
    NT201 = "NT201"
    NT202 = "NT202"
    NT203 = "NT203"
    NT204 = "NT204"
    NT205 = "NT205"
    NT206 = "NT206"
    NT207 = "NT207"

    @property
    def tier(self) -> Tier:
        """Return the confidence tier associated with this rule code."""
        return Tier.LOCAL if self.value.startswith("NT1") else Tier.WHOLE_REPO


class TargetKind(StrEnum):
    """Kind of annotation target being narrowed."""

    PARAMETER = "parameter"
    RETURN = "return"
    ATTRIBUTE = "attribute"


class VerificationStatus(StrEnum):
    """Soundness verification outcome for a candidate."""

    UNVERIFIED = "unverified"
    VERIFIED = "verified"
    REJECTED = "rejected"


@dataclass(frozen=True)
class EvidenceItem:
    """Single piece of provenance explaining why a narrowing was suggested."""

    kind: str
    detail: str
    file: Path | None = None
    line: int | None = None


@dataclass(frozen=True)
class CheckerDiagnostic:
    """Normalized diagnostic emitted by an external type checker."""

    file: str
    line: int
    col: int
    severity: str
    message: str
    rule: str = ""

    def signature(self) -> tuple[str, int, str, str]:
        """Return a stable tuple for diffing diagnostics across runs."""
        return (self.file, self.line, self.rule, self.message)

    def format_short(self) -> str:
        """Render a concise single-line diagnostic summary."""
        rule_part = f" [{self.rule}]" if self.rule else ""
        return f"{self.file}:{self.line}:{self.col}: {self.message}{rule_part}"


@dataclass(frozen=True)
class TypedDictScaffold:
    """Specification for scaffolding a new module-level TypedDict definition."""

    class_name: str
    fields: tuple[tuple[str, str, bool], ...]  # (key, value_type, is_required)
    anchor_symbol: str
    use_functional_syntax: bool = False
    total: bool = True
    needs_not_required_import: bool = False
    needs_any_import: bool = False


@dataclass(frozen=True)
class LiteralAliasScaffold:
    """Specification for scaffolding a module-level `TypeAlias = Literal[...]` definition."""

    alias_name: str
    literal_type: str
    anchor_symbol: str


@dataclass(frozen=True)
class EnumScaffold:
    """Specification for scaffolding a StrEnum/IntEnum and rewriting local return/attr literals."""

    class_name: str
    base_class: str  # "StrEnum" or "IntEnum"
    members: tuple[tuple[str, str | int], ...]  # (MEMBER_NAME, raw_value)
    anchor_symbol: str
    define_class: bool = True
    attr_name: str | None = None


@dataclass
class NarrowingCandidate:
    """Proposed narrowing of a single parameter, return, or attribute type annotation."""

    code: RuleCode
    tier: Tier
    file: Path
    line: int
    col: int
    symbol: str
    target_kind: TargetKind
    target_name: str | None
    current_type: str
    suggested_type: str
    needs_literal_import: bool
    message: str
    needs_no_return_import: bool = False
    evidence: list[EvidenceItem] = field(default_factory=list)
    score: int = 0
    is_public: bool = False
    is_single_constant: bool = False
    drop_none_default: bool = False
    is_fixable: bool = True
    typeddict_scaffold: TypedDictScaffold | None = None
    literal_alias_scaffold: LiteralAliasScaffold | None = None
    enum_scaffold: EnumScaffold | None = None
    verification: VerificationStatus = VerificationStatus.UNVERIFIED
    blocking_diagnostics: list[str] = field(default_factory=list)

    @property
    def candidate_key(self) -> tuple[Path, int, str, TargetKind, str | None, RuleCode]:
        """Return a deterministic unique key for this candidate."""
        return (
            self.file,
            self.line,
            self.symbol,
            self.target_kind,
            self.target_name,
            self.code,
        )


@dataclass
class AnalysisResult:
    """Aggregate output of an analysis or fix run."""

    candidates: list[NarrowingCandidate] = field(default_factory=list)
    rejected: list[NarrowingCandidate] = field(default_factory=list)
    applied: list[NarrowingCandidate] = field(default_factory=list)
    diffs: dict[Path, str] = field(default_factory=dict)
    passes_run: int = 1
    verifier_used: str | None = None
