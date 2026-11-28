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
    """Identifiers for type-narrowing rules."""

    NT101 = "NT101"  # Tier 1: Guarded str/int parameter -> Literal[...]
    NT102 = "NT102"  # Tier 1: Return T | None -> T when None is never returned
    NT103 = "NT103"  # Tier 1: Return str/int -> Literal[...] when all returns are literals
    NT104 = "NT104"  # Tier 1: Always-initialized class attribute T | None -> T
    NT105 = "NT105"  # Tier 1: Return union A | B | C has unused branch(es)
    NT106 = "NT106"  # Tier 1: Variadic tuple[T, ...] return -> fixed-length tuple[T1, T2]
    NT107 = "NT107"  # Tier 1: Container/generator element T | None never contains/yields None
    NT108 = "NT108"  # Tier 1: Any / object return narrowed to concrete observed return type(s)
    NT109 = "NT109"  # Tier 1: Structured dict return -> TypedDict or dict[Literal[...], V]
    NT110 = "NT110"  # Tier 1: isinstance/match-guarded Any/object parameter -> T1 | T2
    NT111 = (
        "NT111"  # Tier 1: Container/generator return with Any/object element -> concrete type(s)
    )
    NT112 = "NT112"  # Tier 1: Unconditionally raising function -> NoReturn
    NT201 = "NT201"  # Tier 2: Call-site str/int parameter -> Literal[...]
    NT202 = "NT202"  # Tier 2: Call-site T | None parameter -> T
    NT203 = "NT203"  # Tier 2: Dataclass / NamedTuple field narrowing across call sites
    NT204 = "NT204"  # Tier 2: Call-site union parameter A | B | C has unused branch(es)
    NT205 = "NT205"  # Tier 2: Constant bool parameter -> Literal[True] / Literal[False]
    NT206 = "NT206"  # Tier 2: Call-site structured dict param -> TypedDict or dict[Literal[...], V]
    NT207 = "NT207"  # Tier 2: Call-site Any / object parameter or field -> concrete type(s)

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
