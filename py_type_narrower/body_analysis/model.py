"""Facts produced by function-body analysis: return summaries and parameter guards."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from py_type_narrower.cst_utils import ExtractedLiteral


@dataclass
class ReturnSummary:
    """Summary of all return statements and control flow in a function body."""

    is_stub: bool = False
    is_generator: bool = False
    has_returns: bool = False
    can_fallthrough: bool = True
    returns_none: bool = False
    all_returns_non_none: bool = True
    has_non_literal_return: bool = False
    returned_literals: set[ExtractedLiteral] = field(default_factory=set)
    returned_types: set[str] = field(default_factory=set)
    has_unknown_return_type: bool = False
    all_returns_fixed_tuple: bool = True
    fixed_tuple_len: int | None = None
    fixed_tuple_slot_types: list[set[str]] = field(default_factory=list)
    fixed_tuple_slot_unknown: list[bool] = field(default_factory=list)
    has_yields: bool = False
    all_yields_non_none: bool = True
    all_returns_non_none_seq: bool = True
    has_non_empty_seq_element: bool = False
    all_returns_non_none_dict: bool = True
    has_non_empty_dict_entry: bool = False
    all_returns_const_str_dict: bool = True
    dict_return_count: int = 0
    dict_key_presence: dict[str, int] = field(default_factory=dict)
    dict_key_types: dict[str, set[str]] = field(default_factory=dict)
    dict_key_unknown: set[str] = field(default_factory=set)
    all_returns_enum_attr: bool = True
    returned_enum_attrs: set[tuple[str, str]] = field(default_factory=set)
    all_returns_typed_seq: bool = True
    seq_elem_types: set[str] = field(default_factory=set)
    all_returns_typed_dict: bool = True
    dict_val_types: set[str] = field(default_factory=set)
    all_yields_typed: bool = True
    yield_types: set[str] = field(default_factory=set)
    always_raises: bool = False


@dataclass
class ParamGuardInfo:
    """Strict and soft literal constraints discovered for a parameter inside a function body."""

    strict_literals: set[ExtractedLiteral] = field(default_factory=set)
    strict_evidence: list[str] = field(default_factory=list)
    soft_literals: set[ExtractedLiteral] = field(default_factory=set)
    coerced_enum_names: set[str] = field(default_factory=set)
    strict_types: set[str] = field(default_factory=set)
    strict_type_evidence: list[str] = field(default_factory=list)


@dataclass
class BodyFacts:
    """Combined intra-procedural facts for a single function."""

    returns: ReturnSummary
    param_guards: dict[str, ParamGuardInfo] = field(default_factory=dict)
    # Constant keys the body uses on dict-typed params; None when a key is dynamic.
    param_dict_keys: dict[str, frozenset[str] | None] = field(default_factory=dict)


@dataclass(frozen=True)
class BodyAnalysisContext:
    """Inputs controlling intra-procedural return and parameter-guard analysis."""

    param_non_none_names: set[str]
    module_const_dicts: dict[str, set[ExtractedLiteral]]
    known_class_names: set[str]
    param_types: dict[str, str] = field(default_factory=dict)
    analyze_returns: bool = True
    guard_param_names: set[str] | None = None
    type_guard_param_names: set[str] | None = None
    dict_param_names: set[str] = field(default_factory=set)
