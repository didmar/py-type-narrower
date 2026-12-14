"""Intra-procedural LibCST analysis of function bodies (returns and parameter guards)."""

from py_type_narrower.body_analysis.analyze import (
    analyze_function_body,
    extract_module_const_dicts,
    filter_literals_by_kind,
)
from py_type_narrower.body_analysis.model import (
    BodyAnalysisContext,
    BodyFacts,
    ParamGuardInfo,
    ReturnSummary,
)

__all__ = [
    "BodyAnalysisContext",
    "BodyFacts",
    "ParamGuardInfo",
    "ReturnSummary",
    "analyze_function_body",
    "extract_module_const_dicts",
    "filter_literals_by_kind",
]
