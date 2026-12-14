"""Intra-procedural LibCST analysis of function bodies (returns and parameter guards)."""

from py_type_narrower.body_analysis.analyze import (
    BodyAnalysisContext,
    BodyFacts,
    ParamGuardInfo,
    ReturnSummary,
    analyze_function_body,
    extract_module_const_dicts,
    filter_literals_by_kind,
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
