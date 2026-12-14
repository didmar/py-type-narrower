"""Whole-repository LibCST indexer collecting definitions, hierarchy, body facts, and calls."""

from py_type_narrower.indexer.build import index_files, index_paths
from py_type_narrower.indexer.discovery import discover_python_files, is_test_path
from py_type_narrower.indexer.model import (
    ClassInfo,
    CodebaseIndex,
    FieldInfo,
    FunctionInfo,
    ObservedArg,
    ParamCallStats,
    ParamInfo,
    ReturnUseStats,
)

__all__ = [
    "ClassInfo",
    "CodebaseIndex",
    "FieldInfo",
    "FunctionInfo",
    "ObservedArg",
    "ParamCallStats",
    "ParamInfo",
    "ReturnUseStats",
    "discover_python_files",
    "index_files",
    "index_paths",
    "is_test_path",
]
