"""Shared evaluation context passed to every rule."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from py_type_narrower.config import NarrowerConfig
    from py_type_narrower.indexer import CodebaseIndex
    from py_type_narrower.models import RuleCode


@dataclass(frozen=True)
class RuleEvalContext:
    """Shared read-only evaluation context threaded across rule evaluators."""

    index: CodebaseIndex
    config: NarrowerConfig
    active: set[RuleCode]
    resolved_targets: set[Path] | None = None
