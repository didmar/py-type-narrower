"""Index data model: functions, parameters, classes, fields and call-site statistics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from typing import Literal as TypingLiteral

if TYPE_CHECKING:
    from pathlib import Path

    import libcst as cst

    from py_type_narrower.body_analysis import BodyFacts
    from py_type_narrower.class_analysis import ClassAttrFact
    from py_type_narrower.cst_utils import ExtractedLiteral
    from py_type_narrower.ignores import LineIgnore


ABSTRACT_BASE_NAMES: frozenset[str] = frozenset(
    {"ABC", "Protocol", "abc.ABC", "typing.Protocol", "typing_extensions.Protocol"}
)
NAMEDTUPLE_BASE_NAMES: frozenset[str] = frozenset({"NamedTuple", "typing.NamedTuple"})
PYDANTIC_BASE_NAMES: frozenset[str] = frozenset({"BaseModel", "pydantic.BaseModel"})
TYPEDDICT_BASE_NAMES: frozenset[str] = frozenset(
    {"TypedDict", "typing.TypedDict", "typing_extensions.TypedDict"}
)
STRENUM_BASE_NAMES: frozenset[str] = frozenset({"StrEnum", "enum.StrEnum"})
INTENUM_BASE_NAMES: frozenset[str] = frozenset({"IntEnum", "enum.IntEnum"})
ENUM_BASE_NAMES: frozenset[str] = frozenset({"Enum", "enum.Enum"})
TRIVIAL_BASE_NAMES: frozenset[str] = (
    ABSTRACT_BASE_NAMES
    | NAMEDTUPLE_BASE_NAMES
    | PYDANTIC_BASE_NAMES
    | TYPEDDICT_BASE_NAMES
    | STRENUM_BASE_NAMES
    | INTENUM_BASE_NAMES
    | ENUM_BASE_NAMES
    | frozenset({"object", "builtins.object", "Generic", "typing.Generic"})
)


@dataclass
class ParamInfo:
    """Indexed metadata for a single function parameter."""

    name: str
    line: int
    col: int
    annotation_str: str | None
    primitive_kind: TypingLiteral["str", "int"] | None
    optional_inner: str | None
    literal_values: tuple[ExtractedLiteral, ...] | None
    has_default: bool
    default_is_none: bool
    default_literal: ExtractedLiteral | None
    kind: TypingLiteral["posonly", "regular", "kwonly"]
    is_bool: bool = False
    union_members: tuple[str, ...] | None = None
    default_type: str | None = None


@dataclass
class FieldInfo:
    """Indexed metadata for a dataclass or NamedTuple field."""

    name: str
    line: int
    col: int
    annotation_str: str
    primitive_kind: TypingLiteral["str", "int"] | None
    optional_inner: str | None
    has_default: bool
    default_is_none: bool
    default_literal: ExtractedLiteral | None
    is_kw_only: bool = False
    is_not_required: bool = False
    not_required_inner: str | None = None


@dataclass
class FunctionInfo:
    """Indexed metadata and body facts for a function or method definition."""

    qualname: str
    name: str
    module_name: str
    class_name: str | None
    file: Path
    line: int
    col: int
    is_private: bool
    is_method: bool
    is_staticmethod: bool
    is_classmethod: bool
    is_abstract: bool
    is_override: bool
    in_protocol_or_abc: bool
    is_test_file: bool
    parameters: list[ParamInfo]
    has_vararg: bool
    has_kwarg: bool
    return_annotation_str: str | None
    return_primitive_kind: TypingLiteral["str", "int"] | None
    return_optional_inner: str | None
    return_line: int
    return_col: int
    body_facts: BodyFacts
    return_union_members: tuple[str, ...] | None = None
    in_external_subclass: bool = False
    # `@singledispatch` base or `@<f>.register` implementation: annotations drive dispatch.
    is_dispatch: bool = False
    is_overridden: bool = False
    in_base_class: bool = False


@dataclass
class ObservedArg:
    """Single observed argument passed to a parameter or field at a call/write site."""

    file: Path
    line: int
    is_test_caller: bool
    is_none: bool = False
    is_non_none: bool = False
    literals: tuple[ExtractedLiteral, ...] | None = None
    is_unknown: bool = False
    observed_type: str | None = None
    dict_literal_keys: tuple[tuple[str, str | None], ...] | None = None
    enum_qualname: str | None = None
    forwarded_from: tuple[str, str] | None = None
    source_func: str | None = None


@dataclass
class ReturnUseStats:
    """Downstream usage summary for an indexed function's return value across non-test callers."""

    total_calls: int = 0
    sink_call_count: int = 0
    sinks: set[tuple[TypingLiteral["param", "field"], str, str]] = field(default_factory=set)
    used_in_categorical_check: bool = False
    used_as_numeric_scalar: bool = False
    escapes_via_return: bool = False


@dataclass
class ParamCallStats:
    """Aggregated call-site observations for one parameter or dataclass field."""

    observations: list[ObservedArg] = field(default_factory=list)
    omitted_count: int = 0
    has_dynamic_star_call: bool = False


@dataclass
class ClassInfo:
    """Indexed class hierarchy, fields, and local attribute facts."""

    qualname: str
    name: str
    module_name: str
    bases: list[str]
    file: Path
    line: int
    col: int
    is_private: bool = False
    is_test_file: bool = False
    methods: set[str] = field(default_factory=set)
    is_protocol_or_abc: bool = False
    is_dataclass: bool = False
    is_namedtuple: bool = False
    is_attrs: bool = False
    is_pydantic: bool = False
    is_typeddict: bool = False
    typeddict_total: bool = True
    is_kw_only_dataclass: bool = False
    enum_kind: TypingLiteral["str", "int"] | None = None
    plain_enum_kind: TypingLiteral["str", "int"] | None = None
    enum_members: frozenset[str] = field(default_factory=frozenset)
    enum_values: frozenset[ExtractedLiteral] = field(default_factory=frozenset)
    enum_member_pairs: tuple[tuple[str, ExtractedLiteral], ...] = ()
    fields: list[FieldInfo] = field(default_factory=list)
    attr_facts: list[ClassAttrFact] = field(default_factory=list)
    base_type_args: frozenset[str] = field(default_factory=frozenset)

    @property
    def is_structured_model(self) -> bool:
        """Return True if this class is a dataclass, NamedTuple, attrs, Pydantic, or TypedDict."""
        return (
            self.is_dataclass
            or self.is_namedtuple
            or self.is_attrs
            or self.is_pydantic
            or self.is_typeddict
        )


@dataclass
class CodebaseIndex:
    """Complete static index for a set of Python files."""

    project_root: Path | None = None
    files: dict[Path, str] = field(default_factory=dict)
    ignores: dict[Path, dict[int, LineIgnore]] = field(default_factory=dict)
    functions: dict[str, FunctionInfo] = field(default_factory=dict)
    classes: dict[str, ClassInfo] = field(default_factory=dict)
    call_stats: dict[tuple[str, str], ParamCallStats] = field(default_factory=dict)
    field_stats: dict[tuple[str, str], ParamCallStats] = field(default_factory=dict)
    return_use_stats: dict[str, ReturnUseStats] = field(default_factory=dict)
    module_imports: dict[str, dict[str, str]] = field(default_factory=dict)
    module_typevars: dict[str, set[str]] = field(default_factory=dict)
    module_literal_aliases: dict[str, dict[str, frozenset[ExtractedLiteral]]] = field(
        default_factory=dict
    )


@dataclass
class ModuleContext:
    """Intermediate per-module parse data kept between definition and call-site passes."""

    file: Path
    module_name: str
    is_test_file: bool
    module: cst.Module
    imports: dict[str, str]
    module_imports: dict[str, str]
    class_names: set[str]
