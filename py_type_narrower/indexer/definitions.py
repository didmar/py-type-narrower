"""Definitions pass: collect classes, functions, parameters and body facts per module."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Literal as TypingLiteral

import libcst as cst

from py_type_narrower.indexer.ast_positions import (
    AstClassPositions,
    AstFuncPositions,
    AstPositionIndex,
    build_ast_position_index,
    lookup_class_attr_position,
)
from py_type_narrower.indexer.class_kinds import (
    build_field_info,
    collect_class_self_attr_types,
    detect_enum_kind,
    extract_enum_members,
    extract_plain_enum_members,
    extract_typeddict_total,
    has_decorator,
    has_plain_enum_base,
    inspect_attrs_decorator,
    inspect_dataclass_decorator,
)
from py_type_narrower.indexer.discovery import compute_module_name, is_test_path
from py_type_narrower.indexer.model import (
    ABSTRACT_BASE_NAMES,
    NAMEDTUPLE_BASE_NAMES,
    PYDANTIC_BASE_NAMES,
    TYPEDDICT_BASE_NAMES,
    ClassInfo,
    CodebaseIndex,
    FieldInfo,
    FunctionInfo,
    ModuleContext,
    ParamInfo,
)
from py_type_narrower.indexer.module_facts import (
    collect_top_level_class_names,
    extract_class_type_params,
    extract_dunder_all,
    extract_imports,
    extract_module_literal_aliases,
    extract_module_typevars,
    is_symbol_private,
)

if TYPE_CHECKING:
    from pathlib import Path

from py_type_narrower.body_analysis import (
    BodyAnalysisContext,
    BodyFacts,
    ReturnSummary,
    analyze_function_body,
    extract_module_const_dicts,
)
from py_type_narrower.class_analysis import analyze_class_attributes
from py_type_narrower.cst_utils import (
    ExtractedLiteral,
    base_primitive_annotation,
    expr_to_code,
    extract_any_container_return,
    extract_literal,
    extract_literal_values_from_annotation,
    extract_optional_container_return,
    extract_optional_inner,
    extract_str_key_dict_annotation,
    extract_union_members,
    extract_variadic_tuple_element,
    infer_simple_expr_type,
    is_bool_annotation,
    is_none_expr,
)
from py_type_narrower.ignores import parse_file_ignores

logger = logging.getLogger(__name__)

# Decorators whose wrapped function's parameter annotations select the runtime dispatch target.
_DISPATCH_DECORATORS = {"singledispatch", "singledispatchmethod", "register"}


@dataclass(frozen=True)
class _DefCollectionConfig:
    """Module-level context passed to _DefinitionCollector."""

    file: Path
    module_name: str
    is_test_file: bool
    exported_all: set[str] | None
    const_dicts: dict[str, set[ExtractedLiteral]]
    known_class_names: set[str]
    positions: AstPositionIndex


class _DefinitionCollector(cst.CSTVisitor):
    """Collect classes, functions, parameters, and local body facts in a single module."""

    def __init__(self, cfg: _DefCollectionConfig, index: CodebaseIndex) -> None:
        self.file = cfg.file
        self.module_name = cfg.module_name
        self.is_test_file = cfg.is_test_file
        self.exported_all = cfg.exported_all
        self.const_dicts = cfg.const_dicts
        self.known_class_names = cfg.known_class_names
        self._positions = cfg.positions
        self.index = index
        self._class_stack: list[ClassInfo] = []
        self._class_attr_types_stack: list[dict[str, str]] = []
        self._func_depth = 0

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        if has_decorator(node, {"no_type_check"}):
            return False
        scope = tuple(c.name for c in self._class_stack)
        cls_pos = self._positions.pop_class(scope, node.name.value)
        bases = [
            expr_to_code(arg.value.value)
            if isinstance(arg.value, cst.Subscript)
            else expr_to_code(arg.value)
            for arg in node.bases
        ]
        base_type_args = extract_class_type_params(node)
        is_proto_abc = any(base in ABSTRACT_BASE_NAMES for base in bases)
        is_dataclass, is_kw_only_dc = inspect_dataclass_decorator(node)
        is_attrs, is_kw_only_attrs = inspect_attrs_decorator(node)
        is_namedtuple = any(base in NAMEDTUPLE_BASE_NAMES for base in bases)
        is_pydantic = any(base in PYDANTIC_BASE_NAMES for base in bases)
        is_typeddict = any(base in TYPEDDICT_BASE_NAMES for base in bases)
        is_structured = is_dataclass or is_attrs or is_namedtuple or is_pydantic or is_typeddict
        typeddict_total = extract_typeddict_total(node) if is_typeddict else True
        enum_kind = detect_enum_kind(bases)
        is_plain_enum = enum_kind is None and has_plain_enum_base(bases)
        plain_enum_kind: TypingLiteral["str", "int"] | None = None
        enum_member_pairs: tuple[tuple[str, ExtractedLiteral], ...] = ()
        if enum_kind is not None:
            enum_members, enum_values, enum_member_pairs = extract_enum_members(node, enum_kind)
        elif is_plain_enum:
            enum_members, enum_values, plain_enum_kind = extract_plain_enum_members(node)
        else:
            enum_members, enum_values = (frozenset(), frozenset())
        prefix = ".".join(c.name for c in self._class_stack)
        cls_name = f"{prefix}.{node.name.value}" if prefix else node.name.value
        qualname = f"{self.module_name}.{cls_name}"
        is_private = is_symbol_private(
            node.name.value,
            class_name=None,
            exported_all=self.exported_all,
            in_nested_function=self._func_depth > 0,
        )
        fields = (
            self._extract_structured_fields(
                node,
                cls_pos=cls_pos,
                is_kw_only_dc=is_kw_only_dc or is_kw_only_attrs or is_pydantic,
                is_typeddict=is_typeddict,
                typeddict_total=typeddict_total,
            )
            if is_structured
            else []
        )
        attr_facts = (
            analyze_class_attributes(
                node,
                self.known_class_names,
                lambda name, in_init: lookup_class_attr_position(cls_pos, name, in_init=in_init),
            )
            if not (is_proto_abc or is_structured or enum_kind or is_plain_enum)
            else []
        )
        cls_info = ClassInfo(
            qualname=qualname,
            name=node.name.value,
            module_name=self.module_name,
            bases=bases,
            file=self.file,
            line=cls_pos.line,
            col=cls_pos.col,
            is_private=is_private,
            is_test_file=self.is_test_file,
            is_protocol_or_abc=is_proto_abc,
            is_dataclass=is_dataclass,
            is_namedtuple=is_namedtuple,
            is_attrs=is_attrs,
            is_pydantic=is_pydantic,
            is_typeddict=is_typeddict,
            typeddict_total=typeddict_total,
            is_kw_only_dataclass=is_kw_only_dc or is_kw_only_attrs or is_pydantic,
            enum_kind=enum_kind,
            plain_enum_kind=plain_enum_kind,
            enum_members=enum_members,
            enum_values=enum_values,
            enum_member_pairs=enum_member_pairs,
            fields=fields,
            attr_facts=attr_facts,
            base_type_args=base_type_args,
        )
        self.index.classes[qualname] = cls_info
        self._class_stack.append(cls_info)
        self._class_attr_types_stack.append(collect_class_self_attr_types(node))
        return True

    def _extract_structured_fields(
        self,
        cls_node: cst.ClassDef,
        *,
        cls_pos: AstClassPositions,
        is_kw_only_dc: bool,
        is_typeddict: bool = False,
        typeddict_total: bool = True,
    ) -> list[FieldInfo]:
        """Extract dataclass / NamedTuple / TypedDict fields from class body annotations."""
        if not isinstance(cls_node.body, cst.IndentedBlock):
            return []
        fields: list[FieldInfo] = []
        kw_only_active = is_kw_only_dc or is_typeddict
        for stmt in cls_node.body.body:
            if not isinstance(stmt, cst.SimpleStatementLine):
                continue
            for small in stmt.body:
                if not isinstance(small, cst.AnnAssign) or not isinstance(small.target, cst.Name):
                    continue
                ann_str = expr_to_code(small.annotation.annotation)
                if ann_str in {"KW_ONLY", "dataclasses.KW_ONLY"}:
                    kw_only_active = True
                    continue
                if ann_str.startswith(("ClassVar", "typing.ClassVar")):
                    continue
                field_pos = cls_pos.body_attrs.get(small.target.value, (cls_pos.line, cls_pos.col))
                field_info = build_field_info(
                    small,
                    ann_str,
                    position=field_pos,
                    kw_only_active=kw_only_active,
                    typeddict_total=typeddict_total if is_typeddict else None,
                )
                if field_info is not None:
                    fields.append(field_info)
        return fields

    def leave_ClassDef(self, original_node: cst.ClassDef) -> None:
        if not has_decorator(original_node, {"no_type_check"}):
            self._class_stack.pop()
            self._class_attr_types_stack.pop()

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        in_nested = self._func_depth > 0
        self._func_depth += 1
        if in_nested or has_decorator(node, {"no_type_check"}):
            return True

        scope = tuple(c.name for c in self._class_stack)
        fn_pos = self._positions.pop_function(scope, node.name.value)
        current_cls = self._class_stack[-1] if self._class_stack else None
        is_method = current_cls is not None
        if current_cls is not None:
            current_cls.methods.add(node.name.value)

        cls_name = current_cls.name if current_cls is not None else None
        qualname = (
            f"{self.module_name}.{cls_name}.{node.name.value}"
            if cls_name is not None
            else f"{self.module_name}.{node.name.value}"
        )

        params = self._extract_params(node.params, fn_pos)
        is_staticmethod = has_decorator(node, {"staticmethod"})
        return_annotation_str = (
            expr_to_code(node.returns.annotation) if node.returns is not None else None
        )
        return_primitive_kind = base_primitive_annotation(node.returns)
        return_optional_inner = extract_optional_inner(node.returns)
        return_union_members = extract_union_members(node.returns)

        needs_return_analysis = _has_narrowable_return_annotation(
            return_annotation_str,
            return_primitive_kind,
            return_optional_inner,
            return_union_members,
        )
        non_receiver = params[1:] if (is_method and not is_staticmethod and params) else params
        guard_param_names = {p.name for p in non_receiver if p.primitive_kind is not None}
        type_guard_param_names = {
            p.name
            for p in non_receiver
            if p.annotation_str in {"Any", "typing.Any", "object", "builtins.object"}
        }

        dict_param_names = {
            p.name for p in non_receiver if extract_str_key_dict_annotation(p.annotation_str)
        }

        if needs_return_analysis or guard_param_names or type_guard_param_names or dict_param_names:
            param_non_none = (
                {
                    p.name
                    for p in params
                    if p.annotation_str is not None
                    and p.optional_inner is None
                    and p.annotation_str != "None"
                }
                if needs_return_analysis
                else set()
            )
            param_types: dict[str, str] = {}
            if needs_return_analysis:
                param_types = {
                    p.name: p.annotation_str for p in params if p.annotation_str is not None
                }
                if self._class_attr_types_stack:
                    for attr_name, attr_type in self._class_attr_types_stack[-1].items():
                        param_types[f"self.{attr_name}"] = attr_type
            body_facts = analyze_function_body(
                node,
                BodyAnalysisContext(
                    param_non_none_names=param_non_none,
                    module_const_dicts=self.const_dicts,
                    known_class_names=self.known_class_names,
                    param_types=param_types,
                    analyze_returns=needs_return_analysis,
                    guard_param_names=guard_param_names,
                    type_guard_param_names=type_guard_param_names,
                    dict_param_names=dict_param_names,
                ),
            )
        else:
            body_facts = BodyFacts(returns=ReturnSummary())

        info = FunctionInfo(
            qualname=qualname,
            name=node.name.value,
            module_name=self.module_name,
            class_name=cls_name,
            file=self.file,
            line=fn_pos.line,
            col=fn_pos.col,
            is_private=is_symbol_private(
                node.name.value, cls_name, self.exported_all, in_nested_function=False
            ),
            is_method=is_method,
            is_staticmethod=is_staticmethod,
            is_classmethod=has_decorator(node, {"classmethod"}),
            is_abstract=has_decorator(node, {"abstractmethod"}),
            is_override=has_decorator(node, {"override"}),
            is_dispatch=has_decorator(node, _DISPATCH_DECORATORS),
            in_protocol_or_abc=current_cls.is_protocol_or_abc if current_cls else False,
            is_test_file=self.is_test_file,
            parameters=params,
            has_vararg=isinstance(node.params.star_arg, cst.Param),
            has_kwarg=node.params.star_kwarg is not None,
            return_annotation_str=return_annotation_str,
            return_primitive_kind=return_primitive_kind,
            return_optional_inner=return_optional_inner,
            return_line=fn_pos.return_line,
            return_col=fn_pos.return_col,
            body_facts=body_facts,
            return_union_members=return_union_members,
        )
        self.index.functions[qualname] = info
        return True

    def leave_FunctionDef(self, original_node: cst.FunctionDef) -> None:
        self._func_depth -= 1

    def on_visit(self, node: cst.CSTNode) -> bool:
        """Skip expressions and simple statements; only descend into definitions and blocks."""
        if isinstance(
            node,
            (
                cst.SimpleStatementLine,
                cst.BaseExpression,
                cst.Parameters,
                cst.Decorator,
                cst.Annotation,
                cst.Arg,
                cst.WithItem,
                cst.MatchPattern,
            ),
        ):
            return False
        return super().on_visit(node)

    def _extract_params(
        self,
        params: cst.Parameters,
        fn_pos: AstFuncPositions,
    ) -> list[ParamInfo]:
        """Extract ParamInfo records for posonly, regular, and kwonly parameters."""
        result: list[ParamInfo] = []
        groups: list[tuple[TypingLiteral["posonly", "regular", "kwonly"], list[cst.Param]]] = [
            ("posonly", list(params.posonly_params)),
            ("regular", list(params.params)),
            ("kwonly", list(params.kwonly_params)),
        ]
        for kind, group in groups:
            for p in group:
                p_line, p_col = fn_pos.params.get(p.name.value, (fn_pos.line, fn_pos.col))
                default = p.default
                result.append(
                    ParamInfo(
                        name=p.name.value,
                        line=p_line,
                        col=p_col,
                        annotation_str=(
                            expr_to_code(p.annotation.annotation)
                            if p.annotation is not None
                            else None
                        ),
                        primitive_kind=base_primitive_annotation(p.annotation),
                        optional_inner=extract_optional_inner(p.annotation),
                        literal_values=extract_literal_values_from_annotation(p.annotation),
                        has_default=default is not None,
                        default_is_none=default is not None and is_none_expr(default),
                        default_literal=extract_literal(default) if default is not None else None,
                        kind=kind,
                        is_bool=is_bool_annotation(p.annotation),
                        union_members=extract_union_members(p.annotation),
                        default_type=infer_simple_expr_type(default)
                        if default is not None
                        else None,
                    )
                )
        return result


_ANY_OR_OBJECT_ANNOTATIONS: frozenset[str] = frozenset(
    {"Any", "typing.Any", "object", "builtins.object"}
)


def _has_narrowable_return_annotation(
    return_annotation_str: str | None,
    return_primitive_kind: TypingLiteral["str", "int"] | None,
    return_optional_inner: str | None,
    return_union_members: tuple[str, ...] | None,
) -> bool:
    """Return True if any return-narrowing rule (NT102-NT109, NT111, NT112) could apply to this annotation."""
    if return_annotation_str is None:
        return False
    if (
        return_optional_inner is not None
        or return_primitive_kind is not None
        or return_union_members is not None
        or return_annotation_str.strip() in _ANY_OR_OBJECT_ANNOTATIONS
        or return_annotation_str.strip() == "None"
    ):
        return True
    return (
        extract_variadic_tuple_element(return_annotation_str) is not None
        or extract_optional_container_return(return_annotation_str) is not None
        or extract_any_container_return(return_annotation_str) is not None
        or extract_str_key_dict_annotation(return_annotation_str) is not None
    )


def index_module_definitions(
    path: Path,
    source: str,
    project_root: Path,
    index: CodebaseIndex,
) -> ModuleContext | None:
    """Parse one module and populate its classes, functions, and body facts in the index."""
    resolved = path.resolve()
    try:
        module = cst.parse_module(source)
    except (cst.ParserSyntaxError, cst.CSTLogicError, cst.CSTValidationError) as exc:
        logger.warning("Skipping file with syntax error %s: %s", path, exc)
        return None

    module_name = compute_module_name(resolved, project_root)
    index.files[resolved] = source
    index.ignores[resolved] = parse_file_ignores(source)
    index.module_typevars[module_name] = extract_module_typevars(module)
    index.module_literal_aliases[module_name] = extract_module_literal_aliases(module)

    positions = build_ast_position_index(source)
    const_dicts = extract_module_const_dicts(module)
    exported_all = extract_dunder_all(module)
    imports, module_imports = extract_imports(module, module_name)
    class_names = collect_top_level_class_names(module)
    test_file = is_test_path(resolved)

    collector = _DefinitionCollector(
        cfg=_DefCollectionConfig(
            file=resolved,
            module_name=module_name,
            is_test_file=test_file,
            exported_all=exported_all,
            const_dicts=const_dicts,
            known_class_names=class_names,
            positions=positions,
        ),
        index=index,
    )
    module.visit(collector)

    return ModuleContext(
        file=resolved,
        module_name=module_name,
        is_test_file=test_file,
        module=module,
        imports=imports,
        module_imports=module_imports,
        class_names=class_names,
    )
