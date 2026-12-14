import ast

import libcst as cst
from hypothesis import example, given
from hypothesis import strategies as st

from py_type_narrower.cst_utils import (
    ExtractedLiteral,
    extract_literal,
    extract_literal_values_from_annotation,
    extract_optional_inner,
    format_literal_type,
)

# Arbitrary UTF-8 strings including newlines, control chars, quotes, and backslashes
_STR_LITERALS = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",)),
    min_size=0,
    max_size=20,
).map(lambda s: ExtractedLiteral(kind="str", value=s))


_INT_LITERALS = st.integers(min_value=-10_000, max_value=10_000).map(
    lambda n: ExtractedLiteral(kind="int", value=n)
)


_LITERAL_LISTS = st.one_of(
    st.lists(_STR_LITERALS, min_size=1, max_size=6, unique=True),
    st.lists(_INT_LITERALS, min_size=1, max_size=6, unique=True),
)


@given(values=_LITERAL_LISTS)
@example(
    values=[
        ExtractedLiteral(kind="str", value="\n"),
        ExtractedLiteral(kind="str", value="\r\n\t"),
        ExtractedLiteral(kind="str", value="a'b\"c\\d\\'e\\\"f"),
        ExtractedLiteral(kind="str", value="\x00"),
    ]
)
def test_format_literal_type_roundtrips_and_is_order_independent(
    values: list[ExtractedLiteral],
) -> None:
    rendered_fwd = format_literal_type(values)
    rendered_rev = format_literal_type(list(reversed(values)))

    # Order-independent formatting
    assert rendered_fwd == rendered_rev

    # Always valid Python syntax
    ast.parse(f"x: {rendered_fwd}")

    # Exact round-trip through extract_literal_values_from_annotation
    ann = cst.Annotation(annotation=cst.parse_expression(rendered_fwd))
    extracted = extract_literal_values_from_annotation(ann)
    assert extracted is not None
    assert set(extracted) == set(values)


@given(n=st.integers(min_value=-100_000, max_value=100_000))
def test_extract_literal_int_preserves_kind_and_value(n: int) -> None:
    expr = cst.parse_expression(repr(n))
    lit = extract_literal(expr)
    assert lit == ExtractedLiteral(kind="int", value=n)
    assert not isinstance(lit.value, bool)


@given(b=st.booleans())
def test_extract_literal_bool_never_confused_with_int(*, b: bool) -> None:
    expr = cst.parse_expression(repr(b))
    lit = extract_literal(expr)
    assert lit == ExtractedLiteral(kind="bool", value=b)
    assert lit.kind == "bool"


@given(
    inner=st.sampled_from(["int", "str", "Path", "list[int]", "dict[str, Any]"]),
    style=st.sampled_from(["bitor_right", "bitor_left", "optional", "union"]),
)
def test_extract_optional_inner_normalizes_all_forms(inner: str, style: str) -> None:
    if style == "bitor_right":
        expr_src = f"{inner} | None"
    elif style == "bitor_left":
        expr_src = f"None | {inner}"
    elif style == "optional":
        expr_src = f"Optional[{inner}]"
    else:
        expr_src = f"Union[{inner}, None]"

    ann = cst.Annotation(annotation=cst.parse_expression(expr_src))
    assert extract_optional_inner(ann) == inner
