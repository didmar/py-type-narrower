from py_type_narrower.rules.type_strings import all_type_tokens_visible


def test_builtin_and_visible_tokens_are_visible() -> None:
    assert all_type_tokens_visible("dict[str, Foo] | None", {"Foo"})


def test_unknown_token_is_not_visible() -> None:
    assert not all_type_tokens_visible("list[Bar]", {"Foo"})


def test_type_string_without_identifiers_is_not_visible() -> None:
    assert not all_type_tokens_visible("", set())
    assert not all_type_tokens_visible("...", set())
