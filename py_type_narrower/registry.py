"""Single source of truth for rule metadata: description, tier, fix safety and canonical order.

The README rules table and the default `select` example are generated from this registry
(`scripts/sync_readme.py`, run by `lint.sh`), and the corpus report orders rules by it.
"""

from __future__ import annotations

from dataclasses import dataclass

from py_type_narrower.models import RuleCode, Tier

_TIER_LABELS = {Tier.LOCAL: "Local", Tier.WHOLE_REPO: "Codebase"}


@dataclass(frozen=True)
class RuleSpec:
    """Static metadata describing one narrowing rule."""

    code: RuleCode
    description: str
    """Markdown description, as shown in the README rules table."""
    scaffold_advisory: bool = False
    """Only auto-fixes when matching an existing type; generating a new one is advisory."""

    @property
    def tier(self) -> Tier:
        """Return the rule's tier (encoded in its code: NT1xx local, NT2xx codebase)."""
        return self.code.tier

    @property
    def tier_label(self) -> str:
        """Return the human-readable tier label, e.g. `1 (Local)`."""
        return f"{self.tier.value} ({_TIER_LABELS[self.tier]})"

    @property
    def fix_safety(self) -> str:
        """Return `Safe` for Tier 1 rules and `Unsafe` (needs `--unsafe-fixes`) for Tier 2."""
        safety = "Safe" if self.tier == Tier.LOCAL else "Unsafe"
        return f"{safety}*" if self.scaffold_advisory else safety


RULES: dict[RuleCode, RuleSpec] = {
    spec.code: spec
    for spec in (
        RuleSpec(
            RuleCode.NT101,
            "Parameter typed `str`/`int` is exhaustively guarded to literals in the function body "
            "(`if/elif/else raise`, negative guard + raise, `match`, constant dict subscript, "
            "or `StrEnum`/`IntEnum` coercion)",
        ),
        RuleSpec(
            RuleCode.NT102,
            "Return type `T \\| None` / `Optional[T]` never returns `None` along any path",
        ),
        RuleSpec(
            RuleCode.NT103,
            "Return type `str`/`int` only returns constant literals or `StrEnum`/`IntEnum` members",
        ),
        RuleSpec(
            RuleCode.NT104,
            "Class attribute narrowed locally (`T \\| None` always initialized non-`None`, "
            "`str`/`int` only assigned literals or `StrEnum`/`IntEnum` members, "
            "or union with unused branch(es))",
        ),
        RuleSpec(RuleCode.NT105, "Return union `A \\| B \\| C` has unused branch(es)"),
        RuleSpec(
            RuleCode.NT106,
            "Variadic `tuple[T, ...]` return always yields a fixed-length tuple literal "
            "(`tuple[T1, T2]`)",
        ),
        RuleSpec(
            RuleCode.NT107,
            "Container or generator return (`list[T \\| None]`, `dict[K, V \\| None]`, "
            "`Iterator[T \\| None]`, `Generator[T \\| None, ...]`) never contains/yields `None`",
        ),
        RuleSpec(
            RuleCode.NT108,
            "Return type `Any` or `object` only returns concrete inferable type(s)",
        ),
        RuleSpec(
            RuleCode.NT109,
            "Structured `dict` return with constant string keys narrows to an existing "
            "`TypedDict`, `dict[Literal[...], V]`, or reports/scaffolds a `TypedDict` "
            "(`--scaffold-typeddict`)",
            scaffold_advisory=True,
        ),
        RuleSpec(
            RuleCode.NT110,
            "Parameter typed `Any`/`object` is exhaustively type-guarded in the function body "
            "(`isinstance` + raise or `match` class patterns + raise)",
        ),
        RuleSpec(
            RuleCode.NT111,
            "Container or generator return (`list[Any]`, `set[Any]`, `dict[K, Any]`, "
            "`Iterator[Any]`, `Generator[Any, ...]`) only contains/yields concrete "
            "inferable type(s)",
        ),
        RuleSpec(
            RuleCode.NT112,
            "Function typed `None`/`Any`/`object` that unconditionally raises on all paths "
            "(excluding `NotImplementedError` stubs) narrows to `NoReturn`",
        ),
        RuleSpec(
            RuleCode.NT201,
            "Parameter typed `str`/`int` only receives literals from a small set or "
            "`StrEnum`/`IntEnum` members across callers (also flags single-constant parameters)",
        ),
        RuleSpec(
            RuleCode.NT202,
            "Parameter typed `T \\| None` never receives `None` across callers",
        ),
        RuleSpec(
            RuleCode.NT203,
            "Dataclass, `NamedTuple`, `attrs`, Pydantic `BaseModel`, or `TypedDict` field "
            "(`str`/`int` literals or `StrEnum`/`IntEnum` members, `T \\| None`, or "
            "`NotRequired[T]`) can be narrowed across instantiations and writes",
        ),
        RuleSpec(
            RuleCode.NT204,
            "Parameter union `A \\| B \\| C` has unused branch(es) across callers",
        ),
        RuleSpec(
            RuleCode.NT205,
            "Boolean parameter always receives a single constant (`True` or `False`)",
        ),
        RuleSpec(
            RuleCode.NT206,
            "Call-site structured `dict` parameter narrows to an existing `TypedDict`, "
            "`dict[Literal[...], V]`, or reports/scaffolds a `TypedDict` "
            "(`--scaffold-typeddict`)",
            scaffold_advisory=True,
        ),
        RuleSpec(
            RuleCode.NT207,
            "Call-site `Any` or `object` parameter or structured model field only receives "
            "concrete visible type(s) across callers",
        ),
    )
}


def render_rules_table() -> str:
    """Render the README rules table (with its scaffold footnote) from the registry."""
    lines = [
        "| Code | Tier | Description | Auto-fix |",
        "| :--- | :---: | :--- | :---: |",
    ]
    lines.extend(
        f"| `{spec.code}` | {spec.tier_label} | {spec.description} | {spec.fix_safety} |"
        for spec in RULES.values()
    )
    advisory = [spec.code for spec in RULES.values() if spec.scaffold_advisory]
    if advisory:
        codes = " and ".join(f"`{code}`" for code in advisory)
        footnote = (
            f"*\\* {codes} auto-fix directly when matching an existing `TypedDict` or "
            "`dict[Literal[...], V]`; generating a new `TypedDict` is advisory unless "
            "`--scaffold-typeddict` is passed.*"
        )
        lines.extend(["", footnote])
    return "\n".join(lines)


def render_select_example() -> str:
    """Render the `select = [...]` line of the README configuration example."""
    codes = ", ".join(f'"{code}"' for code in RULES)
    return f"select = [{codes}]"
