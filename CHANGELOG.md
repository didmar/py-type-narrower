# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

### Added
- SARIF output lists every rule in `tool.driver.rules` (description, tier, fix safety), so code-scanning UIs can explain rule IDs.

### Fixed
- Parameter rules no longer narrow `@singledispatch` base functions or `@<f>.register` implementations, whose annotations select the runtime dispatch target.
- Tuple literals infer precise element types (`((1, 2), "a")` -> `tuple[tuple[int, int], str]`) instead of a bare `tuple` (implicit `tuple[Any, ...]`); `NT108`/`NT111` now narrow tuple returns such as `tuple[int, str]` and `list[tuple[int, int]]`, and `NT106` keeps a declared `object`/`Any` slot rather than emit a bare container.
- `NT206` no longer narrows a `dict` parameter whose function body reads or writes a key no caller passes, uses a dynamic key, or calls `update()` on it.

### Internal
- `registry.py` is the single source of rule metadata; the README rules table is generated from it (`scripts/sync_readme.py`).
- Corpus repos are pinned to commit SHAs, and `scripts/corpus_baseline.json` records per-rule verifier outcomes; `scripts/run_corpus.py --baseline` reports drift (`--write-baseline` refreshes it).

## [0.2.0] - 2026-12-14

### Added
- `NT110`: narrow `Any`/`object` parameters that are exhaustively type-guarded (`isinstance` + raise, or `match` class patterns + raise).
- `NT111`: narrow `Any`/`object` elements in container and generator returns (`list[Any]`, `dict[K, Any]`, `Iterator[Any]`, ...).
- `NT112`: narrow functions that unconditionally raise on all paths to `NoReturn`.
- `NT207`: narrow call-site `Any`/`object` parameters and structured model fields that only receive concrete visible types.
- `--literal-style enum` with `--[no-]use-strenum` / `--[no-]use-intenum`: report closed `str`/`int` domains as `StrEnum`/`IntEnum`/`Enum` suggestions; `StrEnum`/`IntEnum` narrowing for `NT104` and `NT203`.
- `--scaffold-enum`: generate (or reuse) enum classes and rewrite local `NT103` returns and private `NT104` attributes to enum members.
- `--extract-literal-alias`: hoist reused or large `Literal[...]` narrowings into module-level `TypeAlias` definitions.
- Matching of existing in-scope `Literal` type aliases when narrowing `str`/`int` domains.
- `per-file-ignores` configuration and `--exit-zero` CLI flag.
- `extend-exclude` configuration option.
- Call-site indexing of `functools.partial` bound arguments and of subscripted generic class / classmethod calls.

### Changed
- `NT201`/`NT203` repetition scoring counts explicit calls rather than omitted defaults.
- Tier 2 scoring recognizes numeric open-domain parameter names and suffixes.
- `NT103` and `NT104` unwrap ternary (`IfExp`) expressions.

### Fixed
- `NT103` no longer fires for open-domain sink and numeric-scalar return usages.
- `NT108` skips unbound `TypeVar`s.
- `NT111` and `NT207` skip quoted forward references and broad tokens.
- In enum literal-style, no new enum is suggested for single-constant values.

## [0.1.1] - 2026-11-27

### Added
- Rules `NT106`–`NT109` and `NT206`; `StrEnum`/`IntEnum` support in `NT101`, `NT103`, `NT201`; `NT104` literal/union attributes; `NT203` for attrs, Pydantic, and `TypedDict`.
- `--scaffold-typeddict`, `--changed` / `--diff-base`, `--exclude`, `--no-project-index`.
- Advisory `is_fixable` status in text, JSON, and SARIF output.

### Changed
- Minimum Python version lowered to 3.11; flake8 extra relaxed to `>=6.0`.
- Faster indexing (lightweight `ast` position lookup, fewer CST copies).

## [0.1.0] - 2026-11-26

- Initial release.
