"""Tests for `scripts/corpus_baseline.py`."""

from __future__ import annotations

from typing import Any

from corpus_baseline import build_baseline, compare_to_baseline, format_diff


def _item(code: str, symbol: str, suggested: str = "Literal['a']") -> dict[str, Any]:
    return {
        "code": code,
        "file": "pkg/mod.py",
        "symbol": symbol,
        "target_name": "x",
        "suggested_type": suggested,
        "score": 90,
        "line": 3,
    }


def _payload(
    candidates: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
    *,
    commit: str = "abc1234",
) -> dict[str, Any]:
    return {
        "tool_version": "0.2.0",
        "tool_commit": "deadbee",
        "options": {"group": "all"},
        "repos": [
            {
                "name": "self",
                "local": ".",
                "commit": "x",
                "candidates": [_item("NT101", "self.f")],
                "rejected": [],
            },
            {
                "name": "ext",
                "local": None,
                "commit": commit,
                "candidates": candidates,
                "rejected": rejected,
            },
        ],
    }


def test_build_baseline_counts_per_rule_and_skips_local_repos() -> None:
    payload = _payload(
        [_item("NT201", "m.f"), _item("NT201", "m.g")],
        [_item("NT201", "m.h"), _item("NT102", "m.k")],
    )

    baseline = build_baseline(payload)

    assert list(baseline["repos"]) == ["ext"]
    assert baseline["rules"] == {
        "NT102": {"accepted": 0, "rejected": 1, "acceptance": 0.0},
        "NT201": {"accepted": 2, "rejected": 1, "acceptance": 0.667},
    }
    finding = baseline["repos"]["ext"]["findings"][0]
    assert set(finding) == {"file", "symbol", "target_name", "code", "suggested_type", "status"}


def test_compare_identical_run_has_no_drift() -> None:
    payload = _payload([_item("NT201", "m.f")], [])

    diff = compare_to_baseline(build_baseline(payload), payload)

    assert not diff.has_drift
    assert format_diff(diff) == ["No drift from baseline."]


def test_compare_reports_added_removed_and_status_changes() -> None:
    baseline = build_baseline(
        _payload([_item("NT201", "m.f"), _item("NT102", "m.g")], [_item("NT201", "m.h")])
    )
    current = _payload([_item("NT201", "m.f"), _item("NT201", "m.h"), _item("NT103", "m.new")], [])

    diff = compare_to_baseline(baseline, current)

    assert diff.has_drift
    assert [f["symbol"] for _, f in diff.added] == ["m.new"]
    assert [f["symbol"] for _, f in diff.removed] == ["m.g"]
    assert [(f["symbol"], old, f["status"]) for _, f, old in diff.status_changed] == [
        ("m.h", "rejected", "accepted")
    ]
    assert [code for code, _, _ in diff.rule_changes] == ["NT102", "NT103", "NT201"]
    lines = format_diff(diff)
    assert "  NT201: 1/1 -> 2/0" in lines


def test_compare_skips_repos_at_a_different_commit() -> None:
    baseline = build_baseline(_payload([_item("NT201", "m.f")], []))
    current = _payload([], [], commit="fff0000")

    diff = compare_to_baseline(baseline, current)

    assert not diff.has_drift
    assert diff.skipped_repos == ["ext"]
