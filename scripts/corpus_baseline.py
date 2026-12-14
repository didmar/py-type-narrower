"""Per-rule corpus baseline: snapshot verifier outcomes and diff later runs against it.

A baseline records, for every pinned (non-local) corpus repo, the commit analysed
and the identity of each finding together with its verifier outcome (`accepted`
or `rejected`). Per-rule totals are derived from those findings. Comparing a new
run against the baseline reports per-rule count changes and the individual
findings that appeared or disappeared, so precision regressions are visible in
review.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from py_type_narrower.registry import RULES

RULE_ORDER = tuple(str(code) for code in RULES)
KEY_FIELDS = ("file", "symbol", "target_name", "code", "suggested_type")
_BUCKETS = (("candidates", "accepted"), ("rejected", "rejected"))


def build_baseline(payload: dict[str, Any]) -> dict[str, Any]:
    """Build a baseline document from a `run_corpus.py` results payload."""
    repos: dict[str, Any] = {}
    for repo in payload.get("repos", []):
        if repo.get("local") is not None or repo.get("error"):
            continue
        repos[repo["name"]] = {
            "commit": repo.get("commit", "unknown"),
            "findings": sorted(_repo_findings(repo), key=_sort_key),
        }
    return {
        "tool_version": payload.get("tool_version"),
        "tool_commit": payload.get("tool_commit"),
        "options": payload.get("options", {}),
        "rules": _rule_totals(repos),
        "repos": repos,
    }


@dataclass
class BaselineDiff:
    """Differences between a baseline and a new run."""

    rule_changes: list[tuple[str, dict[str, int], dict[str, int]]] = field(default_factory=list)
    added: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    removed: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    status_changed: list[tuple[str, dict[str, Any], str]] = field(default_factory=list)
    skipped_repos: list[str] = field(default_factory=list)

    @property
    def has_drift(self) -> bool:
        """Whether any finding was added, removed, or changed verifier outcome."""
        return bool(self.added or self.removed or self.status_changed)


def compare_to_baseline(baseline: dict[str, Any], payload: dict[str, Any]) -> BaselineDiff:
    """Diff a run against `baseline`, only over repos analysed at the same commit."""
    current = build_baseline(payload)
    diff = BaselineDiff()
    base_repos: dict[str, Any] = baseline.get("repos", {})
    shared: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for name, base_repo in base_repos.items():
        cur_repo = current["repos"].get(name)
        if cur_repo is None or cur_repo["commit"] != base_repo["commit"]:
            diff.skipped_repos.append(name)
            continue
        shared[name] = (base_repo, cur_repo)

    for name, (base_repo, cur_repo) in shared.items():
        base_index = {_key(f): f for f in base_repo["findings"]}
        cur_index = {_key(f): f for f in cur_repo["findings"]}
        diff.added.extend(
            (name, cur_index[k]) for k in sorted(cur_index.keys() - base_index.keys())
        )
        diff.removed.extend(
            (name, base_index[k]) for k in sorted(base_index.keys() - cur_index.keys())
        )
        for k in sorted(base_index.keys() & cur_index.keys()):
            if base_index[k]["status"] != cur_index[k]["status"]:
                diff.status_changed.append((name, cur_index[k], base_index[k]["status"]))

    base_totals = _rule_totals({n: b for n, (b, _) in shared.items()})
    cur_totals = _rule_totals({n: c for n, (_, c) in shared.items()})
    empty = {"accepted": 0, "rejected": 0}
    for code in RULE_ORDER:
        before = base_totals.get(code, empty)
        after = cur_totals.get(code, empty)
        if before != after:
            diff.rule_changes.append((code, before, after))
    return diff


def format_diff(diff: BaselineDiff) -> list[str]:
    """Render a baseline diff as log lines."""
    lines: list[str] = []
    if diff.skipped_repos:
        lines.append(f"Skipped (missing or commit changed): {', '.join(diff.skipped_repos)}")
    if not diff.has_drift:
        lines.append("No drift from baseline.")
        return lines
    lines.append("Per-rule changes (accepted/rejected):")
    lines.extend(
        f"  {code}: {before['accepted']}/{before['rejected']} -> {after['accepted']}/{after['rejected']}"
        for code, before, after in diff.rule_changes
    )
    lines.extend(f"  + {name}: {_describe(f)} [{f['status']}]" for name, f in diff.added)
    lines.extend(f"  - {name}: {_describe(f)} [{f['status']}]" for name, f in diff.removed)
    lines.extend(
        f"  ~ {name}: {_describe(f)} [{old} -> {f['status']}]"
        for name, f, old in diff.status_changed
    )
    return lines


def _repo_findings(repo: dict[str, Any]) -> list[dict[str, Any]]:
    """Reduce a repo's candidates and rejections to identity fields plus outcome."""
    return [
        {**{k: str(item.get(k, "")) for k in KEY_FIELDS}, "status": status}
        for bucket, status in _BUCKETS
        for item in repo.get(bucket, [])
    ]


def _rule_totals(repos: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per-rule accepted/rejected counts and verifier acceptance rate, in registry order."""
    counts: Counter[tuple[str, str]] = Counter()
    for repo in repos.values():
        for finding in repo["findings"]:
            counts[finding["code"], finding["status"]] += 1
    totals: dict[str, dict[str, Any]] = {}
    for code in RULE_ORDER:
        accepted = counts[code, "accepted"]
        rejected = counts[code, "rejected"]
        if accepted or rejected:
            totals[code] = {
                "accepted": accepted,
                "rejected": rejected,
                "acceptance": round(accepted / (accepted + rejected), 3),
            }
    return totals


def _key(finding: dict[str, Any]) -> tuple[str, ...]:
    return tuple(finding[k] for k in KEY_FIELDS)


def _sort_key(finding: dict[str, Any]) -> tuple[str, ...]:
    return (finding["code"], *_key(finding), finding["status"])


def _describe(finding: dict[str, Any]) -> str:
    return (
        f"{finding['code']} {finding['file']} {finding['symbol']} "
        f"{finding['target_name']} -> {finding['suggested_type']}"
    )
