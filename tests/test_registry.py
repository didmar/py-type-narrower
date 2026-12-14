"""The rule registry covers every rule and the generated README sections stay in sync."""

import subprocess
import sys
from pathlib import Path

from py_type_narrower.models import RuleCode, Tier
from py_type_narrower.registry import RULES, render_rules_table

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_registry_covers_every_rule_in_enum_order():
    assert list(RULES) == list(RuleCode)
    assert all(code == spec.code for code, spec in RULES.items())


def test_fix_safety_follows_tier_and_scaffold_flag():
    assert RULES[RuleCode.NT101].fix_safety == "Safe"
    assert RULES[RuleCode.NT109].fix_safety == "Safe*"
    assert RULES[RuleCode.NT201].fix_safety == "Unsafe"
    assert RULES[RuleCode.NT206].fix_safety == "Unsafe*"
    assert RULES[RuleCode.NT207].tier == Tier.WHOLE_REPO


def test_rules_table_footnote_names_scaffold_rules():
    table = render_rules_table()
    assert "*\\* `NT109` and `NT206` auto-fix directly" in table
    assert table.count("\n| `NT") == len(RuleCode)


def test_readme_is_in_sync_with_registry():
    proc = subprocess.run(  # noqa: S603
        [sys.executable, str(REPO_ROOT / "scripts" / "sync_readme.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
