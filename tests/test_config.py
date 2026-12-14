from pathlib import Path

from py_type_narrower.config import load_config
from py_type_narrower.models import RuleCode


def test_load_config_from_pyproject(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        """
[tool.py-type-narrower]
max-tier = 1
min-confidence = 80
closed-world = true
max-literals = 5
max-passes = 2
verifier = "ty"
select = ["NT101", "NT102"]
ignore = ["NT102"]
extend-exclude = ["tests", "generated/**"]
""",
        encoding="utf-8",
    )
    cfg = load_config(tmp_path)
    assert cfg.max_tier == 1
    assert cfg.min_confidence == 80
    assert cfg.closed_world is True
    assert cfg.max_literals == 5
    assert cfg.max_passes == 2
    assert cfg.verifier == "ty"
    assert cfg.active_rules() == {RuleCode.NT101}
    assert ".venv" in cfg.exclude
    assert ".git" in cfg.exclude
    assert "tests" in cfg.exclude
    assert "generated/**" in cfg.exclude

    # Explicit `exclude` replaces defaults; `extend-exclude` still appends to it.
    custom_dir = tmp_path / "custom_exclude"
    custom_dir.mkdir()
    (custom_dir / "pyproject.toml").write_text(
        """
[tool.py-type-narrower]
exclude = ["build"]
extend-exclude = ["tests"]
""",
        encoding="utf-8",
    )
    custom_cfg = load_config(custom_dir)
    assert custom_cfg.exclude == ["build", "tests"]
