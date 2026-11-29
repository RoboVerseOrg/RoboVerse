"""``tools/release/changelog_check.py``: the CHANGELOG guard the release tag and the release dry run share."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "release" / "changelog_check.py"


@pytest.fixture
def guard(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("changelog_check", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    root = tmp_path / "CHANGELOG.md"
    core = tmp_path / "packages" / "metasim" / "CHANGELOG.md"
    core.parent.mkdir(parents=True)
    monkeypatch.setattr(module, "REPO", tmp_path)
    monkeypatch.setattr(module, "CHANGELOGS", (("roboverse-py", root), ("roboverse-metasim", core)))
    return module, root, core


def _write(path: Path, *, unreleased: str, released: str = "- shipped it\n") -> None:
    path.write_text(
        f"# Changelog\n\n## [Unreleased]\n\n{unreleased}\n## [1.0.0] - 2026-11-27\n\n### Added\n{released}\n"
    )


def test_section_must_exist_and_unreleased_must_be_empty_for_a_tag(guard, capsys):
    module, root, core = guard
    _write(root, unreleased="### Added\n- not yet released\n")
    _write(core, unreleased="")
    assert module.main(["--version", "1.0.0"]) == 0, "the dry run only needs the section"
    assert module.main(["--version", "1.0.0", "--require-empty-unreleased"]) == 1
    err = capsys.readouterr().err
    assert "CHANGELOG.md: [Unreleased] still lists 1 entry" in err and "packages/metasim" not in err
    assert module.main(["--version", "1.0.1"]) == 1
    assert "no '## [1.0.1] - YYYY-MM-DD' section" in capsys.readouterr().err


def test_notes_are_the_two_sections(guard, tmp_path):
    module, root, core = guard
    _write(root, unreleased="", released="- content line\n")
    _write(core, unreleased="", released="- core line\n")
    notes = tmp_path / "notes.md"
    assert module.main(["--version", "1.0.0", "--notes", str(notes)]) == 0
    text = notes.read_text()
    assert text.startswith("## roboverse-py 1.0.0\n\n### Added\n- content line")
    assert "## roboverse-metasim 1.0.0\n\n### Added\n- core line" in text


def test_the_committed_changelogs_name_the_pyproject_version():
    """What release-dry-run runs on every PR: main is always taggable."""
    import tomllib

    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    spec = importlib.util.spec_from_file_location("changelog_check_live", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    assert module.main(["--version", version]) == 0
