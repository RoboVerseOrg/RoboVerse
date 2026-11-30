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


def test_wheel_check_names_missing_and_stray_files(tmp_path, capsys):
    """``tools/release/wheel_check.py``: a wheel without the instance sets, or with tests inside, fails with the pattern named."""
    import zipfile

    spec = importlib.util.spec_from_file_location(
        "wheel_check", Path(__file__).resolve().parents[1] / "tools" / "release" / "wheel_check.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def wheel(name, files):
        path = tmp_path / name
        with zipfile.ZipFile(path, "w") as z:
            for f in files:
                z.writestr(f, "x")
        return path

    complete = [
        "roboverse_pack/suites/__init__.py",
        "roboverse_pack/suites/manifests/s.json",
        "roboverse_pack/suites/instances/s/t/bot_v2.json.gz",
        "roboverse_pack/suites/instances/s/t/bot_v2.json.gz.json",
        "roboverse_pack/tasks/x/y.py",
        "roboverse_pack/robots/y.py",
        "roboverse_py-1.0.0.dist-info/licenses/NOTICE",
        "roboverse_py-1.0.0.dist-info/licenses/THIRD_PARTY_NOTICES.md",
    ]
    good = wheel("roboverse_py-1.0.0-py3-none-any.whl", complete)
    assert module.check(good) == []
    assert module.main([str(good)]) == 0 and "carry what the benchmark needs" in capsys.readouterr().out
    without_sets = wheel("roboverse_py-1.0.1-py3-none-any.whl", [f for f in complete if not f.endswith(".json.gz")])
    (problem,) = module.check(without_sets)
    assert "*_v2.json.gz'" in problem and "package-data" in problem
    stray = wheel("roboverse_py-1.0.2-py3-none-any.whl", [*complete, "tests/test_x.py", "results/s/r.json"])
    problems = module.check(stray)
    assert len(problems) == 2 and all("do not belong in a wheel" in p for p in problems)
    assert module.check(wheel("other-1.0-py3-none-any.whl", [])) == [
        "other-1.0-py3-none-any.whl: unknown distribution 'other'; add its required contents to wheel_check.py"
    ]
    assert module.main([]) == 2
