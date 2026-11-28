import re

import yaml

from iu_ai_engineer import __version__, skills_installer

# Regra de nome exigida pelo OpenCode (e compatível com Claude Code e Devin CLI).
NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


def test_bundled_skills_have_valid_frontmatter():
    names = skills_installer.bundled_skill_names()
    assert len(names) == 6
    for name in names:
        text = (skills_installer.bundled_skills_dir() / name / "SKILL.md").read_text()
        frontmatter = yaml.safe_load(text.split("---")[1])
        assert frontmatter["name"] == name
        assert NAME_RE.match(name)
        assert len(frontmatter["description"]) > 20


def test_detect_and_install(tmp_path):
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".config" / "opencode").mkdir(parents=True)
    targets = skills_installer.detect_targets(home=tmp_path)
    assert targets == ["claude-code", "agents"]

    written = skills_installer.install(targets, home=tmp_path)
    assert len(written) == 12
    assert (tmp_path / ".claude/skills/aws-auth/SKILL.md").is_file()
    assert (tmp_path / ".agents/skills/aws-auth/SKILL.md").is_file()

    versions = skills_installer.installed_versions(home=tmp_path)
    assert set(versions["claude-code"].values()) == {__version__}


def test_dry_run_writes_nothing(tmp_path):
    skills_installer.install(["claude-code"], home=tmp_path, dry_run=True)
    assert not (tmp_path / ".claude").exists()
