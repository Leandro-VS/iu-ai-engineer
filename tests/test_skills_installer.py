import itertools
import re

import pytest
import yaml

from iu_ai_engineer import __version__
from iu_ai_engineer import skills_installer as si

# Regra de nome exigida pelo OpenCode (e compatível com Claude Code e Devin CLI).
NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
ALL = list(si.HARNESSES)


def test_bundled_skills_have_valid_frontmatter():
    names = si.bundled_skill_names()
    assert len(names) == 6
    for name in names:
        text = (si.bundled_skills_dir() / name / "SKILL.md").read_text()
        frontmatter = yaml.safe_load(text.split("---")[1])
        assert frontmatter["name"] == name
        assert NAME_RE.match(name)
        assert len(frontmatter["description"]) > 20


@pytest.mark.parametrize(
    "harnesses,expected",
    [
        (["claude-code"], ["claude"]),
        (["opencode"], ["opencode"]),
        (["devin"], ["agents"]),
        (["claude-code", "opencode"], ["claude"]),
        (["opencode", "devin"], ["agents"]),
        (["claude-code", "devin"], ["claude", "agents"]),
        (["claude-code", "opencode", "devin"], ["claude", "devin"]),
    ],
)
def test_plan_matches_expected(harnesses, expected):
    assert si.plan_dirs(harnesses) == expected


def test_every_combination_sees_each_skill_exactly_once():
    for size in range(1, len(ALL) + 1):
        for combo in itertools.combinations(ALL, size):
            dirs = si.plan_dirs(list(combo))
            assert set(si.coverage(list(combo), dirs).values()) == {1}, combo
            # Nunca cria a pasta de um harness que não foi detectado.
            for d in dirs:
                owner = si.SKILL_DIRS[d].owner
                assert owner is None or owner in combo


def test_detect_and_install_claude_and_opencode(tmp_path):
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".opencode" / "bin").mkdir(parents=True)
    harnesses = si.detect_harnesses(home=tmp_path)
    assert harnesses == ["claude-code", "opencode"]

    result = si.install(harnesses, home=tmp_path)
    assert result.dirs == ["claude"] and len(result.paths) == 6
    assert (tmp_path / ".claude/skills/aws-auth/SKILL.md").is_file()
    assert not (tmp_path / ".agents/skills").exists()
    assert result.describe() == ["~/.claude/skills (lido por Claude Code, OpenCode)"]

    versions = si.installed_versions(home=tmp_path)
    assert set(versions["~/.claude/skills"].values()) == {__version__}


def test_warns_about_stale_copies_that_would_duplicate(tmp_path):
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".opencode").mkdir()
    old = tmp_path / ".agents" / "skills" / "aws-auth"
    old.mkdir(parents=True)
    (old / si.VERSION_FILE).write_text("0.0.1")

    result = si.install(["claude-code", "opencode"], home=tmp_path)
    assert len(result.warnings) == 1
    assert "~/.agents/skills" in result.warnings[0] and "rm -rf" in result.warnings[0]


def test_dry_run_writes_nothing(tmp_path):
    si.install(["claude-code"], home=tmp_path, dry_run=True)
    assert not (tmp_path / ".claude").exists()


def test_unknown_harness():
    with pytest.raises(ValueError):
        si.plan_dirs(["vscode"])
