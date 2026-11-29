"""Copia as skills empacotadas para os harnesses suportados, sem duplicar.

Harnesses e os diretórios globais de skills que cada um lê:

| Harness     | Lê                                                                    |
| ----------- | --------------------------------------------------------------------- |
| Claude Code | ~/.claude/skills                                                      |
| OpenCode    | ~/.config/opencode/skills, ~/.claude/skills, ~/.agents/skills         |
| Devin CLI   | ~/.config/devin/skills, ~/.agents/skills                              |

Como o OpenCode lê vários diretórios, gravar em todos faria ele ver cada skill em dobro.
O instalador escolhe o menor conjunto de diretórios em que **cada harness detectado lê as
skills exatamente uma vez**. Exemplos: Claude Code + OpenCode → só ~/.claude/skills;
os três → ~/.claude/skills + ~/.config/devin/skills.

TODO: Devin CLI no Windows usa %APPDATA%\\devin\\skills.
"""

from __future__ import annotations

import itertools
import shutil
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from iu_ai_engineer import __version__

VERSION_FILE = ".iu-ai-engineer-version"


@dataclass(frozen=True)
class SkillDir:
    key: str
    path: str  # relativo à home, com "~/"
    owner: str | None  # harness dono da pasta; None = padrão compartilhado (.agents)


@dataclass(frozen=True)
class Harness:
    key: str
    name: str
    markers: tuple[str, ...]  # pastas cuja existência indica o harness instalado
    reads: tuple[str, ...]  # chaves de SkillDir que ele lê


SKILL_DIRS: dict[str, SkillDir] = {
    "claude": SkillDir("claude", "~/.claude/skills", "claude-code"),
    "opencode": SkillDir("opencode", "~/.config/opencode/skills", "opencode"),
    "agents": SkillDir("agents", "~/.agents/skills", None),
    "devin": SkillDir("devin", "~/.config/devin/skills", "devin"),
}
# Preferência no desempate entre planos do mesmo tamanho.
DIR_PREFERENCE = ["claude", "opencode", "agents", "devin"]

HARNESSES: dict[str, Harness] = {
    "claude-code": Harness("claude-code", "Claude Code", ("~/.claude",), ("claude",)),
    "opencode": Harness(
        "opencode",
        "OpenCode",
        ("~/.config/opencode", "~/.opencode"),
        ("opencode", "claude", "agents"),
    ),
    "devin": Harness("devin", "Devin CLI", ("~/.config/devin",), ("devin", "agents")),
}


def _expand(path: str, home: Path | None) -> Path:
    return (home / path[2:]) if home else Path(path).expanduser()


def bundled_skills_dir() -> Path:
    return Path(str(resources.files("iu_ai_engineer") / "skills"))


def bundled_skill_names() -> list[str]:
    root = bundled_skills_dir()
    return sorted(p.name for p in root.iterdir() if (p / "SKILL.md").is_file())


def detect_harnesses(home: Path | None = None) -> list[str]:
    return [
        key
        for key, harness in HARNESSES.items()
        if any(_expand(m, home).exists() for m in harness.markers)
    ]


def coverage(harnesses: list[str], dirs: list[str]) -> dict[str, int]:
    """Quantas vezes cada harness enxerga as skills com esse conjunto de diretórios."""
    return {h: sum(1 for d in dirs if d in HARNESSES[h].reads) for h in harnesses}


def plan_dirs(harnesses: list[str]) -> list[str]:
    """Menor conjunto de diretórios em que cada harness lê as skills exatamente uma vez."""
    unknown = sorted(set(harnesses) - HARNESSES.keys())
    if unknown:
        raise ValueError(f"Harness(es) desconhecido(s): {', '.join(unknown)}")
    if not harnesses:
        return []
    # Só pastas de harnesses detectados ou o padrão compartilhado: não cria ~/.claude à toa.
    candidates = [
        key
        for key in DIR_PREFERENCE
        if any(key in HARNESSES[h].reads for h in harnesses)
        and (SKILL_DIRS[key].owner is None or SKILL_DIRS[key].owner in harnesses)
    ]
    for size in range(1, len(candidates) + 1):
        valid = [
            list(combo)
            for combo in itertools.combinations(candidates, size)
            if all(n == 1 for n in coverage(harnesses, list(combo)).values())
        ]
        if valid:
            return min(valid, key=lambda c: sum(DIR_PREFERENCE.index(d) for d in c))
    raise RuntimeError(f"Sem plano sem duplicação para: {', '.join(harnesses)}")


@dataclass
class InstallResult:
    harnesses: list[str]
    dirs: list[str]
    paths: list[Path]
    warnings: list[str]

    def describe(self) -> list[str]:
        lines = []
        for d in self.dirs:
            readers = [HARNESSES[h].name for h in self.harnesses if d in HARNESSES[h].reads]
            lines.append(f"{SKILL_DIRS[d].path} (lido por {', '.join(readers)})")
        return lines


def install(
    harnesses: list[str], *, home: Path | None = None, dry_run: bool = False
) -> InstallResult:
    dirs = plan_dirs(harnesses)
    source_root = bundled_skills_dir()
    names = bundled_skill_names()
    paths: list[Path] = []
    for d in dirs:
        for name in names:
            dest = _expand(SKILL_DIRS[d].path, home) / name
            paths.append(dest)
            if dry_run:
                continue
            # TODO: remover arquivos que deixaram de existir numa versão nova da skill.
            shutil.copytree(source_root / name, dest, dirs_exist_ok=True)
            (dest / VERSION_FILE).write_text(__version__, encoding="utf-8")

    # Cópias antigas fora do plano, lidas por um harness detectado, causam duplicação.
    warnings = []
    for key, skill_dir in SKILL_DIRS.items():
        if key in dirs or not any(key in HARNESSES[h].reads for h in harnesses):
            continue
        base = _expand(skill_dir.path, home)
        stale = [n for n in names if (base / n / VERSION_FILE).exists()]
        if stale:
            folders = " ".join(str(base / n) for n in stale)
            warnings.append(
                f"Há skills do iu-ai-engineer em {skill_dir.path} (fora do plano) que vão "
                f"aparecer duplicadas. Remova com: rm -rf {folders}"
            )
    return InstallResult(harnesses, dirs, paths, warnings)


def installed_versions(home: Path | None = None) -> dict[str, dict[str, str | None]]:
    """Versão de cada skill instalada, por diretório. None = não instalada."""
    report: dict[str, dict[str, str | None]] = {}
    names = bundled_skill_names()
    for skill_dir in SKILL_DIRS.values():
        base = _expand(skill_dir.path, home)
        versions = {}
        for name in names:
            version_file = base / name / VERSION_FILE
            versions[name] = (
                version_file.read_text(encoding="utf-8").strip() if version_file.exists() else None
            )
        if any(v is not None for v in versions.values()):
            report[skill_dir.path] = versions
    return report
