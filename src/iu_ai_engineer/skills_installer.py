"""Copia as skills empacotadas para os diretórios dos harnesses suportados.

Harnesses suportados: Claude Code, Devin CLI e OpenCode.
- Claude Code lê ~/.claude/skills/
- Devin CLI e OpenCode leem o diretório padrão ~/.agents/skills/

TODO(validar): o OpenCode também lê ~/.claude/skills/, então pode ver as skills
duplicadas quando os dois destinos são gravados. Validar como ele trata nomes
repetidos e ajustar os destinos se for preciso.
"""

from __future__ import annotations

import shutil
from importlib import resources
from pathlib import Path

from iu_ai_engineer import __version__

VERSION_FILE = ".iu-ai-engineer-version"

# Destino de cada alvo do --target.
TARGET_DIRS: dict[str, str] = {
    "claude-code": "~/.claude/skills",
    "agents": "~/.agents/skills",  # Devin CLI e OpenCode
}

# Pastas cuja existência indica que o harness está instalado.
HARNESS_MARKERS: dict[str, tuple[str, ...]] = {
    "claude-code": ("~/.claude",),
    "agents": ("~/.agents", "~/.config/devin", "~/.config/opencode"),
}


def bundled_skills_dir() -> Path:
    return Path(str(resources.files("iu_ai_engineer") / "skills"))


def bundled_skill_names() -> list[str]:
    root = bundled_skills_dir()
    return sorted(p.name for p in root.iterdir() if (p / "SKILL.md").is_file())


def detect_targets(home: Path | None = None) -> list[str]:
    def expand(path: str) -> Path:
        return (home / path[2:]) if home else Path(path).expanduser()

    return [
        target
        for target, markers in HARNESS_MARKERS.items()
        if any(expand(m).exists() for m in markers)
    ]


def target_dir(target: str, home: Path | None = None) -> Path:
    raw = TARGET_DIRS[target]
    return (home / raw[2:]) if home else Path(raw).expanduser()


def install(targets: list[str], *, home: Path | None = None, dry_run: bool = False) -> list[Path]:
    """Copia (ou atualiza) cada skill empacotada em cada destino. Devolve as pastas gravadas."""
    unknown = sorted(set(targets) - TARGET_DIRS.keys())
    if unknown:
        raise ValueError(f"Destino(s) desconhecido(s): {', '.join(unknown)}")

    written: list[Path] = []
    source_root = bundled_skills_dir()
    for target in targets:
        for name in bundled_skill_names():
            dest = target_dir(target, home) / name
            written.append(dest)
            if dry_run:
                continue
            # TODO: remover arquivos que deixaram de existir numa versão nova da skill.
            shutil.copytree(source_root / name, dest, dirs_exist_ok=True)
            (dest / VERSION_FILE).write_text(__version__, encoding="utf-8")
    return written


def installed_versions(home: Path | None = None) -> dict[str, dict[str, str | None]]:
    """Versão de cada skill instalada, por destino. None = não instalada."""
    report: dict[str, dict[str, str | None]] = {}
    for target in TARGET_DIRS:
        base = target_dir(target, home)
        report[target] = {}
        for name in bundled_skill_names():
            version_file = base / name / VERSION_FILE
            report[target][name] = (
                version_file.read_text(encoding="utf-8").strip() if version_file.exists() else None
            )
    return report
