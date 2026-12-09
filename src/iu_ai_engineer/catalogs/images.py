"""Catálogo de imagens DLC de treino (gerado por knowledge/scripts/build_catalog.py).

O plano, o submit e o `images resolve` usam este catálogo em vez de chamar o SDK na hora: a
imagem de um job sempre sai de uma lista conhecida, com as datas de suporte da AWS.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from importlib import resources
from typing import Any

GPU_FAMILIES = ("ml.g", "ml.p")  # g4dn, g5, g6, g6e, p4d, p5...
SUPPORT_WARNING_DAYS = 30
URI_RE = re.compile(
    r"^(?P<account>\d{12})\.dkr\.ecr\.(?P<region>[a-z0-9-]+)\.amazonaws\.com(?:\.cn)?/"
    r"(?P<repository>[^:]+):(?P<tag>.+)$"
)


class ImageNotFound(Exception):
    pass


@dataclass(frozen=True)
class Image:
    entry: dict[str, Any]
    region: str

    @property
    def uri(self) -> str:
        account = self.entry["registries"][self.region]
        domain = "amazonaws.com.cn" if self.region.startswith("cn-") else "amazonaws.com"
        repo, tag = self.entry["repository"], self.entry["tag"]
        return f"{account}.dkr.ecr.{self.region}.{domain}/{repo}:{tag}"

    def support(self, today: date | None = None) -> tuple[str, str]:
        """(estado, mensagem): ok, ending (perto do fim), ended (fora de patches) ou unknown."""
        today = today or date.today()
        eop = self.entry.get("eop")
        if not eop:
            return "unknown", "sem data de suporte no catálogo (versão antiga)"
        end = date.fromisoformat(eop)
        if end < today:
            return "ended", f"fora do período de patches da AWS desde {eop}"
        if (end - today).days <= SUPPORT_WARNING_DAYS:
            return "ending", f"o período de patches da AWS termina em {eop}"
        return "ok", f"com patches da AWS até {eop}"


@lru_cache(maxsize=1)
def load_catalog() -> dict[str, Any]:
    path = resources.files("iu_ai_engineer") / "catalogs" / "image_catalog.json"
    return json.loads(path.read_text(encoding="utf-8"))


def processor_for(instance_type: str) -> str:
    return "gpu" if instance_type.startswith(GPU_FAMILIES) else "cpu"


def resolve(
    framework: str, version: str, py_version: str, instance_type: str, region: str
) -> Image:
    processor = processor_for(instance_type)
    images = load_catalog()["images"]
    matches = [
        i
        for i in images
        if (i["framework"], i["version"], i["py_version"], i["processor"])
        == (framework, version, py_version, processor)
    ]
    if not matches:
        available = sorted(
            {
                f"{i['version']}/{i['py_version']}"
                for i in images
                if i["framework"] == framework and i["processor"] == processor
            },
            key=lambda s: [int(p) for p in s.split("/")[0].split(".")],
        )
        raise ImageNotFound(
            f"{framework} {version} ({py_version}, {processor}) não está no catálogo. "
            f"Disponíveis: {', '.join(available[-5:])}"
        )
    entry = matches[0]
    if region not in entry["registries"]:
        raise ImageNotFound(f"A imagem {entry['tag']} não está disponível na região {region}.")
    return Image(entry, region)


def resolve_inference(framework: str, version: str, region: str) -> Image:
    """Imagem de inferência (ex.: djl-lmi, para o endpoint de teste da F4)."""
    entries = [
        i
        for i in load_catalog()["images"]
        if i.get("scope") == "inference" and i["framework"] == framework
    ]
    match = next((i for i in entries if i["version"] == version), None)
    if match is None:
        available = ", ".join(i["version"] for i in entries)
        raise ImageNotFound(f"{framework} {version} não está no catálogo. Disponíveis: {available}")
    if region not in match["registries"]:
        raise ImageNotFound(f"A imagem {match['tag']} não está disponível na região {region}.")
    return Image(match, region)


def find_by_uri(uri: str) -> Image | None:
    """A imagem do catálogo que corresponde a uma URI informada no job.yaml, se houver."""
    match = URI_RE.match(uri)
    if not match:
        return None
    for entry in load_catalog()["images"]:
        if (
            entry["repository"] == match["repository"]
            and match["tag"] in [entry["tag"], *entry.get("full_tags", [])]
            and entry["registries"].get(match["region"]) == match["account"]
        ):
            return Image(entry, match["region"])
    return None


def latest(framework: str = "pytorch", processor: str = "gpu") -> dict[str, Any] | None:
    images = [
        i
        for i in load_catalog()["images"]
        if i["framework"] == framework
        and i["processor"] == processor
        and i.get("scope", "training") == "training"
    ]
    return max(images, key=lambda i: [int(p) for p in i["version"].split(".")], default=None)
