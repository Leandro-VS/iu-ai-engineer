"""Gera src/iu_ai_engineer/catalogs/image_catalog.json (catálogo de DLCs de treino).

Fontes:
1. Os JSONs de configuração de imagens do SageMaker Python SDK v3 instalado (os mesmos usados
   por `image_uris.retrieve`): versões, Python, repositório e contas do ECR por região.
2. Os YAMLs de dados das DLCs no repo aws/deep-learning-containers (docs/src/data/...): CUDA,
   sistema operacional, tags completas e as datas de GA e de fim de patches (EOP).

Uso (na raiz do repo):
    uv run python knowledge/scripts/build_catalog.py

TODO: incluir as DLCs Hugging Face de treino e as versões embarcadas de bibliotecas.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from datetime import UTC, datetime
from importlib import metadata, resources
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "src/iu_ai_engineer/catalogs/image_catalog.json"
DLC_DATA = (
    "https://raw.githubusercontent.com/aws/deep-learning-containers/main/docs/src/data/"
    "{repository}/{minor}-{processor}-sagemaker.yml"
)
FRAMEWORKS = {"pytorch": "pytorch-training"}  # framework do SDK → repositório da DLC
MIN_VERSION = (2, 0)
# ML clássico (F8): containers nativos da AWS (sem os YAMLs de datas das DLCs).
# xgboost: uma imagem só para CPU e GPU (tag = versão); sklearn: só CPU (tag versão-cpu-py3).
TABULAR = {"xgboost": (1, 7), "sklearn": (1, 2)}


def sdk_config(framework: str) -> dict:
    path = resources.files("sagemaker.core") / "image_uri_config" / f"{framework}.json"
    return json.loads(path.read_text())["training"]


def dlc_data(repository: str, minor: str, processor: str) -> dict | None:
    url = DLC_DATA.format(repository=repository, minor=minor, processor=processor)
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            return yaml.safe_load(resp.read())
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def tabular_images() -> list[dict]:
    """Entradas dos containers de ML clássico, a partir do JSON do SDK (sem rede)."""
    out = []
    for framework, minimum in TABULAR.items():
        path = resources.files("sagemaker.core") / "image_uri_config" / f"{framework}.json"
        for version, spec in json.loads(path.read_text())["training"]["versions"].items():
            parts = version.split("-")[0].split(".")
            if not all(p.isdigit() for p in parts) or "registries" not in spec:
                continue
            if tuple(int(p) for p in parts[:2]) < minimum or "py3" in version.split("-")[-1]:
                continue  # versões antigas e variantes como 1.4-2-py312
            tag = version if framework == "xgboost" else f"{version}-cpu-py3"
            out.append(
                {
                    "framework": framework,
                    "version": version,
                    "py_version": "py3",
                    "processor": "any" if framework == "xgboost" else "cpu",
                    "scope": "training",
                    "repository": spec["repository"],
                    "tag": tag,
                    "full_tags": [],
                    "cuda": None,
                    "os": None,
                    "ga": None,
                    "eop": None,
                    "registries": spec["registries"],
                }
            )
    return out


def build() -> dict:
    images = []
    for framework, dlc_repo in FRAMEWORKS.items():
        config = sdk_config(framework)
        for version, spec in config["versions"].items():
            parts = tuple(int(p) for p in version.split(".")[:2])
            if parts < MIN_VERSION or "registries" not in spec:
                continue
            minor = ".".join(version.split(".")[:2])
            for processor in config.get("processors", ["cpu", "gpu"]):
                data = dlc_data(dlc_repo, minor, processor) or {}
                for py in spec["py_versions"]:
                    tags = data.get("tags") or []
                    images.append(
                        {
                            "framework": framework,
                            "version": version,
                            "py_version": py,
                            "processor": processor,
                            "scope": "training",
                            "repository": spec["repository"],
                            "tag": f"{version}-{processor}-{py}",
                            "full_tags": [t for t in tags if py in t],
                            "cuda": data.get("cuda"),
                            "os": data.get("os"),
                            "ga": data.get("ga"),
                            "eop": data.get("eop"),
                            "registries": spec["registries"],
                        }
                    )
    images += tabular_images()
    images.sort(
        key=lambda i: (
            i["framework"],
            [int(p) for p in re.split(r"[.-]", i["version"]) if p.isdigit()],
            i["processor"],
            i["py_version"],
        )
    )
    return {
        "_comment": "Gerado por knowledge/scripts/build_catalog.py. Não editar à mão.",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sagemaker_sdk_version": metadata.version("sagemaker"),
        "images": images,
    }


def main() -> None:
    catalog = build()
    OUT.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with_dates = sum(1 for i in catalog["images"] if i["eop"])
    print(f"{len(catalog['images'])} imagens ({with_dates} com datas de suporte) → {OUT}")


if __name__ == "__main__":
    main()
