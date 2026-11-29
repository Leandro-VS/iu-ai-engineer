"""Confere e pede as quotas do SageMaker para desenvolver e testar o iu-ai-engineer.

Uso (na raiz do repo):
    uv run python infra/quotas/request_dev_quotas.py --profile leandro-admin          # só mostra
    uv run python infra/quotas/request_dev_quotas.py --profile leandro-admin --apply  # pede

Sem --apply, só mostra a tabela (atual × desejado × ação). Com --apply, abre os pedidos de
aumento no Service Quotas para o que estiver abaixo do desejado e sem pedido em aberto.

Atenção (conta nova): o valor do Service Quotas pode ser maior que o limite que o SageMaker
aplica de fato. Quotas que já aparecem com o valor desejado são listadas no fim para entrar
num caso do AWS Support, caso o CreateTrainingJob recuse com limite 0.
"""

from __future__ import annotations

import argparse

import boto3

# (nome exato da quota, valor desejado, motivo)
DESIRED: list[tuple[str, int, str]] = [
    # Treino on-demand: testes baratos em paralelo e GPUs de 1 placa
    ("ml.g4dn.xlarge for training job usage", 2, "testes baratos em paralelo (T4)"),
    ("ml.g6.xlarge for training job usage", 2, "padrão de treino (L4, bf16)"),
    ("ml.g5.xlarge for training job usage", 2, "comparação com A10G"),
    # Distribuído: multi-nó com 1 GPU por nó e multi-GPU num nó só
    ("ml.g6.2xlarge for training job usage", 2, "treino distribuído multi-nó (2 nós)"),
    ("ml.g6.12xlarge for training job usage", 1, "multi-GPU num nó (4x L4, FSDP/DDP)"),
    ("ml.g5.12xlarge for training job usage", 1, "multi-GPU num nó (4x A10G)"),
    # CPU: job de cache de modelos
    ("ml.m5.large for training job usage", 2, "job de cache de modelos"),
    ("ml.m5.xlarge for training job usage", 2, "job de cache de modelos (default)"),
    # Spot (default dos limites do projeto)
    ("ml.g4dn.xlarge for spot training job usage", 2, "testes com spot"),
    ("ml.g6.xlarge for spot training job usage", 2, "treino padrão com spot"),
    ("ml.g6.2xlarge for spot training job usage", 2, "distribuído multi-nó com spot"),
    ("ml.g6.12xlarge for spot training job usage", 1, "multi-GPU com spot"),
    # Warm pools: iteração rápida sem esperar a instância subir de novo
    ("ml.g4dn.xlarge for training warm pool usage", 1, "warm pool para iteração rápida"),
    ("ml.g6.xlarge for training warm pool usage", 1, "warm pool para iteração rápida"),
    # Endpoints de teste (playground)
    ("ml.g4dn.xlarge for endpoint usage", 2, "endpoint de teste barato"),
    ("ml.g6.xlarge for endpoint usage", 2, "endpoint de teste padrão"),
    ("ml.g5.xlarge for endpoint usage", 2, "endpoint de teste A10G"),
    ("ml.g6.12xlarge for endpoint usage", 1, "endpoint de modelo maior (4 GPUs)"),
    # Limite global de instâncias somando todos os training jobs
    ("Number of instances across all training jobs", 10, "jobs em paralelo"),
]


def paginate(client, method: str, **kwargs) -> list[dict]:
    items: list[dict] = []
    for page in client.get_paginator(method).paginate(**kwargs):
        items += page["Quotas"] if "Quotas" in page else page["RequestedQuotas"]
    return items


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--profile", default="leandro-admin")
    p.add_argument("--region", default="us-east-1")
    p.add_argument("--apply", action="store_true", help="Abre os pedidos de aumento")
    args = p.parse_args()

    client = boto3.Session(profile_name=args.profile, region_name=args.region).client(
        "service-quotas"
    )
    applied = {
        q["QuotaName"]: q for q in paginate(client, "list_service_quotas", ServiceCode="sagemaker")
    }
    defaults = {
        q["QuotaName"]: q
        for q in paginate(client, "list_aws_default_service_quotas", ServiceCode="sagemaker")
    }
    pending = {
        r["QuotaName"]: r
        for r in paginate(
            client, "list_requested_service_quota_change_history", ServiceCode="sagemaker"
        )
        if r["Status"] in ("PENDING", "CASE_OPENED")
    }

    already_ok: list[str] = []
    print(f"{'QUOTA':<50} {'ATUAL':>6} {'DESEJ.':>6}  AÇÃO")
    for name, want, _reason in DESIRED:
        quota = applied.get(name) or defaults.get(name)
        if quota is None:
            print(f"{name:<50} {'?':>6} {want:>6}  não encontrada nesta região")
            continue
        current = int(quota["Value"])
        if name in pending:
            req = pending[name]
            action = f"pedido já aberto ({req['Status']}, {int(req['DesiredValue'])})"
        elif current >= want:
            action = "ok no Service Quotas (validar limite efetivo)"
            already_ok.append(name)
        elif not quota.get("Adjustable", True):
            action = "não ajustável pelo Service Quotas: abrir caso no Support"
        elif args.apply:
            resp = client.request_service_quota_increase(
                ServiceCode="sagemaker", QuotaCode=quota["QuotaCode"], DesiredValue=float(want)
            )
            action = f"pedido aberto ({resp['RequestedQuota']['Status']})"
        else:
            action = "pedir (rode com --apply)"
        print(f"{name:<50} {current:>6} {want:>6}  {action}")

    if already_ok:
        print(
            "\nJá aparecem com o valor desejado no Service Quotas. Se o CreateTrainingJob "
            "recusar com limite 0, inclua estas no caso do AWS Support:"
        )
        for name in already_ok:
            print(f"  - {name}")


if __name__ == "__main__":
    main()
