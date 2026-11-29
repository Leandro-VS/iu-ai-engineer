"""Preço on-demand das instâncias do SageMaker e custo estimado de um job.

Fonte principal: AWS Price List API (`pricing:GetProducts`). Se ela não responder (sem
permissão, sem rede), usa uma tabela local aproximada e deixa isso explícito no resultado.

Custo de um training job = preço on-demand por hora × BillableTimeInSeconds × instâncias.
Com managed spot, o BillableTimeInSeconds já vem reduzido pela economia do spot.

Decisão do projeto: o custo dos jobs vem desta estimativa (Price List API). As cost allocation
tags do Cost Explorer não são usadas.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

# Endpoints da Price List API existem só em algumas regiões; us-east-1 atende todas.
PRICING_REGION = "us-east-1"

# Aproximação usada só quando a Price List API não responde. Preço on-demand de training em
# us-east-1 (USD/h). TODO(F2): gerar junto com o catálogo de imagens em vez de manter à mão.
FALLBACK_PRICES_USD_PER_HOUR = {
    ("us-east-1", "ml.g4dn.xlarge"): 0.736,
    ("us-east-1", "ml.g5.xlarge"): 1.41,
}


@dataclass(frozen=True)
class Price:
    instance_type: str
    region: str
    usd_per_hour: float | None
    source: str  # "price-list-api", "fallback-aproximado" ou "indisponível"


def _training_price_from_products(products: list[str], instance_type: str) -> float | None:
    for raw in products:
        product = json.loads(raw)
        attrs = product.get("product", {}).get("attributes", {})
        usage = attrs.get("usagetype", "")
        component = attrs.get("component", "").lower()
        if attrs.get("instanceName") != instance_type:
            continue
        if "spot" in usage.lower():
            continue
        if component != "training" and "Train:" not in usage:
            continue
        for term in product.get("terms", {}).get("OnDemand", {}).values():
            for dim in term.get("priceDimensions", {}).values():
                usd = dim.get("pricePerUnit", {}).get("USD")
                if usd and float(usd) > 0:
                    return float(usd)
    return None


_CACHE: dict[tuple[str, str], float | None] = {}


def _lookup(client: Any, instance_type: str, region: str) -> float | None:
    key = (region, instance_type)
    if key not in _CACHE:
        products: list[str] = []
        for page in client.get_paginator("get_products").paginate(
            ServiceCode="AmazonSageMaker",
            Filters=[
                {"Type": "TERM_MATCH", "Field": "instanceName", "Value": instance_type},
                {"Type": "TERM_MATCH", "Field": "regionCode", "Value": region},
            ],
        ):
            products += page["PriceList"]
        _CACHE[key] = _training_price_from_products(products, instance_type)
    return _CACHE[key]


def training_price(session: Any, instance_type: str, region: str) -> Price:
    """Preço on-demand de training para a instância, com a origem do valor."""
    try:
        client = session.client("pricing", region_name=PRICING_REGION)
        usd = _lookup(client, instance_type, region)
        if usd is not None:
            return Price(instance_type, region, usd, "price-list-api")
    except Exception:  # sem permissão pricing:GetProducts, sem rede, etc.
        pass
    fallback = FALLBACK_PRICES_USD_PER_HOUR.get((region, instance_type))
    if fallback is not None:
        return Price(instance_type, region, fallback, "fallback-aproximado")
    return Price(instance_type, region, None, "indisponível")


def estimate_cost(price: Price, billable_seconds: float | None, instance_count: int = 1) -> dict:
    if price.usd_per_hour is None or billable_seconds is None:
        return {"usd": None, "price": price.__dict__, "billable_seconds": billable_seconds}
    usd = price.usd_per_hour * billable_seconds / 3600 * instance_count
    return {
        "usd": round(usd, 4),
        "price": price.__dict__,
        "billable_seconds": billable_seconds,
        "instance_count": instance_count,
    }
