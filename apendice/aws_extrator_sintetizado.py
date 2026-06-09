#Trecho sintetizado do extrator AWS (apêndice do TCC)
#Baixa o JSON de preços, filtra instâncias, extrai On-Demand e gera Spot

from __future__ import annotations

import re
from typing import Iterator

import httpx

#URL base da Bulk Pricing API da AWS
BULK_BASE = "https://pricing.us-east-1.amazonaws.com"
#Cada região tem seu próprio arquivo JSON
EC2_REGION_URL = (
    f"{BULK_BASE}/offers/v1.0/aws/AmazonEC2/current/{{region}}/index.json"
)

#Pega o número antes de "GiB" (ex: "64 GiB" -> 64)
_MEM_PATTERN = re.compile(r"([\d.,]+)\s*GiB", re.IGNORECASE)


def parse_memory(mem_str: str) -> float:
    #A API manda memória como texto, aqui viramos número
    match = _MEM_PATTERN.search(mem_str)
    return float(match.group(1).replace(",", "")) if match else 0.0


def extract_ondemand_price(terms_on_demand: dict, sku: str) -> float | None:
    #Busca o preço por hora em USD dentro de terms.OnDemand
    sku_terms = terms_on_demand.get(sku)
    if not sku_terms:
        return None

    for offer in sku_terms.values():
        for dimension in offer.get("priceDimensions", {}).values():
            unit = dimension.get("unit", "").lower()
            #Só queremos preço por hora
            if unit in ("hrs", "hours"):
                price = float(dimension.get("pricePerUnit", {}).get("USD", "0"))
                return price if price > 0 else None

    return None


def download_region(region: str, timeout: float = 120.0) -> dict:
    #Faz o download do JSON da região via HTTP
    url = EC2_REGION_URL.format(region=region)
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        response = client.get(url)
        response.raise_for_status()
        return response.json()


def parse_region(data: dict) -> Iterator[dict]:
    #Percorre os produtos do JSON e monta os registros finais
    products = data.get("products", {})
    on_demand = data.get("terms", {}).get("OnDemand", {})

    for sku, product in products.items():
        #Só instâncias de computação
        if product.get("productFamily") != "Compute Instance":
            continue

        attrs = product.get("attributes", {})

        #Só tenancy compartilhada (ignora dedicated, host, etc.)
        if attrs.get("tenancy", "") not in ("Shared", ""):
            continue

        #Pega o preço On-Demand; sem preço, descarta o produto
        ondemand_price = extract_ondemand_price(on_demand, sku)
        if ondemand_price is None:
            continue

        ram_gb = parse_memory(attrs.get("memory", "0 GiB"))
        hourly = round(ondemand_price, 6)

        #Registro base no esquema final (On-Demand)
        base = {
            "provider": "AWS",
            "instance_type": attrs.get("instanceType", ""),
            "vcpus": int(attrs.get("vcpu", "0")),
            "ram_gb": ram_gb,
            "region": attrs.get("regionCode", ""),
            "os": attrs.get("operatingSystem", "Linux"),
            "price_per_hour_usd": hourly,
            "price_per_month_usd": round(hourly * 730, 2),  #730h = 1 mês
            "price_type": "on_demand",
        }
        yield base

        #Spot não vem direto da API aqui — estimamos ~70% mais barato
        spot_hourly = round(hourly * 0.3, 6)
        yield {
            **base,
            "price_per_hour_usd": spot_hourly,
            "price_per_month_usd": round(spot_hourly * 730, 2),
            "price_type": "spot",
        }


def extract(regions: list[str]) -> Iterator[dict]:
    #Roda a extração para cada região da lista
    for region in regions:
        data = download_region(region)
        yield from parse_region(data)


if __name__ == "__main__":
    #Exemplo rápido: extrai us-east-1 e imprime os registros
    for record in extract(["us-east-1"]):
        print(record)
