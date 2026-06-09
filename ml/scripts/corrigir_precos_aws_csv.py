"""Corrige preços AWS On-Demand no CSV usando o menor SKU Shared/Used da Bulk Pricing API."""
from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "app" / "data" / "cloud_instances_training_data.csv"
REGIONS = ["us-east-1", "us-west-2", "eu-west-1", "sa-east-1"]
OS_MAP = {"Linux": "Linux", "Windows": "Windows"}


def _sku_price(terms_od: dict, sku: str) -> float | None:
    for offer in terms_od.get(sku, {}).values():
        for dim in offer.get("priceDimensions", {}).values():
            if dim.get("unit", "").lower() in ("hrs", "hours"):
                p = float(dim.get("pricePerUnit", {}).get("USD", "0"))
                if p > 0:
                    return p
    return None


def _effective_min(prices: list[float], linux_min: float | None, os_name: str) -> float:
    """Ignora SKUs de licença Windows abaixo do preço Linux (ex.: p5.4xlarge a US$ 0,736/h)."""
    if os_name == "Windows" and linux_min is not None:
        valid = [p for p in prices if p >= linux_min * 0.95]
        if valid:
            return min(valid)
    return min(prices)


def fetch_min_prices(region: str) -> dict[tuple[str, str], float]:
    url = f"https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/{region}/index.json"
    print(f"  {region} ...")
    data = httpx.get(url, timeout=120, follow_redirects=True).json()
    products = data["products"]
    terms_od = data["terms"]["OnDemand"]
    raw: dict[tuple[str, str], list[float]] = {}

    for sku, prod in products.items():
        if prod.get("productFamily") != "Compute Instance":
            continue
        attrs = prod.get("attributes", {})
        if attrs.get("tenancy", "") not in ("Shared", ""):
            continue
        if (attrs.get("capacitystatus") or "Used") != "Used":
            continue
        os_name = attrs.get("operatingSystem", "")
        if os_name not in OS_MAP:
            continue
        instance_type = attrs.get("instanceType", "")
        price = _sku_price(terms_od, sku)
        if price is None:
            continue
        key = (instance_type, OS_MAP[os_name])
        raw.setdefault(key, []).append(price)

    linux_mins = {
        itype: min(prices)
        for (itype, os_name), prices in raw.items()
        if os_name == "Linux"
    }
    mins: dict[tuple[str, str], float] = {}
    for (instance_type, os_name), prices in raw.items():
        linux_min = linux_mins.get(instance_type)
        mins[(instance_type, os_name)] = _effective_min(prices, linux_min, os_name)

    return mins


def main() -> None:
    all_mins: dict[tuple[str, str, str], float] = {}
    print("Baixando preços mínimos AWS ...")
    for region in REGIONS:
        for (instance_type, os_name), price in fetch_min_prices(region).items():
            all_mins[(instance_type, region, os_name)] = price

    df = pd.read_csv(CSV, low_memory=False)
    mask = (df["provider"] == "AWS") & (df["price_type"] == "on_demand")
    changes = 0

    for idx in df.index[mask]:
        row = df.loc[idx]
        key = (row["instance_type"], row["region"], row["os"])
        api_min = all_mins.get(key)
        if api_min is None:
            continue
        current = float(row["price_per_hour_usd"])
        if abs(current - api_min) > 1e-4:
            print(
                f"  {row['instance_type']} {row['region']} {row['os']}: "
                f"${current:.4f} -> ${api_min:.4f}/h"
            )
            df.at[idx, "price_per_hour_usd"] = round(api_min, 6)
            df.at[idx, "price_per_month_usd"] = round(api_min * 730, 2)
            vcpus = float(row["vcpus"])
            ram = float(row["ram_gb"])
            df.at[idx, "cost_per_vcpu_hour"] = round(api_min / vcpus, 6)
            df.at[idx, "cost_per_gb_ram_hour"] = round(api_min / ram, 6)
            df.at[idx, "price_per_vcpu"] = round(api_min / vcpus, 6)
            df.at[idx, "price_per_ram_gb"] = round(api_min / ram, 6)
            changes += 1

    df.to_csv(CSV, index=False)
    print(f"\n{changes} preços AWS On-Demand corrigidos em {CSV}")

    od = df[df["price_type"] == "on_demand"]
    print(f"On-Demand: n={len(od)}, min=${od['price_per_hour_usd'].min():.4f}, "
          f"max=${od['price_per_hour_usd'].max():.2f}, mean=${od['price_per_hour_usd'].mean():.2f}, "
          f"skew={od['price_per_hour_usd'].skew():.2f}")
    mx = od.loc[od["price_per_hour_usd"].idxmax()]
    print(f"Max row: {mx['instance_type']} {mx['region']} {mx['os']} ${mx['price_per_hour_usd']:.2f}/h")


if __name__ == "__main__":
    main()
