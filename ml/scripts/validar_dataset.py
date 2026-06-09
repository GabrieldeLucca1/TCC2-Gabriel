"""Validação do dataset contra APIs públicas (amostra AWS)."""
from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "app" / "data" / "cloud_instances_training_data.csv"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def aws_lookup(products, terms_od, instance_type: str, os_name: str) -> list[dict]:
    matches = []
    for sku, prod in products.items():
        a = prod.get("attributes", {})
        if a.get("instanceType") != instance_type:
            continue
        if a.get("operatingSystem") != os_name:
            continue
        if a.get("tenancy", "") not in ("Shared", ""):
            continue
        if (a.get("capacitystatus") or "Used") != "Used":
            continue
        price = None
        for offer in terms_od.get(sku, {}).values():
            for dim in offer.get("priceDimensions", {}).values():
                if dim.get("unit", "").lower() in ("hrs", "hours"):
                    p = float(dim.get("pricePerUnit", {}).get("USD", "0"))
                    if p > 0:
                        price = p
        if price:
            matches.append(
                {
                    "api_os": a.get("operatingSystem"),
                    "api_vcpu": a.get("vcpu"),
                    "api_memory": a.get("memory"),
                    "api_price": price,
                }
            )
    return matches


def main() -> None:
    print("Fetching AWS us-east-1 pricing...")
    data = httpx.get(
        "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/us-east-1/index.json",
        timeout=120,
    ).json()
    products = data["products"]
    terms_od = data["terms"]["OnDemand"]

    od = pd.read_csv(CSV, low_memory=False)
    od_aws = od[(od["provider"] == "AWS") & (od["price_type"] == "on_demand") & (od["region"] == "us-east-1")]

    samples = [
        "u7in-24tb.224xlarge",
        "t4g.nano",
        "m5.xlarge",
        "p3.2xlarge",
        "c5.large",
        "g5.xlarge",
    ]

    print("\n=== AWS us-east-1: DATASET vs API ===")
    issues = []
    for it in samples:
        rows = od_aws[od_aws["instance_type"] == it]
        print(f"\n--- {it} ---")
        if rows.empty:
            print("  Dataset: NOT FOUND")
            continue
        for _, r in rows.iterrows():
            print(
                f"  Dataset: os={r['os']}, vcpus={int(r['vcpus'])}, "
                f"ram={r['ram_gb']}GB, ${r['price_per_hour_usd']:.4f}/h"
            )
        for api_os in ["Linux", "RHEL", "Windows"]:
            api = aws_lookup(products, terms_od, it, api_os)
            if api:
                prices = sorted({round(m["api_price"], 5) for m in api})
                print(
                    f"  API {api_os}: vcpu={api[0]['api_vcpu']}, "
                    f"memory={api[0]['api_memory']}, prices={prices}"
                )
        # flag Linux rows priced as RHEL
        linux_rows = rows[rows["os"] == "Linux"]
        rhel_prices = {round(m["api_price"], 5) for m in aws_lookup(products, terms_od, it, "RHEL")}
        linux_api_prices = {round(m["api_price"], 5) for m in aws_lookup(products, terms_od, it, "Linux")}
        for _, r in linux_rows.iterrows():
            p = round(r["price_per_hour_usd"], 5)
            if p in rhel_prices and p not in linux_api_prices:
                issues.append((it, p, "Linux label but RHEL price"))

    print("\n=== OS MISLABEL ISSUES (Linux row = RHEL price) ===")
    for it, p, msg in issues:
        print(f"  {it}: ${p}/h -> {msg}")

    # Azure sample: check inferred specs
    print("\n=== AZURE SAMPLE (inferred specs) ===")
    od_az = od[(od["provider"] == "Azure") & (od["price_type"] == "on_demand")]
    for sku in ["Standard_D4s_v3", "Standard_E8-2s_v4", "Standard_M128ms_v2"]:
        sub = od_az[od_az["instance_type"] == sku].head(3)
        if sub.empty:
            print(f"  {sku}: not in dataset")
        else:
            r = sub.iloc[0]
            print(f"  {sku}: vcpus={int(r['vcpus'])}, ram={r['ram_gb']}GB, ${r['price_per_hour_usd']:.4f}/h")

    # GCP sample
    print("\n=== GCP SAMPLE (predefined types) ===")
    od_gcp = od[(od["provider"] == "GCP") & (od["price_type"] == "on_demand")]
    for name in ["n1-standard-4", "n2-standard-8", "e2-standard-4"]:
        sub = od_gcp[od_gcp["instance_type"] == name]
        if sub.empty:
            print(f"  {name}: not in dataset")
        else:
            r = sub.iloc[0]
            print(
                f"  {name}: vcpus={int(r['vcpus'])}, ram={r['ram_gb']}GB, "
                f"region={r['region']}, ${r['price_per_hour_usd']:.4f}/h"
            )

    # Corrected stats excluding RHEL-mapped prices
    od_all = od[od["price_type"] == "on_demand"].copy()
    rhel_tier = {615.33288, 624.74088, 386.85288, 396.26088, 294.47528, 279.33288}
    mask_rhel = od_all["price_per_hour_usd"].round(5).isin({round(x, 5) for x in rhel_tier})
    print("\n=== ON-DEMAND PRICE STATS ===")
    print(f"Raw max: ${od_all['price_per_hour_usd'].max():.2f}/h")
    print(f"Max excl. RHEL-tier prices: ${od_all[~mask_rhel]['price_per_hour_usd'].max():.2f}/h")
    mx = od_all.loc[od_all["price_per_hour_usd"].idxmax()]
    print(f"Raw max row: {mx['instance_type']} {mx['region']} os={mx['os']}")


if __name__ == "__main__":
    main()
