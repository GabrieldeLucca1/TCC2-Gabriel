"""Auditoria completa do CSV vs APIs públicas (AWS, amostras Azure/GCP)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "app" / "data" / "cloud_instances_training_data.csv"
OUT = Path(__file__).resolve().parent / "auditoria_dataset_report.json"
AWS_REGIONS = ["us-east-1", "us-west-2", "eu-west-1", "sa-east-1"]
TOL_PRICE = 0.02  # USD/h — tolerância para arredondamento
TOL_PCT = 0.5  # % relativo para preços baixos


def fetch_aws_catalog() -> dict[tuple[str, str, str], dict]:
    """(instance_type, region, os) -> {min_price, vcpus, memory_gib, sku_count}."""
    catalog: dict[tuple[str, str, str], dict] = {}
    for region in AWS_REGIONS:
        print(f"  AWS {region} ...")
        url = f"https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/{region}/index.json"
        data = httpx.get(url, timeout=120, follow_redirects=True).json()
        products = data["products"]
        terms_od = data["terms"]["OnDemand"]

        for sku, prod in products.items():
            if prod.get("productFamily") != "Compute Instance":
                continue
            attrs = prod.get("attributes", {})
            if attrs.get("tenancy", "") not in ("Shared", ""):
                continue
            if (attrs.get("capacitystatus") or "Used") != "Used":
                continue
            os_name = attrs.get("operatingSystem", "")
            if os_name not in ("Linux", "Windows"):
                continue

            price = None
            for offer in terms_od.get(sku, {}).values():
                for dim in offer.get("priceDimensions", {}).values():
                    if dim.get("unit", "").lower() in ("hrs", "hours"):
                        p = float(dim.get("pricePerUnit", {}).get("USD", "0"))
                        if p > 0:
                            price = p
            if price is None:
                continue

            itype = attrs.get("instanceType", "")
            key = (itype, region, os_name)
            mem_str = attrs.get("memory", "0 GiB")
            import re

            m = re.search(r"([\d.,]+)\s*GiB", mem_str, re.I)
            mem = float(m.group(1).replace(",", "")) if m else 0.0
            vcpu = int(attrs.get("vcpu", "0") or 0)

            entry = catalog.get(key)
            if entry is None:
                catalog[key] = {
                    "min_price": price,
                    "max_price": price,
                    "vcpus": vcpu,
                    "ram_gb": mem,
                    "sku_prices": [price],
                }
            else:
                entry["min_price"] = min(entry["min_price"], price)
                entry["max_price"] = max(entry["max_price"], price)
                entry["sku_prices"].append(price)
                if vcpu:
                    entry["vcpus"] = vcpu
                if mem:
                    entry["ram_gb"] = mem

    return catalog


def price_match(csv_price: float, api_min: float, api_max: float) -> bool:
    if abs(csv_price - api_min) <= TOL_PRICE:
        return True
    if api_min > 0 and abs(csv_price - api_min) / api_min * 100 <= TOL_PCT:
        return True
    return csv_price <= api_max + TOL_PRICE


def main() -> None:
    print("Carregando CSV ...")
    df = pd.read_csv(CSV, low_memory=False)
    od = df[df["price_type"] == "on_demand"].copy()

    report: dict = {
        "totals": {
            "rows": len(df),
            "on_demand": len(od),
            "by_provider": od.groupby("provider").size().to_dict(),
        },
        "aws": {},
        "azure": {},
        "gcp": {},
    }

    # --- AWS ---
    print("\nBaixando catálogo AWS (4 regiões) ...")
    catalog = fetch_aws_catalog()
    aws_od = od[od["provider"] == "AWS"].copy()

    missing_api = []
    price_high = []  # csv > api_min significativamente
    price_low = []  # csv < api_min - tol (improvável)
    spec_vcpu = []
    spec_ram = []
    multi_sku = []  # api tem vários preços, csv não é o min

    for _, row in aws_od.iterrows():
        key = (row["instance_type"], row["region"], row["os"])
        api = catalog.get(key)
        if api is None:
            missing_api.append(
                {
                    "instance_type": row["instance_type"],
                    "region": row["region"],
                    "os": row["os"],
                    "csv_price": float(row["price_per_hour_usd"]),
                }
            )
            continue

        cp = float(row["price_per_hour_usd"])
        api_min = api["min_price"]
        api_max = api["max_price"]

        if len(set(round(p, 5) for p in api["sku_prices"])) > 1:
            if abs(cp - api_min) > TOL_PRICE:
                multi_sku.append(
                    {
                        "instance_type": row["instance_type"],
                        "region": row["region"],
                        "os": row["os"],
                        "csv_price": cp,
                        "api_min": api_min,
                        "api_max": api_max,
                        "spread_pct": round((api_max - api_min) / api_min * 100, 1) if api_min else 0,
                    }
                )

        if cp > api_min + TOL_PRICE and (cp - api_min) / max(api_min, 1e-9) * 100 > TOL_PCT:
            price_high.append(
                {
                    "instance_type": row["instance_type"],
                    "region": row["region"],
                    "os": row["os"],
                    "csv_price": cp,
                    "api_min": api_min,
                    "delta": round(cp - api_min, 4),
                    "delta_pct": round((cp - api_min) / api_min * 100, 1),
                }
            )
        elif cp < api_min - TOL_PRICE:
            price_low.append(
                {
                    "instance_type": row["instance_type"],
                    "region": row["region"],
                    "os": row["os"],
                    "csv_price": cp,
                    "api_min": api_min,
                }
            )

        if api["vcpus"] and int(row["vcpus"]) != int(api["vcpus"]):
            spec_vcpu.append(
                {
                    "instance_type": row["instance_type"],
                    "region": row["region"],
                    "csv": int(row["vcpus"]),
                    "api": int(api["vcpus"]),
                }
            )
        if api["ram_gb"] and abs(float(row["ram_gb"]) - api["ram_gb"]) > 0.5:
            spec_ram.append(
                {
                    "instance_type": row["instance_type"],
                    "region": row["region"],
                    "csv": float(row["ram_gb"]),
                    "api": api["ram_gb"],
                }
            )

    report["aws"] = {
        "on_demand_rows": len(aws_od),
        "catalog_keys": len(catalog),
        "missing_in_api": len(missing_api),
        "price_above_api_min": len(price_high),
        "price_below_api_min": len(price_low),
        "spec_vcpu_mismatch": len(spec_vcpu),
        "spec_ram_mismatch": len(spec_ram),
        "multi_sku_not_at_min": len(multi_sku),
        "samples": {
            "missing_in_api": missing_api[:15],
            "price_above_api_min": sorted(price_high, key=lambda x: -x["delta_pct"])[:20],
            "price_below_api_min": price_low[:10],
            "spec_vcpu_mismatch": spec_vcpu[:10],
            "spec_ram_mismatch": spec_ram[:10],
            "multi_sku_not_at_min": sorted(multi_sku, key=lambda x: -x["spread_pct"])[:15],
        },
    }

    # --- Azure: sanity on inferred specs ---
    az = od[od["provider"] == "Azure"].copy()
    az_zero = az[(az["vcpus"] == 0) | (az["ram_gb"] == 0)]
    az_high = az[az["price_per_hour_usd"] > 100]
    report["azure"] = {
        "on_demand_rows": len(az),
        "zero_specs": len(az_zero),
        "price_above_100_usd": len(az_high),
        "unique_instance_types": int(az["instance_type"].nunique()),
        "samples_zero_specs": az_zero[["instance_type", "region", "price_per_hour_usd"]].head(10).to_dict("records"),
        "top_prices": az.nlargest(10, "price_per_hour_usd")[
            ["instance_type", "region", "os", "vcpus", "ram_gb", "price_per_hour_usd"]
        ].to_dict("records"),
    }

    # --- GCP: check against predefined catalog in code ---
    sys.path.insert(0, str(Path(__file__).resolve().parents[1].parent / "app"))
    from src.extractors.gcp import PREDEFINED_MACHINE_TYPES  # noqa: E402

    gcp_catalog = {m["name"]: m for m in PREDEFINED_MACHINE_TYPES}
    gcp = od[od["provider"] == "GCP"].copy()
    gcp_bad_spec = []
    for _, row in gcp.iterrows():
        ref = gcp_catalog.get(row["instance_type"])
        if ref is None:
            gcp_bad_spec.append({"instance_type": row["instance_type"], "issue": "not_in_predefined_list"})
            continue
        if int(row["vcpus"]) != ref["vcpus"] or abs(float(row["ram_gb"]) - ref["ram_gb"]) > 0.01:
            gcp_bad_spec.append(
                {
                    "instance_type": row["instance_type"],
                    "csv_vcpu": int(row["vcpus"]),
                    "ref_vcpu": ref["vcpus"],
                    "csv_ram": float(row["ram_gb"]),
                    "ref_ram": ref["ram_gb"],
                }
            )

    report["gcp"] = {
        "on_demand_rows": len(gcp),
        "predefined_types": len(gcp_catalog),
        "spec_mismatch": len(gcp_bad_spec),
        "samples_spec_mismatch": gcp_bad_spec[:10],
        "price_range": {
            "min": float(gcp["price_per_hour_usd"].min()),
            "max": float(gcp["price_per_hour_usd"].max()),
            "median": float(gcp["price_per_hour_usd"].median()),
        },
    }

    # --- Global duplicates ---
    dup_key = ["provider", "instance_type", "vcpus", "ram_gb", "region", "os", "price_type"]
    dups = od[od.duplicated(subset=dup_key, keep=False)]
    report["duplicates_on_demand"] = len(dups)

    # --- Global sanity ---
    report["global"] = {
        "invalid_price": int((od["price_per_hour_usd"] <= 0).sum()),
        "invalid_vcpu": int((od["vcpus"] <= 0).sum()),
        "invalid_ram": int((od["ram_gb"] <= 0).sum()),
        "on_demand_stats": {
            "min": float(od["price_per_hour_usd"].min()),
            "max": float(od["price_per_hour_usd"].max()),
            "mean": round(float(od["price_per_hour_usd"].mean()), 4),
            "median": float(od["price_per_hour_usd"].median()),
            "skew": round(float(od["price_per_hour_usd"].skew()), 2),
        },
    }

    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRelatório salvo em {OUT}")

    # Console summary
    print("\n" + "=" * 60)
    print("RESUMO AUDITORIA")
    print("=" * 60)
    print(f"On-Demand total: {len(od)}")
    print(f"\nAWS ({len(aws_od)} linhas):")
    print(f"  Sem match na API:        {len(missing_api)}")
    print(f"  Preço > API mínimo:      {len(price_high)}")
    print(f"  Preço < API mínimo:      {len(price_low)}")
    print(f"  vCPU divergente:         {len(spec_vcpu)}")
    print(f"  RAM divergente:          {len(spec_ram)}")
    print(f"  Multi-SKU não no mínimo: {len(multi_sku)}")
    print(f"\nAzure ({len(az)} linhas):")
    print(f"  Specs zero (parse fail): {len(az_zero)}")
    print(f"\nGCP ({len(gcp)} linhas):")
    print(f"  Spec vs catálogo interno:{len(gcp_bad_spec)}")
    print(f"\nDuplicatas On-Demand:      {len(dups)}")
    print(f"Preço max On-Demand:       US$ {od['price_per_hour_usd'].max():.2f}/h")

    if price_high:
        print("\nTop 5 preços AWS acima do mínimo API:")
        for r in sorted(price_high, key=lambda x: -x["delta_pct"])[:5]:
            print(
                f"  {r['instance_type']} {r['region']} {r['os']}: "
                f"${r['csv_price']:.4f} vs min ${r['api_min']:.4f} (+{r['delta_pct']}%)"
            )

    if missing_api:
        print(f"\nAmostra sem match API ({min(5, len(missing_api))}):")
        for r in missing_api[:5]:
            print(f"  {r['instance_type']} {r['region']} {r['os']}")


if __name__ == "__main__":
    main()
