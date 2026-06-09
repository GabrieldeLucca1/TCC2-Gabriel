"""Compara extrator GCP atual (52 tipos) vs catálogo expandido por família."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app"
sys.path.insert(0, str(APP))

from dotenv import load_dotenv

load_dotenv(APP / ".env")
load_dotenv(ROOT.parent / ".env")

from src.config import GCP_API_KEY, GCP_REGIONS
from src.extractors.gcp import (
    GCPExtractor,
    PREDEFINED_MACHINE_TYPES,
    build_machine_type_catalog,
)


def build_expanded_machine_types() -> list[dict]:
    return build_machine_type_catalog()


def _count_from_catalog(price_map: dict, catalog: list[dict], regions: list[str]) -> dict:
    on_demand = 0
    spot = 0
    families_hit: set[str] = set()
    regions_hit: set[str] = set()
    types_hit: set[str] = set()

    for mt in catalog:
        family = mt["family"]
        name = mt["name"]
        regions_with_prices = {r for (f, r, _) in price_map if f == family}
        for region in sorted(regions_with_prices):
            if region not in regions:
                continue
            core = price_map.get((family, region, "core"))
            ram = price_map.get((family, region, "ram"))
            if core is None or ram is None:
                continue
            on_demand += 1
            spot += 1
            families_hit.add(family)
            regions_hit.add(region)
            types_hit.add(name)

    return {
        "machine_types_catalog": len(catalog),
        "on_demand": on_demand,
        "spot": spot,
        "total": on_demand + spot,
        "families": sorted(families_hit),
        "regions": sorted(regions_hit),
        "unique_types": len(types_hit),
    }


def _price_map_summary(price_map: dict, regions: list[str]) -> dict:
    families = sorted({f for (f, r, c) in price_map if r in regions})
    by_family = {}
    for fam in families:
        regs = sorted({r for (f, r, c) in price_map if f == fam and r in regions})
        has_core = [r for r in regs if (fam, r, "core") in price_map]
        has_ram = [r for r in regs if (fam, r, "ram") in price_map]
        by_family[fam] = {
            "regions_core_ram": sorted(set(has_core) & set(has_ram)),
            "regions_core_only": sorted(set(has_core) - set(has_ram)),
            "regions_ram_only": sorted(set(has_ram) - set(has_core)),
        }
    return {"families_in_api": families, "by_family": by_family}


def _offline_report() -> None:
    import pandas as pd

    csv_path = APP / "data" / "cloud_instances_training_data.csv"
    current_total = current_od = current_spot = 0
    if csv_path.exists():
        df = pd.read_csv(csv_path, low_memory=False)
        g = df[df["provider"] == "GCP"]
        current_total = len(g)
        current_od = int((g["price_type"] == "on_demand").sum())
        current_spot = int((g["price_type"] == "spot").sum())

    expanded_catalog = build_expanded_machine_types()
    baseline_families = sorted({t["family"] for t in PREDEFINED_MACHINE_TYPES})
    expanded_families = sorted({t["family"] for t in expanded_catalog})

    # teto teórico: se todas as famílias expandidas tiverem core+ram nas 4 regiões
    theoretical_max = len(expanded_catalog) * len(GCP_REGIONS) * 2

    print("MODO OFFLINE (sem GCP_API_KEY)")
    print("\n=== Extrator ATUAL (dataset salvo) ===")
    print(f"  Catálogo fixo no código: {len(PREDEFINED_MACHINE_TYPES)} tipos")
    print(f"  Famílias no código: {baseline_families}")
    if current_total:
        print(f"  Dataset atual: {current_total} ({current_od} on_demand + {current_spot} spot)")
    else:
        print("  Dataset atual: não encontrado")

    print("\n=== Catálogo EXPANDIDO (simulado) ===")
    print(f"  Tipos no catálogo expandido: {len(expanded_catalog)}")
    print(f"  Famílias incluídas: {expanded_families}")
    print(f"  Novas famílias vs atual: {sorted(set(expanded_families) - set(baseline_families))}")
    print(f"  Teto teórico (todos com preço em {len(GCP_REGIONS)} regiões × 2 modalidades): {theoretical_max}")

    if current_total:
        print("\n=== Estimativa de ganho (teto teórico) ===")
        print(f"  {current_total} -> até {theoretical_max} registros")
        print(f"  Ganho potencial máximo: +{theoretical_max - current_total} (+{100*(theoretical_max-current_total)/current_total:.1f}%)")


def main() -> None:
    if not GCP_API_KEY:
        _offline_report()
        print("\nPara comparação REAL com preços da API, configure GCP_API_KEY no .env e rode de novo.")
        return

    print("Buscando SKUs na Cloud Billing Catalog API...")
    extractor = GCPExtractor(GCP_API_KEY, regions=GCP_REGIONS)
    skus = extractor._fetch_compute_skus()
    price_map = extractor._build_price_map(skus)

    current = list(extractor.extract())
    current_od = sum(1 for r in current if r["price_type"] == "on_demand")
    current_spot = sum(1 for r in current if r["price_type"] == "spot")

    expanded_catalog = build_expanded_machine_types()
    baseline_stats = _count_from_catalog(price_map, PREDEFINED_MACHINE_TYPES, GCP_REGIONS)
    expanded_stats = _count_from_catalog(price_map, expanded_catalog, GCP_REGIONS)
    api_summary = _price_map_summary(price_map, GCP_REGIONS)

    print("\n=== API: famílias com preço core+ram nas regiões configuradas ===")
    for fam, info in api_summary["by_family"].items():
        print(f"  {fam}: {len(info['regions_core_ram'])} regiões com core+ram")

    print("\n=== Extrator ATUAL (código em produção) ===")
    print(f"  Catálogo fixo: {len(PREDEFINED_MACHINE_TYPES)} tipos")
    print(f"  Extraído real: {len(current)} ({current_od} on_demand + {current_spot} spot)")
    print(f"  Famílias: {sorted({t['family'] for t in PREDEFINED_MACHINE_TYPES})}")

    print("\n=== Simulação CATÁLOGO EXPANDIDO ===")
    print(f"  Catálogo expandido: {expanded_stats['machine_types_catalog']} tipos")
    print(f"  Estimativa extraível: {expanded_stats['total']} ({expanded_stats['on_demand']} on_demand + {expanded_stats['spot']} spot)")
    print(f"  Tipos com preço: {expanded_stats['unique_types']}")
    print(f"  Famílias cobertas: {expanded_stats['families']}")

    delta = expanded_stats["total"] - len(current)
    pct = 100 * delta / len(current) if current else 0
    print("\n=== DIFERENÇA ===")
    print(f"  {len(current)} -> {expanded_stats['total']} registros (+{delta}, +{pct:.1f}%)")

    missing_families = sorted(set(api_summary["families_in_api"]) - set(baseline_stats["families"]))
    if missing_families:
        print(f"\nFamílias na API mas FORA do catálogo atual: {missing_families}")


if __name__ == "__main__":
    main()
