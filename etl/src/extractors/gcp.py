"""GCP VM pricing via Cloud Billing Catalog API (requires free API key).

GCP prices vCPU/hour and GB-RAM/hour separately. We combine them with
predefined machine-type specs to get a total hourly price.

Docs: https://cloud.google.com/billing/v1/how-tos/catalog-api
"""

from __future__ import annotations

import logging
import re
from typing import Iterator

import httpx

from src.extractors.base import BaseExtractor

logger = logging.getLogger(__name__)

CATALOG_URL = "https://cloudbilling.googleapis.com/v1"
COMPUTE_ENGINE_SERVICE_ID = "6F81-5844-456A"

# Specs exatas para famílias com nomenclatura ou RAM não derivável por razão fixa.
_EXPLICIT_MACHINE_TYPES: list[dict] = [
    # A2 — accelerator-optimized (NVIDIA A100 40GB)
    {"family": "A2", "name": "a2-highgpu-1g", "vcpus": 12, "ram_gb": 85, "gpu_count": 1},
    {"family": "A2", "name": "a2-highgpu-2g", "vcpus": 24, "ram_gb": 170, "gpu_count": 2},
    {"family": "A2", "name": "a2-highgpu-4g", "vcpus": 48, "ram_gb": 340, "gpu_count": 4},
    {"family": "A2", "name": "a2-highgpu-8g", "vcpus": 96, "ram_gb": 680, "gpu_count": 8},
    {"family": "A2", "name": "a2-megagpu-16g", "vcpus": 96, "ram_gb": 1360, "gpu_count": 16},
    {"family": "A2", "name": "a2-ultragpu-1g", "vcpus": 12, "ram_gb": 170, "gpu_count": 1},
    # A3 — accelerator-optimized (NVIDIA H100)
    {"family": "A3", "name": "a3-highgpu-1g", "vcpus": 26, "ram_gb": 234, "gpu_count": 1},
    {"family": "A3", "name": "a3-highgpu-2g", "vcpus": 52, "ram_gb": 468, "gpu_count": 2},
    {"family": "A3", "name": "a3-highgpu-4g", "vcpus": 104, "ram_gb": 936, "gpu_count": 4},
    {"family": "A3", "name": "a3-highgpu-8g", "vcpus": 208, "ram_gb": 1872, "gpu_count": 8},
    {"family": "A3", "name": "a3-megagpu-8g", "vcpus": 208, "ram_gb": 1872, "gpu_count": 8},
    {"family": "A3", "name": "a3-ultragpu-8g", "vcpus": 224, "ram_gb": 2952, "gpu_count": 8},
    # G2 — GPU (NVIDIA L4)
    {"family": "G2", "name": "g2-standard-4", "vcpus": 4, "ram_gb": 16, "gpu_count": 1},
    {"family": "G2", "name": "g2-standard-8", "vcpus": 8, "ram_gb": 32, "gpu_count": 1},
    {"family": "G2", "name": "g2-standard-12", "vcpus": 12, "ram_gb": 48, "gpu_count": 1},
    {"family": "G2", "name": "g2-standard-16", "vcpus": 16, "ram_gb": 64, "gpu_count": 1},
    {"family": "G2", "name": "g2-standard-24", "vcpus": 24, "ram_gb": 96, "gpu_count": 2},
    {"family": "G2", "name": "g2-standard-32", "vcpus": 32, "ram_gb": 128, "gpu_count": 1},
    {"family": "G2", "name": "g2-standard-48", "vcpus": 48, "ram_gb": 192, "gpu_count": 4},
    {"family": "G2", "name": "g2-standard-96", "vcpus": 96, "ram_gb": 384, "gpu_count": 8},
    # M1 — memory-optimized
    {"family": "M1", "name": "m1-megamem-96", "vcpus": 96, "ram_gb": 1433.6, "gpu_count": 0},
    {"family": "M1", "name": "m1-ultramem-40", "vcpus": 40, "ram_gb": 961, "gpu_count": 0},
    {"family": "M1", "name": "m1-ultramem-80", "vcpus": 80, "ram_gb": 1922, "gpu_count": 0},
    {"family": "M1", "name": "m1-ultramem-160", "vcpus": 160, "ram_gb": 3844, "gpu_count": 0},
    # M2
    {"family": "M2", "name": "m2-megamem-416", "vcpus": 416, "ram_gb": 5888, "gpu_count": 0},
    {"family": "M2", "name": "m2-hypermem-208", "vcpus": 208, "ram_gb": 4608, "gpu_count": 0},
    {"family": "M2", "name": "m2-ultramem-208", "vcpus": 208, "ram_gb": 6144, "gpu_count": 0},
    # M3
    {"family": "M3", "name": "m3-megamem-128", "vcpus": 128, "ram_gb": 1792, "gpu_count": 0},
    {"family": "M3", "name": "m3-megamem-256", "vcpus": 256, "ram_gb": 3584, "gpu_count": 0},
    {"family": "M3", "name": "m3-hypermem-128", "vcpus": 128, "ram_gb": 2688, "gpu_count": 0},
    {"family": "M3", "name": "m3-hypermem-256", "vcpus": 256, "ram_gb": 5376, "gpu_count": 0},
    {"family": "M3", "name": "m3-ultramem-128", "vcpus": 128, "ram_gb": 3584, "gpu_count": 0},
    {"family": "M3", "name": "m3-ultramem-256", "vcpus": 256, "ram_gb": 7168, "gpu_count": 0},
]

# Tamanhos de vCPU por família e tier (predefined machine types do GCP).
_FAMILY_TIER_SIZES: dict[str, dict[str, list[int]]] = {
    "N1": {
        "standard": [1, 2, 4, 8, 16, 32, 64, 96],
        "highcpu": [2, 4, 8, 16, 32],
        "highmem": [2, 4, 8, 16, 32],
    },
    "N2": {
        "standard": [2, 4, 8, 16, 32, 48, 64, 80, 96, 128],
        "highcpu": [2, 4, 8, 16, 32, 48, 64, 80, 96],
        "highmem": [2, 4, 8, 16, 32, 48, 64, 80, 96, 128],
    },
    "N2D": {
        "standard": [2, 4, 8, 16, 32, 48, 64, 80, 96, 128, 224],
        "highcpu": [2, 4, 8, 16, 32, 48, 64, 80, 96, 128],
        "highmem": [2, 4, 8, 16, 32, 48, 64, 80, 96, 128],
    },
    "E2": {
        "standard": [2, 4, 8, 16, 32],
        "highcpu": [2, 4, 8, 16, 32],
        "highmem": [2, 4, 8, 16, 32],
    },
    "C2": {
        "standard": [4, 8, 16, 30, 60],
        "highcpu": [4, 8, 16, 30, 60],
        "highmem": [4, 8, 16, 30, 60],
    },
    "C2D": {
        "standard": [2, 4, 8, 16, 32, 56, 112],
        "highcpu": [2, 4, 8, 16, 32, 56, 112],
        "highmem": [4, 8, 16, 32, 56, 112],
    },
    "C3": {
        "standard": [4, 8, 22, 44, 88, 176],
        "highcpu": [4, 8, 22, 44, 88, 176],
        "highmem": [4, 8, 22, 44, 88, 176],
    },
    "T2D": {
        "standard": [1, 2, 4, 8, 16, 32, 48, 60],
        "highcpu": [1, 2, 4, 8, 16, 32, 48, 60],
        "highmem": [1, 2, 4, 8, 16, 32, 48, 60],
    },
}

# GB de RAM por vCPU, por família e tier.
_FAMILY_TIER_RAM_RATIO: dict[tuple[str, str], float] = {
    ("N1", "standard"): 3.75,
    ("N1", "highcpu"): 0.9,
    ("N1", "highmem"): 6.5,
    ("N2", "standard"): 4.0,
    ("N2", "highcpu"): 1.0,
    ("N2", "highmem"): 8.0,
    ("N2D", "standard"): 4.0,
    ("N2D", "highcpu"): 1.0,
    ("N2D", "highmem"): 8.0,
    ("E2", "standard"): 4.0,
    ("E2", "highcpu"): 2.0,
    ("E2", "highmem"): 8.0,
    ("C2", "standard"): 4.0,
    ("C2", "highcpu"): 2.0,
    ("C2", "highmem"): 8.0,
    ("C2D", "standard"): 4.0,
    ("C2D", "highcpu"): 2.0,
    ("C2D", "highmem"): 8.0,
    ("C3", "standard"): 4.0,
    ("C3", "highcpu"): 2.0,
    ("C3", "highmem"): 8.0,
    ("T2D", "standard"): 4.0,
    ("T2D", "highcpu"): 2.0,
    ("T2D", "highmem"): 8.0,
}

_FAMILY_PATTERN = re.compile(
    r"^(N1|N2D?|E2|C3|C2D?|M[123]|A[23]|G2|T2D)\s", re.IGNORECASE
)


def _ram_gb(family: str, tier: str, vcpus: int) -> float:
    ratio = _FAMILY_TIER_RAM_RATIO.get((family, tier), 4.0)
    return round(vcpus * ratio, 2)


def build_machine_type_catalog(families: set[str] | None = None) -> list[dict]:
    """Monta catálogo completo de predefined machine types do GCP."""
    catalog: list[dict] = []

    for item in _EXPLICIT_MACHINE_TYPES:
        if families is None or item["family"] in families:
            catalog.append({**item, "gpu_count": item.get("gpu_count", 0)})

    for family, tiers in _FAMILY_TIER_SIZES.items():
        if families is not None and family not in families:
            continue
        prefix = family.lower()
        for tier, sizes in tiers.items():
            for vcpus in sizes:
                catalog.append(
                    {
                        "family": family,
                        "name": f"{prefix}-{tier}-{vcpus}",
                        "vcpus": vcpus,
                        "ram_gb": _ram_gb(family, tier, vcpus),
                        "gpu_count": 0,
                    }
                )

    seen: set[str] = set()
    unique: list[dict] = []
    for item in catalog:
        if item["name"] in seen:
            continue
        seen.add(item["name"])
        unique.append(item)
    return unique


# Catálogo completo (compatível com scripts de auditoria).
PREDEFINED_MACHINE_TYPES: list[dict] = build_machine_type_catalog()


def _extract_family(description: str) -> str | None:
    match = _FAMILY_PATTERN.match(description)
    return match.group(1).upper() if match else None


def _is_core_sku(description: str) -> bool:
    desc = description.lower()
    return (
        "instance core" in desc or "predefined instance core" in desc
    ) and "sole tenancy" not in desc


def _is_ram_sku(description: str) -> bool:
    desc = description.lower()
    return (
        "instance ram" in desc or "predefined instance ram" in desc
    ) and "sole tenancy" not in desc


def _sku_price_per_hour(sku: dict) -> float:
    pricing_info = sku.get("pricingInfo", [])
    if not pricing_info:
        return 0.0
    expression = pricing_info[0].get("pricingExpression", {})
    tiered_rates = expression.get("tieredRates", [])
    if not tiered_rates:
        return 0.0
    unit_price = tiered_rates[0].get("unitPrice", {})
    return int(unit_price.get("units", 0)) + int(unit_price.get("nanos", 0)) / 1_000_000_000


def _categorize_gcp(name: str) -> str:
    if any(t in name for t in ("highgpu", "megagpu", "ultragpu", "g2-standard")):
        return "gpu_optimized"
    if any(t in name for t in ("megamem", "hypermem", "ultramem")):
        return "memory_optimized"
    if "highmem" in name:
        return "memory_optimized"
    if "highcpu" in name:
        return "compute_optimized"
    return "general_purpose"


def _families_with_pricing(
    price_map: dict[tuple[str, str, str], float],
    regions: list[str] | None,
) -> set[str]:
    """Famílias com preço core e ram em pelo menos uma região configurada."""
    families: set[str] = set()
    for family, region, component in price_map:
        if regions and region not in regions:
            continue
        if component != "core":
            continue
        if (family, region, "ram") in price_map:
            families.add(family)
    return families


class GCPExtractor(BaseExtractor):
    PROVIDER = "GCP"

    def __init__(
        self,
        api_key: str,
        *,
        regions: list[str] | None = None,
        timeout: float = 60.0,
    ):
        self.api_key = api_key
        self.regions = regions
        self.timeout = timeout

    def _fetch_compute_skus(self) -> list[dict]:
        headers: dict[str, str] = {}
        url = f"{CATALOG_URL}/services/{COMPUTE_ENGINE_SERVICE_ID}/skus"
        params: dict[str, str | int] = {"pageSize": 5000}

        if self.api_key:
            params["key"] = self.api_key
        else:
            try:
                import google.auth
                from google.auth.transport.requests import Request as AuthRequest
            except ImportError as exc:
                raise RuntimeError(
                    "GCP extractor requires GCP_API_KEY in .env or ADC configured "
                    "(and google-auth installed)."
                ) from exc

            scopes = ["https://www.googleapis.com/auth/cloud-platform"]
            try:
                credentials, _ = google.auth.default(scopes=scopes)
            except Exception as exc:
                raise RuntimeError(
                    "GCP sem credenciais: defina GCP_API_KEY no .env "
                    "ou configure ADC com `gcloud auth application-default login`."
                ) from exc
            credentials.refresh(AuthRequest())
            headers["Authorization"] = f"Bearer {credentials.token}"

        all_skus: list[dict] = []

        with httpx.Client(timeout=self.timeout) as client:
            while True:
                resp = client.get(url, params=params, headers=headers)
                resp.raise_for_status()
                data = resp.json()
                all_skus.extend(data.get("skus", []))
                token = data.get("nextPageToken")
                if not token:
                    break
                params["pageToken"] = token

        logger.info("GCP: %d SKUs fetched", len(all_skus))
        return all_skus

    def _build_price_map(self, skus: list[dict]) -> dict[tuple[str, str, str], float]:
        price_map: dict[tuple[str, str, str], float] = {}
        for sku in skus:
            if sku.get("category", {}).get("usageType", "") != "OnDemand":
                continue
            desc = sku.get("description", "")
            family = _extract_family(desc)
            if family is None:
                continue

            price = _sku_price_per_hour(sku)
            if price <= 0:
                continue

            component = None
            if _is_core_sku(desc):
                component = "core"
            elif _is_ram_sku(desc):
                component = "ram"
            else:
                continue

            for region in sku.get("serviceRegions", []):
                if self.regions and region not in self.regions:
                    continue
                key = (family, region, component)
                if key not in price_map:
                    price_map[key] = price

        return price_map

    def extract(self) -> Iterator[dict]:
        skus = self._fetch_compute_skus()
        price_map = self._build_price_map(skus)
        priced_families = _families_with_pricing(price_map, self.regions)
        catalog = build_machine_type_catalog(families=priced_families)

        logger.info(
            "GCP: %d machine types in catalog (%d families with pricing)",
            len(catalog),
            len(priced_families),
        )

        for mt in catalog:
            family = mt["family"]
            vcpus, ram_gb, name = mt["vcpus"], mt["ram_gb"], mt["name"]
            gpu_count = mt.get("gpu_count", 0)
            regions_with_prices = {
                r
                for (f, r, _) in price_map
                if f == family and (self.regions is None or r in self.regions)
            }

            for region in sorted(regions_with_prices):
                core_price = price_map.get((family, region, "core"))
                ram_price = price_map.get((family, region, "ram"))
                if core_price is None or ram_price is None:
                    continue

                hourly = round(core_price * vcpus + ram_price * ram_gb, 6)

                base_instance = {
                    "provider": "GCP",
                    "instance_type": name,
                    "vcpus": vcpus,
                    "ram_gb": ram_gb,
                    "region": region,
                    "os": "Linux",
                    "price_per_hour_usd": hourly,
                    "price_per_month_usd": round(hourly * 730, 2),
                    "price_type": "on_demand",
                    "gpu_count": gpu_count,
                    "instance_family": family,
                    "category": _categorize_gcp(name),
                }
                yield base_instance

                spot_instance = base_instance.copy()
                spot_hourly = round(hourly * 0.3, 6)
                spot_instance.update({
                    "price_per_hour_usd": spot_hourly,
                    "price_per_month_usd": round(spot_hourly * 730, 2),
                    "price_type": "spot",
                })
                yield spot_instance
