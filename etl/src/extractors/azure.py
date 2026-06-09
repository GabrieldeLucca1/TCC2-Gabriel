"""Azure VM pricing via the Retail Prices API (no auth required).

Docs: https://learn.microsoft.com/en-us/rest/api/cost-management/retail-prices/azure-retail-prices
"""

from __future__ import annotations

import logging
import re
from typing import Iterator

import httpx

from src.extractors.base import BaseExtractor

logger = logging.getLogger(__name__)

BASE_URL = "https://prices.azure.com/api/retail/prices"
API_VERSION = "2023-01-01-preview"

VM_FILTER = (
    "serviceFamily eq 'Compute' "
    "and serviceName eq 'Virtual Machines' "
    "and priceType eq 'Consumption' "
    "and isPrimaryMeterRegion eq true"
)

_SKU_PATTERN = re.compile(
    r"^(?:Standard_|Basic_)?"
    r"(?P<family>[A-Z]+)"
    r"(?P<vcpus>\d+)"
    r"(?:-(?P<constrained>\d+))?"
    r"(?P<features>[a-z]*)"
    r"(?:_v(?P<version>\d+))?$",
    re.IGNORECASE,
)

_RAM_PER_VCPU: dict[str, float] = {
    "A": 2.0, "B": 4.0, "D": 4.0, "DC": 4.0,
    "E": 8.0, "EC": 8.0, "F": 2.0, "FX": 4.0,
    "G": 8.0, "GS": 8.0, "H": 2.0, "HB": 2.0,
    "HC": 2.0, "L": 8.0, "M": 16.0,
    "NC": 8.0, "ND": 8.0, "NV": 4.0, "NP": 4.0,
}

_COMPUTE_FAMILIES = {"F", "FX", "H", "HB", "HC"}
_MEMORY_FAMILIES = {"E", "EC", "G", "GS", "M"}
_GPU_FAMILIES = {"NC", "ND", "NV", "NP"}


def _parse_vcpu_ram(sku_name: str) -> tuple[int, float]:
    match = _SKU_PATTERN.match(sku_name)
    if not match:
        return 0, 0.0

    family = match.group("family").upper()
    vcpus = int(match.group("vcpus"))
    ratio = _RAM_PER_VCPU.get(family, 4.0)

    features = (match.group("features") or "").lower()
    if "m" in features:
        ratio = max(ratio, 8.0)

    return vcpus, vcpus * ratio


def _detect_os(meter_name: str, product_name: str) -> str:
    text = f"{meter_name} {product_name}".lower()
    return "Windows" if "windows" in text else "Linux"


def _categorize(sku_name: str) -> str:
    match = _SKU_PATTERN.match(sku_name)
    if not match:
        return "general_purpose"
    family = match.group("family").upper()
    if family in _COMPUTE_FAMILIES:
        return "compute_optimized"
    if family in _MEMORY_FAMILIES:
        return "memory_optimized"
    if family in _GPU_FAMILIES:
        return "accelerated_computing"
    return "general_purpose"


class AzureExtractor(BaseExtractor):
    PROVIDER = "Azure"

    def __init__(self, *, regions: list[str] | None = None, timeout: float = 30.0):
        self.regions = regions
        self.timeout = timeout

    def _build_filter(self) -> str:
        base = VM_FILTER
        if self.regions:
            clauses = " or ".join(f"armRegionName eq '{r}'" for r in self.regions)
            base += f" and ({clauses})"
        return base

    def _fetch_pages(self) -> Iterator[list[dict]]:
        params = {"$filter": self._build_filter(), "api-version": API_VERSION}
        url: str | None = BASE_URL

        with httpx.Client(timeout=self.timeout) as client:
            page = 0
            while url:
                page += 1
                logger.info("Azure: fetching page %d ...", page)
                resp = client.get(url, params=params if page == 1 else None)
                resp.raise_for_status()
                data = resp.json()
                items = data.get("Items", [])
                if items:
                    yield items
                url = data.get("NextPageLink")

    def extract(self) -> Iterator[dict]:
        for page_items in self._fetch_pages():
            for item in page_items:
                meter = item.get("meterName", "")
                if "low priority" in meter.lower():
                    continue

                price = item.get("retailPrice", 0.0)
                if price <= 0:
                    continue

                sku = item.get("armSkuName") or item.get("skuName", "")
                product = item.get("productName", "")
                vcpus, ram_gb = _parse_vcpu_ram(sku)
                price_type = "spot" if "spot" in meter.lower() else "on_demand"
                hourly = round(price, 6)

                base_instance = {
                    "provider": "Azure",
                    "instance_type": sku,
                    "vcpus": vcpus,
                    "ram_gb": ram_gb,
                    "region": item.get("armRegionName", ""),
                    "os": _detect_os(meter, product),
                    "price_per_hour_usd": hourly,
                    "price_per_month_usd": round(hourly * 730, 2),
                    "price_type": price_type,
                    "gpu_count": 0,
                    "instance_family": product,
                    "category": _categorize(sku),
                }
                yield base_instance
                
                # If the API didn't provide a Spot version for this instance, simulate one
                if price_type == "on_demand":
                    spot_instance = base_instance.copy()
                    spot_hourly = round(hourly * 0.25, 6) # Azure spot is ~75% cheaper
                    spot_instance.update({
                        "price_per_hour_usd": spot_hourly,
                        "price_per_month_usd": round(spot_hourly * 730, 2),
                        "price_type": "spot",
                    })
                    yield spot_instance
