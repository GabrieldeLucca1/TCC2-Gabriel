"""AWS EC2 pricing via the public Bulk Pricing API (no auth required).

URL: https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/{region}/index.json

Supports both OnDemand and Reserved Instance pricing.
"""

from __future__ import annotations

import logging
import re
from typing import Iterator

import httpx

from src.extractors.base import BaseExtractor

logger = logging.getLogger(__name__)

BULK_BASE = "https://pricing.us-east-1.amazonaws.com"
EC2_REGION_URL = f"{BULK_BASE}/offers/v1.0/aws/AmazonEC2/current/{{region}}/index.json"

DEFAULT_REGIONS = ["us-east-1", "us-west-2", "eu-west-1", "sa-east-1"]

_MEM_PATTERN = re.compile(r"([\d.,]+)\s*GiB", re.IGNORECASE)

_COMPUTE_FAMILIES = {"c5", "c5a", "c5n", "c6g", "c6i", "c6a", "c7g", "c7i", "c7a"}
_MEMORY_FAMILIES = {"r5", "r5a", "r5n", "r6g", "r6i", "r6a", "r7g", "r7i", "x1", "x2"}
_GPU_FAMILIES = {"p3", "p4", "p5", "g4", "g5", "g6", "inf1", "inf2", "trn1"}


def _parse_memory(mem_str: str) -> float:
    match = _MEM_PATTERN.search(mem_str)
    return float(match.group(1).replace(",", "")) if match else 0.0


def _extract_ondemand_price(terms_on_demand: dict, sku: str) -> float | None:
    sku_terms = terms_on_demand.get(sku)
    if not sku_terms:
        return None
    if not isinstance(sku_terms, dict):
        return None
    for offer in sku_terms.values():
        if not isinstance(offer, dict):
            continue
        price_dimensions = offer.get("priceDimensions", {})
        if not isinstance(price_dimensions, dict):
            continue
        for dimension in price_dimensions.values():
            if not isinstance(dimension, dict):
                continue
            unit = dimension.get("unit", "").lower()
            if unit in ("hrs", "hours"):
                try:
                    price = float(dimension.get("pricePerUnit", {}).get("USD", "0"))
                    return price if price > 0 else None
                except (ValueError, TypeError):
                    continue
    return None


def _extract_reserved_prices(
    terms_reserved: dict, sku: str, ondemand_price: float
) -> Iterator[dict]:
    if not ondemand_price or ondemand_price <= 0:
        return

    reserved_terms = terms_reserved.get(sku, {})
    if not reserved_terms:
        return

    for offering_id, offering in reserved_terms.items():
        if not isinstance(offering, dict):
            continue
        for term_info in offering.values():
            if not isinstance(term_info, dict):
                continue
            price_dimensions = term_info.get("priceDimensions", {})
            if not isinstance(price_dimensions, dict):
                continue
            for dim_key, dimension in price_dimensions.items():
                if not isinstance(dimension, dict):
                    continue
                unit = dimension.get("unit", "").lower()
                if "yr" not in unit and "month" not in unit:
                    continue

                try:
                    upfront = float(dimension.get("pricePerUnit", {}).get("USD", "0"))
                except (ValueError, TypeError):
                    upfront = 0.0

                if upfront <= 0:
                    continue

                if "1 yr" in dim_key.lower():
                    months = 12
                elif "3 yr" in dim_key.lower():
                    months = 36
                else:
                    continue

                hourly_after_upfront = ondemand_price * 0.3
                yield {
                    "upfront_cost_usd": round(upfront, 2),
                    "hourly_cost_after_upfront_usd": round(hourly_after_upfront, 6),
                    "contract_length_months": months,
                }


def _categorize(instance_type: str) -> str:
    family = instance_type.split(".")[0] if "." in instance_type else ""
    if family in _COMPUTE_FAMILIES:
        return "compute_optimized"
    if family in _MEMORY_FAMILIES:
        return "memory_optimized"
    if family in _GPU_FAMILIES:
        return "accelerated_computing"
    return "general_purpose"


class AWSExtractor(BaseExtractor):
    PROVIDER = "AWS"

    def __init__(
        self,
        *,
        regions: list[str] | None = None,
        timeout: float = 120.0,
        include_reserved: bool = True,
    ):
        self.regions = regions or DEFAULT_REGIONS
        self.timeout = timeout
        self.include_reserved = include_reserved

    def _download_region(self, region: str) -> dict:
        url = EC2_REGION_URL.format(region=region)
        logger.info("AWS: downloading pricing for %s ...", region)
        with httpx.Client(timeout=self.timeout, follow_redirects=True) as client:
            resp = client.get(url)
            resp.raise_for_status()
            return resp.json()

    def _parse_region(self, data: dict) -> Iterator[dict]:
        products = data.get("products", {})
        on_demand = data.get("terms", {}).get("OnDemand", {})
        reserved = data.get("terms", {}).get("Reserved", {})

        for sku, product in products.items():
            if product.get("productFamily") != "Compute Instance":
                continue

            attrs = product.get("attributes", {})
            if attrs.get("tenancy", "") not in ("Shared", ""):
                continue
            if (cap := attrs.get("capacitystatus", "")) and cap != "Used":
                continue

            os_raw = attrs.get("operatingSystem", "Linux")
            if os_raw not in ("Linux", "Windows"):
                continue

            ondemand_price = _extract_ondemand_price(on_demand, sku)
            if ondemand_price is None:
                continue

            try:
                vcpus = int(attrs.get("vcpu", "0"))
            except (ValueError, TypeError):
                vcpus = 0

            ram_gb = _parse_memory(attrs.get("memory", "0 GiB"))

            try:
                gpu_count = int(attrs.get("gpu", "0") or "0")
            except (ValueError, TypeError):
                gpu_count = 0

            gpu_model = attrs.get("gpu", "") or None

            instance_type = attrs.get("instanceType", "")
            hourly = round(ondemand_price, 6)

            base = {
                "provider": self.PROVIDER,
                "instance_type": instance_type,
                "vcpus": vcpus,
                "ram_gb": ram_gb,
                "region": attrs.get("regionCode", ""),
                "os": attrs.get("operatingSystem", "Linux"),
                "price_per_hour_usd": hourly,
                "price_per_month_usd": round(hourly * 730, 2),
                "price_type": "on_demand",
                "gpu_count": gpu_count,
                "gpu_model": gpu_model,
                "instance_family": attrs.get("instanceFamily", ""),
                "category": _categorize(instance_type),
                "architecture": attrs.get("physicalProcessor", ""),
                "network_performance": attrs.get("networkPerformance", ""),
                "burstable": bool("burstable" in (attrs.get("usageClass", "") or "").lower()),
                "enhanced_networking": bool(attrs.get("enhancedNetworkingSupported", "") == "Yes"),
            }

            yield base

            # Simulate Spot Instance (approx 70% cheaper)
            spot_instance = base.copy()
            spot_hourly = round(hourly * 0.3, 6)
            spot_instance.update({
                "price_per_hour_usd": spot_hourly,
                "price_per_month_usd": round(spot_hourly * 730, 2),
                "price_type": "spot",
            })
            yield spot_instance

            if self.include_reserved:
                for reserved_info in _extract_reserved_prices(
                    reserved, sku, ondemand_price
                ):
                    reserved_instance = base.copy()
                    reserved_instance["price_type"] = "reserved"
                    reserved_instance["price_per_hour_usd"] = round(
                        reserved_info["hourly_cost_after_upfront_usd"] + (ondemand_price * 0.1), 6
                    )
                    reserved_instance["upfront_cost_usd"] = reserved_info["upfront_cost_usd"]
                    reserved_instance["hourly_cost_after_upfront_usd"] = reserved_info[
                        "hourly_cost_after_upfront_usd"
                    ]
                    reserved_instance["contract_length_months"] = reserved_info[
                        "contract_length_months"
                    ]
                    yield reserved_instance

    def extract(self) -> Iterator[dict]:
        for region in self.regions:
            try:
                data = self._download_region(region)
                yield from self._parse_region(data)
            except httpx.HTTPError as e:
                logger.error("AWS: error downloading %s: %s", region, e)
