"""Clean and normalize raw instance data before loading to DB."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

VALID_OS = {"Linux", "Windows"}

# Variantes com licença de SO cobrada separadamente — fora do catálogo Linux/Windows padrão.
SKIP_OS = {
    "rhel",
    "suse",
    "red hat enterprise linux",
    "red hat enterprise linux with ha",
    "ubuntu pro",
}

OS_MAPPING = {
    "linux": "Linux",
    "windows": "Windows",
    "ubuntu": "Linux",
    "na": "Linux",
}

MIN_PRICE_PER_VCPU = 0.001
MIN_PRICE_PER_GB_RAM = 0.0001

_BURSTABLE_FAMILIES = {"t2", "t3", "t3a", "t4g"}
_ENHANCED_NETWORK_FAMILIES = {
    "c5", "c5a", "c5n", "c6g", "c6i", "c6a", "c7g", "c7i", "c7a",
    "m5", "m5a", "m5n", "m6i", "m6a",
    "r5", "r5a", "r5n", "r6g", "r6i", "r6a", "r7g", "r7i",
}


def transform(instances: list[dict]) -> list[dict]:
    """Apply all cleaning steps and return valid instance dicts."""
    initial = len(instances)
    best: dict[tuple, dict] = {}

    for inst in instances:
        if not _valid_specs(inst):
            continue

        raw_os = inst.get("os", "").strip().lower()
        if raw_os in SKIP_OS:
            continue

        _normalize_os(inst)

        if inst.get("os") not in VALID_OS:
            continue

        if _is_surcharge(inst):
            continue

        dedup_key = (
            inst["provider"],
            inst["instance_type"],
            inst["vcpus"],
            inst["ram_gb"],
            inst["region"],
            inst["os"],
            inst.get("price_type", "on_demand"),
        )
        current = best.get(dedup_key)
        if current is None or inst["price_per_hour_usd"] < current["price_per_hour_usd"]:
            best[dedup_key] = inst.copy()

    result: list[dict] = []
    for inst in best.values():
        _add_derived(inst)
        _detect_burstable(inst)
        result.append(inst)

    logger.info("Transform: %d -> %d instances (%.0f%% kept)",
                initial, len(result), 100 * len(result) / initial if initial else 0)
    return result


def _valid_specs(inst: dict) -> bool:
    return (
        inst.get("vcpus", 0) > 0
        and inst.get("ram_gb", 0) > 0
        and inst.get("price_per_hour_usd", 0) > 0
        and "PLACEHOLDER" not in inst.get("instance_type", "").upper()
    )


def _normalize_os(inst: dict) -> None:
    raw = inst.get("os", "").strip().lower()
    inst["os"] = OS_MAPPING.get(raw, "Linux")


def _is_surcharge(inst: dict) -> bool:
    price = inst["price_per_hour_usd"]
    vcpus = inst["vcpus"]
    ram = inst["ram_gb"]
    is_surcharge = (price / vcpus) < MIN_PRICE_PER_VCPU or (price / ram) < MIN_PRICE_PER_GB_RAM
    if is_surcharge:
        logger.debug(
            "Filtered surcharge: type=%s, price=%.6f, vcpus=%d, ram=%.1f, "
            "price_per_vcpu=%.6f, price_per_ram=%.6f",
            inst.get("instance_type"), price, vcpus, ram,
            price / vcpus if vcpus else 0,
            price / ram if ram else 0,
        )
    return is_surcharge


def _add_derived(inst: dict) -> None:
    price = inst["price_per_hour_usd"]
    vcpus = inst["vcpus"]
    ram = inst["ram_gb"]

    inst["cost_per_vcpu_hour"] = round(price / vcpus, 6)
    inst["cost_per_gb_ram_hour"] = round(price / ram, 6)
    inst["ram_per_vcpu"] = round(ram / vcpus, 2)
    inst["price_per_vcpu"] = round(price / vcpus, 6)
    inst["price_per_ram_gb"] = round(price / ram, 6)

    if "price_per_month_usd" not in inst or inst["price_per_month_usd"] is None:
        inst["price_per_month_usd"] = round(price * 730, 2)

    if inst.get("price_type") == "reserved" and inst.get("upfront_cost_usd"):
        _calculate_reserved_savings(inst)


def _calculate_reserved_savings(inst: dict) -> None:
    upfront = inst.get("upfront_cost_usd", 0)
    hourly_after = inst.get("hourly_cost_after_upfront_usd", inst["price_per_hour_usd"])
    contract_months = inst.get("contract_length_months", 12)

    total_ondemand_cost = inst["price_per_hour_usd"] * 730 * contract_months
    total_reserved_cost = upfront + (hourly_after * 730 * contract_months)

    if total_ondemand_cost > 0:
        savings = ((total_ondemand_cost - total_reserved_cost) / total_ondemand_cost) * 100
        inst["savings_vs_ondemand_pct"] = round(savings, 2)


def _detect_burstable(inst: dict) -> None:
    instance_type = inst.get("instance_type", "").lower()
    family = instance_type.split(".")[0] if "." in instance_type else instance_type

    inst["burstable"] = family in _BURSTABLE_FAMILIES
    inst["enhanced_networking"] = family in _ENHANCED_NETWORK_FAMILIES
