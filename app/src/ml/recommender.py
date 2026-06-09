"""Multi-criteria recommendation engine.

Scores candidate instances using weighted MCDM (Multi-Criteria Decision Making)
based on workload profiles, value ratio from the price model, and fit-to-requirements.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

WORKLOAD_PROFILES: dict[str, dict[str, float]] = {
    "general": {
        "compute_weight": 0.25,
        "memory_weight": 0.25,
        "cost_weight": 0.30,
        "value_weight": 0.20,
    },
    "compute": {
        "compute_weight": 0.40,
        "memory_weight": 0.10,
        "cost_weight": 0.25,
        "value_weight": 0.25,
    },
    "memory": {
        "compute_weight": 0.10,
        "memory_weight": 0.40,
        "cost_weight": 0.25,
        "value_weight": 0.25,
    },
    "balanced": {
        "compute_weight": 0.30,
        "memory_weight": 0.30,
        "cost_weight": 0.20,
        "value_weight": 0.20,
    },
    "cost_optimized": {
        "compute_weight": 0.15,
        "memory_weight": 0.15,
        "cost_weight": 0.45,
        "value_weight": 0.25,
    },
}

REGION_LABELS: dict[str, str] = {
    "us-east-1": "US East (Virginia)",
    "us-west-2": "US West (Oregon)",
    "eu-west-1": "Europe (Ireland)",
    "sa-east-1": "South America (Sao Paulo)",
    "eastus": "US East",
    "westus2": "US West 2",
    "westeurope": "West Europe",
    "brazilsouth": "Brazil South",
    "us-east1": "US East 1",
    "us-central1": "US Central 1",
    "europe-west1": "Europe West 1",
    "southamerica-east1": "South America East 1",
}


def recommend(
    df: pd.DataFrame,
    *,
    min_vcpus: int = 1,
    min_ram_gb: float = 1.0,
    max_monthly_budget: float = 1000.0,
    usage_hours_per_day: int = 24,
    workload_type: str = "general",
    os: str = "Linux",
    providers: list[str] | None = None,
    regions: list[str] | None = None,
    price_types: list[str] | None = None,
    top_n: int = 10,
) -> list[dict]:
    """Filter, score, and rank cloud instances."""
    monthly_hours = usage_hours_per_day * 30
    max_hourly = max_monthly_budget / monthly_hours

    candidates = _filter(
        df,
        min_vcpus=min_vcpus,
        min_ram_gb=min_ram_gb,
        max_hourly=max_hourly,
        os=os,
        providers=providers,
        regions=regions,
        price_types=price_types,
    )

    if candidates.empty:
        return []

    # Recalculate monthly price based on actual usage hours
    candidates["price_per_month_usd"] = (
        candidates["price_per_hour_usd"] * monthly_hours
    ).round(2)

    weights = WORKLOAD_PROFILES.get(workload_type, WORKLOAD_PROFILES["general"])
    scored = _score(candidates, min_vcpus, min_ram_gb, weights)
    
    # Count how many regions each instance type is available in
    region_counts = candidates.groupby(["provider", "instance_type"])["region"].nunique().reset_index(name="available_regions_count")
    
    # Deduplicate by provider and instance type, keeping the highest score (best region)
    scored = scored.sort_values("score", ascending=False)
    scored = scored.drop_duplicates(subset=["provider", "instance_type"], keep="first")
    
    # Fair Allocation (Round-Robin) by Provider
    # Instead of mathematically penalizing scores (which fails if a provider's base score is too low),
    # we group by provider and pick the 1st of each, then the 2nd of each, and so on.
    provider_groups = {
        provider: df_group.to_dict("records") 
        for provider, df_group in scored.groupby("provider")
    }
    
    round_robin_results = []
    while len(round_robin_results) < top_n and any(provider_groups.values()):
        # Try to pull one instance from each available provider in each round
        for p in ["Azure", "AWS", "GCP"]: # Order of precedence if tied
            if p in provider_groups and provider_groups[p]:
                round_robin_results.append(provider_groups[p].pop(0))
                if len(round_robin_results) >= top_n:
                    break
                    
    # Convert back to DataFrame
    top = pd.DataFrame(round_robin_results)
    
    # Merge the region counts back
    top = top.merge(region_counts, on=["provider", "instance_type"], how="left")

    return _format_results(top, min_vcpus, min_ram_gb, workload_type, len(candidates))


def _filter(
    df: pd.DataFrame,
    *,
    min_vcpus: int,
    min_ram_gb: float,
    max_hourly: float,
    os: str,
    providers: list[str] | None,
    regions: list[str] | None,
    price_types: list[str] | None,
) -> pd.DataFrame:
    mask = (
        (df["vcpus"] >= min_vcpus)
        & (df["ram_gb"] >= min_ram_gb)
        & (df["price_per_hour_usd"] <= max_hourly)
        & (df["os"] == os)
    )
    if providers:
        mask &= df["provider"].isin(providers)
    if regions:
        mask &= df["region"].isin(regions)
    if price_types:
        mask &= df["price_type"].isin(price_types)

    return df[mask].copy()


def _score(
    df: pd.DataFrame,
    min_vcpus: int,
    min_ram_gb: float,
    weights: dict[str, float],
) -> pd.DataFrame:
    vcpu_max = df["vcpus"].max() or 1
    ram_max = df["ram_gb"].max() or 1
    price_max = df["price_per_hour_usd"].max() or 1

    compute_score = np.clip(df["vcpus"].values / vcpu_max, 0, 1)
    memory_score = np.clip(df["ram_gb"].values / ram_max, 0, 1)
    cost_score = 1.0 - np.clip(df["price_per_hour_usd"].values / price_max, 0, 1)

    value_ratio = df["value_ratio"].fillna(1.0).values
    value_score = np.clip((value_ratio - 0.5) / 1.0, 0, 1)

    vcpu_excess = np.maximum(0, df["vcpus"].values - min_vcpus * 4) / vcpu_max
    ram_excess = np.maximum(0, df["ram_gb"].values - min_ram_gb * 4) / ram_max
    fit_penalty = 0.1 * (vcpu_excess + ram_excess)

    total = (
        weights["compute_weight"] * compute_score
        + weights["memory_weight"] * memory_score
        + weights["cost_weight"] * cost_score
        + weights["value_weight"] * value_score
        - fit_penalty
    )

    df["score"] = np.round(np.clip(np.asarray(total, dtype=float), 0, 1), 4).astype(float)
    df["compute_score"] = np.round(compute_score.astype(float), 4)
    df["memory_score"] = np.round(memory_score.astype(float), 4)
    df["cost_score"] = np.round(cost_score.astype(float), 4)
    df["value_score"] = np.round(value_score.astype(float), 4)

    return df


def _stars(score: float) -> int:
    if score >= 0.85:
        return 5
    if score >= 0.70:
        return 4
    if score >= 0.55:
        return 3
    if score >= 0.40:
        return 2
    return 1


def _safe_float(value: object, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: object, default: int = 0) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _format_results(
    df: pd.DataFrame,
    min_vcpus: int,
    min_ram_gb: float,
    workload_type: str,
    total_candidates: int,
) -> list[dict]:
    results = []
    max_price = df["price_per_month_usd"].max() if not df.empty else 0

    for rank, (_, row) in enumerate(df.iterrows(), 1):
        price_month = _safe_float(row.get("price_per_month_usd"), 0.0)
        savings_pct = round((1 - price_month / max_price) * 100, 1) if max_price > 0 else 0

        badges = []
        if row.get("is_deal"):
            badges.append("Oferta")
        vl = row.get("value_label") or ""
        if vl in ("Excelente valor", "Bom valor"):
            badges.append(vl)
        if row.get("category") == "compute_optimized" and workload_type == "compute":
            badges.append("Otimizado p/ Compute")
        if row.get("category") == "memory_optimized" and workload_type == "memory":
            badges.append("Otimizado p/ Memoria")

        explanation = _build_explanation(row, min_vcpus, min_ram_gb, workload_type)

        results.append({
            "rank": rank,
            "id": _safe_int(row.get("id"), 0),
            "provider": row["provider"],
            "instance_type": row["instance_type"],
            "vcpus": _safe_int(row.get("vcpus"), 0),
            "ram_gb": _safe_float(row.get("ram_gb"), 0.0),
            "price_per_hour_usd": round(_safe_float(row.get("price_per_hour_usd"), 0.0), 4),
            "price_per_month_usd": round(price_month, 2),
            "region": row["region"],
            "region_label": REGION_LABELS.get(row["region"], row["region"]),
            "os": row["os"],
            "category": row.get("category") or "",
            "instance_family": row.get("instance_family") or "",
            "price_type": row.get("price_type", "on_demand"),
            "gpu_count": _safe_int(row.get("gpu_count"), 0),
            "score": round(_safe_float(row.get("score"), 0.0), 4),
            "stars": _stars(_safe_float(row.get("score"), 0.0)),
            "compute_score": round(_safe_float(row.get("compute_score"), 0.0), 4),
            "memory_score": round(_safe_float(row.get("memory_score"), 0.0), 4),
            "cost_score": round(_safe_float(row.get("cost_score"), 0.0), 4),
            "value_score": round(_safe_float(row.get("value_score"), 0.0), 4),
            "value_ratio": round(_safe_float(row.get("value_ratio"), 1.0), 4),
            "value_label": vl,
            "is_deal": bool(row.get("is_deal", False)),
            "badges": badges,
            "savings_vs_max_pct": savings_pct,
            "explanation": explanation,
            "cluster_id": _safe_int(row.get("cluster_id"), -1),
            "pca_x": round(_safe_float(row.get("pca_x"), 0.0), 4),
            "pca_y": round(_safe_float(row.get("pca_y"), 0.0), 4),
            "available_regions_count": _safe_int(row.get("available_regions_count"), 1),
        })

    return results


def _build_explanation(row: pd.Series, min_vcpus: int, min_ram_gb: float, workload: str) -> str:
    parts = []
    provider = row["provider"]
    itype = row["instance_type"]
    vcpus = int(row["vcpus"])
    ram = float(row["ram_gb"])
    price = round(float(row.get("price_per_month_usd", 0)), 2)

    parts.append(
        f"{provider} {itype} oferece {vcpus} vCPUs e {ram:.1f} GB RAM "
        f"por US${price}/mes."
    )

    if vcpus >= min_vcpus * 2:
        parts.append(f"Excede o minimo de {min_vcpus} vCPUs com margem para escalar.")
    if ram >= min_ram_gb * 2:
        parts.append(f"Oferece {ram:.0f} GB RAM, acima dos {min_ram_gb:.0f} GB solicitados.")

    vl = row.get("value_label", "")
    if vl == "Excelente valor":
        parts.append("Classificado como excelente custo-beneficio pelo modelo de precos.")
    elif vl == "Bom valor":
        parts.append("Bom custo-beneficio segundo o modelo de precos.")

    if row.get("is_deal"):
        parts.append("Detectado como oferta incomum pelo detector de anomalias.")

    return " ".join(parts)
