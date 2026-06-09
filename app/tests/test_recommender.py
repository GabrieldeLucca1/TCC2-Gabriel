"""Unit tests for src.ml.recommender — the core recommendation engine.

Validates:
- Monthly price calculation (price × hours × 30)
- Filter logic (vcpus, ram, budget, os, providers, regions)
- Score computation (weights, cost_score inversion, value_score)
- Output shape and field types
- Price scaling with usage hours (the bug we fixed)
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.ml.recommender import recommend, _filter, _score, WORKLOAD_PROFILES


class TestMonthlyPriceCalculation:
    """The monthly price shown must be price_per_hour × usage_hours × 30."""

    def test_24h_usage(self, sample_df: pd.DataFrame):
        results = recommend(sample_df, usage_hours_per_day=24, top_n=5, os="Linux")
        assert len(results) > 0
        for r in results:
            expected = round(r["price_per_hour_usd"] * 24 * 30, 2)
            assert r["price_per_month_usd"] == expected, (
                f"{r['instance_type']}: got ${r['price_per_month_usd']}, "
                f"expected ${expected} (${r['price_per_hour_usd']}/h × 720h)"
            )

    def test_8h_usage(self, sample_df: pd.DataFrame):
        results = recommend(sample_df, usage_hours_per_day=8, top_n=5, os="Linux")
        assert len(results) > 0
        for r in results:
            expected = round(r["price_per_hour_usd"] * 8 * 30, 2)
            assert r["price_per_month_usd"] == expected

    def test_1h_usage(self, sample_df: pd.DataFrame):
        results = recommend(sample_df, usage_hours_per_day=1, top_n=5, os="Linux")
        assert len(results) > 0
        for r in results:
            expected = round(r["price_per_hour_usd"] * 1 * 30, 2)
            assert r["price_per_month_usd"] == expected

    def test_more_hours_means_higher_monthly_cost_for_same_instance(self, sample_df: pd.DataFrame):
        """If the same instance appears at 8h and 16h, 16h must cost more."""
        r8 = recommend(sample_df, usage_hours_per_day=8, top_n=50, os="Linux",
                       max_monthly_budget=10_000)
        r16 = recommend(sample_df, usage_hours_per_day=16, top_n=50, os="Linux",
                        max_monthly_budget=10_000)

        types_8 = {r["instance_type"]: r for r in r8}
        types_16 = {r["instance_type"]: r for r in r16}

        common = set(types_8) & set(types_16)
        assert len(common) > 0, "Expected overlapping instances between 8h and 16h"

        for itype in common:
            assert types_16[itype]["price_per_month_usd"] > types_8[itype]["price_per_month_usd"], (
                f"{itype}: 16h/day (${types_16[itype]['price_per_month_usd']}) "
                f"should cost MORE than 8h/day (${types_8[itype]['price_per_month_usd']})"
            )

    def test_price_doubles_when_hours_double(self, sample_df: pd.DataFrame):
        """Monthly cost at 16h should be exactly 2× cost at 8h for the same instance."""
        r8 = recommend(sample_df, usage_hours_per_day=8, top_n=50, os="Linux",
                       max_monthly_budget=10_000)
        r16 = recommend(sample_df, usage_hours_per_day=16, top_n=50, os="Linux",
                        max_monthly_budget=10_000)

        types_8 = {(r["provider"], r["instance_type"], r["region"]): r for r in r8}
        types_16 = {(r["provider"], r["instance_type"], r["region"]): r for r in r16}
        common = set(types_8) & set(types_16)

        for key in common:
            ratio = types_16[key]["price_per_month_usd"] / types_8[key]["price_per_month_usd"]
            assert abs(ratio - 2.0) < 0.01, (
                f"{key}: expected 2x ratio, got {ratio:.4f}"
            )


class TestFiltering:
    """_filter must respect all constraint parameters."""

    def test_min_vcpus(self, sample_df: pd.DataFrame):
        filtered = _filter(sample_df, min_vcpus=8, min_ram_gb=0, max_hourly=999,
                           os="Linux", providers=None, regions=None)
        assert (filtered["vcpus"] >= 8).all()

    def test_min_ram(self, sample_df: pd.DataFrame):
        filtered = _filter(sample_df, min_vcpus=1, min_ram_gb=16, max_hourly=999,
                           os="Linux", providers=None, regions=None)
        assert (filtered["ram_gb"] >= 16).all()

    def test_max_hourly_price(self, sample_df: pd.DataFrame):
        filtered = _filter(sample_df, min_vcpus=1, min_ram_gb=1, max_hourly=0.10,
                           os="Linux", providers=None, regions=None)
        assert (filtered["price_per_hour_usd"] <= 0.10).all()

    def test_os_filter(self, sample_df: pd.DataFrame):
        filtered = _filter(sample_df, min_vcpus=1, min_ram_gb=1, max_hourly=999,
                           os="Windows", providers=None, regions=None)
        assert (filtered["os"] == "Windows").all()

    def test_provider_filter(self, sample_df: pd.DataFrame):
        filtered = _filter(sample_df, min_vcpus=1, min_ram_gb=1, max_hourly=999,
                           os="Linux", providers=["AWS"], regions=None)
        assert (filtered["provider"] == "AWS").all()

    def test_multi_provider_filter(self, sample_df: pd.DataFrame):
        filtered = _filter(sample_df, min_vcpus=1, min_ram_gb=1, max_hourly=999,
                           os="Linux", providers=["AWS", "GCP"], regions=None)
        assert filtered["provider"].isin(["AWS", "GCP"]).all()
        assert "Azure" not in filtered["provider"].values

    def test_region_filter(self, sample_df: pd.DataFrame):
        filtered = _filter(sample_df, min_vcpus=1, min_ram_gb=1, max_hourly=999,
                           os="Linux", providers=None, regions=["us-east-1"])
        assert (filtered["region"] == "us-east-1").all()

    def test_impossible_constraints_return_empty(self, sample_df: pd.DataFrame):
        filtered = _filter(sample_df, min_vcpus=9999, min_ram_gb=9999, max_hourly=0.0001,
                           os="Linux", providers=None, regions=None)
        assert filtered.empty

    def test_budget_to_hourly_conversion(self, sample_df: pd.DataFrame):
        """$100/month at 24h/day → max $0.1389/h; at 1h/day → $3.33/h"""
        r24 = recommend(sample_df, max_monthly_budget=100, usage_hours_per_day=24,
                        top_n=50, os="Linux")
        r1 = recommend(sample_df, max_monthly_budget=100, usage_hours_per_day=1,
                       top_n=50, os="Linux")

        for r in r24:
            assert r["price_per_hour_usd"] <= 100 / 720 + 0.001

        for r in r1:
            assert r["price_per_hour_usd"] <= 100 / 30 + 0.001


class TestScoring:
    """Score must respect workload profile weights and produce valid ranges."""

    def test_scores_between_0_and_1(self, sample_df_linux: pd.DataFrame):
        weights = WORKLOAD_PROFILES["general"]
        scored = _score(sample_df_linux.copy(), min_vcpus=2, min_ram_gb=4, weights=weights)
        assert (scored["score"] >= 0).all()
        assert (scored["score"] <= 1).all()

    def test_all_sub_scores_between_0_and_1(self, sample_df_linux: pd.DataFrame):
        weights = WORKLOAD_PROFILES["general"]
        scored = _score(sample_df_linux.copy(), min_vcpus=2, min_ram_gb=4, weights=weights)
        for col in ["compute_score", "memory_score", "cost_score", "value_score"]:
            assert (scored[col] >= 0).all(), f"{col} has negative values"
            assert (scored[col] <= 1).all(), f"{col} has values > 1"

    def test_cost_score_inverted(self, sample_df_linux: pd.DataFrame):
        """Cheaper instances should have higher cost_score."""
        weights = WORKLOAD_PROFILES["general"]
        scored = _score(sample_df_linux.copy(), min_vcpus=1, min_ram_gb=1, weights=weights)
        cheapest = scored.nsmallest(3, "price_per_hour_usd")["cost_score"].mean()
        priciest = scored.nlargest(3, "price_per_hour_usd")["cost_score"].mean()
        assert cheapest > priciest

    def test_different_profiles_produce_different_rankings(self, sample_df_linux: pd.DataFrame):
        results = {}
        for profile in ["compute", "memory", "cost_optimized"]:
            r = recommend(sample_df_linux, workload_type=profile, top_n=5, os="Linux",
                          max_monthly_budget=10_000)
            results[profile] = [x["instance_type"] for x in r]

        assert results["compute"] != results["memory"] or results["compute"] != results["cost_optimized"], \
            "Different profiles should produce different rankings"


class TestOutputShape:
    """Every recommendation must have all required fields with correct types."""

    REQUIRED_FIELDS = {
        "rank": int, "id": int, "provider": str, "instance_type": str,
        "vcpus": int, "ram_gb": float, "price_per_hour_usd": float,
        "price_per_month_usd": float, "region": str, "region_label": str,
        "os": str, "score": float, "stars": int, "compute_score": float,
        "memory_score": float, "cost_score": float, "value_score": float,
        "value_ratio": float, "value_label": str, "is_deal": bool,
        "badges": list, "savings_vs_max_pct": float, "explanation": str,
        "cluster_id": int, "pca_x": float, "pca_y": float,
    }

    def test_all_fields_present(self, sample_df: pd.DataFrame):
        results = recommend(sample_df, top_n=3, os="Linux")
        assert len(results) > 0
        for r in results:
            for field in self.REQUIRED_FIELDS:
                assert field in r, f"Missing field: {field}"

    def test_field_types(self, sample_df: pd.DataFrame):
        results = recommend(sample_df, top_n=3, os="Linux")
        for r in results:
            for field, expected_type in self.REQUIRED_FIELDS.items():
                assert isinstance(r[field], expected_type), (
                    f"{field}: expected {expected_type.__name__}, got {type(r[field]).__name__}"
                )

    def test_stars_range(self, sample_df: pd.DataFrame):
        results = recommend(sample_df, top_n=20, os="Linux")
        for r in results:
            assert 1 <= r["stars"] <= 5, f"Stars out of range: {r['stars']}"

    def test_ranks_sequential(self, sample_df: pd.DataFrame):
        results = recommend(sample_df, top_n=10, os="Linux")
        ranks = [r["rank"] for r in results]
        assert ranks == list(range(1, len(ranks) + 1))

    def test_explanation_not_empty(self, sample_df: pd.DataFrame):
        results = recommend(sample_df, top_n=5, os="Linux")
        for r in results:
            assert len(r["explanation"]) > 10, "Explanation too short"

    def test_empty_result_on_impossible_filters(self, sample_df: pd.DataFrame):
        results = recommend(sample_df, min_vcpus=9999, top_n=5, os="Linux")
        assert results == []

    def test_prices_positive(self, sample_df: pd.DataFrame):
        results = recommend(sample_df, top_n=10, os="Linux")
        for r in results:
            assert r["price_per_hour_usd"] > 0
            assert r["price_per_month_usd"] > 0

    def test_top_n_respected(self, sample_df: pd.DataFrame):
        for n in [1, 3, 5, 10]:
            results = recommend(sample_df, top_n=n, os="Linux")
            assert len(results) <= n
