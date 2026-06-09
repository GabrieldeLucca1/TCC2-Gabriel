"""Tests that validate the display values shown in the UI.

These test the same logic that the frontend uses for formatting,
and ensure backend outputs produce correct display strings.
"""

from __future__ import annotations

import pytest

from src.ml.recommender import recommend, _stars


class TestStarsDisplay:
    """Stars shown in the UI must match score thresholds."""

    def test_star_thresholds(self):
        assert _stars(0.90) == 5
        assert _stars(0.85) == 5
        assert _stars(0.84) == 4
        assert _stars(0.70) == 4
        assert _stars(0.69) == 3
        assert _stars(0.55) == 3
        assert _stars(0.54) == 2
        assert _stars(0.40) == 2
        assert _stars(0.39) == 1
        assert _stars(0.0) == 1

    def test_stars_in_results(self, sample_df):
        results = recommend(sample_df, top_n=20, os="Linux", max_monthly_budget=10_000)
        for r in results:
            expected = _stars(r["score"])
            assert r["stars"] == expected, (
                f"Score {r['score']:.4f} → expected {expected} stars, got {r['stars']}"
            )


class TestPriceDisplayValues:
    """Validate that displayed prices are consistent and correctly formatted."""

    def test_hourly_price_has_four_decimals(self, sample_df):
        results = recommend(sample_df, top_n=10, os="Linux")
        for r in results:
            s = str(r["price_per_hour_usd"])
            parts = s.split(".")
            if len(parts) == 2:
                assert len(parts[1]) <= 4

    def test_monthly_price_has_two_decimals(self, sample_df):
        results = recommend(sample_df, top_n=10, os="Linux")
        for r in results:
            s = str(r["price_per_month_usd"])
            parts = s.split(".")
            if len(parts) == 2:
                assert len(parts[1]) <= 2

    def test_savings_percentage_in_range(self, sample_df):
        results = recommend(sample_df, top_n=10, os="Linux")
        for r in results:
            assert 0 <= r["savings_vs_max_pct"] <= 100


class TestBadgesDisplay:
    """Badges shown on cards must be valid strings."""

    KNOWN_BADGES = {
        "Oferta", "Excelente valor", "Bom valor",
        "Otimizado p/ Compute", "Otimizado p/ Memoria",
    }

    def test_badges_are_strings(self, sample_df):
        results = recommend(sample_df, top_n=20, os="Linux", max_monthly_budget=10_000)
        for r in results:
            assert isinstance(r["badges"], list)
            for b in r["badges"]:
                assert isinstance(b, str)
                assert len(b) > 0

    def test_deal_badge_only_when_is_deal(self, sample_df):
        results = recommend(sample_df, top_n=50, os="Linux", max_monthly_budget=10_000)
        for r in results:
            if "Oferta" in r["badges"]:
                assert r["is_deal"], "Badge 'Oferta' should only appear when is_deal=True"


class TestValueLabelDisplay:
    """Value labels used for color-coding in the table/cards."""

    VALID_LABELS = {"Excelente valor", "Bom valor", "Preco justo", "Caro", ""}

    def test_value_labels_valid(self, sample_df):
        results = recommend(sample_df, top_n=20, os="Linux", max_monthly_budget=10_000)
        for r in results:
            assert r["value_label"] in self.VALID_LABELS, (
                f"Unknown value_label: '{r['value_label']}'"
            )


class TestRegionLabelDisplay:
    """Region labels should be human-readable, not just codes."""

    def test_region_label_not_empty(self, sample_df):
        results = recommend(sample_df, top_n=10, os="Linux")
        for r in results:
            assert len(r["region_label"]) > 0

    def test_known_regions_have_labels(self, sample_df):
        results = recommend(sample_df, top_n=50, os="Linux", max_monthly_budget=10_000)
        labeled_regions = {r["region"]: r["region_label"] for r in results}
        known_mappings = {
            "us-east-1": "US East (Virginia)",
            "eastus": "US East",
            "us-central1": "US Central 1",
        }
        for code, expected_label in known_mappings.items():
            if code in labeled_regions:
                assert labeled_regions[code] == expected_label, (
                    f"Region {code}: expected '{expected_label}', got '{labeled_regions[code]}'"
                )


class TestExplanationDisplay:
    """Explanations shown below each card must be informative."""

    def test_explanation_contains_provider_and_type(self, sample_df):
        results = recommend(sample_df, top_n=5, os="Linux")
        for r in results:
            assert r["provider"] in r["explanation"]
            assert r["instance_type"] in r["explanation"]

    def test_explanation_contains_price(self, sample_df):
        results = recommend(sample_df, top_n=5, os="Linux")
        for r in results:
            assert "$" in r["explanation"] or "US$" in r["explanation"]

    def test_explanation_mentions_specs(self, sample_df):
        results = recommend(sample_df, top_n=5, os="Linux")
        for r in results:
            assert "vCPU" in r["explanation"] or "vCPUs" in r["explanation"]
            assert "RAM" in r["explanation"] or "GB" in r["explanation"]


class TestScoreDisplayValues:
    """Sub-scores shown in the progress bars must be valid."""

    def test_sub_scores_between_0_and_1(self, sample_df):
        results = recommend(sample_df, top_n=20, os="Linux", max_monthly_budget=10_000)
        for r in results:
            for key in ["compute_score", "memory_score", "cost_score", "value_score"]:
                assert 0 <= r[key] <= 1, f"{key} = {r[key]} out of range [0, 1]"

    def test_overall_score_between_0_and_1(self, sample_df):
        results = recommend(sample_df, top_n=20, os="Linux", max_monthly_budget=10_000)
        for r in results:
            assert 0 <= r["score"] <= 1, f"score = {r['score']} out of range [0, 1]"
