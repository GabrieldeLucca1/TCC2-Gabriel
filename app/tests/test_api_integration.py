"""Integration tests for the FastAPI endpoints.

Uses a TestClient with an in-memory SQLite DB populated with test instances.
Validates response codes, shapes, field types, and business logic.
"""

from __future__ import annotations

import pytest


class TestHealthEndpoint:

    def test_health(self, api_client):
        resp = api_client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"


class TestStatsEndpoint:

    def test_stats_returns_200(self, api_client):
        resp = api_client.get("/api/stats")
        assert resp.status_code == 200

    def test_stats_structure(self, api_client):
        data = api_client.get("/api/stats").json()
        assert "total_instances" in data
        assert "providers" in data
        assert "regions" in data
        assert data["total_instances"] > 0

    def test_stats_providers_are_dict(self, api_client):
        data = api_client.get("/api/stats").json()
        providers = data["providers"]
        assert isinstance(providers, dict)
        assert "AWS" in providers
        assert "Azure" in providers
        assert "GCP" in providers
        assert all(isinstance(v, int) and v > 0 for v in providers.values())

    def test_stats_regions_are_list(self, api_client):
        data = api_client.get("/api/stats").json()
        assert isinstance(data["regions"], list)
        assert len(data["regions"]) > 0

    def test_stats_price_range(self, api_client):
        data = api_client.get("/api/stats").json()
        pr = data.get("price_range")
        if pr:
            assert pr["min"] > 0
            assert pr["max"] > pr["min"]


class TestScenariosEndpoint:

    def test_scenarios_returns_200(self, api_client):
        resp = api_client.get("/api/scenarios")
        assert resp.status_code == 200

    def test_scenarios_structure(self, api_client):
        data = api_client.get("/api/scenarios").json()
        assert "scenarios" in data
        assert "workload_profiles" in data
        assert isinstance(data["scenarios"], dict)
        assert len(data["scenarios"]) >= 3

    def test_each_scenario_has_required_fields(self, api_client):
        data = api_client.get("/api/scenarios").json()
        for key, scenario in data["scenarios"].items():
            assert "label" in scenario, f"Scenario {key} missing 'label'"
            assert "min_vcpus" in scenario, f"Scenario {key} missing 'min_vcpus'"
            assert "min_ram_gb" in scenario, f"Scenario {key} missing 'min_ram_gb'"
            assert "workload_type" in scenario, f"Scenario {key} missing 'workload_type'"

    def test_workload_profiles_list(self, api_client):
        data = api_client.get("/api/scenarios").json()
        profiles = data["workload_profiles"]
        assert "general" in profiles
        assert "compute" in profiles or "compute_intensive" in profiles


class TestRecommendEndpoint:

    DEFAULT_BODY = {
        "min_vcpus": 2,
        "min_ram_gb": 4,
        "max_monthly_budget": 500,
        "usage_hours_per_day": 24,
        "workload_type": "general",
        "os": "Linux",
        "top_n": 5,
    }

    def test_recommend_returns_200(self, api_client):
        resp = api_client.post("/api/recommend", json=self.DEFAULT_BODY)
        assert resp.status_code == 200

    def test_recommend_response_structure(self, api_client):
        data = api_client.post("/api/recommend", json=self.DEFAULT_BODY).json()
        assert "recommendations" in data
        assert "total_candidates" in data
        assert "workload_type" in data
        assert "weights" in data

    def test_recommendation_fields(self, api_client):
        data = api_client.post("/api/recommend", json=self.DEFAULT_BODY).json()
        assert len(data["recommendations"]) > 0
        rec = data["recommendations"][0]

        required = [
            "rank", "id", "provider", "instance_type", "vcpus", "ram_gb",
            "price_per_hour_usd", "price_per_month_usd", "region",
            "region_label", "os", "score", "stars", "badges", "explanation",
        ]
        for field in required:
            assert field in rec, f"Missing field: {field}"

    def test_prices_are_positive(self, api_client):
        data = api_client.post("/api/recommend", json=self.DEFAULT_BODY).json()
        for rec in data["recommendations"]:
            assert rec["price_per_hour_usd"] > 0
            assert rec["price_per_month_usd"] > 0

    def test_monthly_price_matches_hourly_times_hours(self, api_client):
        """The monthly price displayed must equal hourly × usage_hours × 30."""
        for hours in [1, 8, 16, 24]:
            body = {**self.DEFAULT_BODY, "usage_hours_per_day": hours, "max_monthly_budget": 10_000}
            data = api_client.post("/api/recommend", json=body).json()
            for rec in data["recommendations"]:
                expected = round(rec["price_per_hour_usd"] * hours * 30, 2)
                assert rec["price_per_month_usd"] == expected, (
                    f"At {hours}h/day: {rec['instance_type']} shows "
                    f"${rec['price_per_month_usd']}, expected ${expected}"
                )

    def test_more_hours_higher_monthly_price_same_instance(self, api_client):
        """For the same instance, more hours/day must yield a higher monthly price."""
        body_8 = {**self.DEFAULT_BODY, "usage_hours_per_day": 8, "max_monthly_budget": 10_000, "top_n": 50}
        body_16 = {**self.DEFAULT_BODY, "usage_hours_per_day": 16, "max_monthly_budget": 10_000, "top_n": 50}

        data_8 = api_client.post("/api/recommend", json=body_8).json()
        data_16 = api_client.post("/api/recommend", json=body_16).json()

        map_8 = {(r["provider"], r["instance_type"], r["region"]): r for r in data_8["recommendations"]}
        map_16 = {(r["provider"], r["instance_type"], r["region"]): r for r in data_16["recommendations"]}

        common = set(map_8) & set(map_16)
        assert len(common) > 0

        for key in common:
            assert map_16[key]["price_per_month_usd"] > map_8[key]["price_per_month_usd"]

    def test_filter_respects_min_vcpus(self, api_client):
        body = {**self.DEFAULT_BODY, "min_vcpus": 8}
        data = api_client.post("/api/recommend", json=body).json()
        for rec in data["recommendations"]:
            assert rec["vcpus"] >= 8

    def test_filter_respects_min_ram(self, api_client):
        body = {**self.DEFAULT_BODY, "min_ram_gb": 16}
        data = api_client.post("/api/recommend", json=body).json()
        for rec in data["recommendations"]:
            assert rec["ram_gb"] >= 16

    def test_filter_respects_os(self, api_client):
        body = {**self.DEFAULT_BODY, "os": "Windows"}
        data = api_client.post("/api/recommend", json=body).json()
        for rec in data["recommendations"]:
            assert rec["os"] == "Windows"

    def test_filter_respects_providers(self, api_client):
        body = {**self.DEFAULT_BODY, "providers": ["GCP"]}
        data = api_client.post("/api/recommend", json=body).json()
        for rec in data["recommendations"]:
            assert rec["provider"] == "GCP"

    def test_filter_respects_regions(self, api_client):
        body = {**self.DEFAULT_BODY, "providers": None, "regions": ["us-east-1"]}
        data = api_client.post("/api/recommend", json=body).json()
        for rec in data["recommendations"]:
            assert rec["region"] == "us-east-1"

    def test_top_n_limit(self, api_client):
        for n in [1, 3, 5]:
            body = {**self.DEFAULT_BODY, "top_n": n}
            data = api_client.post("/api/recommend", json=body).json()
            assert len(data["recommendations"]) <= n

    def test_impossible_filters_return_empty(self, api_client):
        body = {**self.DEFAULT_BODY, "min_vcpus": 9999, "min_ram_gb": 9999}
        data = api_client.post("/api/recommend", json=body).json()
        assert data["recommendations"] == []
        assert data["total_candidates"] == 0

    def test_stars_in_valid_range(self, api_client):
        data = api_client.post("/api/recommend", json=self.DEFAULT_BODY).json()
        for rec in data["recommendations"]:
            assert 1 <= rec["stars"] <= 5

    def test_ranks_sequential(self, api_client):
        data = api_client.post("/api/recommend", json=self.DEFAULT_BODY).json()
        ranks = [r["rank"] for r in data["recommendations"]]
        assert ranks == list(range(1, len(ranks) + 1))

    def test_budget_constrains_results(self, api_client):
        """With a tiny budget at 24h, very few or no instances should pass."""
        body = {**self.DEFAULT_BODY, "max_monthly_budget": 5, "usage_hours_per_day": 24}
        data = api_client.post("/api/recommend", json=body).json()
        for rec in data["recommendations"]:
            assert rec["price_per_month_usd"] <= 5


class TestExchangeRateEndpoint:

    def test_exchange_rate_returns_200(self, api_client):
        resp = api_client.get("/api/exchange-rate")
        assert resp.status_code == 200

    def test_exchange_rate_structure(self, api_client):
        data = api_client.get("/api/exchange-rate").json()
        assert "rate" in data
        assert isinstance(data["rate"], (int, float))
        assert data["rate"] > 0


class TestInstancesEndpoint:

    def test_list_instances(self, api_client):
        resp = api_client.get("/api/instances?limit=5")
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data, list)
        assert len(data) <= 5

    def test_filter_by_provider(self, api_client):
        data = api_client.get("/api/instances?provider=AWS&limit=10").json()
        for inst in data:
            assert inst["provider"] == "AWS"

    def test_filter_by_min_vcpus(self, api_client):
        data = api_client.get("/api/instances?min_vcpus=8&limit=10").json()
        for inst in data:
            assert inst["vcpus"] >= 8

    def test_instances_sorted_by_price(self, api_client):
        data = api_client.get("/api/instances?limit=20").json()
        prices = [d["price_per_hour_usd"] for d in data]
        assert prices == sorted(prices)


class TestModelInfoEndpoint:

    def test_model_info_returns_200(self, api_client):
        resp = api_client.get("/api/model-info")
        assert resp.status_code == 200
        data = resp.json()
        assert "models" in data
        assert isinstance(data["models"], list)

    def test_feature_importance_returns_200(self, api_client):
        resp = api_client.get("/api/feature-importance")
        assert resp.status_code == 200
        data = resp.json()
        assert "features" in data

    def test_value_distribution_returns_200(self, api_client):
        resp = api_client.get("/api/value-distribution")
        assert resp.status_code == 200
        data = resp.json()
        assert "distribution" in data
        assert "total" in data
