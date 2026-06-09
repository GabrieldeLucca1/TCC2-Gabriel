"""Shared fixtures for the test suite.

Provides:
- sample_df: a realistic DataFrame of cloud instances for unit tests
- db_session: a SQLite in-memory session for integration tests
- api_client: a FastAPI TestClient wired to the in-memory DB
"""

from __future__ import annotations

import os
from typing import Generator

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from src.database.connection import Base, get_db  # noqa: E402
from src.database.models import CloudInstance  # noqa: E402


def _make_instances() -> list[dict]:
    """Generate deterministic test instances across 3 providers."""
    rng = np.random.RandomState(42)
    rows: list[dict] = []
    idx = 1

    configs = [
        ("AWS", "us-east-1", "Linux"),
        ("AWS", "us-west-2", "Linux"),
        ("AWS", "sa-east-1", "Windows"),
        ("Azure", "eastus", "Linux"),
        ("Azure", "brazilsouth", "Linux"),
        ("Azure", "westeurope", "Windows"),
        ("GCP", "us-central1", "Linux"),
        ("GCP", "southamerica-east1", "Linux"),
        ("GCP", "europe-west1", "Windows"),
    ]

    instance_types = {
        "AWS": ["m5.large", "m5.xlarge", "m5.2xlarge", "c5.large", "c5.xlarge",
                "r5.large", "r5.xlarge", "t3.medium", "t3.large", "t3.xlarge"],
        "Azure": ["Standard_D2s_v3", "Standard_D4s_v3", "Standard_D8s_v3",
                  "Standard_E2s_v3", "Standard_E4s_v3", "Standard_B2s",
                  "Standard_B4ms", "Standard_F2s_v2", "Standard_F4s_v2", "Standard_D11_v2"],
        "GCP": ["n1-standard-2", "n1-standard-4", "n1-standard-8",
                "n1-highmem-2", "n1-highmem-4", "e2-medium", "e2-standard-2",
                "e2-standard-4", "n2-standard-2", "n2-standard-4"],
    }

    for provider, region, os_type in configs:
        for itype in instance_types[provider]:
            vcpus = rng.choice([2, 4, 8, 16, 32])
            ram = vcpus * rng.choice([2.0, 4.0, 8.0])
            base_price = 0.01 * vcpus + 0.005 * ram + rng.uniform(0, 0.05)
            if os_type == "Windows":
                base_price *= 1.3
            if "sa-east-1" in region or "brazil" in region or "southamerica" in region:
                base_price *= 1.15

            price_hour = round(base_price, 4)
            price_month = round(price_hour * 730, 2)

            rows.append({
                "id": idx,
                "provider": provider,
                "instance_type": itype,
                "vcpus": int(vcpus),
                "ram_gb": float(ram),
                "region": region,
                "os": os_type,
                "price_per_hour_usd": price_hour,
                "price_per_month_usd": price_month,
                "price_type": "on_demand",
                "gpu_count": 0,
                "gpu_model": None,
                "category": "general_purpose",
                "instance_family": itype.split(".")[0] if "." in itype else itype.split("_")[0],
                "architecture": "x86_64",
                "network_performance": "Up to 10 Gbps",
                "cost_per_vcpu_hour": round(price_hour / vcpus, 6),
                "cost_per_gb_ram_hour": round(price_hour / ram, 6),
                "ram_per_vcpu": round(ram / vcpus, 2),
                "cluster_id": rng.randint(0, 5),
                "pca_x": round(rng.uniform(-3, 3), 4),
                "pca_y": round(rng.uniform(-3, 3), 4),
                "value_ratio": round(rng.uniform(0.7, 1.5), 4),
                "value_label": rng.choice(["Excelente valor", "Bom valor", "Preco justo", "Caro"]),
                "anomaly_score": round(rng.uniform(-0.3, 0.3), 4),
                "is_deal": bool(rng.random() < 0.1),
            })
            idx += 1

    return rows


INSTANCE_DICTS = _make_instances()


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """A realistic DataFrame for unit testing ML/recommender logic."""
    return pd.DataFrame(INSTANCE_DICTS)


@pytest.fixture
def sample_df_linux(sample_df: pd.DataFrame) -> pd.DataFrame:
    return sample_df[sample_df["os"] == "Linux"].copy()


@pytest.fixture(scope="session")
def engine():
    eng = create_engine(
        "sqlite:///:memory:",
        echo=False,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(eng)
    return eng


@pytest.fixture
def db_session(engine) -> Generator[Session, None, None]:
    """Transactional in-memory DB session; rolls back after each test."""
    connection = engine.connect()
    transaction = connection.begin()
    session = sessionmaker(bind=connection)()

    for row in INSTANCE_DICTS:
        clean = {k: v for k, v in row.items() if k != "id"}
        session.add(CloudInstance(**clean))
    session.commit()

    yield session

    session.close()
    transaction.rollback()
    connection.close()


@pytest.fixture
def api_client(db_session):
    """FastAPI TestClient using the in-memory DB session."""
    from fastapi.testclient import TestClient
    from src.api.app import app

    def _override_db():
        try:
            yield db_session
        finally:
            pass

    app.dependency_overrides[get_db] = _override_db
    client = TestClient(app)
    yield client
    app.dependency_overrides.clear()
