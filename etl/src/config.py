from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ETL_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = ETL_DIR.parent

load_dotenv(REPO_ROOT / ".env")

GCP_API_KEY: str = os.getenv("GCP_API_KEY", "")

AWS_REGIONS: list[str] = ["us-east-1", "us-west-2", "eu-west-1", "sa-east-1"]

AZURE_REGIONS: list[str] = ["eastus", "westus2", "westeurope", "brazilsouth"]

GCP_REGIONS: list[str] = [
    "us-east1",
    "us-central1",
    "europe-west1",
    "southamerica-east1",
]

DEFAULT_DATA_CSV = REPO_ROOT / "data" / "cloud_instances_training_data.csv"
