from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Garante que o .env da raiz do projeto seja carregado
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATABASE_URL: str = os.getenv(
    "DATABASE_URL",
    "postgresql://calculator:calculator123@localhost:5432/cloud_calculator",
)

GCP_API_KEY: str = os.getenv("GCP_API_KEY", "")

AWS_REGIONS: list[str] = ["us-east-1", "us-west-2", "eu-west-1", "sa-east-1"]

AZURE_REGIONS: list[str] = ["eastus", "westus2", "westeurope", "brazilsouth"]

GCP_REGIONS: list[str] = [
    "us-east1",
    "us-central1",
    "europe-west1",
    "southamerica-east1",
]