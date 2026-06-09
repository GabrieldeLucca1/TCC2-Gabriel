"""Orquestra extração → transformação → CSV unificado (sem banco de dados)."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.config import AWS_REGIONS, AZURE_REGIONS, DEFAULT_DATA_CSV, GCP_API_KEY, GCP_REGIONS
from src.etl.transform import transform
from src.extractors.aws import AWSExtractor
from src.extractors.azure import AzureExtractor
from src.extractors.gcp import GCPExtractor

logger = logging.getLogger(__name__)

EXTRACTORS = {
    "AWS": lambda: AWSExtractor(regions=AWS_REGIONS),
    "Azure": lambda: AzureExtractor(regions=AZURE_REGIONS),
    "GCP": lambda: GCPExtractor(GCP_API_KEY, regions=GCP_REGIONS),
}


def run_etl_csv(
    providers: list[str] | None = None,
    output_path: Path | None = None,
    merge_existing: bool = True,
) -> dict[str, int]:
    """Extrai provedores, transforma e grava o dataset unificado em CSV."""
    targets = providers or list(EXTRACTORS.keys())
    output_path = output_path or DEFAULT_DATA_CSV
    output_path.parent.mkdir(parents=True, exist_ok=True)

    existing = pd.DataFrame()
    if merge_existing and output_path.exists():
        existing = pd.read_csv(output_path, low_memory=False)

    new_rows: list[dict] = []
    results: dict[str, int] = {}

    for provider in targets:
        factory = EXTRACTORS.get(provider)
        if factory is None:
            logger.warning("Provedor desconhecido: %s", provider)
            continue

        if provider == "GCP" and not GCP_API_KEY:
            logger.error("GCP_API_KEY não configurada — pulando GCP")
            results[provider] = 0
            continue

        extractor = factory()
        logger.info("ETL [%s]: iniciando extração", provider)

        try:
            raw = extractor.extract_all()
            clean = transform(raw)
            new_rows.extend(clean)
            results[provider] = len(clean)
            logger.info("ETL [%s]: %d instâncias extraídas", provider, len(clean))
        except Exception as exc:
            logger.error("ETL [%s]: falhou — %s", provider, exc)
            results[provider] = 0

    if not new_rows and existing.empty:
        raise RuntimeError("Nenhum dado extraído. Verifique conexão e variáveis de ambiente.")

    df_new = pd.DataFrame(new_rows)

    if not existing.empty and merge_existing and targets != list(EXTRACTORS.keys()):
        keep = existing[~existing["provider"].isin(targets)].copy()
        merged = pd.concat([keep, df_new], ignore_index=True)
    elif not existing.empty and merge_existing:
        merged = df_new
    else:
        merged = df_new if not df_new.empty else existing

    if "id" not in merged.columns:
        merged.insert(0, "id", range(1, len(merged) + 1))
    else:
        merged["id"] = range(1, len(merged) + 1)

    merged.to_csv(output_path, index=False)
    logger.info("Dataset salvo em %s (%d registros)", output_path, len(merged))
    return results
