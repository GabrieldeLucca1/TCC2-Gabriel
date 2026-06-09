"""Orchestrate extract -> transform -> load to PostgreSQL."""

from __future__ import annotations

import logging

from sqlalchemy.orm import Session

from src.config import AWS_REGIONS, AZURE_REGIONS, GCP_API_KEY, GCP_REGIONS
from src.database.repository import (
    bulk_insert_instances,
    bulk_insert_final_version,
    create_extraction_run,
    delete_final_version_by_provider,
    delete_instances_by_provider,
    finish_extraction_run,
)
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


def run_etl(db: Session, providers: list[str] | None = None) -> dict[str, int]:
    """Run ETL for specified providers (or all). Returns {provider: count}."""
    targets = providers or list(EXTRACTORS.keys())
    results: dict[str, int] = {}

    for provider in targets:
        factory = EXTRACTORS.get(provider)
        if factory is None:
            logger.warning("Unknown provider: %s", provider)
            continue

        extractor = factory()

        run = create_extraction_run(db, provider)
        logger.info("ETL [%s]: extraction started (run_id=%d)", provider, run.id)

        try:
            raw = extractor.extract_all()
            clean = transform(raw)

            delete_instances_by_provider(db, provider)
            delete_final_version_by_provider(db, provider)
            count = bulk_insert_instances(db, clean, run.id)
            bulk_insert_final_version(db, clean, run.id)

            finish_extraction_run(db, run, instance_count=count)
            results[provider] = count
            logger.info("ETL [%s]: %d instances loaded", provider, count)

        except Exception as e:
            finish_extraction_run(db, run, instance_count=0, status="failed", error=str(e))
            logger.error("ETL [%s]: failed - %s", provider, e)
            results[provider] = 0

    return results
