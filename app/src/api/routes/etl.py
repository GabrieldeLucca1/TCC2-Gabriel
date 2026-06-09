"""Routes for triggering ETL runs."""

from typing import List, Optional

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from src.api.schemas import ETLRunRequest, ETLRunResponse
from src.database.connection import SessionLocal, get_db
from src.etl.pipeline import run_etl

router = APIRouter(prefix="/api", tags=["etl"])


def _run_etl_background(providers: Optional[List[str]]) -> None:
    db = SessionLocal()
    try:
        run_etl(db, providers=providers)
    finally:
        db.close()


@router.post("/etl/run", response_model=ETLRunResponse)
def trigger_etl(
    req: ETLRunRequest,
    db: Session = Depends(get_db),
):
    results = run_etl(db, providers=req.providers)
    return ETLRunResponse(results=results, total=sum(results.values()))
