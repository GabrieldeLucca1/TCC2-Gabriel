"""FastAPI application entry point."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import etl, instances, ml, recommendations, clusters, similar, prediction, ranking, compare
from src.api.schemas import ExchangeRateResponse
from src.currency import get_usd_brl_rate
from src.database.connection import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Cloud Calculator API",
    description="Calculadora inteligente de instancias cloud com ML",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3002",
        "http://127.0.0.1:3002",
    ],
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(1[6-9]|2\d|3[0-1])\.\d+\.\d+):30\d{2}",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(instances.router)
app.include_router(recommendations.router)
app.include_router(ml.router)
app.include_router(etl.router)
app.include_router(clusters.router)
app.include_router(similar.router)
app.include_router(prediction.router)
app.include_router(ranking.router)
app.include_router(compare.router)


@app.get("/api/exchange-rate", response_model=ExchangeRateResponse)
def exchange_rate():
    return ExchangeRateResponse(rate=get_usd_brl_rate())


@app.get("/health")
def health():
    return {"status": "ok"}
