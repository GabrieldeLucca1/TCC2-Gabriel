"""USD -> BRL exchange rate with cache."""

from __future__ import annotations

import logging
import time

import httpx

logger = logging.getLogger(__name__)

_CACHE: dict[str, tuple[float, float]] = {}
_CACHE_TTL = 3600

AWESOMEAPI_URL = "https://economia.awesomeapi.com.br/json/last/USD-BRL"


def get_usd_brl_rate() -> float:
    now = time.time()
    cached = _CACHE.get("USD-BRL")
    if cached and (now - cached[1]) < _CACHE_TTL:
        return cached[0]

    try:
        resp = httpx.get(AWESOMEAPI_URL, timeout=10)
        resp.raise_for_status()
        rate = float(resp.json()["USDBRL"]["bid"])
        _CACHE["USD-BRL"] = (rate, now)
        return rate
    except Exception as e:
        logger.warning("Failed to fetch USD-BRL rate: %s", e)
        return cached[0] if cached else 5.50
