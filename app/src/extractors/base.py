from __future__ import annotations

import abc
import logging
from typing import Iterator

logger = logging.getLogger(__name__)


class BaseExtractor(abc.ABC):
    """Interface for all cloud pricing extractors."""

    PROVIDER: str = ""

    @abc.abstractmethod
    def extract(self) -> Iterator[dict]:
        """Yield instance dicts ready for DB insertion."""

    def extract_all(self) -> list[dict]:
        instances = list(self.extract())
        logger.info("%s: %d instances extracted", self.PROVIDER, len(instances))
        return instances
