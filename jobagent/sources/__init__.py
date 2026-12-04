"""Job sources. Each is isolated so one failing API cannot abort a run."""

from __future__ import annotations

import logging

from .adzuna import AdzunaSource
from .arbeitnow import ArbeitnowSource
from .base import HttpClient, JobSource, SourceUnavailable
from .bundesagentur import BundesagenturSource
from .company_boards import CompanyBoardsSource

log = logging.getLogger(__name__)

__all__ = [
    "AdzunaSource",
    "ArbeitnowSource",
    "BundesagenturSource",
    "CompanyBoardsSource",
    "HttpClient",
    "JobSource",
    "SourceUnavailable",
    "build_sources",
]


def build_sources(detail_cache=None) -> list[JobSource]:
    return [
        BundesagenturSource(detail_cache=detail_cache),
        ArbeitnowSource(),
        AdzunaSource(),
        CompanyBoardsSource(),
    ]
