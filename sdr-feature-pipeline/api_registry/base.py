"""Core abstractions shared by every API Registry module.

Every external data source is wrapped in a small async client that subclasses
:class:`BaseAPIClient`. Each client knows:

* the canonical endpoint it would hit in production (``endpoint``),
* how to parse a successful response into normalized :class:`APIReading` rows,
* how to synthesize physically-plausible mock data when the network or an API
  key is unavailable (``_mock_readings``).

The mock fallback is what lets the whole pipeline run end-to-end on a laptop
with no credentials. Wiring in a live source is a matter of filling in
``_parse`` and removing the fallback.
"""

from __future__ import annotations

import abc
import asyncio
import math
import random
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

try:
    import aiohttp
except ImportError:  # pragma: no cover - aiohttp is an optional runtime dep
    aiohttp = None  # type: ignore[assignment]


@dataclass(slots=True)
class APIReading:
    """A single normalized scalar observation from an external source.

    Attributes:
        source: Short client identifier (e.g. ``"noaa_swpc_rtsw"``).
        name: Canonical feature name (e.g. ``"imf_bz"``, ``"tec"``).
        value: Numeric value in ``unit``.
        unit: Physical unit string (e.g. ``"nT"``, ``"TECU"``).
        timestamp: POSIX seconds (UTC) the observation is valid for.
        mock: True when the value was synthesized rather than fetched live.
        meta: Free-form provenance (station id, lat/lon, model run, ...).
    """

    source: str
    name: str
    value: float
    unit: str
    timestamp: float = field(default_factory=time.time)
    mock: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


class BaseAPIClient(abc.ABC):
    """Async client base class for a single external data source."""

    #: Human readable provider name, e.g. "NOAA SWPC Real-Time Solar Wind".
    provider: str = "unknown-provider"
    #: Stable machine identifier used as ``APIReading.source``.
    source_id: str = "unknown-source"
    #: Canonical production endpoint (documentation only for mock clients).
    endpoint: str = ""
    #: Whether this source requires an API key/token.
    requires_key: bool = False

    def __init__(
        self,
        *,
        lat: float = 38.0,
        lon: float = -97.0,
        api_key: str | None = None,
        timeout_s: float = 10.0,
        force_mock: bool = True,
        seed: int | None = None,
    ) -> None:
        self.lat = lat
        self.lon = lon
        self.api_key = api_key
        self.timeout_s = timeout_s
        # Default to mock so the registry is runnable out of the box. Flip to
        # False per-client once a real ``_parse`` implementation exists.
        self.force_mock = force_mock
        self._rng = random.Random(seed)

    # -- public API ---------------------------------------------------------
    async def poll(self, session: "aiohttp.ClientSession | None" = None) -> list[APIReading]:
        """Return the current normalized readings for this source.

        Attempts a live fetch unless ``force_mock`` is set or the network is
        unavailable; always falls back to synthetic data so callers never have
        to special-case an offline source.
        """
        if self.force_mock or aiohttp is None or not self.endpoint:
            return self._mock_readings()
        try:
            owns_session = session is None
            session = session or aiohttp.ClientSession()
            try:
                raw = await self._fetch_raw(session)
                readings = self._parse(raw)
                return readings or self._mock_readings()
            finally:
                if owns_session:
                    await session.close()
        except Exception:
            # Network error, auth failure, schema drift -> degrade gracefully.
            return self._mock_readings()

    # -- live fetch path ----------------------------------------------------
    async def _fetch_raw(self, session: "aiohttp.ClientSession") -> Any:
        params = self._request_params()
        headers = self._request_headers()
        timeout = aiohttp.ClientTimeout(total=self.timeout_s)
        async with session.get(
            self.endpoint, params=params, headers=headers, timeout=timeout
        ) as resp:
            resp.raise_for_status()
            ctype = resp.headers.get("Content-Type", "")
            if "json" in ctype:
                return await resp.json()
            return await resp.text()

    def _request_params(self) -> dict[str, Any]:
        return {}

    def _request_headers(self) -> dict[str, str]:
        return {"User-Agent": "sdr-feature-pipeline/0.1 (api-registry)"}

    def _parse(self, raw: Any) -> list[APIReading]:  # pragma: no cover - stub
        """Parse a live response into readings. Override per source."""
        raise NotImplementedError(
            f"{type(self).__name__}._parse is a stub; running in mock mode."
        )

    # -- mock fallback ------------------------------------------------------
    @abc.abstractmethod
    def _mock_readings(self) -> list[APIReading]:
        """Synthesize physically-plausible readings for offline operation."""

    # -- helpers for subclasses --------------------------------------------
    def _diurnal(self, amplitude: float, *, phase: float = 0.0) -> float:
        """A smooth daily sinusoid in [-amplitude, amplitude]."""
        frac = (time.time() % 86_400) / 86_400.0
        return amplitude * math.sin(2 * math.pi * frac + phase)

    def _jitter(self, scale: float) -> float:
        return self._rng.gauss(0.0, scale)

    def _reading(self, name: str, value: float, unit: str, **meta: Any) -> APIReading:
        return APIReading(
            source=self.source_id,
            name=name,
            value=float(value),
            unit=unit,
            mock=True,
            meta=meta,
        )


class CompositeModule:
    """Groups several :class:`BaseAPIClient` instances into one logical module.

    Each ``api_registry`` file exposes one ``CompositeModule`` subclass so the
    feature compiler can treat "space weather", "atmospheric", etc. as single
    pollable units regardless of how many underlying providers they fan out to.
    """

    #: Short name used in logs and the feature provenance map.
    name: str = "module"

    def __init__(self, clients: Sequence[BaseAPIClient]) -> None:
        self.clients = list(clients)

    async def poll(self, session: "aiohttp.ClientSession | None" = None) -> list[APIReading]:
        results = await asyncio.gather(
            *(c.poll(session) for c in self.clients), return_exceptions=True
        )
        readings: list[APIReading] = []
        for r in results:
            if isinstance(r, Exception):
                continue
            readings.extend(r)
        return readings
