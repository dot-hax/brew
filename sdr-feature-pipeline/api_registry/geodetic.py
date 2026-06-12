"""Local terrestrial / microseismic deflection and hyper-local mesonet.

Provides structural-noise features (microseismic shock, ground-skin thermal
expansion, solar irradiance) that the ML layer categorizes as hardware noise
rather than a location-signal shift.

Providers:
* USGS Earthquake Hazards / FDSN -> microseismic event magnitude, distance
* Synoptic Data (National Mesonet) -> solar irradiance, ground-skin temp
"""

from __future__ import annotations

from typing import Any

from .base import APIReading, BaseAPIClient, CompositeModule


class UsgsSeismicClient(BaseAPIClient):
    """USGS FDSN event service: recent local microseismic activity."""

    provider = "USGS Earthquake Hazards / FDSN"
    source_id = "usgs_fdsn"
    endpoint = "https://earthquake.usgs.gov/fdsnws/event/1/query"

    def _request_params(self) -> dict[str, Any]:
        return {
            "format": "geojson",
            "latitude": self.lat,
            "longitude": self.lon,
            "maxradiuskm": 250,
            "minmagnitude": 1.0,
            "orderby": "time",
            "limit": 1,
        }

    def _parse(self, raw: Any) -> list[APIReading]:
        feats = raw.get("features", []) if isinstance(raw, dict) else []
        if not feats:
            return [self._reading("seismic_magnitude", 0.0, "Mw")]
        props = feats[0].get("properties", {})
        mag = float(props.get("mag") or 0.0)
        return [self._reading("seismic_magnitude", mag, "Mw")]

    def _mock_readings(self) -> list[APIReading]:
        # Mostly background microseism; occasional small local event.
        mag = 0.0 if self._rng.random() > 0.15 else 1.5 + abs(self._jitter(0.5))
        dist = 0.0 if mag == 0.0 else 50.0 + abs(self._jitter(40.0))
        return [
            self._reading("seismic_magnitude", mag, "Mw"),
            self._reading("seismic_distance", dist, "km"),
        ]


class SynopticMesonetClient(BaseAPIClient):
    """Synoptic Data / National Mesonet hyper-local infrastructure arrays."""

    provider = "Synoptic Data (National Mesonet Program)"
    source_id = "synoptic_mesonet"
    endpoint = "https://api.synopticdata.com/v2/stations/latest"
    requires_key = True

    def _request_params(self) -> dict[str, Any]:
        return {
            "token": self.api_key or "",
            "radius": f"{self.lat},{self.lon},25",
            "vars": "solar_radiation,soil_temp",
            "limit": 1,
        }

    def _mock_readings(self) -> list[APIReading]:
        irradiance = max(0.0, self._diurnal(650.0, phase=-1.57) + 350.0 + self._jitter(20.0))
        ground_temp = 18.0 + self._diurnal(12.0, phase=-1.0) + self._jitter(1.0)
        return [
            self._reading("solar_irradiance", irradiance, "W/m2"),
            self._reading("ground_skin_temp", ground_temp, "degC"),
        ]


class GeodeticModule(CompositeModule):
    """Microseismic + mesonet structural-noise providers."""

    name = "geodetic"

    def __init__(self, **kw: Any) -> None:
        super().__init__([UsgsSeismicClient(**kw), SynopticMesonetClient(**kw)])


__all__ = [
    "UsgsSeismicClient",
    "SynopticMesonetClient",
    "GeodeticModule",
]
