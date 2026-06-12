"""Volcanic ash and suspended particulate matter.

Feeds the ``M_ash_loading`` component of the feature vector.

Providers:
* NOAA NESDIS VAAC / VOLCAT -> ash detection, mass loading, cloud-top height
* Copernicus CAMS           -> Aerosol Optical Depth, PM2.5 / PM10, sulfate
"""

from __future__ import annotations

from typing import Any

from .base import APIReading, BaseAPIClient, CompositeModule


class NesdisVolcatClient(BaseAPIClient):
    """NOAA NESDIS VAAC Volcanic Cloud Analysis Toolkit (VOLCAT)."""

    provider = "NOAA NESDIS VAAC / VOLCAT"
    source_id = "nesdis_volcat"
    endpoint = "https://volcano.ssec.wisc.edu/api/volcat"

    def _mock_readings(self) -> list[APIReading]:
        # Quiescent baseline: near-zero ash loading most of the time.
        ash_loading = max(0.0, self._jitter(0.05))  # g/m^2
        cloud_top = 0.0 if ash_loading < 0.02 else 6.0 + abs(self._jitter(2.0))
        return [
            self._reading("ash_mass_loading", ash_loading, "g/m2"),
            self._reading("ash_cloud_top", cloud_top, "km"),
        ]


class CamsAerosolClient(BaseAPIClient):
    """Copernicus Atmosphere Monitoring Service aerosol analysis."""

    provider = "Copernicus CAMS"
    source_id = "cams_aerosol"
    endpoint = "https://ads.atmosphere.copernicus.eu/api/v2"
    requires_key = True

    def _mock_readings(self) -> list[APIReading]:
        aod = max(0.0, 0.15 + abs(self._diurnal(0.05)) + abs(self._jitter(0.03)))
        pm25 = max(0.0, 8.0 + abs(self._jitter(3.0)))  # ug/m^3
        pm10 = pm25 + max(0.0, 6.0 + abs(self._jitter(3.0)))
        sulfate = max(0.0, 1.5 + abs(self._jitter(0.5)))
        return [
            self._reading("aerosol_optical_depth", aod, "dimensionless"),
            self._reading("pm2_5", pm25, "ug/m3"),
            self._reading("pm10", pm10, "ug/m3"),
            self._reading("volcanic_sulfate", sulfate, "ug/m3"),
        ]


class ParticulateModule(CompositeModule):
    """Volcanic ash + aerosol providers."""

    name = "particulate"

    def __init__(self, **kw: Any) -> None:
        super().__init__([NesdisVolcatClient(**kw), CamsAerosolClient(**kw)])


__all__ = ["NesdisVolcatClient", "CamsAerosolClient", "ParticulateModule"]
