"""Clear Air Turbulence (CAT) and wind-shear mechanics.

Feeds the ``EDR_turbulence`` component of the feature vector.

Providers:
* NOAA/NWS Aviation Weather Center GTG -> CAT probability, Eddy Dissipation Rate
* NCAR/UCAR RDA                         -> upper-air shear vectors, temp gradients
"""

from __future__ import annotations

from typing import Any

from .base import APIReading, BaseAPIClient, CompositeModule


class AwcGtgClient(BaseAPIClient):
    """Aviation Weather Center Graphical Turbulence Guidance (GTG)."""

    provider = "NOAA NWS AWC GTG"
    source_id = "awc_gtg"
    endpoint = "https://aviationweather.gov/api/data/gairmet"

    def _mock_readings(self) -> list[APIReading]:
        # EDR ~ m^(2/3)/s; light <0.1, moderate ~0.2-0.4, severe >0.5.
        edr = max(0.0, 0.12 + abs(self._diurnal(0.08)) + abs(self._jitter(0.03)))
        cat_prob = max(0.0, min(1.0, 0.2 + abs(self._jitter(0.08))))
        return [
            self._reading("eddy_dissipation_rate", edr, "m^2/3 s^-1", flight_level="FL340"),
            self._reading("cat_probability", cat_prob, "fraction", flight_level="FL340"),
        ]


class NcarShearClient(BaseAPIClient):
    """NCAR/UCAR RDA upper-air wind shear and horizontal temp gradients."""

    provider = "NCAR / UCAR Research Data Archive"
    source_id = "ncar_rda_shear"
    endpoint = "https://rda.ucar.edu/api/"
    requires_key = True

    def _mock_readings(self) -> list[APIReading]:
        shear = 0.012 + abs(self._diurnal(0.004)) + abs(self._jitter(0.002))  # 1/s
        temp_grad = 1.5 + self._jitter(0.4)  # K / 100km
        richardson = max(0.1, 1.2 + self._jitter(0.3))
        return [
            self._reading("vertical_wind_shear", shear, "1/s"),
            self._reading("horizontal_temp_gradient", temp_grad, "K/100km"),
            self._reading("richardson_number", richardson, "dimensionless"),
        ]


class AviationCatModule(CompositeModule):
    """CAT probability + EDR + shear providers."""

    name = "aviation_cat"

    def __init__(self, **kw: Any) -> None:
        super().__init__([AwcGtgClient(**kw), NcarShearClient(**kw)])


__all__ = ["AwcGtgClient", "NcarShearClient", "AviationCatModule"]
