"""Space weather + magnetosphere + ionosphere data sources.

Feeds the ``B_space`` and ``TEC_ionosphere`` components of the feature vector.

Providers:
* NOAA SWPC Real-Time Solar Wind (RTSW)  -> IMF Bz, solar wind speed/density
* NOAA SWPC planetary K-index            -> Kp
* NOAA SWPC US-TEC                        -> ionospheric Total Electron Content
* NOAA SWPC GOES particle flux           -> electron/proton flux
* INTERMAGNET (nearest IMO)              -> ground magnetometer H/D/Z
* SuperMAG                               -> SML / SMR derived indices
"""

from __future__ import annotations

from typing import Any

from .base import APIReading, BaseAPIClient, CompositeModule


class NoaaRtswClient(BaseAPIClient):
    """Real-Time Solar Wind: IMF Bz vector, bulk speed and density."""

    provider = "NOAA SWPC Real-Time Solar Wind (SOLAR-1 / DSCOVR)"
    source_id = "noaa_swpc_rtsw"
    endpoint = "https://services.swpc.noaa.gov/products/solar-wind/mag-1-day.json"

    def _parse(self, raw: Any) -> list[APIReading]:
        # SWPC products are column-major: row[0] is the header.
        rows = raw[1:] if isinstance(raw, list) and len(raw) > 1 else []
        if not rows:
            return []
        header, last = raw[0], rows[-1]
        idx = {name: i for i, name in enumerate(header)}
        bz = float(last[idx["bz_gsm"]])
        bt = float(last[idx["bt"]])
        return [
            self._reading("imf_bz", bz, "nT"),
            self._reading("imf_bt", bt, "nT"),
        ]

    def _mock_readings(self) -> list[APIReading]:
        bz = self._diurnal(4.0, phase=1.1) + self._jitter(1.5)
        bt = abs(bz) + 3.0 + abs(self._jitter(1.0))
        speed = 420.0 + self._diurnal(60.0) + self._jitter(15.0)
        density = 5.0 + abs(self._jitter(1.2))
        return [
            self._reading("imf_bz", bz, "nT"),
            self._reading("imf_bt", bt, "nT"),
            self._reading("solar_wind_speed", speed, "km/s"),
            self._reading("solar_wind_density", density, "p/cc"),
        ]


class NoaaKpClient(BaseAPIClient):
    """Planetary K-index (global geomagnetic activity, 0-9)."""

    provider = "NOAA SWPC Planetary K-index"
    source_id = "noaa_swpc_kp"
    endpoint = "https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json"

    def _parse(self, raw: Any) -> list[APIReading]:
        rows = raw[1:] if isinstance(raw, list) and len(raw) > 1 else []
        if not rows:
            return []
        kp = float(rows[-1][1])
        return [self._reading("kp_index", kp, "index")]

    def _mock_readings(self) -> list[APIReading]:
        kp = max(0.0, min(9.0, 2.0 + self._diurnal(1.5) + abs(self._jitter(0.6))))
        return [self._reading("kp_index", kp, "index")]


class NoaaUstecClient(BaseAPIClient):
    """US Total Electron Content map sampled at the ground-station cell."""

    provider = "NOAA SWPC US-TEC"
    source_id = "noaa_swpc_ustec"
    endpoint = "https://services.swpc.noaa.gov/json/ustec/ustec_high_cadence.json"

    def _mock_readings(self) -> list[APIReading]:
        # vTEC peaks mid-afternoon local; baseline ~15 TECU.
        tec = 18.0 + self._diurnal(12.0, phase=-1.2) + self._jitter(1.5)
        tec = max(2.0, tec)
        s4 = max(0.0, 0.15 + self._jitter(0.05))
        return [
            self._reading("tec", tec, "TECU"),
            self._reading("scintillation_s4", s4, "index"),
        ]


class NoaaGoesFluxClient(BaseAPIClient):
    """GOES electron/proton flux for ionospheric charging events."""

    provider = "NOAA SWPC GOES Particle Flux"
    source_id = "noaa_swpc_goes_flux"
    endpoint = "https://services.swpc.noaa.gov/json/goes/primary/integral-electrons-1-day.json"

    def _mock_readings(self) -> list[APIReading]:
        electron = 1.0e3 * (1.0 + abs(self._jitter(0.4)))
        proton = 1.0e0 * (1.0 + abs(self._jitter(0.3)))
        return [
            self._reading("goes_electron_flux", electron, "e/cm2/s/sr"),
            self._reading("goes_proton_flux", proton, "p/cm2/s/sr"),
        ]


class IntermagnetClient(BaseAPIClient):
    """Nearest INTERMAGNET observatory ground magnetometer components."""

    provider = "INTERMAGNET / Geomagnetic Information Nodes"
    source_id = "intermagnet_imo"
    endpoint = "https://imag-data.bgs.ac.uk/GIN_V1/GINServices"
    requires_key = True

    def _mock_readings(self) -> list[APIReading]:
        h = 21_000.0 + self._diurnal(40.0) + self._jitter(8.0)
        d = self._diurnal(0.05) + self._jitter(0.01)
        z = 47_000.0 + self._diurnal(30.0) + self._jitter(6.0)
        return [
            self._reading("mag_h", h, "nT", observatory="NEAREST_IMO"),
            self._reading("mag_d", d, "deg", observatory="NEAREST_IMO"),
            self._reading("mag_z", z, "nT", observatory="NEAREST_IMO"),
        ]


class SuperMagClient(BaseAPIClient):
    """SuperMAG derived electrojet (SML) and ring-current (SMR) indices."""

    provider = "SuperMAG"
    source_id = "supermag"
    endpoint = "https://supermag.jhuapl.edu/services/data-api/"
    requires_key = True

    def _mock_readings(self) -> list[APIReading]:
        sml = -120.0 + self._diurnal(80.0) + self._jitter(20.0)
        smr = -8.0 + self._diurnal(6.0) + self._jitter(3.0)
        return [
            self._reading("sml_index", sml, "nT"),
            self._reading("smr_index", smr, "nT"),
        ]


class SpaceWeatherModule(CompositeModule):
    """All space-weather / magnetosphere / ionosphere providers."""

    name = "space_weather"

    def __init__(self, **kw: Any) -> None:
        super().__init__(
            [
                NoaaRtswClient(**kw),
                NoaaKpClient(**kw),
                NoaaUstecClient(**kw),
                NoaaGoesFluxClient(**kw),
                IntermagnetClient(**kw),
                SuperMagClient(**kw),
            ]
        )


__all__ = [
    "NoaaRtswClient",
    "NoaaKpClient",
    "NoaaUstecClient",
    "NoaaGoesFluxClient",
    "IntermagnetClient",
    "SuperMagClient",
    "SpaceWeatherModule",
]
