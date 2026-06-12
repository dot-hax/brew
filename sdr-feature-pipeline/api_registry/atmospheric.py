"""Tropospheric path delay + surface boundary-layer baselines.

Feeds the ``T_troposphere`` and ``P_barometric`` components of the feature
vector.

Providers:
* ECMWF ERA5 / HRES        -> Zenith Total/Wet Delay, water vapor profile
* NOAA NWS station obs      -> surface temp, pressure, dewpoint, wind
* OpenWeatherMap One Call   -> ambient temp, pressure, humidity (fallback)
* IGRA radiosonde / COSMIC-2 RO -> vertical profile soundings
"""

from __future__ import annotations

from typing import Any

from .base import APIReading, BaseAPIClient, CompositeModule


class Era5Client(BaseAPIClient):
    """ECMWF ERA5 reanalysis: zenith tropospheric delay terms."""

    provider = "ECMWF ERA5 / HRES"
    source_id = "ecmwf_era5"
    endpoint = "https://cds.climate.copernicus.eu/api/v2/resources/reanalysis-era5-single-levels"
    requires_key = True

    def _mock_readings(self) -> list[APIReading]:
        ztd = 2.45 + self._diurnal(0.08) + self._jitter(0.02)  # meters
        zwd = 0.18 + self._diurnal(0.05, phase=0.7) + abs(self._jitter(0.01))
        iwv = 22.0 + self._diurnal(6.0, phase=0.7) + self._jitter(1.0)
        return [
            self._reading("zenith_total_delay", ztd, "m"),
            self._reading("zenith_wet_delay", zwd, "m"),
            self._reading("integrated_water_vapor", iwv, "kg/m2"),
        ]


class NwsStationClient(BaseAPIClient):
    """NOAA NWS surface station observations (weather.gov)."""

    provider = "NOAA NWS (weather.gov)"
    source_id = "nws_station_obs"
    endpoint = "https://api.weather.gov/stations/KMCI/observations/latest"

    def _parse(self, raw: Any) -> list[APIReading]:
        props = raw.get("properties", {}) if isinstance(raw, dict) else {}
        out: list[APIReading] = []
        temp = props.get("temperature", {}).get("value")
        pres = props.get("barometricPressure", {}).get("value")
        dew = props.get("dewpoint", {}).get("value")
        if temp is not None:
            out.append(self._reading("surface_temp", float(temp), "degC"))
        if pres is not None:
            out.append(self._reading("surface_pressure", float(pres) / 100.0, "hPa"))
        if dew is not None:
            out.append(self._reading("dewpoint", float(dew), "degC"))
        return out

    def _mock_readings(self) -> list[APIReading]:
        temp = 15.0 + self._diurnal(8.0, phase=-1.0) + self._jitter(0.8)
        pres = 1013.0 + self._diurnal(2.5) + self._jitter(0.7)
        dew = temp - (6.0 + abs(self._jitter(1.0)))
        return [
            self._reading("surface_temp", temp, "degC"),
            self._reading("surface_pressure", pres, "hPa"),
            self._reading("dewpoint", dew, "degC"),
        ]


class OpenWeatherMapClient(BaseAPIClient):
    """OpenWeatherMap One Call 3.0: low-overhead local thermal baseline."""

    provider = "OpenWeatherMap One Call 3.0"
    source_id = "openweathermap"
    endpoint = "https://api.openweathermap.org/data/3.0/onecall"
    requires_key = True

    def _request_params(self) -> dict[str, Any]:
        return {
            "lat": self.lat,
            "lon": self.lon,
            "appid": self.api_key or "",
            "units": "metric",
            "exclude": "minutely,hourly,daily,alerts",
        }

    def _parse(self, raw: Any) -> list[APIReading]:
        cur = raw.get("current", {}) if isinstance(raw, dict) else {}
        out: list[APIReading] = []
        if "temp" in cur:
            out.append(self._reading("owm_temp", float(cur["temp"]), "degC"))
        if "pressure" in cur:
            out.append(self._reading("barometric_pressure", float(cur["pressure"]), "hPa"))
        if "humidity" in cur:
            out.append(self._reading("relative_humidity", float(cur["humidity"]), "%"))
        return out

    def _mock_readings(self) -> list[APIReading]:
        temp = 16.0 + self._diurnal(7.0, phase=-1.0) + self._jitter(0.6)
        pres = 1012.0 + self._diurnal(2.0) + self._jitter(0.6)
        hum = 55.0 + self._diurnal(15.0, phase=2.0) + self._jitter(3.0)
        return [
            self._reading("owm_temp", temp, "degC"),
            self._reading("barometric_pressure", pres, "hPa"),
            self._reading("relative_humidity", max(1.0, min(100.0, hum)), "%"),
        ]


class RadiosondeClient(BaseAPIClient):
    """IGRA / COSMIC-2 vertical profile soundings (column refractivity)."""

    provider = "NOAA NCEI IGRA / UCAR COSMIC-2"
    source_id = "radiosonde_profile"
    endpoint = "https://www.ncei.noaa.gov/access/services/data/v1"

    def _mock_readings(self) -> list[APIReading]:
        # A single scalar summary of column refractivity gradient.
        n_gradient = -40.0 + self._diurnal(5.0) + self._jitter(2.0)  # N-units/km
        tropopause_km = 11.5 + self._jitter(0.3)
        return [
            self._reading("refractivity_gradient", n_gradient, "N/km"),
            self._reading("tropopause_height", tropopause_km, "km"),
        ]


class AtmosphericModule(CompositeModule):
    """Tropospheric delay + surface baseline providers."""

    name = "atmospheric"

    def __init__(self, **kw: Any) -> None:
        super().__init__(
            [
                Era5Client(**kw),
                NwsStationClient(**kw),
                OpenWeatherMapClient(**kw),
                RadiosondeClient(**kw),
            ]
        )


__all__ = [
    "Era5Client",
    "NwsStationClient",
    "OpenWeatherMapClient",
    "RadiosondeClient",
    "AtmosphericModule",
]
