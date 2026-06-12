"""Environmental noise orchestration + visualization demo.

End-to-end mock of the Python ML service's data-ingest side:

1. Async-poll the NOAA SWPC stream for the current Kp-Index / IMF Bz vector.
2. Query OpenWeatherMap for local barometric pressure and humidity.
3. Map these external variables into a pandas DataFrame alongside a dummy
   high-frequency NumPy array simulating the SDR I/Q signal stream.
4. Plot the "Environmental Noise Interference Potential" over time (Matplotlib).

Runs fully offline (all registry clients default to mock mode). Provide real
credentials and pass ``force_mock=False`` to the clients to go live.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")  # headless-safe; remove for interactive backends
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from api_registry.atmospheric import OpenWeatherMapClient
from api_registry.base import APIReading
from api_registry.space_weather import NoaaKpClient, NoaaRtswClient


@dataclass(slots=True)
class EnvSnapshot:
    """A single timestep of external environmental drivers."""

    kp_index: float
    imf_bz: float
    barometric_pressure: float
    relative_humidity: float


def _pick(readings: list[APIReading], name: str, default: float = float("nan")) -> float:
    for r in readings:
        if r.name == name:
            return r.value
    return default


async def poll_environment(
    *, lat: float, lon: float, api_key: str | None, force_mock: bool
) -> EnvSnapshot:
    """Concurrently poll SWPC (Kp + IMF Bz) and OpenWeatherMap (P + RH)."""
    kp_client = NoaaKpClient(force_mock=force_mock)
    rtsw_client = NoaaRtswClient(force_mock=force_mock)
    owm_client = OpenWeatherMapClient(
        lat=lat, lon=lon, api_key=api_key, force_mock=force_mock or not api_key
    )

    kp_r, rtsw_r, owm_r = await asyncio.gather(
        kp_client.poll(), rtsw_client.poll(), owm_client.poll()
    )
    return EnvSnapshot(
        kp_index=_pick(kp_r, "kp_index", 2.0),
        imf_bz=_pick(rtsw_r, "imf_bz", 0.0),
        barometric_pressure=_pick(owm_r, "barometric_pressure", 1013.0),
        relative_humidity=_pick(owm_r, "relative_humidity", 50.0),
    )


def simulate_sdr_iq(n_samples: int, *, rng: np.random.Generator) -> np.ndarray:
    """Dummy high-frequency complex I/Q array standing in for the SDR stream."""
    t = np.linspace(0, 1, n_samples, endpoint=False)
    carrier = np.exp(2j * np.pi * 50.0 * t)
    noise = rng.normal(0, 0.3, n_samples) + 1j * rng.normal(0, 0.3, n_samples)
    return carrier + noise


def noise_interference_potential(snap: EnvSnapshot, iq_rms: float) -> float:
    """Heuristic scalar combining external drivers with SDR noise floor.

    Higher Kp, larger |Bz| southward, lower pressure, and higher humidity all
    raise the modeled interference potential. This is a stand-in for the ML
    model's learned correction weighting.
    """
    geomag = 0.35 * snap.kp_index + 0.20 * max(0.0, -snap.imf_bz)
    tropo = 0.15 * (1015.0 - snap.barometric_pressure) + 0.01 * snap.relative_humidity
    return float(geomag + tropo + 2.0 * iq_rms)


async def build_timeseries(
    steps: int, *, lat: float, lon: float, api_key: str | None, force_mock: bool
) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows: list[dict[str, float]] = []
    for step in range(steps):
        snap = await poll_environment(
            lat=lat, lon=lon, api_key=api_key, force_mock=force_mock
        )
        iq = simulate_sdr_iq(4096, rng=rng)
        iq_rms = float(np.sqrt(np.mean(np.abs(iq) ** 2)) - 1.0)  # excess over carrier
        rows.append(
            {
                "step": step,
                "kp_index": snap.kp_index,
                "imf_bz": snap.imf_bz,
                "barometric_pressure": snap.barometric_pressure,
                "relative_humidity": snap.relative_humidity,
                "sdr_iq_rms": iq_rms,
                "noise_interference_potential": noise_interference_potential(snap, iq_rms),
            }
        )
    return pd.DataFrame(rows).set_index("step")


def plot_interference(df: pd.DataFrame, out_path: str) -> str:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    ax1.plot(df.index, df["noise_interference_potential"], color="crimson", lw=2,
             marker="o", ms=3, label="Interference Potential")
    ax1.fill_between(df.index, df["noise_interference_potential"], alpha=0.15, color="crimson")
    ax1.set_ylabel("ENIP (a.u.)")
    ax1.set_title("Environmental Noise Interference Potential over Time")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left")

    ax2.plot(df.index, df["kp_index"], label="Kp index", color="darkorange")
    ax2.plot(df.index, df["imf_bz"], label="IMF Bz (nT)", color="steelblue")
    ax2.plot(df.index, df["relative_humidity"] / 10.0, label="RH /10 (%)", color="seagreen")
    ax2.set_xlabel("Time step")
    ax2.set_ylabel("Drivers")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", ncol=3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


async def main_async(args: argparse.Namespace) -> None:
    df = await build_timeseries(
        args.steps,
        lat=args.lat,
        lon=args.lon,
        api_key=args.api_key,
        force_mock=not args.live,
    )
    pd.set_option("display.width", 160)
    print(df.round(3).to_string())
    out = plot_interference(df, args.out)
    print(f"\nSaved plot -> {out}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=30, help="number of timesteps")
    p.add_argument("--lat", type=float, default=38.0)
    p.add_argument("--lon", type=float, default=-97.0)
    p.add_argument("--api-key", default=None, help="OpenWeatherMap API key (optional)")
    p.add_argument("--live", action="store_true", help="attempt live API calls")
    p.add_argument("--out", default="enip_timeseries.png", help="output plot path")
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
