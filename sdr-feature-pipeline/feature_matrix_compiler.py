r"""Feature matrix compiler.

Async-polls all five :mod:`api_registry` modules, runs a (mock)
matrix-normalization step, and exports a unified time-series array whose rows
are the environmental feature vector::

    X = [B_space, TEC_ionosphere, T_troposphere, EDR_turbulence,
         M_ash_loading, P_barometric]

This is the parallel data stream that gets cross-referenced against the SDR
I/Q stream inside the Go ML correction layer. The compiler itself is abstract:
subclasses define how raw ``APIReading`` rows map onto the canonical feature
axes and how normalization is performed.
"""

from __future__ import annotations

import abc
import asyncio
import time
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

try:
    import aiohttp
except ImportError:  # pragma: no cover
    aiohttp = None  # type: ignore[assignment]

from api_registry import build_registry
from api_registry.base import APIReading, CompositeModule

#: Canonical ordering of the exported feature vector X.
FEATURE_AXES: tuple[str, ...] = (
    "B_space",          # nT      - magnetospheric / IMF Bz driver
    "TEC_ionosphere",   # TECU    - ionospheric total electron content
    "T_troposphere",    # m       - tropospheric (zenith) path delay proxy
    "EDR_turbulence",   # m^2/3/s - clear-air turbulence eddy dissipation rate
    "M_ash_loading",    # g/m^2   - volcanic ash mass loading
    "P_barometric",     # hPa     - surface barometric pressure
)


@dataclass(slots=True)
class FeatureSample:
    """One timestamped feature vector plus its raw provenance."""

    timestamp: float
    vector: np.ndarray  # shape (len(FEATURE_AXES),)
    raw: list[APIReading] = field(default_factory=list)

    def as_dict(self) -> dict[str, float]:
        return {axis: float(v) for axis, v in zip(FEATURE_AXES, self.vector)}


class AbstractFeatureMatrixCompiler(abc.ABC):
    """Abstract base for assembling the unified environmental feature matrix.

    Lifecycle per sample:
        1. ``poll_all()``     -> gather raw readings from every module.
        2. ``map_features()`` -> reduce readings onto ``FEATURE_AXES``.
        3. ``normalize()``    -> mock matrix-normalization step.
        4. accumulate into the running time-series buffer.
    """

    axes: tuple[str, ...] = FEATURE_AXES

    def __init__(self, modules: Sequence[CompositeModule]) -> None:
        self.modules = list(modules)
        self._buffer: list[FeatureSample] = []

    # -- step 1: polling ----------------------------------------------------
    async def poll_all(self, session: "aiohttp.ClientSession | None" = None) -> list[APIReading]:
        results = await asyncio.gather(
            *(m.poll(session) for m in self.modules), return_exceptions=True
        )
        readings: list[APIReading] = []
        for r in results:
            if isinstance(r, Exception):
                continue
            readings.extend(r)
        return readings

    # -- step 2: feature mapping (subclass responsibility) ------------------
    @abc.abstractmethod
    def map_features(self, readings: Iterable[APIReading]) -> np.ndarray:
        """Reduce raw readings into a vector aligned with :attr:`axes`."""

    # -- step 3: normalization (subclass responsibility) --------------------
    @abc.abstractmethod
    def normalize(self, matrix: np.ndarray) -> np.ndarray:
        """Apply the matrix-normalization step over the time-series buffer."""

    # -- orchestration ------------------------------------------------------
    async def compile_once(
        self, session: "aiohttp.ClientSession | None" = None
    ) -> FeatureSample:
        readings = await self.poll_all(session)
        vector = self.map_features(readings)
        sample = FeatureSample(timestamp=time.time(), vector=vector, raw=readings)
        self._buffer.append(sample)
        return sample

    async def compile_series(
        self, n: int = 10, interval_s: float = 0.0
    ) -> np.ndarray:
        """Compile ``n`` samples and return the normalized (n, len(axes)) array."""
        session = None
        if aiohttp is not None and not all(self._all_mock()):
            session = aiohttp.ClientSession()
        try:
            for i in range(n):
                await self.compile_once(session)
                if interval_s and i < n - 1:
                    await asyncio.sleep(interval_s)
        finally:
            if session is not None:
                await session.close()
        return self.export()

    # -- export -------------------------------------------------------------
    def export(self) -> np.ndarray:
        if not self._buffer:
            return np.empty((0, len(self.axes)))
        raw_matrix = np.vstack([s.vector for s in self._buffer])
        return self.normalize(raw_matrix)

    @property
    def timestamps(self) -> np.ndarray:
        return np.array([s.timestamp for s in self._buffer])

    @property
    def samples(self) -> list[FeatureSample]:
        return list(self._buffer)

    def _all_mock(self) -> list[bool]:
        return [getattr(c, "force_mock", True) for m in self.modules for c in m.clients]


class MockFeatureMatrixCompiler(AbstractFeatureMatrixCompiler):
    """Reference implementation used by the demo/orchestration script.

    * ``map_features``: averages all readings whose ``name`` belongs to a known
      axis bucket; missing axes fall back to NaN-safe zeros.
    * ``normalize``: per-column z-score (mock matrix-normalization), guarding
      against zero-variance columns.
    """

    #: Maps raw reading names onto the canonical feature axis they feed.
    AXIS_SOURCES: dict[str, tuple[str, ...]] = {
        "B_space": ("imf_bz", "imf_bt", "sml_index", "smr_index"),
        "TEC_ionosphere": ("tec",),
        "T_troposphere": ("zenith_total_delay",),
        "EDR_turbulence": ("eddy_dissipation_rate",),
        "M_ash_loading": ("ash_mass_loading",),
        "P_barometric": ("barometric_pressure", "surface_pressure"),
    }

    def map_features(self, readings: Iterable[APIReading]) -> np.ndarray:
        by_name: dict[str, list[float]] = {}
        for r in readings:
            by_name.setdefault(r.name, []).append(r.value)

        vector = np.zeros(len(self.axes), dtype=float)
        for i, axis in enumerate(self.axes):
            names = self.AXIS_SOURCES.get(axis, ())
            vals: list[float] = []
            for name in names:
                vals.extend(by_name.get(name, []))
            if axis == "B_space":
                # Use signed IMF Bz magnitude as the headline driver if present.
                bz = by_name.get("imf_bz")
                vector[i] = float(np.mean(bz)) if bz else (float(np.mean(vals)) if vals else 0.0)
            else:
                vector[i] = float(np.mean(vals)) if vals else 0.0
        return vector

    def normalize(self, matrix: np.ndarray) -> np.ndarray:
        if matrix.size == 0:
            return matrix
        mean = matrix.mean(axis=0, keepdims=True)
        std = matrix.std(axis=0, keepdims=True)
        std[std == 0] = 1.0
        return (matrix - mean) / std


def build_default_compiler(**client_kwargs: object) -> MockFeatureMatrixCompiler:
    """Convenience constructor wiring the full registry into the mock compiler."""
    return MockFeatureMatrixCompiler(build_registry(**client_kwargs))


async def _demo() -> None:
    compiler = build_default_compiler(seed=7)
    normalized = await compiler.compile_series(n=8)
    print("Feature axes:", ", ".join(FEATURE_AXES))
    print("Raw last sample:", compiler.samples[-1].as_dict())
    print("Normalized matrix shape:", normalized.shape)
    print(np.array_str(normalized, precision=3, suppress_small=True))


if __name__ == "__main__":
    asyncio.run(_demo())
