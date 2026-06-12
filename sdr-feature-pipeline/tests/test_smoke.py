"""Smoke tests: registry polls, compiler exports, orchestrator builds a frame.

Runs fully offline (every client defaults to mock mode). Executable either via
``pytest`` or directly: ``python tests/test_smoke.py``.
"""

from __future__ import annotations

import asyncio
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api_registry import MODULE_CLASSES, build_registry
from feature_matrix_compiler import (
    FEATURE_AXES,
    build_default_compiler,
)
from orchestrator import build_timeseries, poll_environment


def test_registry_has_five_modules() -> None:
    assert len(MODULE_CLASSES) == 5
    registry = build_registry(seed=1)
    assert len(registry) == 5


def test_every_module_polls_readings() -> None:
    async def _run() -> None:
        for module in build_registry(seed=1):
            readings = await module.poll()
            assert readings, f"{module.name} returned no readings"
            assert all(r.mock for r in readings)

    asyncio.run(_run())


def test_compiler_exports_normalized_matrix() -> None:
    async def _run() -> None:
        compiler = build_default_compiler(seed=3)
        matrix = await compiler.compile_series(n=6)
        assert matrix.shape == (6, len(FEATURE_AXES))
        # z-score normalization -> per-column mean ~ 0.
        assert np.allclose(matrix.mean(axis=0), 0.0, atol=1e-9)

    asyncio.run(_run())


def test_orchestrator_builds_dataframe() -> None:
    async def _run() -> None:
        snap = await poll_environment(lat=38.0, lon=-97.0, api_key=None, force_mock=True)
        assert snap.barometric_pressure > 0
        df = await build_timeseries(5, lat=38.0, lon=-97.0, api_key=None, force_mock=True)
        assert len(df) == 5
        assert "noise_interference_potential" in df.columns

    asyncio.run(_run())


if __name__ == "__main__":
    test_registry_has_five_modules()
    test_every_module_polls_readings()
    test_compiler_exports_normalized_matrix()
    test_orchestrator_builds_dataframe()
    print("all smoke tests passed")
