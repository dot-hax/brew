"""API Registry: async clients for the environmental data streams that
cross-reference the SDR signal stream feeding the Go ML correction layer.

Each submodule wraps a family of real providers behind a single
``CompositeModule`` so the :mod:`feature_matrix_compiler` can poll all five
streams uniformly and assemble the unified feature vector::

    X = [B_space, TEC_ionosphere, T_troposphere, EDR_turbulence,
         M_ash_loading, P_barometric]

All clients default to ``force_mock=True`` so the registry runs end-to-end with
no credentials; flip the flag (or pass ``force_mock=False``) once a provider's
``_parse`` implementation and API key are in place.
"""

from __future__ import annotations

from .atmospheric import AtmosphericModule
from .aviation_cat import AviationCatModule
from .base import APIReading, BaseAPIClient, CompositeModule
from .geodetic import GeodeticModule
from .particulate import ParticulateModule
from .space_weather import SpaceWeatherModule

#: Canonical ordered registry of the five environmental modules.
MODULE_CLASSES: tuple[type[CompositeModule], ...] = (
    SpaceWeatherModule,
    AtmosphericModule,
    AviationCatModule,
    ParticulateModule,
    GeodeticModule,
)


def build_registry(**client_kwargs: object) -> list[CompositeModule]:
    """Instantiate all five modules with shared client kwargs."""
    return [cls(**client_kwargs) for cls in MODULE_CLASSES]


__all__ = [
    "APIReading",
    "BaseAPIClient",
    "CompositeModule",
    "SpaceWeatherModule",
    "AtmosphericModule",
    "AviationCatModule",
    "ParticulateModule",
    "GeodeticModule",
    "MODULE_CLASSES",
    "build_registry",
]
