"""hyperloop: vacuum-tube maglev & Kantrowitz-limit pod simulator."""

from hyperloop.physics import (
    KantrowitzState,
    PodParams,
    TripResult,
    kantrowitz_state,
    simulate_trip,
)
from hyperloop.presets import PRESET_ORDER, PRESETS, PresetSpec, get_preset, list_presets

__version__ = "1.0.0"

__all__ = [
    "PRESETS",
    "PRESET_ORDER",
    "KantrowitzState",
    "PodParams",
    "PresetSpec",
    "TripResult",
    "__version__",
    "get_preset",
    "kantrowitz_state",
    "list_presets",
    "simulate_trip",
]
