"""Declarative mission presets for hyperloop."""

from __future__ import annotations

from dataclasses import dataclass

from hyperloop.physics import CO2, PodParams


@dataclass(frozen=True)
class PresetSpec:
    preset_id: str
    title: str
    subtitle: str
    badge: str
    accent_rgb: tuple[int, int, int]
    params: PodParams


PRESETS: dict[str, PresetSpec] = {
    "la-to-sf-express": PresetSpec(
        preset_id="la-to-sf-express",
        title="LA -> SF Express",
        subtitle="560 km California corridor, 100 Pa, 1,100 km/h cruise",
        badge="SUB-35 MIN",
        accent_rgb=(108, 244, 255),
        params=PodParams(
            route_km=560.0,
            tube_pressure_pa=100.0,
            blockage=0.36,
            cruise_kmh=1100.0,
            max_accel_g=0.20,
            jerk_g_s=0.05,
            mass_kg=30000.0,
            passengers=28,
            compressor_mass_fraction=0.42,
        ),
    ),
    "kantrowitz-choke": PresetSpec(
        preset_id="kantrowitz-choke",
        title="Kantrowitz Choke",
        subtitle="High blockage beta = 0.65, transonic shock ahead of the pod",
        badge="CHOKED SHOCK",
        accent_rgb=(255, 120, 72),
        params=PodParams(
            route_km=120.0,
            tube_pressure_pa=300.0,
            blockage=0.65,
            cruise_kmh=1300.0,
            max_accel_g=0.25,
            mass_kg=26000.0,
            passengers=20,
        ),
    ),
    "transatlantic-vac": PresetSpec(
        preset_id="transatlantic-vac",
        title="Transatlantic Vac",
        subtitle="5,500 km evacuated submerged tunnel, 10 Pa, Mach 2.5+",
        badge="MACH 2.5+",
        accent_rgb=(170, 140, 255),
        params=PodParams(
            route_km=5500.0,
            tube_pressure_pa=10.0,
            tube_diameter_m=4.6,
            blockage=0.30,
            cruise_kmh=3150.0,
            max_accel_g=0.25,
            mass_kg=42000.0,
            passengers=40,
            compressor_mass_fraction=0.25,
        ),
    ),
    "mars-tube-transit": PresetSpec(
        preset_id="mars-tube-transit",
        title="Mars Tube Transit",
        subtitle="Jezero to Arcadia, 3.72 m/s^2, thin CO2 tube atmosphere",
        badge="MARS 0.38 g",
        accent_rgb=(255, 150, 96),
        params=PodParams(
            route_km=2900.0,
            tube_pressure_pa=60.0,
            blockage=0.34,
            cruise_kmh=1200.0,
            max_accel_g=0.15,
            mass_kg=24000.0,
            passengers=16,
            gravity=3.72,
            gas=CO2,
            temperature_k=230.0,
            compressor_mass_fraction=0.45,
        ),
    ),
    "freight-heavy": PresetSpec(
        preset_id="freight-heavy",
        title="Freight Heavy",
        subtitle="Autonomous cargo pod, gentle 0.3 G profile, regen recovery",
        badge="REGEN CARGO",
        accent_rgb=(90, 242, 190),
        params=PodParams(
            route_km=300.0,
            tube_pressure_pa=150.0,
            tube_diameter_m=4.4,
            blockage=0.50,
            cruise_kmh=650.0,
            max_accel_g=0.30,
            jerk_g_s=0.03,
            mass_kg=90000.0,
            passengers=1,
            payload_kg=60000.0,
            hotel_kw=15.0,
        ),
    ),
    "record-mach1": PresetSpec(
        preset_id="record-mach1",
        title="Record Mach 1.2",
        subtitle="Ultra-low-pressure test track, active nose compressor",
        badge="MACH 1.2+",
        accent_rgb=(255, 214, 92),
        params=PodParams(
            route_km=40.0,
            tube_pressure_pa=5.0,
            tube_diameter_m=3.6,
            blockage=0.42,
            cruise_kmh=1560.0,
            max_accel_g=0.80,
            jerk_g_s=0.20,
            mass_kg=12000.0,
            passengers=2,
            compressor_mass_fraction=0.55,
            compressor_pr=4.0,
            hotel_kw=20.0,
        ),
    ),
}

PRESET_ORDER: tuple[str, ...] = tuple(PRESETS.keys())


def get_preset(preset_id: str) -> PresetSpec:
    """Return a PresetSpec by ID or raise KeyError listing valid options."""
    if preset_id not in PRESETS:
        raise KeyError(f"Unknown preset {preset_id!r}. Valid presets: {', '.join(PRESET_ORDER)}")
    return PRESETS[preset_id]


def list_presets() -> list[PresetSpec]:
    return [PRESETS[k] for k in PRESET_ORDER]
