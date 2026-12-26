"""Independent midpoint integration and export checks for trip timing."""

import json

import numpy as np
import pytest

from hyperloop import PodParams, get_preset, simulate_trip
from hyperloop.cli import main
from hyperloop.physics import Gas, area_mach_ratio, normal_shock_total_pressure_ratio


@pytest.mark.parametrize("key", [
    "kantrowitz-choke", "transatlantic-vac", "record-mach1", "mars-tube-transit",
])
def test_choked_duration_is_independent_of_trip_sampling(key):
    p = get_preset(key).params
    coarse = simulate_trip(p, dt=1e6, samples=2)
    fine = simulate_trip(p, dt=0.25)
    elapsed = coarse.metrics["choked_time_s"]
    assert elapsed == pytest.approx(fine.metrics["choked_time_s"], abs=1e-9)
    # Reconstruct speed at independent midpoints from the segment accelerations.
    t = (np.arange(200000) + 0.5) * coarse.t_s[-1] / 200000
    i = np.searchsorted(coarse.t_s, t) - 1
    delta = t - coarse.t_s[i]
    a = np.interp(t, coarse.t_s, coarse.a_mps2)
    v = coarse.v_mps[i] + (coarse.a_mps2[i] + a) * delta / 2
    mach = v / coarse.metrics["speed_of_sound_mps"]
    capacity = (1 - p.blockage) * area_mach_ratio(mach, p.gas.gamma)
    capacity *= normal_shock_total_pressure_ratio(mach, p.gas.gamma)
    fraction = (capacity + p.compressor_mass_fraction < 1).mean()
    assert coarse.metrics["choked_time_fraction"] == pytest.approx(fraction, abs=2e-5)
    assert elapsed == pytest.approx(coarse.t_s[-1] * fraction, abs=2e-5 * coarse.t_s[-1])


@pytest.mark.parametrize("overrides", [
    {"gas": Gas("invalid", 1, 100)}, {"gravity": -1}, {"compressor_pr": 0.9},
    {"cd_base": np.nan}, {"passengers": np.inf},
])
def test_invalid_inputs_cannot_create_energy_credit(overrides):
    with pytest.raises(ValueError):
        simulate_trip(PodParams(**overrides))


def test_json_series_reconstructs_net_energy(capsys):
    main(["simulate", "--preset", "record-mach1", "--series", "--json"])
    data = json.loads(capsys.readouterr().out)
    s = data["series"]
    power = np.asarray(s["power_mw"])
    net_kwh = np.sum((power[1:] + power[:-1]) * np.diff(s["t_s"])) / 7.2
    assert net_kwh == pytest.approx(data["metrics"]["energy_net_kwh"])
    assert s["x_m"][0] == 0 and s["x_m"][-1] == 40000
    assert s["v_mps"][0] == 0 and s["v_mps"][-1] == 0
