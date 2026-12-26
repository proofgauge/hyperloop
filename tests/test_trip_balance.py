"""Independent route, energy and normal-shock checks."""

import json

import numpy as np
import pytest

from hyperloop import PodParams, get_preset, list_presets, simulate_trip
from hyperloop.cli import main
from hyperloop.physics import (
    G0,
    area_mach_ratio,
    kantrowitz_bypass_ratio,
    normal_shock_total_pressure_ratio,
)


def integrate(y, t):
    return np.sum((y[1:] + y[:-1]) * np.diff(t) * 0.5)


@pytest.mark.parametrize("spec", list_presets(), ids=lambda s: s.preset_id)
def test_kinematics_and_energy_reconstruct_from_samples(spec):
    p = spec.params
    trip = simulate_trip(p)
    m = trip.metrics
    t, x, v, a = trip.t_s, trip.x_m, trip.v_mps, trip.a_mps2
    h = np.diff(t)
    assert np.all(h > 0) and np.max(h) <= 0.25 + 1e-10
    assert np.max(np.abs(np.diff(a) / h)) <= p.jerk_g_s * G0 + 1e-10
    assert max(v) * 3.6 <= p.cruise_kmh + 1e-8
    assert integrate(v, t) == pytest.approx(p.route_km * 1000, abs=1e-7)
    # Piecewise linear acceleration gives exact trapezoidal velocity increments.
    np.testing.assert_allclose(np.diff(v), 0.5 * (a[1:] + a[:-1]) * h, atol=1e-9)
    assert np.all(np.diff(x) >= 0)
    assert t[trip.state_at(0.5)] == pytest.approx(t[-1] / 2, abs=max(h) / 2 + 1e-10)
    assert integrate(trip.power_mw, t) / 3.6 == pytest.approx(m["energy_net_kwh"], abs=1e-8)
    assert 0 <= m["regen_fraction_of_peak_ke"] <= p.regen_efficiency + 1e-9
    json.dumps(m, allow_nan=False)


def test_short_route_triangular_acceleration():
    p = PodParams(route_km=0.001, max_accel_g=1, jerk_g_s=1 / G0)
    trip = simulate_trip(p, dt=0.1)
    # Four equal jerk ramps, unit jerk. Distance = 2 * ramp^3.
    ramp = (0.5) ** (1 / 3)
    assert trip.t_s[-1] == pytest.approx(4 * ramp)
    assert max(trip.v_mps) == pytest.approx(ramp**2)
    assert 1 not in trip.phase


def test_unpowered_recovery_and_no_loss_limit():
    base = PodParams(route_km=2, tube_pressure_pa=0, gravity=0, hotel_kw=0, lim_efficiency=1)
    trip = simulate_trip(base.with_overrides(regen_efficiency=1))
    peak_ke_kwh = 0.5 * base.mass_kg * max(trip.v_mps) ** 2 / 3.6e6
    assert trip.metrics["energy_traction_kwh"] == pytest.approx(peak_ke_kwh, rel=1e-5)
    assert trip.metrics["energy_net_kwh"] == pytest.approx(0, abs=1e-9)
    disabled = simulate_trip(base.with_overrides(regen_efficiency=0, hotel_kw=10))
    assert disabled.metrics["peak_regen_mw"] == disabled.metrics["peak_export_mw"] == 0
    assert disabled.metrics["energy_hotel_kwh"] == pytest.approx(10 * disabled.t_s[-1] / 3600)


def test_shock_throat_matches_stagnation_pressure_loss():
    mach = np.array([1, 1.1, 2, 3, 10, 100.0])
    pressure_ratio = normal_shock_total_pressure_ratio(mach)
    required = kantrowitz_bypass_ratio(mach)
    np.testing.assert_allclose(required * area_mach_ratio(mach) * pressure_ratio, 1, atol=1e-12)
    assert required[2] == pytest.approx(0.8220476, abs=1e-6)
    assert simulate_trip(get_preset("kantrowitz-choke").params).metrics["kantrowitz_mach"] is None


def test_freight_reports_payload_basis(capsys):
    main(["simulate", "--preset", "freight-heavy", "--json"])
    result = json.loads(capsys.readouterr().out)
    m = result["metrics"]
    assert m["wh_per_pax_km"] is None
    assert m["wh_per_payload_tonne_km"] == pytest.approx(m["energy_net_kwh"] * 1000 / (60 * 300))
    assert m["wh_per_tonne_km"] == pytest.approx(m["energy_net_kwh"] * 1000 / (90 * 300))


@pytest.mark.parametrize("args", [["--speed", "0"], ["--beta", "nan"], ["--accel", "-1"]])
def test_cli_bad_input(args, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["simulate", "--json", *args])
    assert exc.value.code == 2 and capsys.readouterr().out == ""
