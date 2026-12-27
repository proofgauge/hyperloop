"""Test suite for hyperloop."""

from __future__ import annotations

import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pytest
from PIL import Image

from hyperloop import __version__
from hyperloop.cli import main as cli_main
from hyperloop.physics import (
    area_mach_ratio,
    eds_drag_n,
    eds_gap_mm,
    eds_lift_to_drag,
    kantrowitz_bypass_ratio,
    kantrowitz_state,
    normal_shock_static_pressure_ratio,
    simulate_trip,
    subsonic_choke_mach,
)
from hyperloop.presets import PRESET_ORDER, get_preset, list_presets
from hyperloop.renderer import render_demo_gif, render_frame, render_proof_sheet, simulate_preset
from hyperloop.studio import build_studio_html, make_handler

EXPECTED = (
    "la-to-sf-express",
    "kantrowitz-choke",
    "transatlantic-vac",
    "mars-tube-transit",
    "freight-heavy",
    "record-mach1",
)


def test_version_and_presets() -> None:
    assert __version__ == "1.0.0"
    assert PRESET_ORDER == EXPECTED
    assert len(list_presets()) == 6
    assert get_preset("kantrowitz-choke").params.blockage == pytest.approx(0.65)
    with pytest.raises(KeyError):
        get_preset("nope")


# ---------------------------------------------------------------- compressible flow
def test_area_mach_minimum_at_sonic() -> None:
    assert area_mach_ratio(1.0) == pytest.approx(1.0)
    assert area_mach_ratio(0.5) > 1.0
    assert area_mach_ratio(2.0) > 1.0


def test_isentropic_limit_monotonic_in_blockage() -> None:
    betas = np.linspace(0.1, 0.8, 15)
    ms = [subsonic_choke_mach(1 - b) for b in betas]
    assert all(a > b for a, b in zip(ms[:-1], ms[1:], strict=True))
    assert all(m < 1.0 for m in ms)


def test_kantrowitz_restart_mach_monotonic_in_blockage() -> None:
    betas = np.linspace(0.1, 0.7, 13)
    mk = [kantrowitz_state(2.0, b).kantrowitz_mach for b in betas]
    # Above the strong-shock limit no finite passive restart exists.
    assert np.isfinite(mk[:6]).all()
    assert np.all(np.diff(mk[:6]) > 0)
    assert np.isposinf(mk[6:]).all()
    ratios = kantrowitz_bypass_ratio(np.linspace(1.0, 4.0, 20))
    assert np.all(np.diff(ratios) < 0)


def test_kantrowitz_margin_decreases_with_blockage_and_increases_with_compressor() -> None:
    margins = [kantrowitz_state(0.85, b).kantrowitz_margin for b in (0.2, 0.36, 0.5, 0.65)]
    assert all(a > b for a, b in zip(margins[:-1], margins[1:], strict=True))
    base = kantrowitz_state(0.89, 0.36).kantrowitz_margin
    boosted = kantrowitz_state(0.89, 0.36, compressor_mass_fraction=0.42).kantrowitz_margin
    assert base < 1.0 < boosted


def test_choke_preset_forms_shock_and_express_is_unchoked() -> None:
    choke = simulate_preset("kantrowitz-choke")
    assert choke.metrics["cruise_regime"] == "choked-shock"
    assert choke.metrics["peak_shock_pressure_ratio"] > 1.5
    express = simulate_preset("la-to-sf-express")
    assert express.metrics["cruise_regime"] == "unchoked-subsonic"
    assert express.metrics["kantrowitz_margin"] > 1.0


def test_normal_shock_pressure_ratio() -> None:
    assert normal_shock_static_pressure_ratio(0.8) == 1.0
    assert normal_shock_static_pressure_ratio(2.0) == pytest.approx(4.5)


# ---------------------------------------------------------------- drag & EDS
def test_aero_drag_scales_with_tube_pressure() -> None:
    base = get_preset("la-to-sf-express").params
    d = []
    for p in (50.0, 100.0, 200.0):
        trip = simulate_trip(base.with_overrides(tube_pressure_pa=p))
        cruise = trip.phase == 1
        d.append(float(np.median(trip.drag_aero_n[cruise])))
    assert d[1] / d[0] == pytest.approx(2.0, rel=0.05)
    assert d[2] / d[1] == pytest.approx(2.0, rel=0.05)


def test_choked_drag_exceeds_compressor_relieved_drag() -> None:
    base = get_preset("la-to-sf-express").params.with_overrides(compressor_mass_fraction=0.0)
    choked = simulate_trip(base)
    relieved = simulate_trip(base.with_overrides(compressor_mass_fraction=0.45))
    assert np.median(choked.drag_aero_n[choked.phase == 1]) > np.median(relieved.drag_aero_n[relieved.phase == 1])


def test_eds_curves() -> None:
    w = 30000 * 9.80665
    assert eds_drag_n(8.0, w) > eds_drag_n(1.0, w)
    assert eds_drag_n(300.0, w) < eds_drag_n(8.0, w)
    assert eds_lift_to_drag(300.0) == pytest.approx(300.0 / 8.0)
    assert eds_gap_mm(0.0) == 0.0
    assert 20.0 < eds_gap_mm(300.0) <= 30.0


# ---------------------------------------------------------------- trip & energy
def test_la_sf_sub_35_minutes() -> None:
    m = simulate_preset("la-to-sf-express").metrics
    assert m["trip_time_min"] < 35.0
    assert m["peak_speed_kmh"] == pytest.approx(1100.0, rel=0.01)


def test_transatlantic_and_record_mach() -> None:
    assert simulate_preset("transatlantic-vac").metrics["peak_mach"] > 2.5
    assert simulate_preset("record-mach1").metrics["peak_mach"] > 1.2
    assert simulate_preset("mars-tube-transit").metrics["cruise_mach"] > 1.0


@pytest.mark.parametrize("preset_id", PRESET_ORDER)
def test_trip_profile_bounds(preset_id: str) -> None:
    trip = simulate_preset(preset_id)
    p = trip.params
    assert trip.x_m[0] == 0.0
    assert trip.x_m[-1] == pytest.approx(p.route_km * 1000.0)
    assert np.all(np.diff(trip.x_m) >= -1e-6)
    assert trip.v_mps[0] == 0.0 and trip.v_mps[-1] == 0.0
    assert np.max(np.abs(trip.a_mps2)) <= p.max_accel_g * 9.80665 * 1.001


@pytest.mark.parametrize("preset_id", PRESET_ORDER)
def test_regen_bounds_and_energy(preset_id: str) -> None:
    m = simulate_preset(preset_id).metrics
    assert m["energy_regen_kwh"] > 0.0
    assert 0.0 < m["regen_fraction_of_peak_ke"] < 1.0
    gross = m["energy_traction_kwh"] + m["energy_compressor_kwh"] + m["energy_hotel_kwh"]
    assert m["energy_net_kwh"] == pytest.approx(gross - m["energy_regen_kwh"])
    assert 0 < m["energy_net_kwh"] < gross
    if preset_id == "freight-heavy":
        assert m["wh_per_pax_km"] is None and m["wh_per_payload_tonne_km"] > 0
    else:
        assert m["wh_per_pax_km"] > 0.0
    assert m["peak_regen_mw"] > 0.0


def test_regen_disabled_costs_more() -> None:
    base = get_preset("freight-heavy").params
    with_regen = simulate_trip(base).metrics["energy_net_kwh"]
    no_regen = simulate_trip(base.with_overrides(regen_efficiency=0.0)).metrics["energy_net_kwh"]
    assert no_regen > with_regen


def test_deterministic_simulation() -> None:
    a = simulate_trip(get_preset("mars-tube-transit").params)
    b = simulate_trip(get_preset("mars-tube-transit").params)
    assert np.array_equal(a.v_mps, b.v_mps)
    assert a.metrics == b.metrics


# ---------------------------------------------------------------- rendering
@pytest.mark.parametrize("preset_id", PRESET_ORDER)
def test_render_all_presets(preset_id: str) -> None:
    img = render_frame(preset_id, phase=0.55, width=480, height=270)
    assert img.size == (480, 270)
    assert float(np.asarray(img).std()) > 18.0


def test_proof_sheet_and_gif(tmp_path: Path) -> None:
    sheet = render_proof_sheet(width=960)
    assert sheet.size[0] == 960
    gif = render_demo_gif(tmp_path / "demo.gif", frames_per_preset=3, presets=("kantrowitz-choke",))
    assert gif.exists() and gif.stat().st_size > 5_000
    with Image.open(gif) as im:
        assert im.size == (480, 270)


def test_docs_assets_present() -> None:
    root = Path(__file__).resolve().parents[1]
    assert (root / "docs" / "proof-sheet.png").exists()
    gif = root / "docs" / "demo.gif"
    assert gif.exists() and gif.stat().st_size < 8_000_000


# ---------------------------------------------------------------- CLI & studio
def test_cli_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["list"]) == 0
    out = capsys.readouterr().out
    for pid in PRESET_ORDER:
        assert pid in out

    assert cli_main(["simulate", "--preset", "la-to-sf-express", "--beta", "0.4", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["params"]["blockage"] == pytest.approx(0.4)
    assert payload["metrics"]["trip_time_min"] < 35.0

    assert cli_main(["simulate", "--preset", "freight-heavy"]) == 0
    assert "trip_time_min" in capsys.readouterr().out

    png = tmp_path / "frame.png"
    assert cli_main(["render", "--preset", "record-mach1", "--out", str(png), "--width", "480", "--height", "270"]) == 0
    assert png.read_bytes().startswith(b"\x89PNG")


def test_studio_http_endpoints() -> None:
    html = build_studio_html()
    assert "HYPERLOOP STUDIO" in html
    for label in ("Tube Pressure (Pa)", "Blockage Ratio beta", "Target Speed (km/h)", "Max Accel (G)"):
        assert label in html
    assert "Export JSON Telemetry" in html

    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler())
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with urlopen(f"http://127.0.0.1:{port}/") as resp:
            assert resp.status == 200 and b"HYPERLOOP STUDIO" in resp.read()
        with urlopen(f"http://127.0.0.1:{port}/api/telemetry?preset=kantrowitz-choke&beta=0.7") as resp:
            data = json.loads(resp.read().decode())
            assert data["params"]["blockage"] == pytest.approx(0.7)
            assert data["metrics"]["kantrowitz_margin"] < 1.0
        with urlopen(f"http://127.0.0.1:{port}/api/render?preset=transatlantic-vac&phase=0.5&speed=3000") as resp:
            assert resp.read().startswith(b"\x89PNG")
    finally:
        server.shutdown()
        server.server_close()
