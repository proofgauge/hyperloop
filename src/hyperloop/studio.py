"""Zero-dependency dark-mode local interactive web studio for hyperloop."""

from __future__ import annotations

import io
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from hyperloop.presets import PRESET_ORDER, list_presets
from hyperloop.renderer import render_frame, simulate_preset

SLIDERS = (
    # key, label, min, max, step, param name
    ("pressure", "Tube Pressure (Pa)", 1.0, 1000.0, 1.0, "tube_pressure_pa"),
    ("beta", "Blockage Ratio beta", 0.10, 0.85, 0.01, "blockage"),
    ("speed", "Target Speed (km/h)", 200.0, 3600.0, 10.0, "cruise_kmh"),
    ("accel", "Max Accel (G)", 0.05, 1.0, 0.01, "max_accel_g"),
)


def build_studio_html() -> str:
    meta = {
        spec.preset_id: {
            "title": spec.title,
            "pressure": spec.params.tube_pressure_pa,
            "beta": spec.params.blockage,
            "speed": spec.params.cruise_kmh,
            "accel": spec.params.max_accel_g,
        }
        for spec in list_presets()
    }
    options = "\n".join(f'<option value="{s.preset_id}">{s.title} ({s.preset_id})</option>' for s in list_presets())
    sliders = "\n".join(
        f'<label for="{k}">{lab} <strong id="v_{k}">-</strong></label>\n'
        f'<input id="{k}" type="range" min="{lo}" max="{hi}" step="{st}" />'
        for k, lab, lo, hi, st, _ in SLIDERS
    )
    return (
        """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>hyperloop studio</title>
<style>
:root { color-scheme: dark; }
  :root { --bg:#070b14; --panel:#0c1220; --border:#283858; --text:#e8effa; --muted:#8a9cba; --accent:#50e2ff; --amber:#ffb040; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background:var(--bg); color:var(--text); }
  header { padding:14px 22px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; }
  header h1 { margin:0; font-size:16px; letter-spacing:.08em; }
  header span { color:var(--accent); font-size:12px; }
  main { display:grid; grid-template-columns:310px 1fr; gap:16px; padding:16px 22px; max-width:1420px; margin:0 auto; }
  .panel { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:16px; }
  label { display:flex; justify-content:space-between; font-size:12px; color:var(--muted); margin-top:12px; }
  label strong { color:var(--accent); }
  select, input[type=range] { width:100%; margin-top:6px; }
  select { background:#091020; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:7px; }
  input[type=range] { accent-color: var(--amber); }
  button, a.btn { display:block; text-align:center; text-decoration:none; margin-top:12px; width:100%; padding:9px; background:#142240; color:var(--accent); border:1px solid var(--accent); border-radius:6px; cursor:pointer; font-family:inherit; font-weight:bold; font-size:13px; }
  a.btn.alt { color:var(--amber); border-color:var(--amber); }
  .preview img { width:100%; border-radius:8px; border:1px solid var(--border); display:block; }
  .metrics { display:grid; grid-template-columns:repeat(4, 1fr); gap:10px; margin-top:12px; }
  .card { background:#080e1d; border:1px solid var(--border); border-radius:6px; padding:10px; }
  .card .k { font-size:10px; color:var(--muted); }
  .card .v { font-size:14px; font-weight:bold; margin-top:4px; }

@media (max-width: 920px) {
  header { flex-wrap: wrap; gap: 8px; padding: 14px; }
  main { grid-template-columns: minmax(0, 1fr); padding: 12px; gap: 12px; }
  main > *, label, input, select { min-width: 0; }
  .metrics { grid-template-columns: repeat(auto-fit, minmax(min(138px, 100%), 1fr)); }
  .card { overflow-wrap: anywhere; }
}
</style>
</head>
<body>
<header>
  <h1>HYPERLOOP STUDIO</h1>
  <span>Vacuum-Tube Maglev &amp; Kantrowitz-Limit Pod Simulator</span>
</header>
<main>
  <section class="panel">
    <label for="preset">Preset</label>
    <select id="preset">"""
        + options
        + """</select>
    """
        + sliders
        + """
    <label for="phase">Trip Phase <strong id="v_phase">0.55</strong></label>
    <input id="phase" type="range" min="0" max="1" step="0.01" value="0.55" />
    <button id="resetBtn" type="button">Reset Preset Defaults</button>
    <a class="btn alt" id="pngBtn" download="hyperloop-frame.png">Export PNG</a>
    <a class="btn alt" id="jsonBtn" download="hyperloop-telemetry.json">Export JSON Telemetry</a>
  </section>
  <section class="panel preview">
    <img id="frame" alt="hyperloop frame" />
    <div class="metrics" id="metrics"></div>
  </section>
</main>
<script>
const PRESETS = """
        + json.dumps(meta)
        + """;
const ids = ["pressure", "beta", "speed", "accel", "phase"];
let timer = null;
function applyPresetDefaults() {
  const p = PRESETS[document.getElementById("preset").value];
  for (const k of ["pressure", "beta", "speed", "accel"]) document.getElementById(k).value = p[k];
  refresh();
}
function queryString() {
  const q = ["preset=" + encodeURIComponent(document.getElementById("preset").value)];
  for (const k of ids) {
    const v = document.getElementById(k).value;
    document.getElementById("v_" + k).textContent = k === "pressure" || k === "speed" ? Number(v).toFixed(0) : Number(v).toFixed(2);
    q.push(k + "=" + v);
  }
  return q.join("&");
}
async function refresh() {
  const qs = queryString();
  document.getElementById("frame").src = "/api/render?" + qs;
  document.getElementById("pngBtn").href = "/api/render?" + qs;
  document.getElementById("jsonBtn").href = "/api/telemetry?" + qs + "&download=1";
  const data = await (await fetch("/api/telemetry?" + qs)).json();
  const m = data.metrics;
  const cards = [
    ["Trip Time", m.trip_time_min.toFixed(1) + " min"],
    ["Peak Speed", m.peak_speed_kmh.toFixed(0) + " km/h"],
    ["Peak Mach", m.peak_mach.toFixed(2)],
    ["Peak G", m.peak_accel_g.toFixed(2) + " G"],
    ["Peak Power", m.peak_power_mw.toFixed(1) + " MW"],
    ["Kantrowitz Margin", m.kantrowitz_margin.toFixed(2)],
    ["Cruise Regime", m.cruise_regime],
    m.wh_per_payload_tonne_km !== null
      ? ["Wh / payload t-km", m.wh_per_payload_tonne_km.toFixed(1)]
      : ["Wh / pax-km", m.wh_per_pax_km.toFixed(1)],
    ["Net energy", m.energy_net_kwh.toFixed(1) + " kWh"],
    ["Regen", m.energy_regen_kwh.toFixed(1) + " kWh"],
  ];
  document.getElementById("metrics").innerHTML = cards.map(function(c) {
    return '<div class="card"><div class="k">' + c[0] + '</div><div class="v">' + c[1] + '</div></div>';
  }).join("");
}
document.getElementById("preset").addEventListener("change", applyPresetDefaults);
document.getElementById("resetBtn").addEventListener("click", applyPresetDefaults);
for (const id of ids) {
  document.getElementById(id).addEventListener("input", function() { clearTimeout(timer); timer = setTimeout(refresh, 150); });
}
applyPresetDefaults();
</script>
</body>
</html>
"""
    )


def parse_query(qs: dict[str, list[str]]) -> tuple[str, float, dict[str, float]]:
    preset = qs.get("preset", ["la-to-sf-express"])[0]
    if preset not in PRESET_ORDER:
        preset = "la-to-sf-express"
    try:
        phase = float(qs.get("phase", ["0.55"])[0])
    except ValueError:
        phase = 0.55
    ov: dict[str, float] = {}
    for key, _, lo, hi, _, param in SLIDERS:
        if qs.get(key):
            try:
                ov[param] = min(max(float(qs[key][0]), lo), hi)
            except ValueError:
                continue
    return preset, min(max(phase, 0.0), 1.0), ov


def telemetry_payload(preset: str, ov: dict[str, float]) -> dict:
    trip = simulate_preset(preset, ov)
    p = trip.params
    return {
        "preset": preset,
        "params": {
            "route_km": p.route_km,
            "tube_pressure_pa": p.tube_pressure_pa,
            "blockage": p.blockage,
            "cruise_kmh": p.cruise_kmh,
            "max_accel_g": p.max_accel_g,
            "mass_kg": p.mass_kg,
            "passengers": p.passengers,
            "payload_kg": p.payload_kg,
            "jerk_g_s": p.jerk_g_s,
            "regen_efficiency": p.regen_efficiency,
            "lim_efficiency": p.lim_efficiency,
            "hotel_kw": p.hotel_kw,
            "compressor_mass_fraction": p.compressor_mass_fraction,
            "gravity": p.gravity,
            "gas": p.gas.name,
        },
        "metrics": trip.metrics,
    }


def make_handler() -> type[BaseHTTPRequestHandler]:
    html_bytes = build_studio_html().encode("utf-8")

    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _send(self, body: bytes, ctype: str, download: str | None = None) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if download:
                self.send_header("Content-Disposition", f'attachment; filename="{download}"')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path in ("/", "/index.html"):
                self._send(html_bytes, "text/html; charset=utf-8")
            elif parsed.path == "/api/telemetry":
                preset, _, ov = parse_query(qs)
                body = json.dumps(telemetry_payload(preset, ov), indent=2, allow_nan=False).encode("utf-8")
                self._send(body, "application/json", "hyperloop-telemetry.json" if "download" in qs else None)
            elif parsed.path == "/api/render":
                preset, phase, ov = parse_query(qs)
                buf = io.BytesIO()
                render_frame(preset, phase=phase, width=960, height=540, overrides=ov).save(buf, format="PNG")
                self._send(buf.getvalue(), "image/png")
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

    return StudioHandler


def serve_studio(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Start the local dark-mode hyperloop studio HTTP server."""
    server = ThreadingHTTPServer((host, port), make_handler())
    print(f"hyperloop studio listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
