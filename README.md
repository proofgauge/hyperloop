# hyperloop

**Vacuum-tube maglev & Kantrowitz-limit pod simulator.** Educational model of compressible-flow choking, electrodynamic suspension (EDS) levitation and linear induction motor (LIM) trip profiles, rendered as dark aerospace telemetry.

Pure CPU (`numpy` + `Pillow`), MIT licensed, no heavy dependencies. Includes a CLI and a local dark-mode web studio.

![hyperloop animated demo](docs/demo.gif)

## 6-Preset Proof Sheet

![hyperloop 6-preset proof sheet](docs/proof-sheet.png)

## Physics Engine

1. **Compressible bypass flow & the Kantrowitz limit**
   - Blockage ratio `beta = A_pod / A_tube`; annulus bypass `1 - beta`.
   - The isentropic area-Mach relation `A/A*(M)` sets the subsonic choking limit: annulus capacity relative to the swept tube mass flow is `(1 - beta) * (A/A*)(M)`.
   - Above Mach 1 the Kantrowitz-Donaldson limit applies: a normal shock can only be swallowed if `(1 - beta) >= sigma_K(M)`, where `sigma_K` includes the normal-shock stagnation-pressure loss. The solver reports the restart Mach, the Kantrowitz margin (capacity / demand) and the regime: `unchoked-subsonic`, `choked-subsonic`, `choked-shock` or `started-supersonic`.
   - A nose compressor that swallows part of the tube mass flow adds capacity, which is how pod designs get past the Kantrowitz limit.
   - A choked pod pushes a compression column (subsonic) or a detached normal shock (supersonic) ahead of itself; the resulting pressure rise feeds the piston drag term.

2. **Electrodynamic suspension (EDS)**
   - Lift build-up `(v/v_t)^2 / (1 + (v/v_t)^2)`, eddy-current magnetic drag that peaks near the transition speed and then decays as `1/v`, lift-to-drag `v / v_t`, and levitation gap versus speed.

3. **LIM trip profile & energy**
   - A symmetric S-curve gives acceleration, optional cruise and braking. Each constant-jerk segment has an analytic position, speed and acceleration. Short trips may never reach the requested cruise speed.
   - Reports trip time, peak km/h and Mach, peak G, peak traction and regen MW, regenerated energy (bounded by peak kinetic energy) and **Wh per passenger-km**, compared with HSR (~50) and aviation (~400).

## Mission Presets

| Preset ID | Route | Tube | beta | Cruise | Result |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `la-to-sf-express` | 560 km California corridor | 100 Pa air | 0.36 | 1,100 km/h | 33.2 min, unchoked bypass with nose compressor |
| `kantrowitz-choke` | 120 km | 300 Pa air | 0.65 | 1,300 km/h | transonic choked normal shock ahead of the pod |
| `transatlantic-vac` | 5,500 km submerged tunnel | 10 Pa air | 0.30 | 3,150 km/h | Mach 2.55 started supersonic |
| `mars-tube-transit` | 2,900 km Jezero to Arcadia | 60 Pa CO2, 3.72 m/s^2 | 0.34 | 1,200 km/h | Mach 1.41 on Mars |
| `freight-heavy` | 300 km | 150 Pa air | 0.50 | 650 km/h | 90 t gross, 60 t payload, 0.3 G profile, regen recovery |
| `record-mach1` | 40 km test track | 5 Pa air | 0.42 | 1,560 km/h | Mach 1.26 with active nose compressor |

## Quickstart

```bash
pip install -e ".[dev]"

hyperloop list
hyperloop simulate --preset la-to-sf-express
hyperloop simulate --preset kantrowitz-choke --beta 0.7 --pressure 400 --json

hyperloop render --preset transatlantic-vac --phase 0.55 --out frame.png
hyperloop sheet --out docs/proof-sheet.png
hyperloop demo --out docs/demo.gif

# Dark-mode interactive web studio at http://127.0.0.1:8765
hyperloop studio
```

The studio has controls for preset, tube pressure (Pa), blockage ratio beta, target speed (km/h), max accel (G) and trip phase, plus one-click PNG and JSON telemetry export.

## Checking the numbers

The model uses Earth g (9.80665 m/s²) for acceleration and jerk limits, even on the
Mars preset. Local gravity enters the suspension model. For the 40 km example, the
integral of velocity should give 40 km, the peak jerk should be 0.2 g/s and the
trip should take about 151.54 s. The samples include segment boundaries, so use
their actual time differences when integrating.

```python
import numpy as np
from hyperloop import get_preset, simulate_trip

trip = simulate_trip(get_preset("record-mach1").params)
h = np.diff(trip.t_s)
distance_km = np.sum((trip.v_mps[1:] + trip.v_mps[:-1]) * h / 2) / 1000
print(distance_km, trip.metrics["peak_jerk_g_s"], trip.t_s[-1])
```

Use `hyperloop simulate --preset record-mach1 --json --series` to export
the time, distance, speed, acceleration, Mach and net power arrays. A
trapezoidal integral of `power_mw` against `t_s` divided by 3.6 gives kWh.

The `choked_time_s` and `choked_time_fraction` metrics use exact crossing
times on each constant-jerk segment. They include the compressor contribution
to capacity and any cruise plateau. This catches short intervals that can
fall entirely between samples. In the `transatlantic-vac` example the fraction
is about 0.02856 even if the output contains only the segment boundaries.
Power peaks and energy integrals still depend on sampling density.

The net electrical energy in kWh equals traction plus compressor plus hotel
loads minus recovered braking energy. The net power trace includes those
same components. Gross regeneration can be positive even when the vehicle
exports no power. The freight example divides by 60 payload tonnes for
`wh_per_payload_tonne_km` and 90 gross tonnes for `wh_per_tonne_km`.
An absent payload or a zero passenger count gives JSON `null` for that intensity.

For passive self-start the required throat fraction is 1 divided by the
product of upstream area ratio and post-shock total-pressure retention.
At Mach 2 in air this is about 0.822. A strong normal shock sets a lower
limit near 0.600. When no finite passive restart Mach exists the exported
`kantrowitz_mach` is `null`. The reported operating regime also includes the
preset's compressor contribution.

These calculations describe an idealized trip with unlimited available motor
power. Drag, pressure rise and suspension are illustrative approximations.
The model excludes station and tube infrastructure energy and does not
establish real-world safety or transport performance.

## Development

```bash
pytest
ruff check .
```

## License

MIT License - Copyright (c) 2026 proofgauge.

### Small screens

The Studio adapts its controls and preview to narrow windows. Resizing the page leaves the export dimensions unchanged.

To check the layout locally, start `hyperloop studio` on the loopback address.
With Node.js, Playwright and Chromium installed, run the command below in a
second terminal. Set `STUDIO_URL` to the local URL printed by Studio.
The test checks the actual page at eight widths from 320 to 1280 pixels.
Playwright is only needed for this test.

```sh
node tests/check-studio.cjs "$STUDIO_URL"
```

## Replacing a PNG

Use `.png` for a still frame or proof sheet and `.gif` for the animated
demo. The CLI checks the extension before rendering.

```sh
hyperloop render --out figures/frame.png
hyperloop sheet --out figures/sheet.png
```

Choose a writable folder with room for a second copy. The exporter checks
the destination before rendering, writes a temporary PNG alongside it and
verifies the format, dimensions and PNG structure before replacement. A
failed or interrupted encode leaves the previous file intact. Choose a
regular file without symbolic or hard links. Avoid concurrent writers.
The final file check cannot prevent every race or protect against power loss.

Run `python -m pytest -q tests/test_png_output.py` to check interrupted
writes, links, output names and the pixels in a successful replacement.

## GIF timing and export

Use `demo --fps 24` for a 24 fps timeline. The default is 10 fps. Accepted rates
are integers from 1 to 100. GIF stores time in 10 ms units. Rounding each frame
boundary keeps the cumulative error within 5 ms. For example, six frames at
24 fps take 250 ms. Identical frames may merge. Some viewers impose a longer
minimum delay, especially above 50 fps.

The encoder writes a temporary GIF alongside the destination, then replaces
the target once encoding succeeds. Use a regular file, allow room for the new
GIF and avoid concurrent writers. The frames are still held in memory.

Run `python -m pytest -q tests/test_gif_output.py` for the export checks.
