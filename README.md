# hyperloop

**Vacuum-tube maglev & Kantrowitz-limit pod simulator.** First-principles compressible-flow choking, electrodynamic suspension (EDS) levitation and linear induction motor (LIM) trip profiles, rendered as dark aerospace telemetry.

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
   - Jerk-limited acceleration to cruise, cruise, and a backward braking envelope for regenerative braking into the arrival station.
   - Reports trip time, peak km/h and Mach, peak G, peak traction and regen MW, regenerated energy (bounded by peak kinetic energy) and **Wh per passenger-km**, compared with HSR (~50) and aviation (~400).

## Mission Presets

| Preset ID | Route | Tube | beta | Cruise | Result |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `la-to-sf-express` | 560 km California corridor | 100 Pa air | 0.36 | 1,100 km/h | 31.9 min, laminar bypass with nose compressor |
| `kantrowitz-choke` | 120 km | 300 Pa air | 0.65 | 1,300 km/h | transonic choked normal shock ahead of the pod |
| `transatlantic-vac` | 5,500 km submerged tunnel | 10 Pa air | 0.30 | 3,150 km/h | Mach 2.55 started supersonic |
| `mars-tube-transit` | 2,900 km Jezero to Arcadia | 60 Pa CO2, 3.72 m/s^2 | 0.34 | 1,200 km/h | Mach 1.41 on Mars |
| `freight-heavy` | 300 km | 150 Pa air | 0.50 | 650 km/h | 90 t cargo pod, 0.3 G profile, regen recovery |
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

## Development

```bash
pytest
ruff check .
```

## License

MIT License - Copyright (c) 2026 proofgauge.
