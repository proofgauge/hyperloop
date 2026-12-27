"""Command-line interface for hyperloop."""

from __future__ import annotations

import argparse
import json

from hyperloop._output import PngOutput, check_output
from hyperloop.presets import PRESET_ORDER, get_preset, list_presets
from hyperloop.renderer import render_demo_gif, render_frame, render_proof_sheet, simulate_preset
from hyperloop.studio import serve_studio, telemetry_payload


def _add_overrides(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", default="la-to-sf-express", choices=PRESET_ORDER, help="Mission preset ID")
    p.add_argument("--pressure", type=float, default=None, dest="tube_pressure_pa", help="Tube pressure [Pa]")
    p.add_argument("--beta", type=float, default=None, dest="blockage", help="Blockage ratio A_pod/A_tube")
    p.add_argument("--speed", type=float, default=None, dest="cruise_kmh", help="Target cruise speed [km/h]")
    p.add_argument("--accel", type=float, default=None, dest="max_accel_g", help="Max acceleration [g]")


def _overrides(args: argparse.Namespace) -> dict[str, float]:
    return {k: getattr(args, k) for k in ("tube_pressure_pa", "blockage", "cruise_kmh", "max_accel_g") if getattr(args, k) is not None}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hyperloop", description="Vacuum-tube maglev & Kantrowitz-limit pod simulator")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("list", help="List mission presets")

    sim = sub.add_parser("simulate", help="Print trip telemetry")
    _add_overrides(sim)
    sim.add_argument("--json", action="store_true", help="Emit JSON")
    sim.add_argument("--series", action="store_true", help="Include trip samples in JSON")

    ren = sub.add_parser("render", help="Render one telemetry frame (PNG)")
    _add_overrides(ren)
    ren.add_argument("--phase", type=float, default=0.55, help="Trip phase 0..1")
    ren.add_argument("--out", default="hyperloop-frame.png")
    ren.add_argument("--width", type=int, default=960)
    ren.add_argument("--height", type=int, default=540)

    sheet = sub.add_parser("sheet", help="Render the 3x2 six-preset proof sheet")
    sheet.add_argument("--out", default="docs/proof-sheet.png")
    sheet.add_argument("--width", type=int, default=1920)

    demo = sub.add_parser("demo", help="Render the animated demo GIF")
    demo.add_argument("--out", default="docs/demo.gif")
    demo.add_argument("--fps", type=int, default=10)

    studio = sub.add_parser("studio", help="Launch the local dark-mode web studio")
    studio.add_argument("--host", default="127.0.0.1")
    studio.add_argument("--port", type=int, default=8765)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


def _run(args: argparse.Namespace) -> int:
    cmd = args.command or "list"

    if cmd == "list":
        for spec in list_presets():
            p = spec.params
            print(f"{spec.preset_id:<18} {p.route_km:>7,.0f} km  {p.tube_pressure_pa:>6.0f} Pa  beta {p.blockage:.2f}  {p.cruise_kmh:>5.0f} km/h  {spec.title}")
        return 0

    if cmd == "simulate":
        if args.series and not args.json:
            raise ValueError("--series requires --json")
        payload = telemetry_payload(args.preset, _overrides(args))
        if args.series:
            trip = simulate_preset(args.preset, _overrides(args))
            payload["series"] = {name: getattr(trip, name).tolist() for name in (
                "t_s", "x_m", "v_mps", "a_mps2", "mach", "power_mw",
            )}
        if args.json:
            print(json.dumps(payload, indent=2, allow_nan=False))
        else:
            m = payload["metrics"]
            print(f"hyperloop :: {get_preset(args.preset).title}")
            for k in (
                "trip_time_min", "peak_speed_kmh", "peak_mach", "peak_accel_g", "peak_power_mw", "peak_regen_mw",
                "kantrowitz_margin", "cruise_regime", "energy_regen_kwh", "energy_net_kwh",
                "wh_per_pax_km", "wh_per_tonne_km", "wh_per_payload_tonne_km",
            ):
                v = m[k]
                if v is None:
                    continue
                print(f"  {k:<22} {v:.3f}" if isinstance(v, float) else f"  {k:<22} {v}")
        return 0

    if cmd == "render":
        output = PngOutput(args.out)
        image = render_frame(args.preset, phase=args.phase, width=args.width, height=args.height, overrides=_overrides(args))
        out = output.save(image)
        print(f"wrote {out}")
        return 0

    if cmd == "sheet":
        output = PngOutput(args.out)
        out = output.save(render_proof_sheet(width=args.width))
        print(f"wrote {out}")
        return 0

    if cmd == "demo":
        check_output(args.out, ".gif")
        out = render_demo_gif(args.out, fps=args.fps)
        print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")
        return 0

    if cmd == "studio":
        serve_studio(args.host, args.port)
        return 0

    simulate_preset(args.preset)  # pragma: no cover
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
