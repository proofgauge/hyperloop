"""Dark aerospace telemetry renderer for hyperloop (NumPy + Pillow only)."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hyperloop.physics import (
    PodParams,
    TripResult,
    kantrowitz_state,
    simulate_trip,
)
from hyperloop.presets import PRESET_ORDER, PresetSpec, get_preset

BG_TOP = (7, 11, 20)
BG_BOT = (13, 19, 33)
PANEL_BG = (12, 18, 32)
PANEL_BORDER = (40, 56, 88)
TEXT_MAIN = (232, 239, 250)
TEXT_MUTED = (138, 156, 186)
TEXT_DIM = (88, 106, 138)
CYAN = (80, 226, 255)
AMBER = (255, 176, 64)
RED = (255, 84, 72)
VIOLET = (168, 140, 255)
GREEN = (88, 236, 180)
GOLD = (255, 212, 96)
STEEL = (120, 140, 170)

_FONTS = {
    "bold": "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "sans": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "mono": "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "monob": "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
}

REGIME_LABEL = {
    "unchoked-subsonic": "UNCHOKED BYPASS",
    "choked-subsonic": "CHOKED BYPASS",
    "choked-shock": "CHOKED SHOCK",
    "started-supersonic": "STARTED SUPERSONIC",
}


@lru_cache(maxsize=64)
def _font(kind: str, size: int):
    path = _FONTS[kind]
    if Path(path).exists():
        return ImageFont.truetype(path, size)
    return ImageFont.load_default()


@lru_cache(maxsize=32)
def _trip(preset_id: str, overrides: tuple[tuple[str, float], ...]) -> TripResult:
    spec = get_preset(preset_id)
    params = spec.params.with_overrides(**dict(overrides)) if overrides else spec.params
    return simulate_trip(params)


def simulate_preset(preset_id: str, overrides: dict[str, float] | None = None) -> TripResult:
    ov = tuple(sorted((k, float(v)) for k, v in (overrides or {}).items() if v is not None))
    return _trip(preset_id, ov)


def _lerp(a, b, t):
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b, strict=True))


def _backdrop(w: int, h: int) -> Image.Image:
    t = np.linspace(0, 1, h)[:, None, None]
    top = np.array(BG_TOP, dtype=float)[None, None, :]
    bot = np.array(BG_BOT, dtype=float)[None, None, :]
    arr = np.repeat(top * (1 - t) + bot * t, w, axis=1)
    return Image.fromarray(arr.astype(np.uint8), "RGB")


def _shock_colormap(v: np.ndarray, choked: bool) -> np.ndarray:
    """v in [0,1] -> RGB. Cyan laminar palette or amber/red choked palette."""
    v = np.clip(v, 0, 1)[..., None]
    if choked:
        stops = [(0.0, (14, 20, 36)), (0.35, (120, 40, 40)), (0.65, (230, 90, 50)), (0.85, (255, 170, 60)), (1.0, (255, 240, 200))]
    else:
        stops = [(0.0, (12, 22, 40)), (0.4, (20, 80, 120)), (0.7, (40, 170, 210)), (1.0, (170, 245, 255))]
    out = np.zeros(v.shape[:-1] + (3,))
    for (p0, c0), (p1, c1) in zip(stops[:-1], stops[1:], strict=True):
        m = (v[..., 0] >= p0) & (v[..., 0] <= p1)
        tt = (v - p0) / (p1 - p0)
        seg = np.array(c0) * (1 - tt) + np.array(c1) * tt
        out[m] = seg[m]
    return out


def _pressure_field(
    w: int,
    h: int,
    nose_x: float,
    tail_x: float,
    cy: float,
    r_tube: float,
    r_pod: float,
    mach: float,
    ks,
    phase_t: float,
) -> np.ndarray:
    """Stylised pressure field in the tube (pod frame), from compressible-flow cues."""
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    dx = xx - nose_x  # negative ahead (left) of nose, positive behind
    dy = yy - cy
    field = np.zeros((h, w))
    if ks.choked:
        strength = min((ks.shock_pressure_ratio - 1.0) / 1.8, 1.0)
        if mach > 1.0:
            # Detached normal shock standing ahead of the nose, slightly curved
            standoff = r_tube * (0.55 + 0.25 / max(mach, 1.0))
            sx = nose_x + standoff - 0.30 * r_tube * (dy / r_tube) ** 2
            shock = np.exp(-((xx - sx) / (0.035 * r_tube + 1.2)) ** 2)
            ahead = (xx > sx).astype(float)
            column = np.clip((sx - xx) / np.maximum(sx - nose_x, 1.0), 0, 1) * (xx <= sx) * (xx >= nose_x)
            field = 0.18 * ahead + 0.95 * shock + (0.55 + 0.4 * column) * (xx <= sx) * (xx > nose_x - r_pod)
            field *= 0.45 + 0.55 * strength
        else:
            # Subsonic piston: compression column builds ahead, decaying upstream
            decay = np.exp(-np.clip(dx, 0, None) / (r_tube * (2.2 + 2.0 * strength)))
            field = np.where(dx > 0, (0.35 + 0.6 * strength) * decay, 0.0)
            # compression waves travelling upstream
            waves = 0.5 + 0.5 * np.cos((dx / (r_tube * 0.45)) + phase_t * 6.0)
            field += np.where(dx > 0, 0.18 * strength * waves * decay, 0.0)
            field = np.where((dx <= 0) & (xx >= tail_x), 0.55 * strength, field)
        # annulus: accelerated flow, fading out past the pod ends
        ann = (np.abs(dy) > r_pod).astype(float)
        span = np.clip((nose_x + r_pod * 2.2 - xx) / (r_pod * 2.2), 0, 1) * np.clip((xx - tail_x + r_pod * 2.2) / (r_pod * 2.2), 0, 1)
        field = np.maximum(field, ann * span * (0.35 + 0.35 * strength))
        wake = xx < tail_x
        field = np.where(wake, 0.12 + 0.25 * strength * np.exp(-(tail_x - xx) / (r_tube * 1.5)) * (0.5 + 0.5 * np.sin(dy / r_tube * 5 + phase_t * 8)), field)
    else:
        # Laminar bypass: smooth streamlines squeezing through the annulus
        base = 0.10 + 0.06 * np.cos(dy / r_tube * math.pi)
        field = base.copy()
        ann = (np.abs(dy) > r_pod * 0.98).astype(float)
        span = np.clip((nose_x + r_pod * 2.5 - xx) / (r_pod * 2.5), 0, 1) * np.clip((xx - tail_x + r_pod * 2.5) / (r_pod * 2.5), 0, 1)
        speed_up = 0.45 + 0.35 * min(mach, 2.5) / 2.5
        field = field * (1 - ann * span) + speed_up * ann * span
        nose_glow = np.exp(-(((xx - nose_x) / (r_pod * 0.9)) ** 2 + (dy / (r_pod * 1.1)) ** 2)) * (xx >= nose_x - r_pod)
        field += 0.35 * nose_glow
        if mach > 1.0:
            # attached oblique bow shock lines from the nose
            mu = math.asin(min(1.0, 1.0 / mach))
            slope = math.tan(mu + 0.25 * (1 - 1 / mach))
            line_up = np.abs((xx - nose_x) * slope - (cy - r_pod * 0.2 - yy))
            line_dn = np.abs((xx - nose_x) * slope - (yy - cy + r_pod * 0.2))
            ahead = xx > nose_x
            field += np.where(ahead, 0.75 * np.exp(-(line_up / 1.6) ** 2) + 0.75 * np.exp(-(line_dn / 1.6) ** 2), 0)
            # trailing expansion/oblique waves from the tail
            lt = np.minimum(np.abs((tail_x - xx) * slope - (cy - yy)), np.abs((tail_x - xx) * slope - (yy - cy)))
            field += np.where(xx < tail_x, 0.45 * np.exp(-(lt / 1.6) ** 2), 0)
        wake = xx < tail_x
        field = np.where(wake & (np.abs(dy) < r_pod), 0.2 + 0.15 * np.sin(xx / 9.0 - phase_t * 10) * np.exp(-(tail_x - xx) / (r_tube * 3)), field)
    return np.clip(field, 0, 1)


def _draw_pod(draw: ImageDraw.ImageDraw, nose_x, tail_x, cy, r_pod, accent, s: float, compressor: bool):
    body = (196, 207, 224)
    nose_len = r_pod * 1.7
    tail_len = r_pod * 0.9
    nl = min(nose_len, (nose_x - tail_x) * 0.35)
    tl = min(tail_len, (nose_x - tail_x) * 0.2)
    top = cy - r_pod
    bot = cy + r_pod
    pts = [
        (tail_x, cy - r_pod * 0.55),
        (tail_x + tl * 0.5, top),
        (nose_x - nl, top),
        (nose_x - nl * 0.45, cy - r_pod * 0.72),
        (nose_x, cy - r_pod * 0.08),
        (nose_x, cy + r_pod * 0.08),
        (nose_x - nl * 0.45, cy + r_pod * 0.72),
        (nose_x - nl, bot),
        (tail_x + tl * 0.5, bot),
        (tail_x, cy + r_pod * 0.55),
    ]
    draw.polygon(pts, fill=body, outline=(236, 242, 252))
    # lower shading and upper highlight
    draw.polygon([(tail_x + tl * 0.5, cy + r_pod * 0.42), (nose_x - nl, cy + r_pod * 0.42), (nose_x - nl, bot), (tail_x + tl * 0.5, bot)], fill=(132, 148, 174))
    draw.line([(tail_x + tl * 0.6, top + 2 * s), (nose_x - nl, top + 2 * s)], fill=(245, 249, 255), width=max(1, round(2 * s)))
    # passenger windows
    n_win = 6
    x0 = tail_x + tl + r_pod * 0.3
    x1 = nose_x - nl - r_pod * 0.3
    if x1 > x0:
        step = (x1 - x0) / n_win
        ww = step * 0.58
        for k in range(n_win):
            xa = x0 + k * step
            draw.rounded_rectangle([xa, cy - r_pod * 0.52, xa + ww, cy - r_pod * 0.02], radius=max(1, int(2 * s)), fill=(16, 30, 56), outline=accent)
    draw.line([(tail_x + tl, cy + r_pod * 0.18), (nose_x - nl * 0.8, cy + r_pod * 0.18)], fill=accent, width=max(1, round(2.5 * s)))
    # EDS magnet pods underneath (Halbach arrays)
    for xm in (tail_x + (nose_x - tail_x) * 0.25, tail_x + (nose_x - tail_x) * 0.72):
        draw.rectangle([xm - r_pod * 0.7, bot - 1, xm + r_pod * 0.7, bot + 3 * s], fill=(90, 80, 160))
    if compressor:
        cx = nose_x - nl * 0.5
        rr = r_pod * 0.46
        draw.ellipse([cx - rr * 0.55, cy - rr, cx + rr * 0.55, cy + rr], fill=(52, 64, 90), outline=GOLD, width=max(1, round(s)))
        for k in range(7):
            ang = k * 2 * math.pi / 7 + 0.4
            draw.line([(cx, cy), (cx + rr * 0.45 * math.cos(ang), cy + rr * 0.85 * math.sin(ang))], fill=GOLD, width=max(1, round(s)))
        draw.polygon([(nose_x - 1, cy - r_pod * 0.1), (cx + rr * 0.55, cy - rr * 0.8), (cx + rr * 0.55, cy + rr * 0.8), (nose_x - 1, cy + r_pod * 0.1)], outline=GOLD)


def _draw_levitation(draw, nose_x, tail_x, cy, r_pod, r_tube, gap_px, s, phase_t):
    """EDS field lines looping from the pod floor magnets into the guideway."""
    y_floor = cy + r_pod
    y_track = cy + r_tube
    n = 7
    xs = np.linspace(tail_x + r_pod * 1.0, nose_x - r_pod * 2.0, n)
    for k, xm in enumerate(xs):
        col = _lerp((60, 90, 170), VIOLET, 0.5 + 0.5 * math.sin(phase_t * 6 + k))
        for j, spread in enumerate((0.35, 0.7, 1.05)):
            w = r_pod * spread
            depth = (y_track - y_floor) * (0.55 + 0.35 * j) + gap_px * 0.3
            pts = []
            for t in np.linspace(0, 1, 24):
                ang = math.pi * t
                pts.append((xm + w * math.cos(ang) * (1 if k % 2 == 0 else -1) * 0.9, y_floor + depth * math.sin(ang) * 0.95))
            draw.line(pts, fill=col, width=1)
    # levitation gap indicator ticks
    if gap_px > 0.5:
        draw.line([(tail_x + r_pod * 0.3, y_floor + gap_px), (nose_x - r_pod * 1.2, y_floor + gap_px)], fill=(90, 120, 180), width=1)


def render_frame(
    preset_id: str,
    phase: float = 0.62,
    width: int = 960,
    height: int = 540,
    overrides: dict[str, float] | None = None,
) -> Image.Image:
    spec: PresetSpec = get_preset(preset_id)
    trip = simulate_preset(preset_id, overrides)
    p: PodParams = trip.params
    m = trip.metrics
    i = trip.state_at(phase)
    accent = spec.accent_rgb
    s = width / 960.0

    img = _backdrop(width, height)
    draw = ImageDraw.Draw(img)
    f_title = _font("bold", max(9, round(19 * s)))
    f_sub = _font("sans", max(7, round(11 * s)))
    f_small = _font("sans", max(6, round(10 * s)))
    f_mono = _font("mono", max(6, round(11 * s)))
    f_monob = _font("monob", max(7, round(12 * s)))

    # ---------------- header
    pad = round(16 * s)
    draw.text((pad, round(9 * s)), "HYPERLOOP", font=f_title, fill=TEXT_MAIN)
    hw = draw.textlength("HYPERLOOP", font=f_title)
    draw.text((pad + hw + round(10 * s), round(15 * s)), f"{spec.title}  |  {spec.subtitle}", font=f_sub, fill=TEXT_MUTED)
    badge = spec.badge
    bw = draw.textlength(badge, font=f_monob)
    bx1 = width - pad
    bx0 = bx1 - bw - round(16 * s)
    draw.rounded_rectangle([bx0, round(9 * s), bx1, round(29 * s)], radius=round(5 * s), outline=accent, width=max(1, round(s)))
    draw.text(((bx0 + bx1) / 2, round(19 * s)), badge, font=f_monob, fill=accent, anchor="mm")
    draw.line([(pad, round(37 * s)), (width - pad, round(37 * s))], fill=PANEL_BORDER, width=1)

    # ---------------- tube view
    tx0, tx1 = pad, width - pad
    ty0, ty1 = round(46 * s), round(318 * s)
    draw.rounded_rectangle([tx0, ty0, tx1, ty1], radius=round(6 * s), fill=(9, 14, 26), outline=PANEL_BORDER)
    cy = (ty0 + ty1) / 2 + round(4 * s)
    r_tube = (ty1 - ty0) / 2 - round(30 * s)
    beta = p.blockage
    r_pod = r_tube * math.sqrt(beta) * 0.86
    pod_len = r_tube * 5.4
    prog = float(trip.x_m[i] / trip.x_m[-1])
    inner0, inner1 = tx0 + round(14 * s), tx1 - round(14 * s)
    nose_x = inner0 + pod_len + prog * (inner1 - inner0 - pod_len - r_tube * 0.4)
    tail_x = nose_x - pod_len

    v = float(trip.v_mps[i])
    mach = float(trip.mach[i])
    ks = kantrowitz_state(mach, beta, p.gas.gamma, p.compressor_mass_fraction)

    fw, fh = int(tx1 - tx0), int(ty1 - ty0)
    field = _pressure_field(fw, fh, nose_x - tx0, tail_x - tx0, cy - ty0, r_tube, r_pod, mach, ks, float(trip.t_s[i]))
    yy = np.arange(fh)[:, None] - (cy - ty0)
    inside = np.abs(yy) <= r_tube
    rgb = _shock_colormap(field, ks.choked)
    base = np.array((9, 14, 26), dtype=float)
    rgb = np.where(inside[..., None], rgb, base)
    tube_img = Image.fromarray(rgb.astype(np.uint8), "RGB")
    mask = Image.new("L", (fw, fh), 0)
    ImageDraw.Draw(mask).rounded_rectangle([1, 1, fw - 2, fh - 2], radius=round(6 * s), fill=255)
    img.paste(tube_img, (int(tx0), int(ty0)), mask)
    draw = ImageDraw.Draw(img)

    # bypass streamlines (pod frame: oncoming flow from the right, squeezed through the annulus)
    if not ks.choked:
        gap = r_tube - r_pod
        nose_tip = nose_x
        for sgn in (-1, 1):
            for frac in (0.3, 0.62, 0.9):
                y_free = cy + sgn * (r_pod * 0.25 + (r_tube - r_pod * 0.25) * frac * 0.8)
                y_ann = cy + sgn * (r_pod + gap * (0.2 + 0.6 * frac))
                pts = []
                for xx_ in np.linspace(tx0 + 4, tx1 - 4, 200):
                    if xx_ >= nose_tip + r_pod * 2.2:
                        t_ = 0.0
                    elif xx_ > nose_tip - r_pod * 0.3:
                        u = (nose_tip + r_pod * 2.2 - xx_) / (r_pod * 2.5)
                        t_ = u * u * (3 - 2 * u)
                    elif xx_ > tail_x:
                        t_ = 1.0
                    elif xx_ > tail_x - r_pod * 2.2:
                        u = (tail_x - xx_) / (r_pod * 2.2)
                        t_ = 1 - u * u * (3 - 2 * u)
                    else:
                        t_ = 0.0
                    pts.append((xx_, y_free * (1 - t_) + y_ann * t_))
                draw.line(pts, fill=(64, 150, 196), width=1)

    # tube walls with structural ribs
    wall_col = (150, 168, 196)
    for sgn in (-1, 1):
        yw = cy + sgn * r_tube
        draw.line([(tx0 + 2, yw), (tx1 - 2, yw)], fill=wall_col, width=max(2, round(3 * s)))
        draw.line([(tx0 + 2, yw + sgn * 5 * s), (tx1 - 2, yw + sgn * 5 * s)], fill=(60, 76, 104), width=max(1, round(2 * s)))
    for xr in np.linspace(tx0 + 30 * s, tx1 - 30 * s, 12):
        for sgn in (-1, 1):
            yw = cy + sgn * r_tube
            draw.line([(xr, yw), (xr, yw + sgn * 5 * s)], fill=(80, 98, 128), width=1)
    # guideway / EDS track on the floor
    draw.line([(tx0 + 2, cy + r_tube - 2 * s), (tx1 - 2, cy + r_tube - 2 * s)], fill=(110, 100, 190), width=max(1, round(2 * s)))

    gap_mm = float(trip.gap_mm[i])
    _draw_levitation(draw, nose_x, tail_x, cy, r_pod, r_tube, gap_mm / 30.0 * 6 * s, s, float(trip.t_s[i]))
    _draw_pod(draw, nose_x, tail_x, cy, r_pod, accent, s, p.compressor_mass_fraction > 0)

    # explicit shock / compression fronts ahead of the nose
    glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    if ks.choked and mach > 1.0:
        standoff = r_tube * (0.55 + 0.25 / max(mach, 1.0))
        pts = []
        for yy_ in np.linspace(-r_tube + 2, r_tube - 2, 40):
            pts.append((nose_x + standoff + 0.22 * r_tube * (yy_ / r_tube) ** 2, cy + yy_))
        lab = f"SHOCK MODEL  p/p_tube {ks.shock_pressure_ratio:.2f}"
        lw = gd.textlength(lab, font=f_small)
        shock_r = nose_x + standoff + 0.05 * r_tube
        if shock_r + round(12 * s) + lw < tx1 - round(10 * s):
            gd.text((shock_r + round(12 * s), cy - r_tube * 0.62), lab, font=f_small, fill=(255, 226, 180, 255))
        else:
            gd.text((tx0 + round(150 * s), cy - r_tube + round(8 * s)), lab, font=f_small, fill=(255, 226, 180, 255))
    elif ks.choked:
        strength = min((ks.shock_pressure_ratio - 1.0) / 1.6, 1.0)
        for k in range(1, 6):
            xw = nose_x + r_pod * 0.3 + k * r_tube * 0.55
            if xw > tx1 - 4:
                break
            alpha = int(200 * strength * (1 - k / 7))
            gd.line([(xw, cy - r_tube + 2), (xw, cy + r_tube - 2)], fill=(255, 190, 110, alpha), width=max(1, round(1.5 * s)))
        gd.text((tx0 + round(150 * s), cy - r_tube + round(8 * s)), f"COMPRESSION COLUMN  x{ks.shock_pressure_ratio:.2f}", font=f_small, fill=(255, 226, 180, 230))
    elif mach > 1.0:
        gd.text((tx0 + round(150 * s), cy - r_tube + round(8 * s)), f"OBLIQUE BOW SHOCK  M {mach:.2f}", font=f_small, fill=(200, 246, 255, 230))
    img.paste(glow, (0, 0), glow)
    draw = ImageDraw.Draw(img)

    # flow arrows in annulus
    arr_col = (255, 214, 150) if ks.choked else (170, 240, 255)
    for sgn in (-1, 1):
        ya = cy + sgn * (r_pod + r_tube) / 2
        for xa in np.linspace(nose_x + r_pod * 0.5, tail_x - r_pod * 0.4, 4):
            L = 14 * s
            draw.line([(xa + L, ya), (xa, ya)], fill=arr_col, width=max(1, round(s)))
            draw.polygon([(xa, ya), (xa + 5 * s, ya - 3 * s), (xa + 5 * s, ya + 3 * s)], fill=arr_col)
    # regime tag inside tube view (top-left) and beta label top-right
    regime = REGIME_LABEL[ks.regime]
    rcol = RED if ks.regime == "choked-shock" else (AMBER if ks.choked else CYAN)
    draw.text((tx0 + round(10 * s), ty0 + round(6 * s)), f"FLOW  {regime}", font=f_monob, fill=rcol)
    pr_txt = f"p_ahead/p_tube {ks.shock_pressure_ratio:.2f}   gap {gap_mm:.1f} mm   L/D_mag {v / p.eds_transition_mps:.0f}"
    draw.text((tx1 - round(10 * s), ty0 + round(7 * s)), pr_txt, font=f_mono, fill=TEXT_MUTED, anchor="ra")
    # station labels
    draw.text((tx0 + round(10 * s), ty1 - round(16 * s)), "DEPART", font=f_small, fill=TEXT_DIM)
    draw.text((tx1 - round(10 * s), ty1 - round(16 * s)), f"ARRIVE  {p.route_km:,.0f} km", font=f_small, fill=TEXT_DIM, anchor="ra")
    draw.text(((tx0 + tx1) / 2, ty1 - round(16 * s)), f"ROUTE {prog * 100:5.1f}%   t+{trip.t_s[i] / 60:6.2f} min", font=f_mono, fill=TEXT_MUTED, anchor="ma")

    # ---------------- profile strip
    py0, py1 = round(328 * s), round(438 * s)
    draw.rounded_rectangle([tx0, py0, tx1, py1], radius=round(6 * s), fill=PANEL_BG, outline=PANEL_BORDER)
    gx0, gx1 = tx0 + round(46 * s), tx1 - round(50 * s)
    gy0, gy1 = py0 + round(20 * s), py1 - round(18 * s)
    xk = trip.x_m / 1000.0
    vk = trip.v_mps * 3.6
    vmax = max(vk.max() * 1.15, 100)
    pw = trip.power_mw
    pmax = max(abs(pw).max() * 1.15, 1.0)
    pmin = min(pw.min() * 1.15, 0.0)
    for q in (0.0, 0.5, 1.0):
        yq = gy1 - q * (gy1 - gy0)
        draw.line([(gx0, yq), (gx1, yq)], fill=(28, 38, 62), width=1)
        draw.text((gx0 - round(5 * s), yq), f"{q * vmax:,.0f}", font=f_small, fill=TEXT_DIM, anchor="rm")
        pv = pmin + q * (pmax - pmin)
        draw.text((gx1 + round(5 * s), yq), f"{pv:.0f}", font=f_small, fill=TEXT_DIM, anchor="lm")
    # Keep both stations and short traction/braking peaks when decimating.
    plot = np.unique(np.r_[np.linspace(0, len(xk) - 1, min(600, len(xk)), dtype=int),
                           np.argmax(vk), np.argmax(pw), np.argmin(pw)])
    xs_ = gx0 + xk[plot] / p.route_km * (gx1 - gx0)
    vy = gy1 - vk[plot] / vmax * (gy1 - gy0)
    pyz = gy1 - (pw[plot] - pmin) / (pmax - pmin) * (gy1 - gy0)
    zero_y = gy1 - (0 - pmin) / (pmax - pmin) * (gy1 - gy0)
    # power fill
    poly = list(zip(xs_, pyz, strict=True)) + [(xs_[-1], zero_y), (xs_[0], zero_y)]
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.polygon(poly, fill=(255, 176, 64, 55))
    img.paste(overlay, (0, 0), overlay)
    draw = ImageDraw.Draw(img)
    draw.line(list(zip(xs_, pyz, strict=True)), fill=AMBER, width=max(1, round(1.5 * s)))
    draw.line(list(zip(xs_, vy, strict=True)), fill=CYAN, width=max(2, round(2 * s)))
    # sonic line
    snd_kmh = m["speed_of_sound_mps"] * 3.6
    if snd_kmh < vmax:
        ys_ = gy1 - snd_kmh / vmax * (gy1 - gy0)
        for xd in np.arange(gx0, gx1, 8 * s):
            draw.line([(xd, ys_), (min(xd + 4 * s, gx1), ys_)], fill=(200, 210, 230), width=1)
        draw.text((gx1 - round(4 * s), ys_ - round(2 * s)), "Mach 1", font=f_small, fill=(200, 210, 230), anchor="rb")
    # cursor
    xc = gx0 + prog * (gx1 - gx0)
    draw.line([(xc, gy0 - 2 * s), (xc, gy1 + 2 * s)], fill=TEXT_MAIN, width=max(1, round(s)))
    draw.ellipse([xc - 3 * s, gy1 - vk[i] / vmax * (gy1 - gy0) - 3 * s, xc + 3 * s, gy1 - vk[i] / vmax * (gy1 - gy0) + 3 * s], fill=CYAN)
    draw.text((tx0 + round(8 * s), py0 + round(4 * s)), "km/h", font=f_small, fill=CYAN)
    draw.text((tx1 - round(8 * s), py0 + round(4 * s)), "LIM MW", font=f_small, fill=AMBER, anchor="ra")
    draw.text(((gx0 + gx1) / 2, py0 + round(4 * s)), "VELOCITY & NET POWER vs DISTANCE", font=f_small, fill=TEXT_MUTED, anchor="ma")
    draw.text((gx0, gy1 + round(3 * s)), "0 km", font=f_small, fill=TEXT_DIM)
    draw.text((gx1, gy1 + round(3 * s)), f"{p.route_km:,.0f} km", font=f_small, fill=TEXT_DIM, anchor="ra")

    # ---------------- HUD
    hy0, hy1 = round(446 * s), height - round(8 * s)
    if p.payload_kg > 0:
        energy_key, energy_unit = "wh_per_payload_tonne_km", "Wh/t-km cargo"
    elif p.passengers > 0:
        energy_key, energy_unit = "wh_per_pax_km", "Wh/pax-km"
    else:
        energy_key, energy_unit = "wh_per_tonne_km", "Wh/t-km gross"
    cells = [
        ("SPEED", f"{v * 3.6:,.0f} km/h", f"Mach {mach:.2f}", CYAN),
        ("TUBE PRESSURE", f"{p.tube_pressure_pa:,.0f} Pa", p.gas.name, TEXT_MAIN),
        ("BLOCKAGE beta", f"{beta:.2f}", f"eff {ks.effective_blockage:.2f}" if p.compressor_mass_fraction > 0 else "A_pod/A_tube", TEXT_MAIN),
        ("KANTROWITZ MARGIN", f"{ks.kantrowitz_margin:.2f}", "choked" if ks.choked else "unchoked", rcol),
        ("TRIP TIME", f"{m['trip_time_min']:.1f} min", f"peak {m['peak_accel_g']:.2f} G", GOLD),
        ("ENERGY", f"{m[energy_key]:.1f}", energy_unit, GREEN),
    ]
    n = len(cells)
    gap = round(6 * s)
    cw = (tx1 - tx0 - gap * (n - 1)) / n
    for k, (lab, val, sub, col) in enumerate(cells):
        x0 = tx0 + k * (cw + gap)
        draw.rounded_rectangle([x0, hy0, x0 + cw, hy1], radius=round(5 * s), fill=PANEL_BG, outline=PANEL_BORDER)
        draw.text((x0 + round(8 * s), hy0 + round(5 * s)), lab, font=f_small, fill=TEXT_MUTED)
        draw.text((x0 + round(8 * s), hy0 + round(19 * s)), val, font=_font("monob", max(8, round(17 * s))), fill=col)
        draw.text((x0 + round(8 * s), hy0 + round(42 * s)), sub, font=f_small, fill=TEXT_DIM)
    return img


def render_proof_sheet(width: int = 1920, height: int | None = None) -> Image.Image:
    """3x2 comparison sheet of all six mission presets (16:9 tiles)."""
    cols, rows = 3, 2
    margin = 12
    cw = (width - margin * (cols + 1)) // cols
    ch = round(cw * 9 / 16)
    height = height or (ch * rows + margin * (rows + 1))
    sheet = _backdrop(width, height)
    for k, pid in enumerate(PRESET_ORDER):
        r, c = divmod(k, cols)
        frame = render_frame(pid, phase=_sheet_phase(pid), width=cw * 2, height=ch * 2).resize((cw, ch), Image.Resampling.LANCZOS)
        x = margin + c * (cw + margin)
        y = margin + r * (ch + margin)
        sheet.paste(frame, (x, y))
        ImageDraw.Draw(sheet).rectangle([x - 1, y - 1, x + cw, y + ch], outline=PANEL_BORDER, width=1)
    return sheet


def _sheet_phase(pid: str) -> float:
    return 0.55


def render_demo_gif(
    out_path: str | Path,
    width: int = 480,
    height: int = 270,
    fps: int = 10,
    frames_per_preset: int = 16,
    presets: tuple[str, ...] = ("kantrowitz-choke", "la-to-sf-express", "record-mach1"),
) -> Path:
    """Animated demo GIF: launch -> acceleration -> cruise, incl. Kantrowitz shock transition."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames: list[Image.Image] = []
    for pid in presets:
        trip = simulate_preset(pid)
        cruise_idx = np.nonzero(trip.phase >= 1)[0]
        end_phase = float(trip.t_s[cruise_idx[0]] / trip.t_s[-1]) if len(cruise_idx) else 0.3
        end_phase = min(0.75, end_phase + 0.25)
        for k in range(frames_per_preset):
            u = k / max(1, frames_per_preset - 1)
            phase = end_phase * u**1.3
            hi = render_frame(pid, phase=phase, width=width * 2, height=height * 2)
            frames.append(hi.resize((width, height), Image.Resampling.LANCZOS).convert("P", palette=Image.Palette.ADAPTIVE, colors=128))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, optimize=True)
    return out
