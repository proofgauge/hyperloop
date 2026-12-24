"""First-principles physics core for hyperloop vacuum-tube maglev pods.

Models, all evaluated with NumPy on the CPU:

* Compressible flow through the pod/tube annulus and the Kantrowitz limit
  (Kantrowitz & Donaldson, 1945): isentropic area-Mach relation, subsonic
  annulus choking, normal-shock total-pressure loss and the shock standoff
  pressure rise ahead of an unstarted pod.
* Electrodynamic suspension (EDS): lift build-up, levitation gap and
  eddy-current magnetic drag versus speed (null-flux track, cf. Post & Ryutov).
* Linear induction motor (LIM) trip profile: jerk-limited acceleration,
  cruise and regenerative braking, with an energy balance giving
  Wh per passenger-km.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

G0 = 9.80665

# Reference energy intensities (well-to-wheel / tank-to-wake averages, Wh per passenger-km)
HSR_WH_PER_PAX_KM = 50.0
AVIATION_WH_PER_PAX_KM = 400.0


@dataclass(frozen=True)
class Gas:
    """Ideal-gas properties of the residual tube atmosphere."""

    name: str
    gamma: float
    r_specific: float  # J/(kg K)


AIR = Gas("dry air", 1.400, 287.05)
CO2 = Gas("CO2", 1.289, 188.92)


@dataclass(frozen=True)
class PodParams:
    """Declarative mission definition for one tube-pod run."""

    route_km: float = 560.0
    tube_pressure_pa: float = 100.0
    tube_diameter_m: float = 4.0
    blockage: float = 0.36  # beta = A_pod / A_tube
    cruise_kmh: float = 1100.0
    max_accel_g: float = 0.20  # passenger-comfort limit on |a|
    jerk_g_s: float = 0.05
    mass_kg: float = 30000.0
    passengers: int = 28
    payload_kg: float = 0.0  # cargo mass (counted in mass_kg)
    gravity: float = G0
    gas: Gas = AIR
    temperature_k: float = 293.15
    compressor_mass_fraction: float = 0.0  # share of tube mass flow swallowed by the nose compressor
    compressor_pr: float = 3.0
    eds_transition_mps: float = 8.0
    eds_peak_drag_n: float = 0.0  # 0 -> auto from weight (peak drag ~ W/8)
    lim_efficiency: float = 0.85
    regen_efficiency: float = 0.75
    hotel_kw: float = 60.0
    cd_base: float = 0.22

    def with_overrides(self, **kw: float | None) -> PodParams:
        clean = {k: v for k, v in kw.items() if v is not None}
        return replace(self, **clean) if clean else self


# --------------------------------------------------------------------------- compressible flow
def area_mach_ratio(mach: float | np.ndarray, gamma: float = 1.4) -> float | np.ndarray:
    """Isentropic A/A* for a given Mach number (always >= 1)."""
    m = np.maximum(np.asarray(mach, dtype=float), 1e-9)
    e = (gamma + 1.0) / (2.0 * (gamma - 1.0))
    out = (1.0 / m) * ((2.0 / (gamma + 1.0)) * (1.0 + 0.5 * (gamma - 1.0) * m * m)) ** e
    return float(out) if np.isscalar(mach) else out


def normal_shock_total_pressure_ratio(mach: float | np.ndarray, gamma: float = 1.4) -> float | np.ndarray:
    """Stagnation pressure ratio p02/p01 across a normal shock (1 for M <= 1)."""
    m = np.asarray(mach, dtype=float)
    ms = np.maximum(m, 1.0)
    t1 = ((gamma + 1.0) * ms * ms / ((gamma - 1.0) * ms * ms + 2.0)) ** (gamma / (gamma - 1.0))
    t2 = ((gamma + 1.0) / (2.0 * gamma * ms * ms - (gamma - 1.0))) ** (1.0 / (gamma - 1.0))
    out = np.where(m <= 1.0, 1.0, t1 * t2)
    return float(out) if np.isscalar(mach) or m.ndim == 0 else out


def normal_shock_static_pressure_ratio(mach: float | np.ndarray, gamma: float = 1.4) -> float | np.ndarray:
    """Static pressure ratio p2/p1 across a normal shock (1 for M <= 1)."""
    m = np.asarray(mach, dtype=float)
    out = np.where(m <= 1.0, 1.0, 1.0 + 2.0 * gamma / (gamma + 1.0) * (m * m - 1.0))
    return float(out) if np.isscalar(mach) or m.ndim == 0 else out


def speed_of_sound(gas: Gas = AIR, temperature_k: float = 293.15) -> float:
    return math.sqrt(gas.gamma * gas.r_specific * temperature_k)


def kantrowitz_bypass_ratio(mach: float | np.ndarray, gamma: float = 1.4) -> float | np.ndarray:
    """Minimum annulus-to-tube area ratio (1 - beta) for self-starting at supersonic Mach.

    Below the Kantrowitz-Donaldson limit the swallowed normal shock cannot pass
    the throat (annulus) and stands ahead of the pod.
    """
    m = np.asarray(mach, dtype=float)
    out = normal_shock_total_pressure_ratio(np.maximum(m, 1.0), gamma) / area_mach_ratio(np.maximum(m, 1.0), gamma)
    return float(out) if np.isscalar(mach) or m.ndim == 0 else out


def isentropic_bypass_ratio(mach: float | np.ndarray, gamma: float = 1.4) -> float | np.ndarray:
    """Minimum annulus ratio for isentropic (started, shock-free supersonic) operation: A*/A."""
    m = np.asarray(mach, dtype=float)
    out = 1.0 / area_mach_ratio(np.maximum(m, 1.0), gamma)
    return float(out) if np.isscalar(mach) or m.ndim == 0 else out


def subsonic_choke_mach(bypass: float, gamma: float = 1.4) -> float:
    """Pod Mach at which the annular gap first chokes for subsonic approach."""
    bypass = min(max(bypass, 1e-6), 1.0)
    if bypass >= 1.0:
        return 1.0
    target = 1.0 / bypass  # A/A* needed
    lo, hi = 1e-4, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if area_mach_ratio(mid, gamma) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _solve_mach_for_bypass(bypass: float, fn, gamma: float, lo: float = 1.0, hi: float = 60.0) -> float:
    """Solve fn(M) = bypass on the supersonic branch where fn decreases with M."""
    if bypass >= fn(lo, gamma):
        return lo
    if bypass <= fn(hi, gamma):
        return hi
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if fn(mid, gamma) > bypass:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class KantrowitzState:
    mach: float
    blockage: float
    effective_blockage: float
    bypass_ratio: float
    subsonic_choke_mach: float  # isentropic limit Mach for this blockage
    kantrowitz_mach: float  # supersonic Kantrowitz (self-start) Mach
    kantrowitz_margin: float  # flow capacity / demand (>1 unchoked)
    choked: bool
    regime: str  # "unchoked-subsonic" | "choked-subsonic" | "choked-shock" | "started-supersonic"
    shock_pressure_ratio: float  # p_ahead / p_tube
    required_bypass: float


def kantrowitz_state(
    mach: float,
    blockage: float,
    gamma: float = 1.4,
    compressor_mass_fraction: float = 0.0,
) -> KantrowitzState:
    """Classify the pod flow regime against the isentropic and Kantrowitz limits.

    Capacity = passive annulus throughput + nose-compressor throughput, both
    normalised by the tube mass flow the pod sweeps.

    * M <= 1: capacity = (1 - beta) * (A/A*)(M) + c  (isentropic limit)
    * M > 1:  capacity = (1 - beta) / sigma_K(M) + c  (Kantrowitz-Donaldson limit,
      normal shock swallowed by the annulus)

    Capacity < 1 means the bypass is choked and the pod pushes a compressed
    column (subsonic) or a normal shock (supersonic) ahead of itself.
    """
    beta = min(max(blockage, 0.01), 0.95)
    comp = min(max(compressor_mass_fraction, 0.0), 0.95)
    bypass = 1.0 - beta
    m = max(float(mach), 1e-3)

    # Critical Mach numbers without compressor (isentropic subsonic limit, Kantrowitz restart)
    m_sub = subsonic_choke_mach(bypass, gamma)
    k_inf = kantrowitz_bypass_ratio(60.0, gamma)
    m_k = 1.0 if bypass >= 1.0 else _solve_mach_for_bypass(bypass, kantrowitz_bypass_ratio, gamma)
    if bypass <= k_inf:
        m_k = math.inf

    if m <= 1.0:
        required = 1.0 / area_mach_ratio(m, gamma)
        passive = bypass * area_mach_ratio(m, gamma)
    else:
        required = kantrowitz_bypass_ratio(m, gamma)
        passive = bypass / required
    capacity = passive + comp
    choked = capacity < 1.0
    if m <= 1.0:
        regime = "choked-subsonic" if choked else "unchoked-subsonic"
    else:
        regime = "choked-shock" if choked else "started-supersonic"

    if not choked:
        pr = 1.0
        if regime == "started-supersonic":
            pr = 1.0 + 0.25 * beta * (m * m - 1.0) * 0.3  # weak attached bow shock
    elif m <= 1.0:
        # Piston-like column: upstream compression grows with the capacity deficit
        pr = 1.0 + 1.6 * (1.0 - capacity) * (0.4 + beta) + 0.8 * m * m * (1.0 - capacity)
    else:
        p2p1 = normal_shock_static_pressure_ratio(m, gamma)
        m2sq = (1.0 + 0.5 * (gamma - 1.0) * m * m) / (gamma * m * m - 0.5 * (gamma - 1.0))
        stag = (1.0 + 0.5 * (gamma - 1.0) * m2sq) ** (gamma / (gamma - 1.0))
        pr = p2p1 * (1.0 + 0.6 * (stag - 1.0)) * (1.0 + 0.5 * (1.0 - capacity))
    return KantrowitzState(
        mach=float(mach),
        blockage=float(beta),
        effective_blockage=float(max(beta * (1.0 - comp), 0.0)),
        bypass_ratio=float(bypass),
        subsonic_choke_mach=float(m_sub),
        kantrowitz_mach=float(m_k),
        kantrowitz_margin=float(capacity),
        choked=bool(choked),
        regime=regime,
        shock_pressure_ratio=float(pr),
        required_bypass=float(required),
    )


# --------------------------------------------------------------------------- EDS levitation
def eds_lift_fraction(speed_mps: float | np.ndarray, v_t: float = 8.0) -> float | np.ndarray:
    """Normalised EDS lift: (v/vt)^2 / (1 + (v/vt)^2)."""
    x = np.asarray(speed_mps, dtype=float) / v_t
    out = x * x / (1.0 + x * x)
    return float(out) if np.isscalar(speed_mps) else out


def eds_drag_n(speed_mps: float | np.ndarray, weight_n: float, v_t: float = 8.0, peak_drag_n: float = 0.0):
    """Eddy-current magnetic drag: rises to a peak near v_t, then decays ~ 1/v."""
    peak = peak_drag_n if peak_drag_n > 0 else weight_n / 8.0
    x = np.asarray(speed_mps, dtype=float) / v_t
    out = peak * 2.0 * x / (1.0 + x * x)
    return float(out) if np.isscalar(speed_mps) else out


def eds_lift_to_drag(speed_mps: float | np.ndarray, v_t: float = 8.0):
    """EDS lift-to-drag ratio = v / v_t (above levitation), characteristic of EDS."""
    out = np.asarray(speed_mps, dtype=float) / v_t
    return float(out) if np.isscalar(speed_mps) else out


def eds_gap_mm(speed_mps: float | np.ndarray, v_t: float = 8.0, nominal_gap_mm: float = 30.0):
    """Levitation gap: 0 on wheels below lift-off, rising toward the cruise clearance."""
    frac = np.asarray(eds_lift_fraction(speed_mps, v_t), dtype=float)
    airborne = np.clip((frac - 0.5) / 0.5, 0.0, 1.0)
    out = nominal_gap_mm * airborne * (0.55 + 0.45 * frac)
    return float(out) if np.isscalar(speed_mps) else out


# --------------------------------------------------------------------------- trip simulation
@dataclass
class TripResult:
    params: PodParams
    t_s: np.ndarray
    x_m: np.ndarray
    v_mps: np.ndarray
    a_mps2: np.ndarray
    phase: np.ndarray  # 0 accel, 1 cruise, 2 brake, 3 stopped
    mach: np.ndarray
    power_mw: np.ndarray  # LIM electrical power (+ traction, - regen)
    drag_aero_n: np.ndarray
    drag_mag_n: np.ndarray
    gap_mm: np.ndarray
    metrics: dict[str, float] = field(default_factory=dict)

    def state_at(self, phase_frac: float) -> int:
        """Index of the sample at a fraction of trip time."""
        f = min(max(phase_frac, 0.0), 1.0)
        return round(f * (len(self.t_s) - 1))

    def telemetry(self) -> dict[str, float | str]:
        return dict(self.metrics)


def _aero_drag(p: PodParams, v: float, ks: KantrowitzState, rho: float, a_pod: float) -> tuple[float, float]:
    """Return (aero drag N, compressor shaft power W)."""
    annulus_factor = 1.0 / max(ks.bypass_ratio, 0.05) ** 2
    d = 0.5 * rho * v * v * p.cd_base * a_pod * annulus_factor
    if ks.choked:
        d += (ks.shock_pressure_ratio - 1.0) * p.tube_pressure_pa * a_pod * 1.0
    elif ks.regime == "started-supersonic":
        d += (ks.shock_pressure_ratio - 1.0) * p.tube_pressure_pa * a_pod
    p_comp = 0.0
    if p.compressor_mass_fraction > 0.0 and v > 1.0:
        a_tube = a_pod / max(p.blockage, 0.01)
        m_dot = rho * v * a_tube * p.compressor_mass_fraction
        cp = p.gas.gamma * p.gas.r_specific / (p.gas.gamma - 1.0)
        t_stag = p.temperature_k * (1.0 + 0.5 * (p.gas.gamma - 1.0) * ks.mach**2)
        spec = cp * t_stag * (p.compressor_pr ** ((p.gas.gamma - 1.0) / p.gas.gamma) - 1.0) / 0.85
        p_comp = m_dot * spec
        # Compressor discharge can be vectored aft (Meredith-like recovery): partial thrust credit
        # aft-vectored discharge recovers momentum: credit capped at 30% of aero drag
        d -= min(0.35 * m_dot * v, 0.30 * d)
    return max(d, 0.0), p_comp


def simulate_trip(params: PodParams, dt: float = 0.25, samples: int = 600) -> TripResult:
    """Integrate a full station-to-station run with a jerk-limited LIM profile."""
    p = params
    g = p.gravity
    a_lim = max(p.max_accel_g, 0.005) * G0  # traction limit expressed in Earth g
    j_lim = max(p.jerk_g_s, 1e-3) * G0
    route = p.route_km * 1000.0
    v_cruise = p.cruise_kmh / 3.6
    a_tube = math.pi * (p.tube_diameter_m / 2.0) ** 2
    a_pod = p.blockage * a_tube
    rho = p.tube_pressure_pa / (p.gas.r_specific * p.temperature_k)
    c_snd = speed_of_sound(p.gas, p.temperature_k)
    weight = p.mass_kg * g

    # Ideal jerk-limited speed profile: forward kinematic integration, then a
    # backward braking envelope; drag is supplied by the LIM as tractive force.
    dt = float(min(dt, max(route / v_cruise / 3000.0, 0.02)))
    n_max = int(4 * route / max(v_cruise, 1.0) / dt) + 10000
    vf = np.zeros(n_max)
    af = np.zeros(n_max)
    xf = np.zeros(n_max)
    v = a = x = 0.0
    i_end = n_max - 1
    for i in range(1, n_max):
        a_t = a_lim if v < v_cruise - a * a / (2.0 * j_lim) else 0.0
        a += float(np.clip(a_t - a, -j_lim * dt, j_lim * dt))
        v_prev = v
        v = v + a * dt
        if a_t == 0.0 and v >= v_cruise and a <= 0.0:
            v = v_cruise
        x += 0.5 * (v_prev + v) * dt
        vf[i], af[i], xf[i] = v, a, x
        if x >= route:
            i_end = i
            break
    vf, af, xf = vf[: i_end + 1], af[: i_end + 1], xf[: i_end + 1]
    # Backward pass: fastest speed from which the pod can still stop at the station
    back_v, back_a, back_d = [0.0], [0.0], [0.0]
    v = a = dist = 0.0
    for _ in range(n_max):
        a_t = -a_lim if v < v_cruise - a * a / (2.0 * j_lim) else 0.0
        a += float(np.clip(a_t - a, -j_lim * dt, j_lim * dt))
        v_prev = v
        v = v - a * dt
        if a_t == 0.0 and v >= v_cruise and a >= 0.0:
            v = v_cruise
        dist += 0.5 * (v_prev + v) * dt
        back_v.append(v)
        back_a.append(a)
        back_d.append(dist)
        if v >= v_cruise and a_t == 0.0:
            break
    back_v_arr = np.array(back_v)
    back_a_arr = np.array(back_a)
    back_d_arr = np.array(back_d)
    remaining = np.maximum(route - xf, 0.0)
    vb = np.interp(remaining, back_d_arr, back_v_arr)
    ab = np.interp(remaining, back_d_arr, back_a_arr)
    use_brake = vb < vf - 1e-9
    v_arr = np.where(use_brake, vb, vf)
    a_arr = np.where(use_brake, ab, af)
    x_arr = np.concatenate([[0.0], np.cumsum(0.5 * (v_arr[1:] + v_arr[:-1]) * dt)])
    x_arr *= route / x_arr[-1]
    t_arr = np.arange(len(v_arr)) * dt
    ph_arr = np.where(use_brake, 2, np.where(v_arr >= v_cruise * 0.999, 1, 0))
    ph_arr[-1] = 3
    v_arr[-1] = 0.0

    mach = v_arr / c_snd
    n = len(t_arr)
    drag_a = np.zeros(n)
    drag_m = np.zeros(n)
    p_comp = np.zeros(n)
    states: list[KantrowitzState] = []
    table: dict[int, KantrowitzState] = {}
    for i in range(n):
        key = round(float(mach[i]) * 2000.0)
        ks = table.get(key)
        if ks is None:
            ks = kantrowitz_state(float(mach[i]), p.blockage, p.gas.gamma, p.compressor_mass_fraction)
            table[key] = ks
        states.append(ks)
        drag_a[i], p_comp[i] = _aero_drag(p, float(v_arr[i]), ks, rho, a_pod)
    drag_m = np.asarray(eds_drag_n(v_arr, weight, p.eds_transition_mps, p.eds_peak_drag_n), dtype=float)
    gap = np.asarray(eds_gap_mm(v_arr, p.eds_transition_mps), dtype=float)

    f_trac = p.mass_kg * a_arr + drag_a + drag_m
    power = np.where(f_trac >= 0, f_trac * v_arr / p.lim_efficiency, f_trac * v_arr * p.regen_efficiency)
    power = power + p_comp + p.hotel_kw * 1000.0
    power_mw = power / 1e6

    # Energy accounting (J)
    dtv = np.diff(t_arr)
    p_mid = 0.5 * (power[:-1] + power[1:])
    e_traction = float(np.sum(np.clip(p_mid - p.hotel_kw * 1000.0, 0, None) * dtv))
    e_regen = float(-np.sum(np.clip(p_mid - p.hotel_kw * 1000.0, None, 0) * dtv))
    e_hotel = p.hotel_kw * 1000.0 * float(t_arr[-1])
    e_net = e_traction - e_regen + e_hotel
    ke_peak = 0.5 * p.mass_kg * float(v_arr.max()) ** 2
    pax = max(p.passengers, 1)
    wh_per_pax_km = e_net / 3600.0 / (pax * p.route_km)

    i_peak = int(np.argmax(v_arr))
    ks_peak = states[i_peak]
    choked_mask = np.array([s.choked for s in states])
    cruise_mask = ph_arr == 1
    m_cruise = float(np.median(mach[cruise_mask])) if cruise_mask.any() else float(mach[i_peak])
    ks_cruise = kantrowitz_state(m_cruise, p.blockage, p.gas.gamma, p.compressor_mass_fraction)
    metrics: dict[str, float] = {
        "trip_time_s": float(t_arr[-1]),
        "trip_time_min": float(t_arr[-1] / 60.0),
        "route_km": float(p.route_km),
        "peak_speed_kmh": float(v_arr.max() * 3.6),
        "peak_mach": float(mach.max()),
        "cruise_mach": m_cruise,
        "peak_accel_g": float(np.max(np.abs(a_arr)) / G0),
        "peak_power_mw": float(np.max(power_mw)),
        "peak_regen_mw": float(-np.min(power_mw)),
        "energy_traction_kwh": e_traction / 3.6e6,
        "energy_regen_kwh": e_regen / 3.6e6,
        "energy_net_kwh": e_net / 3.6e6,
        "regen_fraction_of_peak_ke": e_regen / max(ke_peak, 1.0),
        "wh_per_pax_km": float(wh_per_pax_km),
        "wh_per_tonne_km": float(e_net / 3600.0 / ((p.mass_kg / 1000.0) * p.route_km)),
        "tube_pressure_pa": float(p.tube_pressure_pa),
        "blockage": float(p.blockage),
        "effective_blockage": ks_peak.effective_blockage,
        "subsonic_choke_mach": ks_peak.subsonic_choke_mach,
        "kantrowitz_mach": ks_peak.kantrowitz_mach,
        "kantrowitz_margin": ks_cruise.kantrowitz_margin,
        "cruise_regime": ks_cruise.regime,
        "peak_shock_pressure_ratio": float(max(s.shock_pressure_ratio for s in states)),
        "choked_time_fraction": float(np.mean(choked_mask)),
        "speed_of_sound_mps": c_snd,
        "cruise_gap_mm": float(gap[i_peak]),
        "cruise_lift_to_drag": float(eds_lift_to_drag(float(v_arr.max()), p.eds_transition_mps)),
        "hsr_wh_per_pax_km": HSR_WH_PER_PAX_KM,
        "aviation_wh_per_pax_km": AVIATION_WH_PER_PAX_KM,
    }
    return TripResult(
        params=p,
        t_s=t_arr,
        x_m=x_arr,
        v_mps=v_arr,
        a_mps2=a_arr,
        phase=ph_arr,
        mach=mach,
        power_mw=power_mw,
        drag_aero_n=drag_a,
        drag_mag_n=drag_m,
        gap_mm=gap,
        metrics=metrics,
    )


def kantrowitz_curve(blockage: float, gamma: float = 1.4, compressor: float = 0.0, m_max: float = 3.0, n: int = 240):
    """Arrays (mach, margin, choked) across Mach for plotting the Kantrowitz map."""
    ms = np.linspace(0.01, m_max, n)
    margin = np.zeros(n)
    choked = np.zeros(n, dtype=bool)
    pr = np.zeros(n)
    for i, m in enumerate(ms):
        ks = kantrowitz_state(float(m), blockage, gamma, compressor)
        margin[i], choked[i], pr[i] = ks.kantrowitz_margin, ks.choked, ks.shock_pressure_ratio
    return ms, margin, choked, pr
