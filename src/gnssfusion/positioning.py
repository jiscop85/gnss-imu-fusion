"""Code-differential GNSS positioning and Doppler velocity.

Differencing against a nearby base station removes satellite clock, orbit and
(on short baselines) atmospheric errors. The base correction of each satellite
is formed at the latest base epoch, so the solution is causal.
"""
import math

import numpy as np

from .geodesy import ned_rotation

C = 299792458.0
FREQ = {"G": 1575.42e6, "E": 1575.42e6, "J": 1575.42e6, "C": 1561.098e6}
MU = {"G": 3.986005e14, "J": 3.986005e14, "E": 3.986004418e14,
      "C": 3.986004418e14}
OMEGA_E = {"G": 7.2921151467e-5, "J": 7.2921151467e-5, "E": 7.2921151467e-5,
           "C": 7.292115e-5}
BEIDOU_GEO = {f"C{n:02d}" for n in (1, 2, 3, 4, 5, 59, 60, 61, 62, 63)}


def satellite_state(eph, t):
    """ECEF position (m) and clock offset (s) at GPS time t."""
    system = eph["system"]
    a = eph["sqrta"] ** 2
    tk = t - eph["toe"]
    n = math.sqrt(MU[system] / a**3) + eph["dn"]
    m = eph["m0"] + n * tk
    e, ea = eph["e"], m
    for _ in range(8):
        ea -= (ea - e * math.sin(ea) - m) / (1 - e * math.cos(ea))
    nu = math.atan2(math.sqrt(1 - e * e) * math.sin(ea), math.cos(ea) - e)
    phi = nu + eph["omega"]
    s2, c2 = math.sin(2 * phi), math.cos(2 * phi)
    u = phi + eph["cus"] * s2 + eph["cuc"] * c2
    r = a * (1 - e * math.cos(ea)) + eph["crs"] * s2 + eph["crc"] * c2
    inc = eph["i0"] + eph["idot"] * tk + eph["cis"] * s2 + eph["cic"] * c2
    we = OMEGA_E[system]
    toe_sow = eph["toe_sow"]
    node = eph["omega0"] + (eph["omegadot"] - we) * tk - we * toe_sow
    x, y = r * math.cos(u), r * math.sin(u)
    pos = (x * math.cos(node) - y * math.cos(inc) * math.sin(node),
           x * math.sin(node) + y * math.cos(inc) * math.cos(node),
           y * math.sin(inc))
    dt = t - eph["toc"]
    clock = (eph["af0"] + eph["af1"] * dt + eph["af2"] * dt * dt
             - 4.442807633e-10 * e * eph["sqrta"] * math.sin(ea))
    return np.array(pos), clock


def select_ephemeris(nav, sat, t):
    if sat in BEIDOU_GEO or sat not in nav:
        return None
    best = min(nav[sat], key=lambda eph: abs(t - eph["toe"]))
    return best if abs(t - best["toe"]) <= 4 * 3600 else None


def _rotate(vec, angle):
    """Earth rotation during signal travel (Sagnac)."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([c * vec[0] + s * vec[1], -s * vec[0] + c * vec[1], vec[2]])


def transmit_state(eph, t_rx, pseudorange, velocity=False):
    """Satellite state at transmission, expressed in the reception frame."""
    t_tx = t_rx - pseudorange / C
    _, clock = satellite_state(eph, t_tx)
    t_tx -= clock
    pos, clock = satellite_state(eph, t_tx)
    angle = OMEGA_E[eph["system"]] * (pseudorange / C)
    if not velocity:
        return _rotate(pos, angle), clock
    ahead, clock_ahead = satellite_state(eph, t_tx + 0.5)
    behind, clock_behind = satellite_state(eph, t_tx - 0.5)
    return (_rotate(pos, angle), clock, _rotate(ahead - behind, angle),
            clock_ahead - clock_behind)


def base_corrections(nav, t, sats, base_ecef):
    """Per satellite: measured minus modelled range at the base station."""
    out = {}
    for sat, (code, _, _) in sats.items():
        eph = select_ephemeris(nav, sat, t)
        if eph is None:
            continue
        pos, clock = transmit_state(eph, t, code)
        out[sat] = code - (np.linalg.norm(pos - base_ecef) - C * clock)
    return out


def _robust_lsq(H, y, sigma, iterations=4):
    """Huber-weighted least squares: solution, covariance and residuals."""
    weight = 1 / sigma
    for _ in range(iterations):
        Hw = H * weight[:, None]
        x, *_ = np.linalg.lstsq(Hw, y * weight, rcond=None)
        res = y - H @ x
        norm = np.abs(res) / sigma
        weight = np.sqrt(np.minimum(1.0, 1.5 / np.maximum(norm, 1e-9))) / sigma
    Hw = H * weight[:, None]
    scale = max(1.0, np.sum((res * weight) ** 2) / max(1, len(y) - len(x)))
    return x, np.linalg.pinv(Hw.T @ Hw) * scale, res


def solve_epoch(nav, t, sats, corrections, x0, to_ned, min_elevation=15.0,
                min_snr=30.0):
    """Position (ECEF), velocity (ECEF) and their covariances, or None."""
    up = -to_ned[2]
    rows = []
    for sat, (code, doppler, snr) in sats.items():
        if sat not in corrections or not snr >= min_snr:
            continue
        eph = select_ephemeris(nav, sat, t)
        pos, clock, vel, drift = transmit_state(eph, t, code, velocity=True)
        line = pos - x0
        elevation = math.asin(float(line @ up) / np.linalg.norm(line))
        if elevation < math.radians(min_elevation):
            continue
        noise = 10 ** (-(snr - 45) / 20) / math.sqrt(math.sin(elevation))
        rows.append((sat[0], code - corrections[sat], pos, clock, vel,
                     drift, -doppler * C / FREQ[sat[0]], noise))
    systems = sorted({r[0] for r in rows})
    if len(rows) < 5 + len(systems):  # keep at least two redundant ranges
        return None

    pos_s = np.array([r[2] for r in rows])
    measured = np.array([r[1] + C * r[3] for r in rows])
    noise = np.array([r[7] for r in rows])
    clocks = np.array([[r[0] == s for s in systems] for r in rows], float)
    x, clk = np.array(x0, float), np.zeros(len(systems))
    for _ in range(8):
        line = pos_s - x
        rho = np.linalg.norm(line, axis=1)
        H = np.hstack([-line / rho[:, None], clocks])
        y = measured - rho - clocks @ clk
        dx, cov, res = _robust_lsq(H, y, noise)
        x, clk = x + dx[:3], clk + dx[3:]
        if np.linalg.norm(dx[:3]) < 1e-3:
            break
    if np.sqrt(np.median(res**2)) > 30:
        return None

    unit = (pos_s - x) / np.linalg.norm(pos_s - x, axis=1)[:, None]
    rate = np.array([r[6] for r in rows])
    vel_s = np.array([r[4] for r in rows])
    drift_s = np.array([r[5] for r in rows])
    ok = np.isfinite(rate)
    velocity, vel_cov = np.full(3, np.nan), np.full((3, 3), np.nan)
    if ok.sum() >= 6:
        sagnac = 7.2921151467e-5 / C * (
            vel_s[:, 1] * x[0] - vel_s[:, 0] * x[1])
        y = rate - np.sum(unit * vel_s, axis=1) - sagnac + C * drift_s
        H = np.hstack([-unit, np.ones((len(rows), 1))])
        sol, cov_v, _ = _robust_lsq(H[ok], y[ok], 0.08 * noise[ok])
        # Reject velocities that the Doppler measurements do not agree on.
        fit = (y[ok] - H[ok] @ sol) / noise[ok]
        if np.median(np.abs(fit)) < 0.5:
            velocity, vel_cov = sol[:3], cov_v[:3, :3]
    return x, velocity, cov[:3, :3], vel_cov, len(rows)


def solve_run(rover_epochs, base_epochs, nav, base_ecef, origin_llh,
              max_sigma=50.0):
    """Solve every rover epoch. Arrays are NED; unsolved epochs are NaN."""
    to_ned = ned_rotation(origin_llh)
    base_iter = iter(base_epochs)
    upcoming = next(base_iter, None)
    base_time, corrections = None, {}
    out = {k: [] for k in ("t", "pos", "vel", "pos_cov", "vel_cov", "nsat")}
    x0 = np.array(base_ecef, float)
    for t, sats in rover_epochs:
        while upcoming is not None and upcoming[0] <= t + 1e-3:
            base_time = upcoming[0]
            corrections = base_corrections(nav, base_time, upcoming[1], base_ecef)
            upcoming = next(base_iter, None)
        solution = None
        if base_time is not None and t - base_time < 2.0:
            solution = solve_epoch(nav, t, sats, corrections, x0, to_ned)
        out["t"].append(t)
        if solution is not None:
            # Poor geometry or inconsistent ranges: better no fix than a bad one.
            horizontal = (to_ned @ solution[2] @ to_ned.T)[:2, :2]
            if math.sqrt(np.trace(horizontal)) > max_sigma:
                solution = None
        if solution is None:
            out["pos"].append(np.full(3, np.nan))
            out["vel"].append(np.full(3, np.nan))
            out["pos_cov"].append(np.full((3, 3), np.nan))
            out["vel_cov"].append(np.full((3, 3), np.nan))
            out["nsat"].append(0)
            continue
        x, v, cov, vcov, nsat = solution
        out["pos"].append(to_ned @ (x - base_ecef))
        out["vel"].append(to_ned @ v)
        out["pos_cov"].append(to_ned @ cov @ to_ned.T)
        out["vel_cov"].append(to_ned @ vcov @ to_ned.T)
        out["nsat"].append(nsat)
    return {k: np.array(v) for k, v in out.items()}
