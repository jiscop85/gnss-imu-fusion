"""Run the filter (and optional offline smoother) over one recorded drive."""
from dataclasses import dataclass

import numpy as np

from .eskf import ESKF, ImuNoise, exp_so3, level_attitude


@dataclass
class Config:
    constraints: bool = True  # non-holonomic and standstill updates
    accel_noise: float = 0.05
    gyro_noise: float = 0.002
    position_scale: float = 2.0  # inflation of the GNSS position sigma
    position_floor: float = 0.5  # m
    velocity_scale: float = 2.0
    velocity_floor: float = 0.05  # m/s
    still_sigma: float = 0.05  # m/s
    nhc_sigma: float = 1.0  # m/s
    nhc_turn: float = 4.0  # extra m/s per rad/s of yaw rate
    still_accel_std: float = 0.08  # m/s^2
    still_gyro_std: float = 0.005  # rad/s


@dataclass
class Result:
    position: np.ndarray  # antenna position per GNSS epoch, causal
    smoothed: np.ndarray  # same, using the whole drive (offline)
    start: int  # first epoch with an estimate


def rolling_std(x, window):
    """Norm of the per-axis standard deviation over the trailing window."""
    pad = np.vstack([np.zeros(3), x])
    s1 = np.cumsum(pad, axis=0)
    s2 = np.cumsum(pad**2, axis=0)
    out = np.full(len(x), np.inf)
    mean = (s1[window:] - s1[:-window]) / window
    var = (s2[window:] - s2[:-window]) / window - mean**2
    out[window - 1:] = np.sqrt(np.maximum(var, 0).sum(axis=1))
    return out


def self_consistent(gnss, tolerance=2.0, min_sats=8):
    """Fixes whose displacement since the previous one matches the Doppler."""
    dt = np.diff(gnss["t"])[:, None]
    mean_velocity = (gnss["vel"][1:] + gnss["vel"][:-1]) / 2
    gap = np.linalg.norm(np.diff(gnss["pos"], axis=0) - mean_velocity * dt, axis=1)
    out = np.zeros(len(gnss["t"]), bool)
    out[1:] = (gap < tolerance) & (gnss["nsat"][1:] >= min_sats)
    return out


def initialise(t, force, rate, gnss, available, lever, cfg):
    """Start at the first fix faster than 3 m/s: yaw is the course over ground.

    Uses only data recorded before that epoch: standstill samples (if any) give
    roll, pitch and gyroscope bias.
    """
    speed = np.hypot(gnss["vel"][:, 0], gnss["vel"][:, 1])
    k = int(np.flatnonzero(
        available & (speed > 3.0) & self_consistent(gnss))[0])
    j = int(np.searchsorted(t, gnss["t"][k] - 0.005))
    slow = gnss["t"][:k][available[:k] & (speed[:k] < 0.1)]
    still = np.isin(np.round(t[:j]).astype(np.int64),
                    np.round(slow).astype(np.int64))
    if still.sum() >= 500:
        mean_force, gyro_bias = force[:j][still].mean(0), rate[:j][still].mean(0)
    else:
        mean_force, gyro_bias = force[max(0, j - 100):j + 1].mean(0), np.zeros(3)
    vel = gnss["vel"][k]
    R = level_attitude(mean_force, np.arctan2(vel[1], vel[0]))
    cov = np.diag(np.concatenate([
        np.full(3, 4.0), np.full(3, 0.25),
        np.radians([2.0, 2.0, 5.0]) ** 2,
        np.full(3, 0.1**2), np.full(3, np.radians(0.3) ** 2)]))
    noise = ImuNoise(accel=cfg.accel_noise, gyro=cfg.gyro_noise)
    filt = ESKF(gnss["pos"][k] - R @ lever, vel - R @ np.cross(rate[j], lever),
                R, cov, noise)
    filt.bg = gyro_bias
    return filt, k, j


def _inflate(cov, scale, floor):
    return cov * scale**2 + np.eye(3) * floor**2


def run_fusion(imu, gnss, lever, withheld=None, cfg=None):
    cfg = cfg or Config()
    t, force, rate = imu
    n = len(gnss["t"])
    available = np.isfinite(gnss["pos"][:, 0]) & np.isfinite(gnss["vel"][:, 0])
    if withheld is not None:
        available &= ~withheld
    filt, start, j = initialise(t, force, rate, gnss, available, lever, cfg)
    still = ((rolling_std(force, 100) < cfg.still_accel_std)
             & (rolling_std(rate, 100) < cfg.still_gyro_std))

    consistent = self_consistent(gnss)
    records, position = [], np.full((n, 3), np.nan)
    standing = False
    rejected_since = None
    for k in range(start, n):
        now = gnss["t"][k]
        phi = np.eye(15)
        while j + 1 < len(t) and t[j + 1] <= now + 0.005:
            # State at the IMU rate, covariance once per block of 5 samples.
            first = j
            while j < first + 5 and j + 1 < len(t) and t[j + 1] <= now + 0.005:
                filt.propagate_state(force[j], rate[j], t[j + 1] - t[j])
                j += 1
            phi = filt.propagate_covariance(
                force[first:j].mean(0), rate[first:j].mean(0),
                t[j] - t[first]) @ phi
        prior = (filt.p.copy(), filt.v.copy(), filt.R.copy(), filt.ba.copy(),
                 filt.bg.copy(), filt.P.copy())

        if available[k] and k > start:
            # A long run of rejections means the filter, not GNSS, is wrong.
            gate = 16.3
            if (rejected_since is not None and now - rejected_since > 5.0
                    and consistent[k]):
                filt.P[:6, :6] += np.diag([25.0] * 3 + [4.0] * 3)
                gate = None
            ok = filt.update_position(
                gnss["pos"][k],
                _inflate(gnss["pos_cov"][k], cfg.position_scale,
                         cfg.position_floor), lever, gate)
            filt.update_velocity(
                gnss["vel"][k],
                _inflate(gnss["vel_cov"][k], cfg.velocity_scale,
                         cfg.velocity_floor), lever, rate[j], gate)
            if ok:
                rejected_since = None
            elif rejected_since is None:
                rejected_since = now
        if cfg.constraints:
            # Entering standstill needs a low speed estimate; once standing, a
            # quiet IMU keeps the update on so that drift cannot switch it off.
            moving = available[k] and np.linalg.norm(gnss["vel"][k][:2]) > 0.3
            standing = bool(still[j] and not moving
                            and (standing or np.linalg.norm(filt.v) < 1.0))
            if standing:
                filt.update_stationary(rate[j], cfg.still_sigma)
            elif np.linalg.norm(filt.v) > 1.0:
                # The IMU is not on the rear axle, so turning adds sideslip.
                filt.update_nhc(cfg.nhc_sigma + cfg.nhc_turn * abs(rate[j][2]))

        position[k] = filt.p + filt.R @ lever
        records.append((prior, phi, (filt.p.copy(), filt.v.copy(), filt.R.copy(),
                        filt.ba.copy(), filt.bg.copy(), filt.P.copy())))
    return Result(position, _smooth(records, position, start, lever), start)


def _log_so3(R):
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    s = np.linalg.norm(w)
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    return w if s < 1e-9 else w / s * np.arctan2(s, c)


def _smooth(records, filtered, start, lever):
    """Rauch-Tung-Striebel backward pass on the error state."""
    out = filtered.copy()
    delta = np.zeros(15)
    for i in range(len(records) - 2, -1, -1):
        prior, _, post = records[i + 1]
        _, _, here = records[i]
        phi = records[i + 1][1]  # propagation from epoch i to i + 1
        correction = np.concatenate([
            post[0] - prior[0], post[1] - prior[1],
            _log_so3(prior[2].T @ post[2]),
            post[3] - prior[3], post[4] - prior[4]])
        gain = np.linalg.solve(prior[5], phi @ here[5]).T
        delta = gain @ (delta + correction)
        R = here[2] @ exp_so3(delta[6:9])
        out[start + i] = here[0] + delta[:3] + R @ lever
    return out
