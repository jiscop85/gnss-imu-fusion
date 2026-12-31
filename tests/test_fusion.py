import numpy as np

from gnssfusion.baseline import gnss_only
from gnssfusion.eskf import GRAVITY, rotation_from_euler
from gnssfusion.fusion import run_fusion
from gnssfusion.outage import periodic_outages

LEVER = np.array([0.5, -0.3, -1.0])


def simulate(seconds=200, seed=1):
    """A car that waits, accelerates, then drives a wide circle."""
    rng = np.random.default_rng(seed)
    dt = 0.01
    t = np.arange(0, seconds, dt)
    speed = np.clip((t - 10) * 1.0, 0, 10)
    accel = np.where((t > 10) & (t < 20), 1.0, 0.0)
    rate_z = speed / 100.0
    heading = np.cumsum(rate_z) * dt
    vel = np.column_stack([speed * np.cos(heading), speed * np.sin(heading), 0 * t])
    pos = np.cumsum(vel, axis=0) * dt
    force = np.column_stack([accel, speed * rate_z, np.full_like(t, -GRAVITY[2])])
    gyro = np.column_stack([0 * t, 0 * t, rate_z])
    noisy_force = force + 0.05 + rng.normal(0, 0.03, force.shape)
    noisy_gyro = gyro + 0.004 + rng.normal(0, 0.001, gyro.shape)

    k = np.arange(0, len(t), 20)
    antenna = np.array([pos[i] + rotation_from_euler(0, 0, heading[i]) @ LEVER for i in k])
    gnss = {
        "t": t[k],
        "pos": antenna + rng.normal(0, 1.5, antenna.shape),
        "vel": vel[k] + rng.normal(0, 0.05, antenna.shape),
        "pos_cov": np.tile(np.eye(3) * 0.5, (len(k), 1, 1)),
        "vel_cov": np.tile(np.eye(3) * 0.001, (len(k), 1, 1)),
        "nsat": np.full(len(k), 12),
    }
    # GNSS fixes must agree with their own Doppler for the initialisation check.
    gnss["pos"] = antenna + 0.3 * rng.normal(0, 1.0, antenna.shape)
    return (t, noisy_force, noisy_gyro), gnss, antenna


def rmse(estimate, truth, mask):
    return np.sqrt(np.mean(np.sum((estimate - truth)[mask, :2] ** 2, axis=1)))


def test_bridges_outages_far_better_than_gnss_alone():
    imu, gnss, truth = simulate()
    withheld = periodic_outages(gnss["t"], duration=30, period=80, warmup=60)
    result = run_fusion(imu, gnss, LEVER, withheld)
    scored = withheld & (np.arange(len(truth)) >= result.start)
    baseline = rmse(gnss_only(gnss, withheld), truth, scored)
    fused = rmse(result.position, truth, scored)
    smoothed = rmse(result.smoothed, truth, scored)
    assert fused < 0.2 * baseline
    assert smoothed < fused


def test_estimates_are_causal():
    imu, gnss, _ = simulate(seconds=80)
    full = run_fusion(imu, gnss, LEVER).position
    half = len(gnss["t"]) // 2
    changed = {k: v.copy() for k, v in gnss.items()}
    changed["pos"][half:] += 3.0
    np.testing.assert_allclose(run_fusion(imu, changed, LEVER).position[:half],
                               full[:half])
