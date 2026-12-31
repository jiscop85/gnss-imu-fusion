import numpy as np
import pytest

from gnssfusion.eskf import (
    ESKF, GRAVITY, exp_so3, level_attitude, rotation_from_euler,
)


def make(rotation=np.eye(3), velocity=(0, 0, 0)):
    cov = np.diag(np.repeat([4.0, 1.0, 0.03, 0.04, 1e-4], 3))
    return ESKF([0, 0, 0], velocity, rotation, cov)


def test_stationary_stays_put():
    f = make()
    for _ in range(1000):
        f.predict(-GRAVITY, np.zeros(3), 0.01)
    assert np.allclose(f.p, 0, atol=1e-9)
    assert np.allclose(f.v, 0, atol=1e-9)


def test_constant_acceleration():
    f = make()
    for _ in range(200):
        f.predict(np.array([1.0, 0, 0]) - GRAVITY, np.zeros(3), 0.01)
    assert np.allclose(f.p, [2.0, 0, 0])
    assert np.allclose(f.v, [2.0, 0, 0])


def test_level_attitude_recovers_roll_and_pitch():
    truth = rotation_from_euler(0.05, -0.1, 1.2)
    assert np.allclose(level_attitude(truth.T @ -GRAVITY, 1.2), truth)


@pytest.mark.parametrize("model", ["position", "nhc", "velocity"])
def test_jacobian_matches_finite_difference(model):
    rotation = rotation_from_euler(0.1, -0.2, 0.7)
    lever = np.array([0.6, -0.7, -1.2])

    def evaluate(delta):
        f = make(rotation @ exp_so3(delta[6:9]), [5.0, 2.0, -0.3] + delta[3:6])
        f.p += delta[:3]
        f.bg = delta[12:15].copy()
        if model == "velocity":
            return f.velocity_model(lever, np.array([0.1, -0.2, 0.4]))
        return f.position_model(lever) if model == "position" else f.nhc_model()

    _, H = evaluate(np.zeros(15))
    step = 1e-6
    numeric = np.stack(
        [(evaluate(e)[0] - evaluate(-e)[0]) / (2 * step) for e in np.eye(15) * step],
        axis=1,
    )
    assert np.allclose(H, numeric, atol=1e-6)


def test_fusion_beats_raw_gnss_on_simulated_circle():
    rng = np.random.default_rng(0)
    speed, omega, dt = 10.0, 0.1, 0.01
    bias_a, bias_g = np.array([0.1, -0.05, 0.08]), np.array([0.01, -0.008, 0.005])
    f = make(velocity=(speed, 0, 0))
    fused, raw = [], []
    for k in range(1, 12001):
        t = k * dt
        heading = omega * t
        truth = speed / omega * np.array([np.sin(heading), 1 - np.cos(heading), 0])
        force = np.array([0, speed * omega, 0]) - GRAVITY
        f.predict(
            force + bias_a + rng.normal(0, 0.05, 3),
            np.array([0, 0, omega]) + bias_g + rng.normal(0, 0.003, 3),
            dt,
        )
        if k % 20 == 0:
            z = truth + rng.normal(0, 2.0, 3)
            f.update_position(z, np.eye(3) * 4.0)
            if t > 30:
                fused.append(np.linalg.norm(f.p - truth))
                raw.append(np.linalg.norm(z - truth))
    assert np.mean(fused) < 0.6 * np.mean(raw)
    assert abs(f.bg[2] - bias_g[2]) < 0.002
    assert np.allclose(f.P, f.P.T)
    assert np.linalg.eigvalsh(f.P).min() > 0


def test_gate_rejects_outlier():
    f = make()
    assert not f.update_position(np.array([500.0, 0, 0]), np.eye(3), gate=16.3)
    assert np.allclose(f.p, 0)
