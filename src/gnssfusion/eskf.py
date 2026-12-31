"""15-state error-state Kalman filter.

Navigation frame: local NED. Body frame: forward-right-down.
Error state: [dp, dv, dtheta, d_accel_bias, d_gyro_bias], with the attitude
error defined in the body frame: R_true = R @ Exp(dtheta).
Earth rotation and transport rate are neglected.
"""
import math
from dataclasses import dataclass

import numpy as np

GRAVITY = np.array([0.0, 0.0, 9.80665])
P_, V_, TH, BA, BG = (slice(i, i + 3) for i in range(0, 15, 3))


def skew(v):
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def exp_so3(phi):
    """Rotation matrix for a rotation vector (Rodrigues)."""
    angle = math.sqrt(phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2])
    if angle < 1e-9:
        return np.eye(3) + skew(phi)
    k = skew(phi) / angle
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def rotation_from_euler(roll, pitch, yaw):
    """Body-to-NED rotation, Z-Y-X order, radians."""
    return exp_so3([0, 0, yaw]) @ exp_so3([0, pitch, 0]) @ exp_so3([roll, 0, 0])


def level_attitude(mean_specific_force, yaw):
    """Roll and pitch from a static accelerometer average; yaw supplied."""
    fx, fy, fz = mean_specific_force
    roll = np.arctan2(-fy, -fz)
    pitch = np.arctan2(fx, np.hypot(fy, fz))
    return rotation_from_euler(roll, pitch, yaw)


@dataclass
class ImuNoise:
    """Continuous-time noise densities. Defaults are tuning values for MEMS."""

    accel: float = 0.05  # m/s^2/sqrt(Hz)
    gyro: float = 0.003  # rad/s/sqrt(Hz)
    accel_bias_walk: float = 1e-3
    gyro_bias_walk: float = 5e-5


class ESKF:
    def __init__(self, position, velocity, rotation, cov, noise=None):
        self.p = np.array(position, dtype=float)
        self.v = np.array(velocity, dtype=float)
        self.R = np.array(rotation, dtype=float)
        self.ba = np.zeros(3)
        self.bg = np.zeros(3)
        self.P = np.array(cov, dtype=float)
        self.noise = noise or ImuNoise()

    def predict(self, specific_force, angular_rate, dt):
        self.propagate_state(specific_force, angular_rate, dt)
        return self.propagate_covariance(specific_force, angular_rate, dt)

    def propagate_state(self, specific_force, angular_rate, dt):
        """Strapdown integration of one IMU sample."""
        acc = self.R @ (specific_force - self.ba) + GRAVITY
        self.p += self.v * dt + 0.5 * acc * dt**2
        self.v += acc * dt
        self.R = self.R @ exp_so3((angular_rate - self.bg) * dt)

    def propagate_covariance(self, specific_force, angular_rate, dt):
        """Error covariance over dt; may cover several averaged IMU samples."""
        f = specific_force - self.ba
        w = angular_rate - self.bg
        phi = np.eye(15)
        phi[P_, V_] = np.eye(3) * dt
        phi[V_, TH] = -self.R @ skew(f) * dt
        phi[V_, BA] = -self.R * dt
        phi[TH, TH] = exp_so3(-w * dt)
        phi[TH, BG] = -np.eye(3) * dt
        n = self.noise
        q = np.repeat(
            [0.0, n.accel, n.gyro, n.accel_bias_walk, n.gyro_bias_walk], 3
        ) ** 2 * dt
        self.P = phi @ self.P @ phi.T + np.diag(q)
        return phi

    def _update(self, residual, H, meas_cov, gate=None):
        S = H @ self.P @ H.T + meas_cov
        if gate is not None and residual @ np.linalg.solve(S, residual) > gate:
            return False
        K = np.linalg.solve(S, H @ self.P).T
        dx = K @ residual
        I_KH = np.eye(15) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ meas_cov @ K.T

        self.p += dx[P_]
        self.v += dx[V_]
        self.R = self.R @ exp_so3(dx[TH])
        self.ba += dx[BA]
        self.bg += dx[BG]
        G = np.eye(15)
        G[TH, TH] -= skew(0.5 * dx[TH])
        self.P = G @ self.P @ G.T
        return True

    def position_model(self, lever_arm):
        """Predicted antenna position and its Jacobian."""
        H = np.zeros((3, 15))
        H[:, P_] = np.eye(3)
        H[:, TH] = -self.R @ skew(lever_arm)
        return self.p + self.R @ lever_arm, H

    def update_position(self, position, meas_cov, lever_arm=(0, 0, 0), gate=None):
        predicted, H = self.position_model(np.asarray(lever_arm, dtype=float))
        return self._update(position - predicted, H, meas_cov, gate)

    def nhc_model(self):
        """Body-frame lateral and vertical velocity and their Jacobian."""
        v_body = self.R.T @ self.v
        H = np.zeros((2, 15))
        H[:, V_] = self.R.T[1:]
        H[:, TH] = skew(v_body)[1:]
        return v_body[1:], H

    def update_nhc(self, sigma=0.3):
        """Non-holonomic constraint: a car does not slide sideways or jump."""
        predicted, H = self.nhc_model()
        return self._update(-predicted, H, np.eye(2) * sigma**2)

    def velocity_model(self, lever_arm, angular_rate):
        """Predicted antenna velocity and its Jacobian."""
        w = angular_rate - self.bg
        arm_velocity = np.cross(w, lever_arm)
        H = np.zeros((3, 15))
        H[:, V_] = np.eye(3)
        H[:, TH] = -self.R @ skew(arm_velocity)
        H[:, BG] = self.R @ skew(lever_arm)
        return self.v + self.R @ arm_velocity, H

    def update_velocity(self, velocity, meas_cov, lever_arm=(0, 0, 0),
                        angular_rate=(0, 0, 0), gate=None):
        predicted, H = self.velocity_model(
            np.asarray(lever_arm, float), np.asarray(angular_rate, float))
        return self._update(velocity - predicted, H, meas_cov, gate)

    def update_stationary(self, angular_rate, sigma_v=0.02, sigma_w=0.003):
        """Zero velocity, and the gyroscope then reads only its bias."""
        H = np.zeros((6, 15))
        H[:3, V_] = np.eye(3)
        H[3:, BG] = np.eye(3)
        residual = np.concatenate([-self.v, angular_rate - self.bg])
        cov = np.diag(np.repeat([sigma_v**2, sigma_w**2], 3))
        return self._update(residual, H, cov)
