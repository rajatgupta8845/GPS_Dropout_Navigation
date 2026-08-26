"""
A small, from-scratch Extended Kalman Filter (EKF) for each navigation mode.

The EKF is the classical "baseline" navigation solution in this project: it
fuses noisy IMU readings (used as the prediction/control input) with GPS,
barometer and optical-flow-like measurements (used as correction/update
steps) whenever they are available. When GPS is lost, the filter simply
keeps predicting from IMU alone -- so its error grows, but much more slowly
than raw dead reckoning (navigation/dead_reckoning.py) because the filter's
covariance and periodic corrections keep it from running away completely.

This is intentionally a compact, readable EKF (not filterpy) so every line
can be explained. See README.md section "Classical Baseline" for the maths.
"""

import numpy as np


class EKFGround:
    """State: [x, y, heading, speed]."""

    def __init__(self, x0=0.0, y0=0.0, heading0=0.0, speed0=0.0,
                 process_noise=None, gps_noise_std=3.0):
        self.state = np.array([x0, y0, heading0, speed0], dtype=float)
        self.P = np.eye(4) * 1.0
        self.Q = process_noise if process_noise is not None else np.diag([0.05, 0.05, 0.01, 0.1])
        self.gps_noise_std = gps_noise_std

    def predict(self, gyro_z: float, accel_x: float, dt: float):
        x, y, heading, speed = self.state
        new_x = x + speed * np.cos(heading) * dt
        new_y = y + speed * np.sin(heading) * dt
        new_heading = heading + gyro_z * dt
        new_speed = max(0.0, speed + accel_x * dt)
        self.state = np.array([new_x, new_y, new_heading, new_speed])

        F = np.eye(4)
        F[0, 2] = -speed * np.sin(heading) * dt
        F[0, 3] = np.cos(heading) * dt
        F[1, 2] = speed * np.cos(heading) * dt
        F[1, 3] = np.sin(heading) * dt

        self.P = F @ self.P @ F.T + self.Q
        return self.state.copy()

    def update_gps(self, gps_x: float, gps_y: float, accuracy: float = None):
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])
        std = accuracy if accuracy and accuracy > 0 else self.gps_noise_std
        R = np.eye(2) * (std ** 2)

        z = np.array([gps_x, gps_y])
        y_residual = z - H @ self.state
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)

        self.state = self.state + K @ y_residual
        self.P = (np.eye(4) - K @ H) @ self.P
        return self.state.copy()

    def update_heading(self, measured_heading: float, noise_std: float = 0.1):
        """
        Direct heading correction from a magnetometer-derived compass
        heading (atan2(mag_y, mag_x)). Unlike the GPS update, this measures
        heading directly rather than inferring it indirectly through
        position cross-covariance, and -- crucially -- it keeps working
        during a GPS outage. Without this, heading has nothing anchoring it
        while GPS is unavailable, and a single bad GPS correction can push
        the (otherwise unobserved) heading state further off track than
        plain dead reckoning would ever drift on its own.
        """
        H = np.array([[0, 0, 1, 0]])
        R = np.eye(1) * (noise_std ** 2)

        residual = measured_heading - self.state[2]
        residual = (residual + np.pi) % (2 * np.pi) - np.pi  # wrap to [-pi, pi]

        S = (H @ self.P @ H.T)[0, 0] + R[0, 0]
        K = (self.P @ H.T).flatten() / S

        self.state = self.state + K * residual
        self.P = (np.eye(4) - np.outer(K, H)) @ self.P
        return self.state.copy()

    def position_uncertainty(self) -> float:
        """Trace of the position sub-covariance -- larger means less confident."""
        return float(np.sqrt(self.P[0, 0] + self.P[1, 1]))


class EKFDrone:
    """State: [x, y, z, vx, vy, vz, yaw] in world frame."""

    def __init__(self, x0=0.0, y0=0.0, z0=0.0, vx0=0.0, vy0=0.0, vz0=0.0, yaw0=0.0,
                 process_noise=None, gps_noise_std=3.0, baro_noise_std=0.5):
        self.state = np.array([x0, y0, z0, vx0, vy0, vz0, yaw0], dtype=float)
        self.P = np.eye(7) * 1.0
        self.Q = process_noise if process_noise is not None else np.diag(
            [0.05, 0.05, 0.05, 0.1, 0.1, 0.1, 0.01])
        self.gps_noise_std = gps_noise_std
        self.baro_noise_std = baro_noise_std
        self.gravity = 9.81

    def predict(self, gyro_z: float, accel_x: float, accel_y: float, accel_z: float, dt: float):
        x, y, z, vx, vy, vz, yaw = self.state
        ax_world = accel_x * np.cos(yaw) - accel_y * np.sin(yaw)
        ay_world = accel_x * np.sin(yaw) + accel_y * np.cos(yaw)
        az_world = accel_z - self.gravity

        new_state = np.array([
            x + vx * dt,
            y + vy * dt,
            max(0.0, z + vz * dt),
            vx + ax_world * dt,
            vy + ay_world * dt,
            vz + az_world * dt,
            yaw + gyro_z * dt,
        ])
        self.state = new_state

        F = np.eye(7)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        F[3, 6] = (-accel_x * np.sin(yaw) - accel_y * np.cos(yaw)) * dt
        F[4, 6] = (accel_x * np.cos(yaw) - accel_y * np.sin(yaw)) * dt

        self.P = F @ self.P @ F.T + self.Q
        return self.state.copy()

    def update_gps(self, gps_x: float, gps_y: float, gps_z: float):
        H = np.zeros((3, 7))
        H[0, 0] = H[1, 1] = H[2, 2] = 1
        R = np.eye(3) * (self.gps_noise_std ** 2)
        self._update(H, R, np.array([gps_x, gps_y, gps_z]))

    def update_barometer(self, baro_altitude: float):
        H = np.zeros((1, 7))
        H[0, 2] = 1
        R = np.eye(1) * (self.baro_noise_std ** 2)
        self._update(H, R, np.array([baro_altitude]))

    def update_heading(self, measured_yaw: float, noise_std: float = 0.1):
        """
        Direct yaw correction from a magnetometer-derived compass heading,
        for the same reason as EKFGround.update_heading: it keeps working
        during a GPS outage, instead of leaving yaw unanchored except for
        indirect (and sometimes wrong) corrections through position
        cross-covariance.
        """
        H = np.zeros((1, 7))
        H[0, 6] = 1
        R = np.eye(1) * (noise_std ** 2)

        residual = measured_yaw - self.state[6]
        residual = (residual + np.pi) % (2 * np.pi) - np.pi

        S = (H @ self.P @ H.T)[0, 0] + R[0, 0]
        K = (self.P @ H.T).flatten() / S

        self.state = self.state + K * residual
        self.P = (np.eye(7) - np.outer(K, H)) @ self.P
        return self.state.copy()

    def update_optical_flow(self, flow_vx_body: float, flow_vy_body: float, noise_std: float = 0.3):
        """
        Approximate update: rotate the body-frame optical-flow velocity into
        world frame using the current yaw estimate and treat it as a direct
        velocity measurement. This is a simplification (real optical flow
        also depends on height above ground) but is realistic enough for a
        research/demo fusion step.
        """
        yaw = self.state[6]
        vx_meas = flow_vx_body * np.cos(yaw) - flow_vy_body * np.sin(yaw)
        vy_meas = flow_vx_body * np.sin(yaw) + flow_vy_body * np.cos(yaw)

        H = np.zeros((2, 7))
        H[0, 3] = 1
        H[1, 4] = 1
        R = np.eye(2) * (noise_std ** 2)
        self._update(H, R, np.array([vx_meas, vy_meas]))

    def _update(self, H, R, z):
        y_residual = z - H @ self.state
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.state = self.state + K @ y_residual
        self.P = (np.eye(7) - K @ H) @ self.P

    def position_uncertainty(self) -> float:
        return float(np.sqrt(self.P[0, 0] + self.P[1, 1] + self.P[2, 2]))
