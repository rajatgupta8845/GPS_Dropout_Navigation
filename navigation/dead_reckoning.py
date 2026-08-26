"""
Classical dead-reckoning baseline: pure double integration of IMU
acceleration, with no correction from GPS at all.

Why this drifts:
    Any tiny, constant bias in an accelerometer reading gets integrated
    once to become a velocity error that GROWS LINEARLY with time, and
    integrated again to become a position error that GROWS QUADRATICALLY
    with time. Sensor noise adds a random-walk error on top of that. There
    is nothing in this method to stop the error from accumulating -- which
    is exactly the problem the EKF (navigation/ekf.py) and the ML residual
    corrector (ml/*) exist to solve.
"""

import numpy as np


def dead_reckon_ground(accel_x: np.ndarray, gyro_z: np.ndarray, dt: float,
                        start_x: float = 0.0, start_y: float = 0.0, start_heading: float = 0.0):
    """
    Integrate body-frame forward acceleration + yaw rate into a 2D trajectory.
    Returns (x, y, heading, speed) arrays, one value per input sample.
    """
    n = len(accel_x)
    heading = np.zeros(n)
    speed = np.zeros(n)
    x = np.zeros(n)
    y = np.zeros(n)

    heading[0] = start_heading
    x[0] = start_x
    y[0] = start_y

    for i in range(1, n):
        heading[i] = heading[i - 1] + gyro_z[i] * dt
        speed[i] = max(0.0, speed[i - 1] + accel_x[i] * dt)
        x[i] = x[i - 1] + speed[i] * np.cos(heading[i]) * dt
        y[i] = y[i - 1] + speed[i] * np.sin(heading[i]) * dt

    return x, y, heading, speed


def dead_reckon_drone(accel_x: np.ndarray, accel_y: np.ndarray, accel_z: np.ndarray,
                       gyro_z: np.ndarray, dt: float,
                       start_x: float = 0.0, start_y: float = 0.0, start_z: float = 0.0,
                       start_yaw: float = 0.0):
    """
    Integrate body-frame acceleration + yaw rate into a 3D trajectory.
    Returns (x, y, z, yaw) arrays.
    """
    n = len(accel_x)
    yaw = np.zeros(n)
    vx_body = np.zeros(n)
    vy_body = np.zeros(n)
    vz = np.zeros(n)
    x = np.zeros(n)
    y = np.zeros(n)
    z = np.zeros(n)

    yaw[0] = start_yaw
    x[0], y[0], z[0] = start_x, start_y, start_z
    gravity = 9.81

    for i in range(1, n):
        yaw[i] = yaw[i - 1] + gyro_z[i] * dt
        vx_body[i] = vx_body[i - 1] + accel_x[i] * dt
        vy_body[i] = vy_body[i - 1] + accel_y[i] * dt
        vz[i] = vz[i - 1] + (accel_z[i] - gravity) * dt

        vx_world = vx_body[i] * np.cos(yaw[i]) - vy_body[i] * np.sin(yaw[i])
        vy_world = vx_body[i] * np.sin(yaw[i]) + vy_body[i] * np.cos(yaw[i])

        x[i] = x[i - 1] + vx_world * dt
        y[i] = y[i - 1] + vy_world * dt
        z[i] = max(0.0, z[i - 1] + vz[i] * dt)

    return x, y, z, yaw
