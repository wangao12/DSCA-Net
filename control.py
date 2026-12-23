"""Section 2.6. Only for use in the supplied MuJoCo simulation."""

import numpy as np
from scipy.spatial.transform import Rotation


def allocate(thrust, moments):
    x, y, z = moments / np.array([0.14, 0.18, 0.1])
    return (thrust + np.array([-x + y + z, -x - y - z, x + y - z, x - y + z])) / 4


class Feedback:
    def __init__(self, pos, yaw):
        self.target = pos.copy()
        self.yaw = yaw

    def step(self, d, cmd, dt):
        pos = d.qpos[:3]
        vx, vy, vz, r = cmd
        self.yaw += r * 1.5 * dt
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        self.target += (
            np.array([2.5 * (vx * c - vy * s), 2.5 * (vx * s + vy * c), 0.5 * vz]) * dt
        )
        self.target[2] = np.clip(self.target[2], 0.2, 2.5)
        delta = self.target - pos
        dist = np.linalg.norm(delta)
        if dist > 2:
            self.target = pos + delta * (2 / dist)
        acc = 4.0 * (self.target - pos) - 3.0 * d.qvel[:3]
        force = 1.325 * (acc - np.array([0, 0, -9.81]))
        R = Rotation.from_quat(d.qpos[[4, 5, 6, 3]]).as_matrix()
        thrust = force @ R[:, 2]
        zd = force / (np.linalg.norm(force) + 1e-6)
        yd = np.cross(zd, [c, s, 0])
        yd /= np.linalg.norm(yd) + 1e-6
        desired = np.column_stack((np.cross(yd, zd), yd, zd))
        # Rotation vector implements the vee of the logarithm on SO(3).
        error = Rotation.from_matrix(R.T @ desired).as_rotvec()
        omega = d.qvel[3:6]
        moments = (
            4.2 * error - 1.8 * omega + np.cross(omega, omega * [0.06, 0.04, 0.02])
        )
        return allocate(thrust, moments)
