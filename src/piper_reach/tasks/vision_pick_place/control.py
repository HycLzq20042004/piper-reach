"""RGB-D perception and feedback controller. No simulation/environment access here.

Only calibrated images and robot proprioception enter this module. Object size
and tabletop height are known task priors; object positions are never supplied.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label
from scipy.spatial.transform import Rotation


@dataclass
class Detection:
    position: np.ndarray
    pixels: int
    bbox: tuple


def detect(rgb, depth, intrinsics, camera_position, camera_quaternion):
    """Back-project color pixels using optical-axis depth and ROS camera axes."""
    colors = rgb.astype(np.float32)
    depth = np.asarray(depth).squeeze()
    valid = np.isfinite(depth) & (depth > 0.025) & (depth < 3.0)
    red = (
        (colors[:, :, 0] > 45)
        & (colors[:, :, 0] > 1.6 * colors[:, :, 1])
        & (colors[:, :, 0] > 1.6 * colors[:, :, 2])
        & valid
    )
    green = (
        (colors[:, :, 1] > 35)
        & (colors[:, :, 1] > 1.6 * colors[:, :, 0])
        & (colors[:, :, 1] > 1.4 * colors[:, :, 2])
        & valid
    )
    result = {}
    for name, mask in [("cube", red), ("bucket", green)]:
        if name == "cube":
            components, n = label(mask)
            if n:
                counts = np.bincount(components.ravel())
                counts[0] = 0
                mask = components == counts.argmax()
        vv, uu = np.where(mask)
        if len(uu) < 20:
            result[name] = None
            continue
        z = depth[vv, uu]
        p = np.stack(
            ((uu - intrinsics[0, 2]) * z / intrinsics[0, 0], (vv - intrinsics[1, 2]) * z / intrinsics[1, 1], z), axis=-1
        )
        p = Rotation.from_quat(camera_quaternion).apply(p) + camera_position
        if name == "cube":
            top = p[p[:, 2] > np.quantile(p[:, 2], 0.85) - 0.002]
            if len(top) < 10:
                result[name] = None
                continue
            bounds = np.quantile(top[:, :2], [0.02, 0.98], axis=0)
            center = np.r_[bounds.mean(0), np.median(top[:, 2]) - 0.020]
        else:
            bounds = np.quantile(p[:, :2], [0.005, 0.995], axis=0)
            center = np.r_[bounds.mean(0), np.quantile(p[:, 2], 0.05)]
        result[name] = Detection(center, len(uu), (int(uu.min()), int(vv.min()), int(uu.max()), int(vv.max())))
    return result


class VisionController:
    """A staged visual feedback controller; no old PPO or simulator object states."""

    NAMES = [
        "acquire",
        "hover",
        "descend",
        "close",
        "lift",
        "transport",
        "release",
        "retreat",
        "verify",
        "done",
        "failed",
    ]

    def __init__(self, tcp):
        self.phase = 0
        self.phase_time = 0.0
        self.elapsed = 0.0
        self.goal = np.asarray(tcp, dtype=float).copy()
        self.cube = None
        self.bucket = None
        self.last_seen = -100.0
        self.visual_lift = False
        self.stable = 0.0
        self.visual_success = False
        self.detections = 0

    def observe(self, measurement):
        red = measurement["cube"]
        green = measurement["bucket"]
        if green is not None:
            self.bucket = green.position.copy()
        if red is not None:
            self.last_seen = self.elapsed
            if self.phase <= 2:
                self.cube = red.position.copy()
            if self.phase >= 4 and red.position[2] > 0.060:
                self.visual_lift = True
        self.latest = measurement
        if red is not None and green is not None:
            self.detections += 1

    def advance(self, dt, tcp):
        self.elapsed += dt
        self.phase_time += dt
        tcp = np.asarray(tcp)
        desired = self.goal.copy()
        opening = 0.033
        phase = self.phase
        if phase == 0:
            if self.detections >= 3 and self.cube is not None and self.bucket is not None:
                self.phase = 1
                self.phase_time = 0.0
            elif self.elapsed > 3.0:
                self.phase = 10
        elif phase == 1:
            if self.elapsed - self.last_seen > 1.0:
                self.phase = 10
            else:
                desired = np.r_[self.cube[:2], 0.115]
                if np.linalg.norm(tcp - desired) < 0.008 and self.phase_time > 0.6:
                    self.phase = 2
                    self.phase_time = 0.0
        elif phase == 2:
            desired = np.r_[self.cube[:2], 0.027]
            if np.linalg.norm(tcp - desired) < 0.009 and self.phase_time > 1.0:
                self.phase = 3
                self.phase_time = 0.0
        elif phase == 3:
            opening = 0.005
            if self.phase_time > 0.9:
                self.phase = 4
                self.phase_time = 0.0
        elif phase == 4:
            opening = 0.005
            desired[2] = 0.16
            if tcp[2] > 0.15 and self.phase_time > 1.4:
                if self.visual_lift:
                    self.phase = 5
                    self.phase_time = 0.0
                elif self.phase_time > 3.0:
                    self.phase = 10
        elif phase == 5:
            opening = 0.005
            desired[2] = 0.16
            red = self.latest["cube"]
            fresh = red is not None and self.elapsed - self.last_seen < 0.25
            if fresh:
                # Integrate image position error. This also compensates robot
                # tracking error and a grasp offset without privileged state.
                desired[:2] += 2.0 * dt * (self.bucket[:2] - red.position[:2])
            aligned = fresh and np.linalg.norm(red.position[:2] - self.bucket[:2]) < 0.014
            self.stable = self.stable + dt if aligned else 0.0
            if self.stable > 0.2 and self.phase_time > 1.8:
                self.phase = 6
                self.phase_time = 0.0
                self.stable = 0.0
        elif phase == 6:
            if self.phase_time > 1.0:
                self.phase = 7
                self.phase_time = 0.0
        elif phase == 7:
            desired = np.r_[self.bucket[0] - 0.08, self.bucket[1], 0.16]
            if self.phase_time > 1.2:
                self.phase = 8
                self.phase_time = 0.0
        elif phase == 8:
            red = self.latest["cube"]
            valid = (
                red is not None
                and self.visual_lift
                and np.linalg.norm(red.position[:2] - self.bucket[:2]) < 0.025
                and 0.015 < red.position[2] < 0.045
            )
            self.stable = self.stable + dt if valid else 0.0
            if self.stable > 0.5:
                self.visual_success = True
                self.phase = 9
            elif self.phase_time > 2.0:
                self.phase = 10
        if self.elapsed > 22.0 and self.phase < 9:
            self.phase = 10
        delta = desired - self.goal
        limit = 0.11 * dt
        self.goal += delta * min(1.0, limit / (np.linalg.norm(delta) + 1e-9))
        return np.r_[self.goal, [0.0, 1.0, 0.0, 0.0], opening].astype(np.float32)
