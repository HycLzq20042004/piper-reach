"""Two identical spheres from RGB-D; decisions have no environment access."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from piper_reach.tasks.vision_pick_place.control import Detection, VisionController

RADIUS = 0.020
BOX_SIZE = (0.28, 0.28, 0.08)
BOX_CENTER = np.array([0.44, 0.325, 0.0])
# Preserve the original ThreeCameraSceneCfg: same side, same direction, 65 cm apart.
BASES = np.array([[0.0, 0.0, 0.0], [0.0, 0.65, 0.0]])
BASE_ROTATIONS = (Rotation.identity(), Rotation.identity())
WORKSPACE_SPLIT = 0.325
DROP_OFFSET = 0.080
SIDES = ("left", "right")


@dataclass
class BallDetection(Detection):
    fit_error: float


def sphere_center(points, radius=RADIUS):
    """Fit known-radius sphere to visible surface, including partially occluded views."""
    points = points[:: max(1, len(points) // 350)]
    origin = points.mean(0)
    q = points - origin
    center = np.linalg.lstsq(2 * q, (q * q).sum(-1), rcond=None)[0] + origin
    fit = least_squares(
        lambda c: np.linalg.norm(points - c, axis=-1) - radius,
        center,
        loss="soft_l1",
        f_scale=0.0005,
        max_nfev=25,
    )
    residual = np.abs(np.linalg.norm(points - fit.x, axis=-1) - radius)
    if np.quantile(residual, 0.9) > 0.0025:
        return None
    return fit.x, float(np.mean(residual))


def perceive(rgb, depth, k, camera_position, camera_quaternion):
    """Return every red sphere and the green box from one calibrated frame."""
    c = rgb.astype(np.float32)
    depth = np.asarray(depth).squeeze()
    valid = np.isfinite(depth) & (depth > 0.025) & (depth < 3.0)
    red = (c[..., 0] > 45) & (c[..., 0] > 1.6 * c[..., 1]) & (c[..., 0] > 1.6 * c[..., 2]) & valid
    green = (c[..., 1] > 35) & (c[..., 1] > 1.6 * c[..., 0]) & (c[..., 1] > 1.4 * c[..., 2]) & valid
    rotation = Rotation.from_quat(camera_quaternion)

    def cloud(mask):
        v, u = np.where(mask)
        z = depth[v, u]
        # NewtonWarpRenderer casts through pixel centers (x+0.5, y+0.5).
        p = np.c_[(u + 0.5 - k[0, 2]) * z / k[0, 0], (v + 0.5 - k[1, 2]) * z / k[1, 1], z]
        return rotation.apply(p) + camera_position, (int(u.min()), int(v.min()), int(u.max()), int(v.max()))

    components, count = label(red)
    sizes = np.bincount(components.ravel())
    balls = []
    for index in range(1, count + 1):
        if sizes[index] < 18:
            continue
        points, bbox = cloud(components == index)
        fit = sphere_center(points)
        if fit is not None:
            balls.append(BallDetection(fit[0], int(sizes[index]), bbox, fit[1]))
    box = None
    if green.sum() >= 40:
        points, bbox = cloud(green)
        bounds = np.quantile(points[:, :2], [0.005, 0.995], axis=0)
        box = Detection(np.r_[bounds.mean(0), np.quantile(points[:, 2], 0.05)], len(points), bbox)
    return {"balls": balls, "box": box}


def local_point(point, arm):
    return BASE_ROTATIONS[arm].inv().apply(np.asarray(point) - BASES[arm])


def associate(measurement, arm, previous=None):
    """Disjoint calibrated workspaces keep identical balls assigned to their own arm."""
    candidates = [b for b in measurement["balls"] if (b.position[1] < WORKSPACE_SPLIT) == (arm == 0)]
    if not candidates:
        return None
    if previous is None:
        return max(candidates, key=lambda b: b.pixels)
    return min(candidates, key=lambda b: np.linalg.norm(local_point(b.position, arm) - previous))


def fuse_views(head, wrists):
    """Prefer each close wrist view, falling back to the calibrated overview.

    Only the overview estimates the box center: a wrist may see just one wall.
    Identical balls remain in disjoint workspaces in all calibrated views.
    """
    balls, sources = [], []
    for arm in range(2):
        wrist = associate(wrists[arm], arm)
        overview = associate(head, arm)
        chosen = wrist if wrist is not None and wrist.pixels >= 50 else overview
        if chosen is not None:
            balls.append(chosen)
        sources.append(
            SIDES[arm] + "_wrist" if chosen is wrist and chosen is not None else "head" if chosen is not None else None
        )
    return {"balls": balls, "box": head["box"], "sources": sources}


class BallController(VisionController):
    """Reuse the verified single-arm stages with independent image-based targets."""

    def __init__(self, tcp, arm):
        super().__init__(tcp)
        self.arm = arm
        self.observed_box = None
        self.observed_ball = None

    def observe_scene(self, measurement):
        found = associate(measurement, self.arm, self.observed_ball)
        red = None
        if found is not None:
            self.observed_ball = local_point(found.position, self.arm)
            red = Detection(self.observed_ball.copy(), found.pixels, found.bbox)
        green = None
        if measurement["box"] is not None:
            self.observed_box = local_point(measurement["box"].position, self.arm)
            drop = self.observed_box.copy()
            # Same-side arms use separate halves of the 28 cm box, 16 cm apart.
            drop[1] += -DROP_OFFSET if self.arm == 0 else DROP_OFFSET
            green = Detection(drop, measurement["box"].pixels, measurement["box"].bbox)
        super().observe({"cube": red, "bucket": green})

    def advance(self, dt, tcp):
        if self.phase == 8:
            # Rolling inside the box is allowed; verify containment rather than
            # requiring the sphere to stay exactly at its release point.
            red = self.latest["cube"]
            valid = (
                red is not None
                and self.observed_box is not None
                and self.visual_lift
                and abs(red.position[0] - self.observed_box[0]) < BOX_SIZE[0] / 2 - 0.008 - RADIUS - 0.005
                and abs(red.position[1] - self.observed_box[1]) < BOX_SIZE[1] / 2 - 0.008 - RADIUS - 0.005
                and 0.020 < red.position[2] < 0.040
            )
            self.stable = self.stable + dt if valid else 0.0
            self.phase_time += dt
            self.elapsed += dt
            if self.stable > 0.8:
                self.visual_success = True
                self.phase = 9
            elif self.phase_time > 4.0:
                self.phase = 10
            return np.r_[self.goal, [0.0, 1.0, 0.0, 0.0], 0.033].astype(np.float32)
        return super().advance(dt, tcp)
