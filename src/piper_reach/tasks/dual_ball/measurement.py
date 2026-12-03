"""Independent physical scoring, including contact tolerance and hold duration."""

import numpy as np

from .control import BOX_SIZE, RADIUS

MEASUREMENT_VERSION = "grasp-0.5s-placement-1s-v2"
GRASP_HOLD_S = 0.5
PLACEMENT_HOLD_S = 1.0
BOX_THICKNESS_M = 0.008
CONTACT_TOLERANCE_M = 0.001


def sphere_inside_box(relative_centers):
    """Test the entire sphere, including valid contact with the floor and walls.

    Centers are expressed in the box frame, whose origin is the bottom center.
    The tolerance accommodates small contact penetration; it is not a target margin.
    """
    p = np.asarray(relative_centers)
    return (
        (np.abs(p[..., 0]) + RADIUS <= BOX_SIZE[0] / 2 - BOX_THICKNESS_M + CONTACT_TOLERANCE_M)
        & (np.abs(p[..., 1]) + RADIUS <= BOX_SIZE[1] / 2 - BOX_THICKNESS_M + CONTACT_TOLERANCE_M)
        & (p[..., 2] - RADIUS >= BOX_THICKNESS_M - CONTACT_TOLERANCE_M)
        & (p[..., 2] + RADIUS <= BOX_SIZE[2] + CONTACT_TOLERANCE_M)
    )


class ContinuousHold:
    """Disconnected intervals never add up to a successful continuous hold."""

    def __init__(self, shape, required_s):
        self.required_s = required_s
        self.current_s = np.zeros(shape)
        self.longest_s = np.zeros(shape)
        self.success = np.zeros(shape, dtype=bool)

    def update(self, valid, dt):
        self.current_s = np.where(valid, self.current_s + dt, 0.0)
        self.longest_s = np.maximum(self.longest_s, self.current_s)
        self.success |= self.current_s >= self.required_s - 1e-9
