"""Reject brief/broken grasps while accepting physical contact inside the box."""

import numpy as np

from piper_reach.tasks.dual_ball.measurement import ContinuousHold, sphere_inside_box


def test_short_and_disconnected_holds_do_not_count_as_a_stable_grasp():
    tracker = ContinuousHold((2,), 0.5)
    for _ in range(20):
        tracker.update([True, True], 0.01)
    tracker.update([False, True], 0.01)
    for _ in range(29):
        tracker.update([True, True], 0.01)
    assert not tracker.success[0]
    assert tracker.success[1]
    np.testing.assert_allclose(tracker.longest_s, [0.29, 0.5])
    tracker.update([True, False], 0.21)
    assert tracker.success.all()
    assert tracker.current_s[1] == 0


def test_containment_accepts_wall_and_floor_contact_but_rejects_real_escape():
    positions = np.array(
        [
            [0.0, 0.112, 0.0276],  # side-wall contact and 0.4 mm floor penetration
            [0.112, -0.112, 0.028],  # both side walls touched
            [0.0, 0.114, 0.028],  # more than 1 mm outside the inner wall
            [0.0, 0.0, 0.026],  # more than 1 mm below the floor
            [0.0, 0.0, 0.062],  # sphere protrudes above the rim
        ]
    )
    np.testing.assert_array_equal(sphere_inside_box(positions), [True, True, False, False, False])
