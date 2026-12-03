"""Regress camera optical axes and isolation from the existing manipulation scene."""

import torch

from isaaclab.utils.math import quat_apply

from piper_reach.tasks.camera_rig.env_cfg import HEAD_EYE, HEAD_TARGET, WRIST_EYE, WRIST_TARGET, ThreeCameraSceneCfg
from piper_reach.tasks.pick_place.env_cfg import PickSceneCfg


def test_camera_optical_axes_point_at_configured_targets():
    scene = ThreeCameraSceneCfg(num_envs=1, env_spacing=2.0)
    for cfg, eye, target in [
        (scene.head_camera, HEAD_EYE, HEAD_TARGET),
        (scene.left_wrist_camera, WRIST_EYE, WRIST_TARGET),
        (scene.right_wrist_camera, WRIST_EYE, WRIST_TARGET),
    ]:
        direction = torch.tensor(target) - torch.tensor(eye)
        direction /= direction.norm()
        forward = quat_apply(torch.tensor([cfg.offset.rot]), torch.tensor([[0.0, 0.0, -1.0]]))[0]
        assert torch.dot(forward, direction) > 0.9999


def test_camera_scene_does_not_mutate_original_pick_place():
    scene = ThreeCameraSceneCfg(num_envs=1, env_spacing=2.0)
    original = PickSceneCfg(num_envs=1, env_spacing=1.4)
    assert original.table.spawn.size == (0.9, 0.9, 0.04)
    assert scene.table.spawn.size == (0.9, 1.6, 0.04)
    assert original.robot.init_state.pos == (0.0, 0.0, 0.0)
    assert scene.robot_right.init_state.pos == (0.0, 0.65, 0.0)
