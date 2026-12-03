"""Pose convention and asset isolation regressions for the manipulation task."""

import gymnasium as gym
import torch

from isaaclab.utils.math import quat_apply

import piper_reach.tasks  # noqa: F401
from piper_reach.assets.piper import PIPER_CFG
from piper_reach.tasks.pick_place.env_cfg import PICK_ROBOT, PickSceneCfg
from piper_reach.tasks.pick_place.mdp import DOWN


def test_tool_pose_points_down_and_preserves_jaw_axis():
    q = torch.tensor([DOWN])
    assert torch.allclose(quat_apply(q, torch.tensor([[0.0, 0.0, 1.0]])), torch.tensor([[0.0, 0.0, -1.0]]))
    assert torch.allclose(quat_apply(q, torch.tensor([[0.0, 1.0, 0.0]])), torch.tensor([[0.0, 1.0, 0.0]]))


def test_task_does_not_mutate_reach_asset_config():
    assert gym.spec("Isaac-PiPER-PickPlace-v0").kwargs["env_cfg_entry_point"].endswith(":PiperPickPlaceEnvCfg")
    assert PICK_ROBOT.spawn.usd_path.endswith("piper_pick.usdc")
    assert PIPER_CFG.spawn.usd_path.endswith("piper.usdc")
    assert PIPER_CFG.actuators["gripper"].stiffness == 200.0
    assert PICK_ROBOT.actuators["gripper"].stiffness == 600.0


def test_bucket_collision_leaves_center_open():
    cfg = PickSceneCfg(num_envs=1, env_spacing=1.4)
    for name in ["bucket_left", "bucket_right", "bucket_front", "bucket_back"]:
        part = getattr(cfg, name)
        p = part.init_state.pos
        s = part.spawn.size
        assert abs(p[0] - 0.30) > s[0] / 2 or abs(p[1] - 0.12) > s[1] / 2
    assert cfg.bucket_floor.spawn.size[2] == 0.008
