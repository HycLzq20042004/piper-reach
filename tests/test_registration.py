# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

import gymnasium as gym

import piper_reach.tasks  # noqa: F401


def test_task_registrations():
    """The project tasks must expose valid environment and agent entry points."""
    spec = gym.spec("Isaac-PiPER-Reach-v0")
    assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
    assert spec.kwargs["default_agent"] == "rsl_rl"
    assert spec.kwargs["env_cfg_entry_point"] == "piper_reach.tasks.reach.reach_env_cfg:PiperReachEnvCfg"


def test_asset_is_self_contained():
    """All layers of the training model must resolve inside this new project."""
    from pathlib import Path

    from pxr import Usd, UsdGeom, UsdPhysics

    from piper_reach.assets import PIPER_REACH_ASSETS_DIR

    stage = Usd.Stage.Open(str(PIPER_REACH_ASSETS_DIR / "piper/piper.usdc"))
    for layer in stage.GetUsedLayers():
        if not layer.anonymous:
            assert Path(layer.realPath).is_relative_to(PIPER_REACH_ASSETS_DIR)
    colliders = [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.CollisionAPI)]
    assert len(colliders) == 10
    assert all(prim.IsA(UsdGeom.Mesh) for prim in colliders)
