"""Validate fixed-base simulation, URDF/USD agreement, and reachable goal samples."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
import warp as wp
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

wp.config.enable_backward = False

from isaaclab.app import launch_simulation

from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args
from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env, create_isaaclab_env

from isaaclab_tasks.utils import resolve_task_config

import piper_reach.tasks  # noqa: F401
from piper_reach.assets.piper import HOME_JOINT_POS, TCP_OFFSET
from piper_reach.tasks.reach.mdp import tcp_position_b

ROOT = Path(__file__).resolve().parents[1]
URDF = ET.parse(ROOT / "assets/piper/piper_description/urdf/piper_description.urdf").getroot()
JOINTS = [URDF.find(f"joint[@name='joint{i}']") for i in range(1, 7)]


def fk(joint_positions):
    transform = np.eye(4)
    for angle, joint in zip(joint_positions, JOINTS, strict=True):
        origin = joint.find("origin")
        xyz = np.fromstring(origin.get("xyz"), sep=" ")
        rpy = np.fromstring(origin.get("rpy"), sep=" ")
        axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
        fixed = np.eye(4)
        fixed[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
        fixed[:3, 3] = xyz
        motion = np.eye(4)
        motion[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix()
        transform = transform @ fixed @ motion
    return transform[:3, 3] + transform[:3, :3] @ np.asarray(TCP_OFFSET)


def main():
    cli = _parse_args(["--task", "Isaac-PiPER-Reach-v0", "--num_envs", "4", "--viz", "none", "physics=newton_mjwarp"])
    cfg, _ = resolve_task_config(cli.task, cli.agent)
    apply_env_overrides(cli, cfg)
    cfg.seed = 42
    command_ranges = cfg.commands.ee_pose.ranges
    rng = np.random.default_rng(2026)
    goals = rng.uniform(
        [command_ranges.pos_x[0], command_ranges.pos_y[0], command_ranges.pos_z[0]],
        [command_ranges.pos_x[1], command_ranges.pos_y[1], command_ranges.pos_z[1]],
        (64, 3),
    )
    clips = cfg.actions.arm.clip
    lower = np.array([clips[f"joint{i}"][0] for i in range(1, 7)])
    upper = np.array([clips[f"joint{i}"][1] for i in range(1, 7)])
    reachability_errors = []
    for goal in goals:
        solution = least_squares(lambda q, goal=goal: fk(q) - goal, HOME_JOINT_POS, bounds=(lower, upper), max_nfev=180)
        reachability_errors.append(float(np.linalg.norm(fk(solution.x) - goal)))
    report = {
        "geometric_goal_samples": len(goals),
        "max_geometric_ik_error_m": max(reachability_errors),
        "home_tcp_m": fk(HOME_JOINT_POS).tolist(),
    }
    with launch_simulation(cfg, cli):
        wrapped_env = create_isaaclab_env(cli.task, cfg, cli, convert_marl_to_single_agent=False)
        env = wrapped_env.unwrapped
        try:
            env.reset()
            robot = env.scene["robot"]
            ids = robot.find_joints("joint[1-6]")[0]
            fingers = robot.find_joints("joint[78]")[0]
            root_start = robot.data.root_pos_w.torch.clone()
            for _ in range(120):
                obs, reward, _, _, _ = env.step(torch.zeros((env.num_envs, 6), device=env.device))
                assert torch.isfinite(obs["policy"]).all().item(), "Non-finite observation"
                assert torch.isfinite(reward).all().item(), "Non-finite reward"
            q = robot.data.joint_pos.torch[0, ids].cpu().numpy()
            tcp_sim = tcp_position_b(env)[0].cpu().numpy()
            error = float(np.linalg.norm(fk(q) - tcp_sim))
            base_drift = float(torch.linalg.vector_norm(robot.data.root_pos_w.torch - root_start, dim=-1).max())
            finger_error = float(
                (robot.data.joint_pos.torch[:, fingers] - robot.data.default_joint_pos.torch[:, fingers]).abs().max()
            )
            report.update(
                {
                    "device": str(env.device),
                    "num_envs": env.num_envs,
                    "joint_names": robot.joint_names,
                    "body_names": robot.body_names,
                    "observation_shape": list(obs["policy"].shape),
                    "action_dimension": 6,
                    "joint_positions_rad": q.tolist(),
                    "sim_tcp_m": tcp_sim.tolist(),
                    "urdf_tcp_m": fk(q).tolist(),
                    "urdf_usd_tcp_error_m": error,
                    "base_drift_m": base_drift,
                    "finger_hold_error_m": finger_error,
                }
            )
            assert error < 0.002, f"URDF/USD frame mismatch: {error} m"
            assert base_drift < 1e-5, f"Base moved by {base_drift} m"
            assert finger_error < 0.005, f"Gripper did not hold: {finger_error} m"
            assert max(reachability_errors) < 0.005, "Some Cartesian goals exceed the configured joint workspace"
            report["passed"] = True
        finally:
            close_env(env)
    (ROOT / "evidence/model-check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
