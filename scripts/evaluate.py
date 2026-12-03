"""Evaluate a PiPER policy against zero actions on identical held-out goals."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp
from tensordict import TensorDict

wp.config.enable_backward = False

from isaaclab.app import launch_simulation

from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args
from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env, create_isaaclab_env
from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)

from isaaclab_tasks.utils import resolve_task_config

import piper_reach.tasks  # noqa: F401
from piper_reach.tasks.reach.mdp import distance_to_target


@torch.inference_mode()
def evaluate_policy(env, policy, all_goals):
    """Run four seconds per target; measure error before the episode auto-reset."""
    raw_env = env.unwrapped
    horizon = raw_env.max_episode_length - 1
    hold_steps = round(0.5 / raw_env.step_dt)
    final_errors, mean_errors, reached, held, held_final, returns = [], [], [], [], [], []
    mean_error_trajectories = []
    for batch in range(len(all_goals) // env.num_envs):
        env.seed(1701 + batch)
        env.reset()
        command = raw_env.command_manager.get_term("ee_pose")
        goals = all_goals[batch * env.num_envs : (batch + 1) * env.num_envs]
        command.pose_command_b[:, :3] = torch.as_tensor(goals, device=env.device)
        command._compute_error()
        raw_env.obs_buf = raw_env.observation_manager.compute()
        obs = TensorDict(raw_env.obs_buf, batch_size=[env.num_envs])
        episode_return = torch.zeros(env.num_envs, device=env.device)
        consecutive = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        best_hold = consecutive.clone()
        ever = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        errors = []
        with torch.inference_mode():
            for _ in range(horizon):
                actions = policy(obs) if policy is not None else torch.zeros((env.num_envs, 6), device=env.device)
                obs, reward, dones, _ = env.step(actions)
                assert not dones.any().item(), "Episode reset earlier than the evaluation horizon"
                assert torch.isfinite(obs["policy"]).all().item(), "Non-finite policy input"
                error = distance_to_target(raw_env)
                assert torch.isfinite(error).all().item(), "Non-finite TCP error"
                errors.append(error.clone())
                in_goal = error < 0.03
                ever |= in_goal
                consecutive = torch.where(in_goal, consecutive + 1, 0)
                best_hold = torch.maximum(best_hold, consecutive)
                episode_return += reward
        errors = torch.stack(errors)
        final_errors.extend(errors[-1].cpu().tolist())
        mean_errors.extend(errors[-round(1.0 / raw_env.step_dt) :].mean(0).cpu().tolist())
        reached.extend(ever.cpu().tolist())
        held.extend((best_hold >= hold_steps).cpu().tolist())
        held_final.extend((consecutive >= hold_steps).cpu().tolist())
        returns.extend(episode_return.cpu().tolist())
        mean_error_trajectories.append(errors.mean(1).cpu().tolist())
    return {
        "episodes": len(final_errors),
        "mean_final_error_m": float(np.mean(final_errors)),
        "median_final_error_m": float(np.median(final_errors)),
        "p95_final_error_m": float(np.quantile(final_errors, 0.95)),
        "mean_error_last_second_m": float(np.mean(mean_errors)),
        "ever_within_3cm_fraction": float(np.mean(reached)),
        "held_3cm_for_0_5s_fraction": float(np.mean(held)),
        "final_0_5s_within_3cm_fraction": float(np.mean(held_final)),
        "final_within_3cm_fraction": float(np.mean(np.array(final_errors) < 0.03)),
        "mean_episode_return": float(np.mean(returns)),
        "per_goal_final_error_m": final_errors,
        "mean_error_trajectory_m": np.mean(mean_error_trajectories, axis=0).tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="latest")
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--output", default="evaluation.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.checkpoint == "latest":
        candidates = list((root / "logs/rsl_rl/piper_reach").glob("*/model_*.pt"))
        if not candidates:
            raise FileNotFoundError("Train PiPER Reach before evaluating a checkpoint")
        args.checkpoint = str(max(candidates, key=lambda p: (p.parent.name, int(p.stem.split("_")[-1]))))
    cli = _parse_args(
        [
            "--task",
            "Isaac-PiPER-Reach-v0",
            "--num_envs",
            str(args.num_envs),
            "--viz",
            "none",
            "--checkpoint",
            args.checkpoint,
            "--seed",
            "1701",
            "physics=newton_mjwarp",
        ]
    )
    cfg, agent_cfg = resolve_task_config(cli.task, cli.agent, play_mode=True)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    apply_env_overrides(cli, cfg)
    cfg.seed = 1701
    cfg.commands.ee_pose.debug_vis = False
    ranges = cfg.commands.ee_pose.ranges
    lower = np.array([ranges.pos_x[0], ranges.pos_y[0], ranges.pos_z[0]])
    upper = np.array([ranges.pos_x[1], ranges.pos_y[1], ranges.pos_z[1]])
    goals = np.random.default_rng(1701).uniform(lower, upper, (args.num_envs * args.batches, 3))
    goals[:8] = np.array(list(itertools.product(*zip(lower, upper, strict=True))))
    goals[8] = (lower + upper) / 2
    with launch_simulation(cfg, cli):
        raw_env = create_isaaclab_env(cli.task, cfg, cli, convert_marl_to_single_agent=False)
        try:
            env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
            runner = create_rsl_rl_runner(env, agent_cfg)
            runner.load(args.checkpoint)
            policy = runner.get_inference_policy(device=env.unwrapped.device)
            result = {
                "checkpoint": str(Path(args.checkpoint).resolve()),
                "device": str(env.device),
                "physics": "newton_mjwarp",
                "num_envs": args.num_envs,
                "seed": 1701,
                "goals_m": goals.tolist(),
                "threshold_m": 0.03,
                "hold_time_s": 0.5,
                "episode_duration_s": (env.unwrapped.max_episode_length - 1) * env.unwrapped.step_dt,
                "zero_actions": evaluate_policy(env, None, goals),
                "trained_policy": evaluate_policy(env, policy, goals),
            }
            (root / "evidence" / args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
            for mode in ["zero_actions", "trained_policy"]:
                print(mode, json.dumps({k: v for k, v in result[mode].items() if not isinstance(v, list)}, indent=2))
        finally:
            close_env(raw_env)


if __name__ == "__main__":
    main()
