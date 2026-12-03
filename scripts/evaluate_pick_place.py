"""Held-out complete-episode manipulation audit, including released and settled placement."""

import argparse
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

from piper_reach.tasks.pick_place import mdp


@torch.inference_mode()
def evaluate(env, policy, batches, open_jaws, seed):
    raw = env.unwrapped
    records = []
    trace = []
    returns = []
    orientation = []
    for batch in range(batches):
        env.seed(seed + batch)
        obs, _ = env.reset()
        obs = TensorDict(raw.observation_manager.compute(), batch_size=[env.num_envs])
        initial = mdp.cube_position(raw).clone()
        peak = initial[:, 2].clone()
        ret = torch.zeros(env.num_envs, device=env.device)
        for step in range(raw.max_episode_length - 1):
            actions = policy(obs) if policy else torch.zeros((env.num_envs, 4), device=env.device)
            if open_jaws:
                actions[:, 3] = 1.0
            obs, reward, dones, _ = env.step(actions)
            assert not dones.any().item(), "Unexpected early reset"
            assert torch.isfinite(obs["policy"]).all().item(), "Non-finite observation"
            cube, pos, angles, contained, valid = mdp.metrics(raw)
            peak = torch.maximum(peak, cube[:, 2])
            ret += reward
            orientation.extend(angles.cpu().tolist())
            if step % 30 == 0:
                a = mdp.term(raw)
                row = {
                    "batch": batch,
                    "time": (step + 1) * raw.step_dt,
                    "phase": int(a.phase[0]),
                    "tcp": pos[0].cpu().tolist(),
                    "cube": cube[0].cpu().tolist(),
                    "fingers": raw.scene["robot"].data.joint_pos.torch[0, a.finger_ids].cpu().tolist(),
                    "angle_deg": float(angles[0]) * 180 / np.pi,
                    "success": int(a.success_ever.sum()),
                }
                trace.append(row)
                print(json.dumps(row), flush=True)
        a = mdp.term(raw)
        for i in range(env.num_envs):
            records.append(
                {
                    "initial_cube": initial[i].cpu().tolist(),
                    "final_cube": cube[i].cpu().tolist(),
                    "peak_cube_height_m": float(peak[i]),
                    "lifted": bool(a.lifted[i]),
                    "success": bool(a.success_ever[i]),
                    "final_valid": bool(valid[i]),
                    "final_speed_mps": float(raw.scene["cube"].data.root_lin_vel_w.torch[i].norm()),
                }
            )
        returns.extend(ret.cpu().tolist())
    return {
        "episodes": len(records),
        "lift_rate": float(np.mean([r["lifted"] for r in records])),
        "success_rate": float(np.mean([r["success"] for r in records])),
        "final_valid_rate": float(np.mean([r["final_valid"] for r in records])),
        "mean_return": float(np.mean(returns)),
        "mean_orientation_error_deg": float(np.mean(orientation) * 180 / np.pi),
        "p95_orientation_error_deg": float(np.quantile(orientation, 0.95) * 180 / np.pi),
        "episodes_detail": records,
        "trace": trace,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="baseline")
    p.add_argument("--num_envs", type=int, default=16)
    p.add_argument("--batches", type=int, default=1)
    p.add_argument("--viz", default="none")
    p.add_argument("--output", default="evaluation.json")
    p.add_argument("--open-jaws", action="store_true")
    p.add_argument("--seed", type=int, default=90210)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.checkpoint == "latest":
        models = list((root / "logs/rsl_rl/piper_pick_place").glob("*/model_*.pt"))
        args.checkpoint = str(max(models, key=lambda f: (f.parent.name, int(f.stem.split("_")[-1]))))
    cli = _parse_args(
        [
            "--task",
            "Isaac-PiPER-PickPlace-v0",
            "--num_envs",
            str(args.num_envs),
            "--viz",
            args.viz,
            "--seed",
            str(args.seed),
            "physics=newton_mjwarp",
        ]
    )
    cfg, agent = resolve_task_config(cli.task, cli.agent, play_mode=True)
    agent = handle_deprecated_rsl_rl_cfg(agent, check_rsl_rl_version())
    apply_env_overrides(cli, cfg)
    cfg.seed = args.seed
    with launch_simulation(cfg, cli):
        wrapped = create_isaaclab_env(cli.task, cfg, cli, convert_marl_to_single_agent=False)
        try:
            env = RslRlVecEnvWrapper(wrapped, clip_actions=1.0)
            policy = None
            if args.checkpoint != "baseline":
                runner = create_rsl_rl_runner(env, agent)
                runner.load(args.checkpoint)
                policy = runner.get_inference_policy(device=env.device)
            result = {
                "checkpoint": args.checkpoint,
                "seed": args.seed,
                "open_jaws_control": args.open_jaws,
                **evaluate(env, policy, args.batches, args.open_jaws, args.seed),
            }
            (root / "evidence/pickplace" / args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
            print("RESULT", json.dumps({k: v for k, v in result.items() if not isinstance(v, list)}, indent=2))
        finally:
            close_env(wrapped)


if __name__ == "__main__":
    main()
