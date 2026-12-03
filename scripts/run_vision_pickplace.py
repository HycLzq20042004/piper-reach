"""Image-driven grasp validation. Ground truth is confined to reset and evaluation.

The controller accepts only RGB-D detections and robot TCP feedback. No old
PPO checkpoint is loaded: this first vision bridge is a classical RGB-D controller.
"""

import argparse
import json
import time
from pathlib import Path
from types import MethodType

import numpy as np
import torch
import warp as wp
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

wp.config.enable_backward = False
from isaaclab_visualizers.newton import NewtonGLVisualizerCfg

from isaaclab.app import launch_simulation

from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args
from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env, create_isaaclab_env

from isaaclab_tasks.utils import resolve_task_config

from piper_reach.tasks.vision_pick_place.control import VisionController, detect

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence/vision_pickplace"


def evaluation_only(env, peak, lifted, hold):
    """Evaluator reads simulator object states; outputs never go to the controller."""
    cube = env.scene["cube"].data
    bucket = env.scene["bucket"].data
    c = cube.root_pos_w.torch.cpu().numpy()
    b = bucket.root_pos_w.torch.cpu().numpy()
    rq = Rotation.from_quat(bucket.root_quat_w.torch.cpu().numpy())
    relative = rq.inv().apply(c - b)
    rotation = rq.inv() * Rotation.from_quat(cube.root_quat_w.torch.cpu().numpy())
    ext = 0.02 * np.abs(rotation.as_matrix()).sum(-1)
    contained = (np.abs(relative[:, 0]) + ext[:, 0] < 0.077) & (np.abs(relative[:, 1]) + ext[:, 1] < 0.067)
    contained &= (relative[:, 2] - ext[:, 2] > 0.003) & (relative[:, 2] + ext[:, 2] < 0.061)
    tcp = (
        env.action_manager.get_term("manipulation")._compute_frame_pose()[0].cpu().numpy()
        + env.scene.env_origins.cpu().numpy()
    )
    fingers = (
        env.scene["robot"]
        .data.joint_pos.torch[:, env.scene["robot"].find_joints("joint[78]")[0]]
        .abs()
        .mean(-1)
        .cpu()
        .numpy()
    )
    height = c[:, 2] - env.scene.env_origins[:, 2].cpu().numpy()
    peak[:] = np.maximum(peak, height)
    lifted |= (height > 0.065) & (np.linalg.norm(c - tcp, axis=-1) < 0.05) & (fingers < 0.027)
    valid = contained & lifted & (fingers > 0.027) & (np.linalg.norm(c - tcp, axis=-1) > 0.06)
    valid &= cube.root_lin_vel_w.torch.norm(dim=-1).cpu().numpy() < 0.05
    hold[:] = np.where(valid, hold + 1, 0)
    return c, b, valid


def preview(rgb, wrist, measurement, controller):
    head = Image.fromarray(rgb.copy())
    d = ImageDraw.Draw(head)
    for key, color in [("cube", "red"), ("bucket", "lime")]:
        item = measurement[key]
        if item:
            d.rectangle(item.bbox, outline=color, width=3)
            d.text((item.bbox[0], max(0, item.bbox[1] - 15)), key, fill=color)
    canvas = Image.new("RGB", (960, 528), (25, 29, 35))
    canvas.paste(head, (0, 24))
    if wrist is not None:
        canvas.paste(Image.fromarray(wrist).resize((320, 240)), (640, 24))
    d = ImageDraw.Draw(canvas)
    d.text((10, 5), "LIVE RGB-D DETECTION -> CONTROL", fill="white")
    d.text((650, 5), "WRIST: inspection", fill="white")
    y = 285
    lines = [
        f"PHASE: {controller.NAMES[controller.phase]}",
        "Control input: camera + TCP",
        "No simulator object positions",
        f"Visual lift: {controller.visual_lift}",
    ]
    for name in ["cube", "bucket"]:
        obj = measurement[name]
        lines.append(f"{name}: " + (np.array2string(obj.position, precision=3) if obj else "NOT VISIBLE"))
    for line in lines:
        d.text((650, y), line, fill="white")
        y += 26
    d.text((10, 510), "RGB + ideal depth | color segmentation + calibrated back-projection + feedback IK", fill="white")
    return np.asarray(canvas).copy()


def setup_viewer(viewer):
    viewer.renderer.window.set_caption("PiPER Vision Pick and Place")
    viewer._image_logger._selected = "Visual Feedback"
    viewer._image_logger._images["Visual Feedback"].window_initialized = True
    viewer._streaming_composite_w = 960
    viewer._streaming_composite_h = 528
    viewer._streaming_panel_needs_sizing = True

    def controls(v):
        imgui = v.ui.imgui
        if imgui.collapsing_header("Visual Feedback"):
            imgui.text("RGB-D detection drives this robot.")
            imgui.text("Red/green boxes = image detections.")

    viewer._draw_streaming_view_controls = MethodType(controls, viewer)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num_envs", type=int, default=1)
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--seed", type=int, default=1217)
    p.add_argument("--live", action="store_true")
    p.add_argument("--blank-images", action="store_true")
    p.add_argument("--move-target", action="store_true")
    p.add_argument("--output", default="evaluation.json")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cli = _parse_args(
        [
            "--task",
            "Isaac-PiPER-VisionPickPlace-v0",
            "--num_envs",
            str(args.num_envs),
            "--viz",
            "newton_gl" if args.live else "none",
            "physics=newton_mjwarp",
        ]
    )
    cli.enable_cameras = True
    cfg, _ = resolve_task_config(cli.task, "")
    apply_env_overrides(cli, cfg)
    cfg.seed = args.seed
    if args.live:
        cfg.sim.visualizer_cfgs = [
            NewtonGLVisualizerCfg(
                streaming_view=False,
                window_width=1600,
                window_height=900,
                eye=(1.0, -0.95, 0.85),
                lookat=(0.28, 0.0, 0.16),
            )
        ]
    rng = np.random.default_rng(args.seed)
    episodes = []
    errors = []
    bucket_errors = []
    traces = []
    closed = False
    configured = False
    sample_counter = 0
    with launch_simulation(cfg, cli):
        wrapper = create_isaaclab_env(cli.task, cfg, cli, convert_marl_to_single_agent=False)
        env = wrapper.unwrapped
        try:
            with torch.inference_mode():
                for batch in range(10**6 if args.live else (args.trials + args.num_envs - 1) // args.num_envs):
                    env.reset()
                    origins = env.scene.env_origins.cpu().numpy()
                    n = env.num_envs
                    positions = np.c_[rng.uniform(0.28, 0.32, n), rng.uniform(-0.12, -0.08, n), np.full(n, 0.021)]
                    destinations = np.c_[rng.uniform(0.285, 0.315, n), rng.uniform(0.105, 0.135, n), np.zeros(n)]
                    # RESET ONLY: evaluator creates test conditions, not controller targets.
                    for name, xyz in [("cube", positions), ("bucket", destinations)]:
                        obj = env.scene[name]
                        pose = obj.data.default_root_pose.torch.clone()
                        pose[:, :3] = torch.tensor(xyz + origins, device=env.device, dtype=torch.float32)
                        obj.write_root_pose_to_sim_index(root_pose=pose)
                        obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=env.device))
                    action_term = env.action_manager.get_term("manipulation")
                    tcp = action_term._compute_frame_pose()[0].cpu().numpy()
                    controllers = [VisionController(p) for p in tcp]
                    peak = np.zeros(n)
                    lifted = np.zeros(n, dtype=bool)
                    hold = np.zeros(n, dtype=int)
                    ever = np.zeros(n, dtype=bool)
                    last_phase = -1
                    perturbed = False
                    last_camera_frame = None
                    for step in range(1400):
                        tick = time.perf_counter()
                        if args.live and not any(v.is_running() and not v.is_closed for v in env.sim.visualizers):
                            closed = True
                            break
                        tcp = action_term._compute_frame_pose()[0].cpu().numpy()
                        actions = np.stack([c.advance(env.step_dt, tcp[i]) for i, c in enumerate(controllers)])
                        _, _, terminated, truncated, _ = env.step(torch.tensor(actions, device=env.device))
                        assert not terminated.any() and not truncated.any()
                        if args.move_target and not perturbed and step == 48:
                            # Explicit perturbation test: move the cube before contact; not part of control.
                            obj = env.scene["cube"]
                            pose = torch.cat((obj.data.root_pos_w.torch, obj.data.root_quat_w.torch), dim=-1).clone()
                            pose[:, 0] += 0.020
                            obj.write_root_pose_to_sim_index(root_pose=pose)
                            obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=env.device))
                            perturbed = True
                        truth, bin_truth, valid = evaluation_only(env, peak, lifted, hold)
                        ever |= hold >= 30
                        if step % 6 == 0:
                            env.sim.render_context.update_scene_state(env.sim.get_physics_step_count())
                            sensor = env.scene["head_camera"]
                            data = sensor.data
                            camera_frame = sensor.frame.torch.cpu().numpy().copy()
                            if last_camera_frame is not None:
                                assert np.all(camera_frame > last_camera_frame), "Camera returned a stale frame"
                            last_camera_frame = camera_frame
                            rgb = data.output["rgb"].torch.cpu().numpy()
                            depth = data.output["depth"].torch.cpu().numpy()
                            intrinsics = data.intrinsic_matrices.torch.cpu().numpy()
                            cp = data.pos_w.torch.cpu().numpy()
                            cq = data.quat_w_ros.torch.cpu().numpy()
                            measurements = []
                            for i, c in enumerate(controllers):
                                image = np.zeros_like(rgb[i]) if args.blank_images else rgb[i]
                                m = detect(image, depth[i], intrinsics[i], cp[i] - origins[i], cq[i])
                                c.observe(m)
                                measurements.append(m)
                                if m["cube"] is not None and c.phase <= 2:
                                    errors.append(float(np.linalg.norm(m["cube"].position - (truth[i] - origins[i]))))
                                if m["bucket"] is not None:
                                    bucket_errors.append(
                                        float(
                                            np.linalg.norm(m["bucket"].position[:2] - (bin_truth[i] - origins[i])[:2])
                                        )
                                    )
                            sample_counter += 1
                            if batch == 0 and sample_counter % 5 == 0:
                                traces.append(
                                    {
                                        "time_s": (step + 1) * env.step_dt,
                                        "phase": controllers[0].NAMES[controllers[0].phase],
                                        "robot_tcp": tcp[0].tolist(),
                                        "commanded_tcp": controllers[0].goal.tolist(),
                                        "estimated_cube": None
                                        if measurements[0]["cube"] is None
                                        else measurements[0]["cube"].position.tolist(),
                                        "estimated_bucket": None
                                        if measurements[0]["bucket"] is None
                                        else measurements[0]["bucket"].position.tolist(),
                                        "cube_truth_evaluation_only": (truth[0] - origins[0]).tolist(),
                                    }
                                )
                            phase = controllers[0].phase
                            if args.live or (batch == 0 and phase != last_phase):
                                wrist = env.scene["wrist_camera"].data.output["rgb"].torch[0].cpu().numpy()
                                image = preview(rgb[0], wrist, measurements[0], controllers[0])
                                if phase != last_phase and batch == 0:
                                    Image.fromarray(image).save(OUT / f"phase_{phase:02d}.jpg", quality=95)
                                    print("PHASE", step, controllers[0].NAMES[phase], traces[-1:] or "", flush=True)
                                if args.live:
                                    viewer = env.sim.visualizers[0]._viewer
                                    viewer.log_image("Visual Feedback", image)
                                    if not configured:
                                        setup_viewer(viewer)
                                        configured = True
                                last_phase = phase
                        if all(c.phase >= 9 for c in controllers):
                            break
                        if args.live:
                            time.sleep(max(0, env.step_dt - (time.perf_counter() - tick)))
                    if closed:
                        break
                    for i, c in enumerate(controllers):
                        episodes.append(
                            {
                                "initial_cube": positions[i].tolist(),
                                "initial_bucket": destinations[i].tolist(),
                                "success": bool(ever[i] and valid[i]),
                                "visual_success": c.visual_success,
                                "lifted": bool(lifted[i]),
                                "peak_height_m": float(peak[i]),
                                "phase": c.NAMES[c.phase],
                                "final_cube": (truth[i] - origins[i]).tolist(),
                                "final_bucket": (bin_truth[i] - origins[i]).tolist(),
                            }
                        )
                    print("BATCH", batch, episodes[-n:], flush=True)
                    result = {
                        "seed": args.seed,
                        "blank_images": args.blank_images,
                        "target_moved_after_start": args.move_target,
                        "camera_resolution": [640, 480],
                        "camera_hz_simulated_time": 10,
                        "fresh_frames_asserted": True,
                        "episodes": episodes,
                        "success_rate": float(np.mean([r["success"] for r in episodes])),
                        "visual_success_rate": float(np.mean([r["visual_success"] for r in episodes])),
                        "mean_cube_localization_error_m": float(np.mean(errors)) if errors else None,
                        "p95_cube_localization_error_m": float(np.quantile(errors, 0.95)) if errors else None,
                        "mean_bucket_xy_error_m": float(np.mean(bucket_errors)) if bucket_errors else None,
                        "trace": traces,
                        "control_inputs": (
                            "RGB + ideal optical-axis depth + calibration + robot TCP; no simulator object states"
                        ),
                        "method": (
                            "Classical color RGB-D perception, visual feedback state machine and IK; no PPO retraining."
                        ),
                    }
                    (OUT / ("live-result.json" if args.live else args.output)).write_text(
                        json.dumps(result, indent=2), encoding="utf-8"
                    )
                    if args.live:
                        episodes = episodes[-30:]
                        traces = []
                        errors = errors[-1000:]
                        bucket_errors = bucket_errors[-1000:]
            if episodes:
                print(
                    "RESULT", json.dumps({k: v for k, v in result.items() if k not in ("episodes", "trace")}, indent=2)
                )
        finally:
            close_env(wrapper)


if __name__ == "__main__":
    main()
