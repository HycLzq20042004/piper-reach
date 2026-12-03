"""Render real camera sensor buffers; audit moving mounts and camera coverage.

Left arm uses the existing validated pick-place policy. Right arm performs a
small scripted inspection sweep; this is not a new bimanual training result.
"""

import argparse
import json
import time
from collections import deque
from pathlib import Path
from types import MethodType

import numpy as np
import torch
import warp as wp
from PIL import Image, ImageDraw
from tensordict import TensorDict

wp.config.enable_backward = False
from isaaclab_visualizers.newton import NewtonGLVisualizerCfg

from isaaclab.app import launch_simulation
from isaaclab.utils.math import (
    combine_frame_transforms,
    convert_camera_frame_orientation_convention,
    quat_error_magnitude,
)

from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args
from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env, create_isaaclab_env
from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)

from isaaclab_tasks.utils import resolve_task_config

from piper_reach.tasks.camera_rig.env_cfg import CAMERA_NAMES, HEAD_EYE, HEAD_TARGET, WRIST_EYE, WRIST_TARGET
from piper_reach.tasks.pick_place import mdp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence/three_cameras"


def panel(images, sim_time):
    canvas = Image.new("RGB", (960, 528), (25, 29, 35))
    draw = ImageDraw.Draw(canvas)
    canvas.paste(Image.fromarray(images[0]), (0, 24))
    canvas.paste(Image.fromarray(images[1]).resize((320, 240)), (640, 24))
    canvas.paste(Image.fromarray(images[2]).resize((320, 240)), (640, 288))
    draw.text((10, 6), "HEAD / fixed overview", fill="white")
    draw.text((650, 6), "LEFT WRIST / trained pick-place", fill="white")
    draw.text((650, 270), "RIGHT WRIST / inspection sweep", fill="white")
    draw.text((10, 510), f"Simulation t={sim_time:.2f}s | RGB 640x480 x3 | generic camera proxies", fill="white")
    return np.asarray(canvas).copy()


def red_pixels(image):
    a = image.astype(np.int16)
    return int(((a[:, :, 0] > 50) & (a[:, :, 0] > a[:, :, 1] * 1.5) & (a[:, :, 0] > a[:, :, 2] * 1.5)).sum())


def configure_viewer(viewer):
    """Give this inspection scene clearly named views and a readable initial panel."""
    keys = ["Three Camera RGB", *CAMERA_NAMES]
    labels = ["Hide", "Composite: all three", "Head overview", "Left wrist", "Right wrist"]

    def controls(self_viewer):
        imgui = self_viewer.ui.imgui
        logger = self_viewer._image_logger
        imgui.set_next_item_open(True, imgui.Cond_.appearing)
        if not imgui.collapsing_header("Camera Views"):
            return
        current = keys.index(logger._selected) + 1 if logger._selected in keys else 0
        changed, index = imgui.combo("View", current, labels)
        if changed:
            logger._selected = None if index == 0 else keys[index - 1]
            if index:
                entry = logger._images.get(logger._selected)
                if entry is not None:
                    entry.window_initialized = True
                self_viewer._streaming_composite_w = 960 if index == 1 else 640
                self_viewer._streaming_composite_h = 528 if index == 1 else 480
                self_viewer._streaming_panel_needs_sizing = True
        imgui.text("Head: global view | Wrists: close-up")

    viewer._draw_streaming_view_controls = MethodType(controls, viewer)
    viewer._image_logger._selected = keys[0]
    viewer._image_logger._images[keys[0]].window_initialized = True
    viewer._streaming_composite_w = 960
    viewer._streaming_composite_h = 528
    viewer._streaming_panel_needs_sizing = True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=540)
    p.add_argument("--viz", choices=["none", "newton_gl"], default="none")
    p.add_argument("--live", action="store_true")
    p.add_argument("--real-time", action="store_true")
    p.add_argument("--capture-hz", type=int, choices=[5, 10, 15, 20, 30], default=20)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    checkpoint = (ROOT / "evidence/pickplace/recommended-checkpoint.txt").read_text().strip()
    cli = _parse_args(
        [
            "--task",
            "Isaac-PiPER-ThreeCamera-v0",
            "--num_envs",
            "1",
            "--viz",
            args.viz,
            "--checkpoint",
            checkpoint,
            "physics=newton_mjwarp",
        ]
    )
    cli.enable_cameras = True
    cfg, agent = resolve_task_config(cli.task, cli.agent, play_mode=True)
    apply_env_overrides(cli, cfg)
    for name in CAMERA_NAMES:
        # Keep the cache current on every physics tick; the loop below selects
        # capture ticks. This avoids float-period rounding yielding old poses.
        getattr(cfg.scene, name).update_period = 0.0
    agent = handle_deprecated_rsl_rl_cfg(agent, check_rsl_rl_version())
    if args.viz == "newton_gl":
        cfg.sim.visualizer_cfgs = [
            NewtonGLVisualizerCfg(
                streaming_view=False,
                window_width=1600,
                window_height=900,
                eye=(1.25, -1.05, 1.10),
                lookat=(0.25, 0.30, 0.18),
            )
        ]
    records = deque(maxlen=600) if args.live else []
    captures = []
    with launch_simulation(cfg, cli):
        wrapped = create_isaaclab_env(cli.task, cfg, cli, convert_marl_to_single_agent=False)
        try:
            env = RslRlVecEnvWrapper(wrapped, clip_actions=1.0)
            raw = env.unwrapped
            runner = create_rsl_rl_runner(env, agent)
            runner.load(checkpoint)
            policy = runner.get_inference_policy(device=env.device)
            with torch.inference_mode():
                obs, _ = env.reset()
                obs = TensorDict(raw.observation_manager.compute(), batch_size=[1])
                cameras = [raw.scene[name] for name in CAMERA_NAMES]
                right = raw.scene["robot_right"]
                home = right.data.default_joint_pos.torch.clone()
                joint1 = right.find_joints("joint1")[0][0]
                finger_ids = right.find_joints("joint[78]")[0]
                frames = 0
                previous_frame = -1
                start = time.perf_counter()
                selected = False
                sample_steps = {30, 150, 270, 360, 468}
                mounted_robots = [None, raw.scene["robot"], right]
                mount_ids = [
                    None,
                    raw.scene["robot"].find_bodies("gripper_base")[0][0],
                    right.find_bodies("gripper_base")[0][0],
                ]
                for step in range(args.steps if not args.live else 10**9):
                    tick = time.perf_counter()
                    if args.viz != "none" and not any(v.is_running() and not v.is_closed for v in raw.sim.visualizers):
                        break
                    t = step * raw.step_dt
                    target = home.clone()
                    target[:, joint1] += 0.10 * np.sin(t * 0.9)
                    opening = 0.025 + 0.008 * np.sin(t * 1.1)
                    target[:, finger_ids[0]] = opening
                    target[:, finger_ids[1]] = -opening
                    right.set_joint_position_target_index(target=target)
                    obs, reward, dones, _ = env.step(policy(obs))
                    assert torch.isfinite(obs["policy"]).all().item()
                    # Read all views at the same physics state; rate is in simulation time.
                    if step % round(1.0 / (raw.step_dt * args.capture_hz)) == 0:
                        raw.sim.render_context.update_scene_state(raw.sim.get_physics_step_count())
                        images = []
                        camera_info = {}
                        for camera_idx, (name, sensor) in enumerate(zip(CAMERA_NAMES, cameras, strict=True)):
                            data = sensor.data
                            image = data.output["rgb"].torch[0].cpu().numpy()
                            depth = data.output["depth"].torch[0].cpu().numpy()
                            assert image.shape == (480, 640, 3) and image.dtype == np.uint8
                            assert np.isfinite(depth).all() and (depth >= 0).all()
                            assert np.std(image) > 3, "Blank camera output"
                            images.append(image)
                            camera_info[name] = {
                                "position_w": data.pos_w.torch[0].cpu().tolist(),
                                "quat_xyzw_ros": data.quat_w_ros.torch[0].cpu().tolist(),
                                "intrinsics": data.intrinsic_matrices.torch[0].cpu().tolist(),
                                "red_pixels": red_pixels(image),
                                "depth_valid_fraction": float((depth > 0).mean()),
                                "capture_frame": int(sensor.frame.torch[0]),
                            }
                            if camera_idx:
                                robot = mounted_robots[camera_idx]
                                bid = mount_ids[camera_idx]
                                offset_q = torch.tensor(sensor.cfg.offset.rot, device=raw.device).reshape(1, 4)
                                offset_q = convert_camera_frame_orientation_convention(
                                    offset_q, origin="opengl", target="ros"
                                )
                                expected_p, expected_q = combine_frame_transforms(
                                    robot.data.body_pos_w.torch[:, bid],
                                    robot.data.body_quat_w.torch[:, bid],
                                    torch.tensor(sensor.cfg.offset.pos, device=raw.device).reshape(1, 3),
                                    offset_q,
                                )
                                attachment_error = float((expected_p - data.pos_w.torch).norm())
                                attachment_angle = float(quat_error_magnitude(expected_q, data.quat_w_ros.torch).max())
                                camera_info[name]["mount_position_error_m"] = attachment_error
                                camera_info[name]["mount_orientation_error_rad"] = attachment_angle
                                assert attachment_error < 1e-4 and attachment_angle < 1e-3, (
                                    f"{name} at step {step}: mount error {attachment_error}m, {attachment_angle}rad"
                                )
                        frame_ids = [camera_info[name]["capture_frame"] for name in CAMERA_NAMES]
                        assert len(set(frame_ids)) == 1, "Camera frames are not synchronized"
                        if int(raw.episode_length_buf[0]) > 3:
                            assert frame_ids[0] > previous_frame, "Repeated or backwards capture frame"
                        previous_frame = frame_ids[0]
                        capture_time = (step + 1) * raw.step_dt
                        composite = panel(images, capture_time)
                        if step in sample_steps:
                            stem = f"frame_{step:04d}"
                            Image.fromarray(composite).save(OUT / f"{stem}_views.jpg", quality=95)
                            for name, image, sensor in zip(CAMERA_NAMES, images, cameras, strict=True):
                                Image.fromarray(image).save(OUT / f"{stem}_{name}.png")
                                np.save(
                                    OUT / f"{stem}_{name}_depth.npy", sensor.data.output["depth"].torch[0].cpu().numpy()
                                )
                            captures.append(stem)
                        records.append(
                            {
                                "step": step,
                                "sim_time_s": capture_time,
                                "phase": int(mdp.term(raw).phase[0]),
                                "left_cube_position_w": raw.scene["cube"].data.root_pos_w.torch[0].cpu().tolist(),
                                "right_joint_positions": right.data.joint_pos.torch[0].cpu().tolist(),
                                "left_success": bool(mdp.term(raw).success_ever[0]),
                                "cameras": camera_info,
                            }
                        )
                        frames += 1
                        if args.viz != "none":
                            viewer = raw.sim.visualizers[0]._viewer
                            if not selected:
                                window = getattr(getattr(viewer, "renderer", None), "window", None)
                                if window is not None:
                                    window.set_caption("PiPER Three Camera Test")
                            viewer.log_image("Three Camera RGB", composite)
                            for name, image in zip(CAMERA_NAMES, images, strict=True):
                                viewer.log_image(name, image)
                            if not selected:
                                configure_viewer(viewer)
                                selected = True
                        if frames % 20 == 0:
                            Image.fromarray(composite).save(OUT / "latest_views.jpg", quality=92)
                            print("CAMERAS", step, {k: v["red_pixels"] for k, v in camera_info.items()}, flush=True)
                            if args.live:
                                (OUT / "live-status.json").write_text(
                                    json.dumps(
                                        {
                                            "capture_batches": frames,
                                            "sim_time_s": capture_time,
                                            "wall_time_s": time.perf_counter() - start,
                                            "latest_capture": records[-1],
                                        },
                                        indent=2,
                                    ),
                                    encoding="utf-8",
                                )
                    if args.real_time:
                        time.sleep(max(0, raw.step_dt - (time.perf_counter() - tick)))
                    if not args.live and step == args.steps - 2:
                        print("LEFT_POLICY_SUCCESS", bool(mdp.term(raw).success_ever[0]), flush=True)
                elapsed = time.perf_counter() - start
                records = list(records)
                settled = next((r for r in records if r["sim_time_s"] >= 1.0), records[0])
                changes = {
                    name: float(
                        np.linalg.norm(
                            np.asarray(records[-1]["cameras"][name]["position_w"])
                            - np.asarray(settled["cameras"][name]["position_w"])
                        )
                    )
                    for name in CAMERA_NAMES
                }
                assert changes["head_camera"] < 1e-6, "Fixed overview camera moved"
                if args.steps >= 180 and not args.live:
                    assert changes["left_wrist_camera"] > 0.001 and changes["right_wrist_camera"] > 0.001
                assert len(records) > 0
                passed = all(
                    r["cameras"][n].get("mount_position_error_m", 0) < 1e-4 for r in records for n in CAMERA_NAMES
                )
                visibility = {
                    name: float(np.mean([r["cameras"][name]["red_pixels"] > 20 for r in records]))
                    for name in CAMERA_NAMES
                }
                assert visibility["head_camera"] > 0.8, "Overview cannot see the red targets"
                assert visibility["left_wrist_camera"] > 0.2, "Left wrist view is occluded"
                assert visibility["right_wrist_camera"] > 0.6, "Right wrist view is occluded"
                result = {
                    "task": cli.task,
                    "physics": "newton_mjwarp",
                    "renderer": "newton_warp",
                    "checkpoint": checkpoint,
                    "camera_names": CAMERA_NAMES,
                    "resolution": [640, 480],
                    "target_fps": args.capture_hz,
                    "capture_batches": frames,
                    "wall_time_s": elapsed,
                    "capture_batches_per_wall_s": frames / elapsed,
                    "head_eye_m": HEAD_EYE,
                    "head_target_m": HEAD_TARGET,
                    "wrist_offset_eye_m": WRIST_EYE,
                    "wrist_offset_target_m": WRIST_TARGET,
                    "head_hfov_deg": 80,
                    "wrist_hfov_deg": 90,
                    "position_change_m": changes,
                    "motion_reference_time_s": settled["sim_time_s"],
                    "sensor_checks_passed": passed,
                    "left_success_before_reset": any(r["left_success"] for r in records),
                    "red_visibility_note": "Color-pixel heuristic for any red object, not object detection accuracy.",
                    "red_visibility_fraction": visibility,
                    "captures": captures,
                    "records": records,
                    "scope": (
                        "Left trained policy, right scripted camera sweep; sensor test only, "
                        "no new bimanual training or visual feedback control."
                    ),
                }
                (OUT / ("live-session.json" if args.live else "camera-test.json")).write_text(
                    json.dumps(result, indent=2), encoding="utf-8"
                )
                print("RESULT", json.dumps({k: v for k, v in result.items() if k != "records"}, indent=2))
        finally:
            close_env(wrapped)


if __name__ == "__main__":
    main()
