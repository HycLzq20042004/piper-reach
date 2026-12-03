"""Simultaneous image-driven ball collection. Object truth is evaluation/reset only."""

import argparse
import csv
import json
import time
from pathlib import Path
from types import MethodType

import numpy as np
import torch
import warp as wp
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

wp.config.enable_backward = False
from isaaclab_visualizers.newton import NewtonGLVisualizerCfg

from isaaclab.app import launch_simulation

from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args
from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env, create_isaaclab_env

from isaaclab_tasks.utils import resolve_task_config

from piper_reach.tasks.dual_ball.control import (
    BASE_ROTATIONS,
    BASES,
    BOX_CENTER,
    BOX_SIZE,
    RADIUS,
    SIDES,
    WORKSPACE_SPLIT,
    BallController,
    associate,
    fuse_views,
    perceive,
)
from piper_reach.tasks.dual_ball.experiment import (
    TrialDiagnostics,
    load_progress,
    pilot_cases,
    pilot_reset,
    source_fingerprint,
    study_plan,
    summarize_cells,
    write_json_atomic,
)
from piper_reach.tasks.dual_ball.measurement import (
    GRASP_HOLD_S,
    MEASUREMENT_VERSION,
    PLACEMENT_HOLD_S,
    ContinuousHold,
    sphere_inside_box,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence/dual_ball"


def tcp_positions(env):
    local = np.stack(
        [env.action_manager.get_term(side)._compute_frame_pose()[0].cpu().numpy() for side in SIDES], axis=1
    )
    world = (
        np.stack([BASE_ROTATIONS[a].apply(local[:, a]) + BASES[a] for a in range(2)], axis=1)
        + env.scene.env_origins.cpu().numpy()[:, None, :]
    )
    return local, world


class Evaluator:
    """Physical outcome/contact measurements; never supplies controller observations."""

    def __init__(self, n):
        self.peak = np.zeros((n, 2))
        self.lifted = np.zeros((n, 2), dtype=bool)
        self.grasp = ContinuousHold((n, 2), GRASP_HOLD_S)
        self.placement = ContinuousHold((n, 2), PLACEMENT_HOLD_S)
        self.ever = self.placement.success
        self.contact_peak = np.zeros(n)
        self.any_left_contact_peak = np.zeros(n)
        self.min_tcp = np.full(n, np.inf)
        self.overlap_steps = np.zeros(n, dtype=int)
        self.simultaneous_carry_steps = np.zeros(n, dtype=int)
        self.initial_box = None
        self.max_box_displacement = np.zeros(n)
        self.final_components = []

    def update(self, env):
        origins = env.scene.env_origins.cpu().numpy()
        _, tcp = tcp_positions(env)
        self.min_tcp = np.minimum(self.min_tcp, np.linalg.norm(tcp[:, 0] - tcp[:, 1], axis=-1))
        box = env.scene["bucket"].data
        b = box.root_pos_w.torch.cpu().numpy()
        if self.initial_box is None:
            self.initial_box = b.copy()
        self.max_box_displacement = np.maximum(
            self.max_box_displacement, np.linalg.norm(b[:, :2] - self.initial_box[:, :2], axis=-1)
        )
        rot = Rotation.from_quat(box.root_quat_w.torch.cpu().numpy()).inv()
        truth = []
        valid = []
        carrying = []
        components = []
        for a, side in enumerate(SIDES):
            obj = env.scene["ball_" + side].data
            position = obj.root_pos_w.torch.cpu().numpy()
            truth.append(position - origins)
            rel = rot.apply(position - b)
            contained = sphere_inside_box(rel)
            robot = env.scene["robot" if a == 0 else "robot_right"]
            fingers = robot.data.joint_pos.torch[:, robot.find_joints("joint[78]")[0]].abs().mean(-1).cpu().numpy()
            height = position[:, 2] - origins[:, 2]
            self.peak[:, a] = np.maximum(self.peak[:, a], height)
            held = (height > 0.075) & (np.linalg.norm(position - tcp[:, a], axis=-1) < 0.05) & (fingers < 0.027)
            self.lifted[:, a] |= held
            carrying.append(held)
            components.append(
                {
                    "contained": contained,
                    "fingers_open": fingers > 0.027,
                    "robot_retreated": np.linalg.norm(position - tcp[:, a], axis=-1) > 0.06,
                    "slow": obj.root_lin_vel_w.torch.norm(dim=-1).cpu().numpy() < 0.03,
                }
            )
        self.grasp.update(np.stack(carrying, axis=1), env.step_dt)
        for a, component in enumerate(components):
            valid.append(self.grasp.success[:, a] & np.logical_and.reduce(list(component.values())))
        self.placement.update(np.stack(valid, axis=1), env.step_dt)
        self.final_components = components
        matrix = env.scene["arm_contact"].data.normal_force_matrix_w.torch
        forces = matrix.reshape(env.num_envs, -1, 3).norm(dim=-1).amax(-1).cpu().numpy()
        self.contact_peak = np.maximum(self.contact_peak, forces)
        total = env.scene["arm_contact"].data.net_normal_forces_w.torch
        total = total.reshape(env.num_envs, -1, 3).norm(dim=-1).amax(-1).cpu().numpy()
        self.any_left_contact_peak = np.maximum(self.any_left_contact_peak, total)
        self.overlap_steps += forces > 0.01
        self.simultaneous_carry_steps += carrying[0] & carrying[1]
        return np.stack(truth, axis=1), b - origins, np.stack(valid, axis=1)


def panel(rgb, wrists, measurement, controllers, batch_number, wrist_measurements=None, sources=None, scene_label=""):
    font = ImageFont.load_default(size=16)
    head = Image.fromarray(rgb.copy())
    draw = ImageDraw.Draw(head)
    for ball in measurement["balls"]:
        side = "LEFT" if ball.position[1] < WORKSPACE_SPLIT else "RIGHT"
        draw.rectangle(ball.bbox, outline="red", width=3)
        draw.text((ball.bbox[0], max(0, ball.bbox[1] - 20)), side + " BALL", fill="red", font=font)
    if measurement["box"] is not None:
        draw.rectangle(measurement["box"].bbox, outline="lime", width=3)
    canvas = Image.new("RGB", (960, 600), (24, 29, 36))
    canvas.paste(head, (0, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 3), scene_label or "SAME SIDE 65 cm | LIVE RGB-D -> DUAL ARM CONTROL", fill="white", font=font)
    for a, side in enumerate(SIDES):
        if wrists[a] is not None:
            view = Image.fromarray(wrists[a].copy())
            if wrist_measurements is not None:
                for ball in wrist_measurements[a]["balls"]:
                    ImageDraw.Draw(view).rectangle(ball.bbox, outline="red", width=3)
            canvas.paste(view.resize((320, 240)), (640, 24 + a * 240))
        draw.text((646, 28 + a * 240), side.upper() + " WRIST (RGB-D control)", fill="white", font=font)
        draw.text(
            (12, 515 + 30 * a),
            side.upper() + ": " + controllers[a].NAMES[controllers[a].phase],
            fill="white",
            font=font,
        )
    draw.text((290, 515), f"Trial {batch_number + 1} | shared 28 cm green box", fill="white", font=font)
    draw.text((290, 545), "4 cm spheres | 28 x 28 x 8 cm box | RGB-D + TCP", fill="white", font=font)
    text = "No object truth in control | box: head camera"
    if sources is not None:
        text += " | balls: " + ", ".join(s or "missing" for s in sources)
    draw.text((12, 577), text, fill="white", font=font)
    return np.asarray(canvas).copy()


def overview(images):
    """Show every scene's three-camera card, with up to four cards per page."""
    canvas = Image.new("RGB", (960, 600), (24, 29, 36))
    for i, item in enumerate(images):
        canvas.paste(Image.fromarray(item).resize((480, 300)), ((i % 2) * 480, (i // 2) * 300))
    return np.asarray(canvas).copy()


def write_pilot_csv(path, episodes):
    fields = [
        "case_id",
        "sample",
        "active_arm",
        "x_m",
        "y_m",
        "lifted",
        "grasp_success",
        "hold_s",
        "placed",
        "outcome",
        "scene",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in episodes:
            case = row["case"]
            arm = SIDES.index(case["active_arm"])
            writer.writerow(
                {
                    "case_id": case["case_id"],
                    "sample": case.get("sample", 1),
                    "active_arm": case["active_arm"],
                    "x_m": case["ball_local_m"][0],
                    "y_m": case["ball_local_m"][1],
                    "lifted": row["lifted"][arm],
                    "grasp_success": row["grasp_success"][arm],
                    "hold_s": row["max_grasp_hold_s"][arm],
                    "placed": row[case["active_arm"] + "_success"],
                    "outcome": row["diagnostics"][case["active_arm"]]["outcome"],
                    "scene": row["scene"],
                }
            )


def configure_viewer(viewer, num_envs):
    viewer.renderer.window.set_caption("PiPER Dual Arm Ball Collection | Same Side 65 cm")
    viewer._image_logger._selected = "Dual Vision Monitor"
    viewer._image_logger._images["Dual Vision Monitor"].window_initialized = True
    viewer._streaming_composite_w = 960
    viewer._streaming_composite_h = 600
    viewer._streaming_panel_needs_sizing = True
    viewer._dual_selected_env = -1 if num_envs > 1 else 0
    viewer._dual_overview_page = 0

    def draw_monitor(logger):
        # Place our image panel on the right, leaving the robot scene visible.
        # This adapts the project viewer instance, not installed Newton code.
        imgui = viewer.ui.imgui
        viewport = imgui.get_main_viewport()
        dimensions = (viewport.work_size.x, viewport.work_size.y)
        if getattr(logger, "_dual_layout_size", None) != dimensions:
            sidebar = float(logger._sidebar_width_px)
            width = min(1000.0, max(480.0, (dimensions[0] - sidebar - 40.0) * 0.48))
            height = min(dimensions[1] - 70.0, width * 600.0 / 960.0 + 40.0)
            imgui.set_next_window_pos(imgui.ImVec2(dimensions[0] - width - 16.0, 50.0), imgui.Cond_.always)
            imgui.set_next_window_size(imgui.ImVec2(width, height), imgui.Cond_.always)
            imgui.set_next_window_collapsed(False, imgui.Cond_.always)
            logger._dual_layout_size = dimensions
        return type(logger).draw(logger)

    viewer._image_logger.draw = MethodType(draw_monitor, viewer._image_logger)

    def controls(v):
        if v.ui.imgui.collapsing_header("Dual Visual Control"):
            v.ui.imgui.text("Head and wrist RGB-D images drive both arms.")
            v.ui.imgui.text("Separate drop zones in one shared green box.")
            if num_envs > 1:
                _, selected = v.ui.imgui.slider_int("Camera scene (0=overview)", v._dual_selected_env + 1, 0, num_envs)
                v._dual_selected_env = selected - 1
                if num_envs > 4 and selected == 0:
                    _, page = v.ui.imgui.slider_int("Overview page", v._dual_overview_page + 1, 1, (num_envs + 3) // 4)
                    v._dual_overview_page = page - 1
            if v.ui.imgui.button("Open camera monitor"):
                v._image_logger._selected = "Dual Vision Monitor"
                v._image_logger._dual_layout_size = None

    viewer._draw_streaming_view_controls = MethodType(controls, viewer)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261103)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--headless", action="store_true", help="Explicitly disable the visualization window.")
    parser.add_argument("--blank-images", action="store_true")
    parser.add_argument("--move-target", action="store_true")
    parser.add_argument("--grid-pilot", choices=SIDES, help="One visible trial at each of four fixed cell centers.")
    parser.add_argument(
        "--grid-study", action="store_true", help="Visible four-lane study of both arms with checkpointing."
    )
    parser.add_argument("--samples-per-cell", type=int, default=30)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", default="evaluation.json")
    args = parser.parse_args()
    if args.num_envs < 1 or args.trials < 1:
        parser.error("num_envs and trials must be positive")
    if args.live and args.headless:
        parser.error("--live requires a visualization window; remove --headless")
    if args.grid_pilot and (
        args.num_envs != 4 or args.trials != 4 or args.live or args.headless or args.move_target or args.blank_images
    ):
        parser.error("grid pilot requires --num_envs 4 --trials 4 and no live/headless/image/target perturbations")
    if args.grid_study and (
        args.num_envs != 4
        or args.live
        or args.headless
        or args.move_target
        or args.blank_images
        or args.grid_pilot
        or args.samples_per_cell < 1
    ):
        parser.error(
            "grid study requires four visible environments, positive samples-per-cell and no perturbation flags"
        )
    if args.resume and not args.grid_study:
        parser.error("--resume is only supported for --grid-study")
    show_viewer = not args.headless
    OUT.mkdir(parents=True, exist_ok=True)
    captures = OUT / ("live" if args.live else Path(args.output).stem)
    captures.mkdir(parents=True, exist_ok=True)
    session_started = time.perf_counter()
    frozen_plan = study_plan(ROOT, args.samples_per_cell, args.seed) if args.grid_study else None
    previous = load_progress(OUT / args.output, frozen_plan, args.resume) if frozen_plan else {"episodes": []}
    previous_elapsed = previous.get("elapsed_wall_s", 0.0)
    start_batch = len(previous["episodes"]) // args.num_envs
    if frozen_plan:
        args.trials = frozen_plan["planned_trials"]
        write_json_atomic(captures / "experiment-plan.json", frozen_plan)
        if len(previous["episodes"]) == args.trials:
            print("Study already complete:", OUT / args.output, flush=True)
            return
        if not previous["episodes"]:
            write_json_atomic(
                OUT / args.output,
                {
                    "plan_hash": frozen_plan["plan_hash"],
                    "measurement_version": MEASUREMENT_VERSION,
                    "episodes": [],
                    "elapsed_wall_s": 0.0,
                    "planned_trials": args.trials,
                    "complete": False,
                },
            )
    cases = pilot_cases(args.grid_pilot) if args.grid_pilot else None
    if cases:
        (captures / "experiment-plan.json").write_text(
            json.dumps(
                {
                    "kind": "four_cell_pilot",
                    "measurement_version": MEASUREMENT_VERSION,
                    "source_files": source_fingerprint(ROOT),
                    "samples_per_cell": 1,
                    "box_initial_position_m": BOX_CENTER.tolist(),
                    "box_external_size_m": BOX_SIZE,
                    "partner_ball_local_m": [0.25, -0.10, 0.021],
                    "cases": cases,
                    "note": "One center sample per cell. Not a statistical success-rate map.",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        for i, case in enumerate(cases):
            print("CASE", i + 1, case, flush=True)
    cli = _parse_args(
        [
            "--task",
            "Isaac-PiPER-DualBall-v0",
            "--num_envs",
            str(args.num_envs),
            "--viz",
            "newton_gl" if show_viewer else "none",
            "physics=newton_mjwarp",
        ]
    )
    cli.enable_cameras = True
    cfg, _ = resolve_task_config(cli.task, "")
    apply_env_overrides(cli, cfg)
    cfg.seed = args.seed
    if show_viewer:
        cfg.sim.visualizer_cfgs = [
            NewtonGLVisualizerCfg(
                streaming_view=False,
                max_visible_envs=args.num_envs,
                window_width=1800,
                window_height=1050,
                eye=(1.65, 0.50, 1.25),
                lookat=(0.30, 0.50, 0.18),
            )
        ]
    rng = np.random.default_rng(args.seed)
    episodes = previous["episodes"]
    result = previous
    errors = [[], []]
    source_counts = [{}, {}]
    traces = []
    closed = False
    configured = False
    with launch_simulation(cfg, cli):
        wrapper = create_isaaclab_env(cli.task, cfg, cli, convert_marl_to_single_agent=False)
        env = wrapper.unwrapped
        try:
            with torch.inference_mode():
                for batch in range(
                    start_batch, 10**6 if args.live else (args.trials + args.num_envs - 1) // args.num_envs
                ):
                    if frozen_plan:
                        cases = frozen_plan["cases"][batch * args.num_envs : (batch + 1) * args.num_envs]
                        print(
                            "STUDY_BATCH",
                            batch + 1,
                            "completed",
                            len(episodes),
                            "/",
                            args.trials,
                            [case["trial_id"] for case in cases],
                            flush=True,
                        )
                    env.reset()
                    n = env.num_envs
                    origins = env.scene.env_origins.cpu().numpy()
                    if show_viewer:
                        # Restore a useful overview on each trial (including after window resize).
                        center = origins.mean(axis=0)
                        spread = 1.0 + float(np.ptp(origins[:, :2], axis=0).max()) / 1.5
                        env.sim.set_camera_view(
                            tuple(center + np.array([1.65, 0.50, 1.25]) * spread),
                            tuple(center + [0.30, 0.50, 0.18]),
                        )
                    positions = np.empty((n, 2, 3))
                    for a in range(2):
                        local = np.c_[rng.uniform(0.24, 0.26, n), rng.uniform(-0.115, -0.085, n), np.full(n, 0.021)]
                        positions[:, a] = BASE_ROTATIONS[a].apply(local) + BASES[a]
                    destinations = (
                        np.c_[rng.uniform(-0.006, 0.006, n), rng.uniform(-0.006, 0.006, n), np.zeros(n)] + BOX_CENTER
                    )
                    if cases:
                        positions, destinations = pilot_reset(cases)
                    # RESET ONLY. No object state is ever passed to BallController.
                    for name, xyz in [
                        ("ball_left", positions[:, 0]),
                        ("ball_right", positions[:, 1]),
                        ("bucket", destinations),
                    ]:
                        obj = env.scene[name]
                        pose = obj.data.default_root_pose.torch.clone()
                        pose[:, :3] = torch.tensor(xyz + origins, device=env.device, dtype=torch.float32)
                        obj.write_root_pose_to_sim_index(root_pose=pose)
                        obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=env.device))
                    local_tcp, _ = tcp_positions(env)
                    controllers = [[BallController(local_tcp[i, a], a) for a in range(2)] for i in range(n)]
                    evaluator = Evaluator(n)
                    diagnostics = [TrialDiagnostics() for _ in range(n)]
                    scene_traces = [[] for _ in range(n)]
                    last_frames = {}
                    last_phases = None
                    last_scene_phases = [None for _ in range(n)]
                    terminal_since = None
                    for step in range(1680):
                        tick = time.perf_counter()
                        if show_viewer and not any(v.is_running() and not v.is_closed for v in env.sim.visualizers):
                            closed = True
                            break
                        local_tcp, _ = tcp_positions(env)
                        commands = np.array(
                            [
                                [controllers[i][a].advance(env.step_dt, local_tcp[i, a]) for a in range(2)]
                                for i in range(n)
                            ]
                        )
                        predicted = np.stack(
                            [BASE_ROTATIONS[a].apply(commands[:, a, :3]) + BASES[a] for a in range(2)], axis=1
                        )
                        assert np.all(np.linalg.norm(predicted[:, 0] - predicted[:, 1], axis=-1) > 0.14), (
                            "TCP guard triggered"
                        )
                        _, _, terminated, truncated, _ = env.step(
                            torch.tensor(commands.reshape(n, 16), device=env.device)
                        )
                        assert not terminated.any() and not truncated.any()
                        if args.move_target and step == 48:
                            # Explicit evaluation perturbation, before contact, not a control input.
                            for a, side in enumerate(SIDES):
                                obj = env.scene["ball_" + side]
                                pose = torch.cat((obj.data.root_pos_w.torch, obj.data.root_quat_w.torch), -1).clone()
                                shift = BASE_ROTATIONS[a].apply([0.015, 0, 0])
                                pose[:, :3] += torch.tensor(shift, device=env.device, dtype=torch.float32)
                                obj.write_root_pose_to_sim_index(root_pose=pose)
                                obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=env.device))
                        truth, box_truth, valid = evaluator.update(env)
                        for i in range(n):
                            diagnostics[i].update_phases(
                                controllers[i], (step + 1) * env.step_dt, evaluator.lifted[i], truth[i, :, 2]
                            )
                        if step % 6 == 0:
                            env.sim.render_context.update_scene_state(env.sim.get_physics_step_count())
                            camera_inputs = {}
                            for name in ("head_camera", "left_wrist_camera", "right_wrist_camera"):
                                sensor = env.scene[name]
                                data = sensor.data
                                frame = sensor.frame.torch.cpu().numpy().copy()
                                if name in last_frames:
                                    assert np.all(frame > last_frames[name]), "Stale " + name + " frame"
                                last_frames[name] = frame
                                camera_inputs[name] = (
                                    data.output["rgb"].torch.cpu().numpy(),
                                    data.output["depth"].torch.cpu().numpy(),
                                    data.intrinsic_matrices.torch.cpu().numpy(),
                                    data.pos_w.torch.cpu().numpy() - origins,
                                    data.quat_w_ros.torch.cpu().numpy(),
                                )
                            rgb = camera_inputs["head_camera"][0]
                            measurements = []
                            head_measurements = []
                            all_views = []
                            for i in range(n):
                                views = []
                                for values in camera_inputs.values():
                                    image = np.zeros_like(values[0][i]) if args.blank_images else values[0][i]
                                    views.append(perceive(image, *(v[i] for v in values[1:])))
                                m = fuse_views(views[0], views[1:])
                                all_views.append(views)
                                head_measurements.append(views[0])
                                measurements.append(m)
                                diagnostics[i].observe_sources(m["sources"])
                                for a in range(2):
                                    source = m["sources"][a] or "missing"
                                    source_counts[a][source] = source_counts[a].get(source, 0) + 1
                                    controllers[i][a].observe_scene(m)
                                    detected = associate(m, a)
                                    if detected is not None and controllers[i][a].phase <= 2:
                                        errors[a].append(float(np.linalg.norm(detected.position - truth[i, a])))
                            phases = tuple(c.phase for c in controllers[0])
                            if (batch == 0 or cases) and step % 30 == 0:
                                for i in range(n if cases else 1):
                                    sample = {
                                        "time_s": (step + 1) * env.step_dt,
                                        "phases": [c.NAMES[c.phase] for c in controllers[i]],
                                        "estimated_balls": [b.position.tolist() for b in measurements[i]["balls"]],
                                        "camera_sources": measurements[i]["sources"],
                                        "robot_tcp": local_tcp[i].tolist(),
                                        "truth_for_evaluation_only": truth[i].tolist(),
                                    }
                                    scene_traces[i].append(sample)
                                    if i == 0:
                                        traces.append(sample)
                            if show_viewer or (batch == 0 and phases != last_phases):
                                wrists = [
                                    camera_inputs[name][0][0] for name in ("left_wrist_camera", "right_wrist_camera")
                                ]
                                image = panel(
                                    rgb[0],
                                    wrists,
                                    head_measurements[0],
                                    controllers[0],
                                    batch,
                                    all_views[0][1:],
                                    measurements[0]["sources"],
                                )
                                if batch == 0 and phases != last_phases:
                                    Image.fromarray(image).save(captures / f"step_{step:04d}.jpg", quality=95)
                                    print("PHASE", step, [c.NAMES[c.phase] for c in controllers[0]], flush=True)
                                if show_viewer:
                                    viewer = env.sim.visualizers[0]._viewer
                                    if not configured:
                                        viewer.log_image("Dual Vision Monitor", image)
                                        configure_viewer(viewer, n)
                                        configured = True
                                    selected = viewer._dual_selected_env
                                    indices = (
                                        list(
                                            range(
                                                viewer._dual_overview_page * 4,
                                                min(n, viewer._dual_overview_page * 4 + 4),
                                            )
                                        )
                                        if selected < 0
                                        else [selected]
                                    )
                                    cards = []
                                    for i in indices:
                                        label = f"SCENE {i + 1} | "
                                        if cases:
                                            case = cases[i]
                                            x, y, _ = case["ball_local_m"]
                                            label += (
                                                f"{case['case_id']} r{case.get('sample', 1)} | "
                                                f"X={x * 100:.1f} Y={y * 100:.1f} cm"
                                            )
                                        else:
                                            label += "Head + left wrist + right wrist"
                                        card = panel(
                                            rgb[i],
                                            [
                                                camera_inputs[name][0][i]
                                                for name in ("left_wrist_camera", "right_wrist_camera")
                                            ],
                                            head_measurements[i],
                                            controllers[i],
                                            batch,
                                            all_views[i][1:],
                                            measurements[i]["sources"],
                                            label,
                                        )
                                        cards.append(card)
                                    image = overview(cards) if selected < 0 else cards[0]
                                    viewer.log_image("Dual Vision Monitor", image)
                                if cases:
                                    for i, case in enumerate(cases):
                                        scene_phases = tuple(c.phase for c in controllers[i])
                                        if scene_phases != last_scene_phases[i]:
                                            folder = (
                                                captures / f"scene_{i + 1:02d}_{case.get('trial_id', case['case_id'])}"
                                            )
                                            folder.mkdir(exist_ok=True)
                                            card = panel(
                                                rgb[i],
                                                [
                                                    camera_inputs[name][0][i]
                                                    for name in ("left_wrist_camera", "right_wrist_camera")
                                                ],
                                                head_measurements[i],
                                                controllers[i],
                                                batch,
                                                all_views[i][1:],
                                                measurements[i]["sources"],
                                                f"SCENE {i + 1} | {case['case_id']}",
                                            )
                                            Image.fromarray(card).save(folder / f"step_{step:04d}.jpg", quality=95)
                                            print(
                                                "CASE_PHASE",
                                                case["case_id"],
                                                [c.NAMES[c.phase] for c in controllers[i]],
                                                flush=True,
                                            )
                                            last_scene_phases[i] = scene_phases
                                last_phases = phases
                        if all(c.phase >= 9 for row in controllers for c in row):
                            if terminal_since is None:
                                terminal_since = step
                            # Let the independent one-second placement check finish after visual completion.
                            if step - terminal_since >= round(1.2 / env.step_dt):
                                break
                        if show_viewer:
                            time.sleep(max(0, env.step_dt - (time.perf_counter() - tick)))
                    if closed:
                        break
                    for i in range(n):
                        if not args.live and len(episodes) >= args.trials:
                            break
                        success = evaluator.ever[i] & valid[i]
                        episodes.append(
                            {
                                "scene": i + 1,
                                "case": cases[i] if cases else None,
                                "left_success": bool(success[0]),
                                "right_success": bool(success[1]),
                                "both_success": bool(success.all()),
                                "lifted": evaluator.lifted[i].tolist(),
                                "grasp_success": evaluator.grasp.success[i].tolist(),
                                "grasp_outcome": [
                                    "stable_grasp"
                                    if evaluator.grasp.success[i, a]
                                    else ("hold_too_short" if evaluator.lifted[i, a] else "not_lifted")
                                    for a in range(2)
                                ],
                                "max_grasp_hold_s": evaluator.grasp.longest_s[i].tolist(),
                                "max_placement_hold_s": evaluator.placement.longest_s[i].tolist(),
                                "final_placement_conditions": {
                                    side: {key: bool(value[i]) for key, value in evaluator.final_components[a].items()}
                                    for a, side in enumerate(SIDES)
                                },
                                "visual_success": [c.visual_success for c in controllers[i]],
                                "phases": [c.NAMES[c.phase] for c in controllers[i]],
                                "peak_ball_height_m": evaluator.peak[i].tolist(),
                                "initial_balls": positions[i].tolist(),
                                "initial_box": destinations[i].tolist(),
                                "final_balls": truth[i].tolist(),
                                "final_box": box_truth[i].tolist(),
                                "final_box_quaternion_xyzw": env.scene["bucket"]
                                .data.root_quat_w.torch[i]
                                .cpu()
                                .tolist(),
                                "max_box_displacement_m": float(evaluator.max_box_displacement[i]),
                                "peak_interarm_contact_force_n": float(evaluator.contact_peak[i]),
                                "peak_left_contact_any_partner_n": float(evaluator.any_left_contact_peak[i]),
                                "contact_steps_at_60hz": int(evaluator.overlap_steps[i]),
                                "minimum_tcp_separation_m": float(evaluator.min_tcp[i]),
                                "simultaneous_carry_time_s": float(evaluator.simultaneous_carry_steps[i] * env.step_dt),
                                "diagnostics": diagnostics[i].results(success, evaluator.lifted[i], controllers[i]),
                                "trace": scene_traces[i] if cases else [],
                            }
                        )
                    result = {
                        "seed": args.seed,
                        "measurement_version": MEASUREMENT_VERSION,
                        "source_files": frozen_plan["source_files"] if frozen_plan else source_fingerprint(ROOT),
                        "plan_hash": frozen_plan["plan_hash"] if frozen_plan else None,
                        "experiment": "two_by_two_uniform_position_study"
                        if frozen_plan
                        else ("four_cell_pilot" if cases else "small_range_randomized_demo"),
                        "samples_per_cell": args.samples_per_cell if frozen_plan else (1 if cases else None),
                        "planned_trials": args.trials if not args.live else None,
                        "complete": len(episodes) == args.trials if not args.live else False,
                        "elapsed_wall_s": previous_elapsed + time.perf_counter() - session_started,
                        "blank_images": args.blank_images,
                        "moved_target": args.move_target,
                        "episodes": episodes,
                        "both_success_rate": float(np.mean([r["both_success"] for r in episodes])),
                        "left_success_rate": float(np.mean([r["left_success"] for r in episodes])),
                        "right_success_rate": float(np.mean([r["right_success"] for r in episodes])),
                        "left_grasp_success_rate": float(np.mean([r["grasp_success"][0] for r in episodes])),
                        "right_grasp_success_rate": float(np.mean([r["grasp_success"][1] for r in episodes])),
                        "session_metrics_only": bool(start_batch),
                        "mean_localization_error_m": [float(np.mean(e)) if e else None for e in errors],
                        "p95_localization_error_m": [float(np.quantile(e, 0.95)) if e else None for e in errors],
                        "fresh_frames_asserted": True,
                        "camera_resolution": [640, 480],
                        "camera_hz_simulated": 10,
                        "camera_source_counts": source_counts,
                        "sphere_radius_m": RADIUS,
                        "box_external_size_m": BOX_SIZE,
                        "layout": "Original same-side and same-facing PiPER bases, 0.65 m apart",
                        "robot_bases_m": BASES.tolist(),
                        "robot_base_quaternions_xyzw": [r.as_quat().tolist() for r in BASE_ROTATIONS],
                        "method": "RGB-D sphere fitting + two visual feedback state machines + IK; no PPO training",
                        "control_inputs": "Head + two wrist RGB-D cameras, calibration and robot TCP; no object truth",
                        "trace": traces,
                    }
                    write_json_atomic(OUT / ("live-result.json" if args.live else args.output), result)
                    if not cases:
                        print("BATCH", batch, episodes[-n:], flush=True)
                    if cases:
                        write_pilot_csv(captures / "pilot-results.csv", episodes)
                        write_json_atomic(captures / "cell-summary.json", summarize_cells(episodes))
                        for row in episodes[-n:]:
                            side = row["case"]["active_arm"]
                            arm = SIDES.index(side)
                            print(
                                "PILOT_RESULT",
                                row["case"]["case_id"],
                                "lifted=",
                                row["lifted"][arm],
                                "grasp_held_0.5s=",
                                row["grasp_success"][arm],
                                "placed=",
                                row[side + "_success"],
                                row["diagnostics"][side]["outcome"],
                                flush=True,
                            )
                        if show_viewer:
                            env.sim.visualizers[0]._viewer.renderer.window.set_caption(
                                f"PiPER | completed {len(episodes)}/{args.trials} | saved | {MEASUREMENT_VERSION}"
                            )
                        print("PROGRESS", len(episodes), "/", args.trials, "saved", OUT / args.output, flush=True)
                        if frozen_plan:
                            from piper_reach.tasks.dual_ball.study_report import write_grid_report

                            write_grid_report(OUT / args.output)
                    if args.live:
                        episodes = episodes[-30:]
                        errors = [e[-1000:] for e in errors]
                        traces = []
                if episodes:
                    print(
                        "RESULT",
                        json.dumps({k: v for k, v in result.items() if k not in ("episodes", "trace")}, indent=2),
                    )
        finally:
            close_env(wrapper)


if __name__ == "__main__":
    main()
