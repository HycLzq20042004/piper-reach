"""Geometry, identical-ball identity, missing-image behavior and task isolation."""

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

from piper_reach.tasks.camera_rig.env_cfg import ThreeCameraSceneCfg
from piper_reach.tasks.dual_ball.control import (
    BASE_ROTATIONS,
    BASES,
    BOX_CENTER,
    BOX_SIZE,
    RADIUS,
    BallController,
    BallDetection,
    associate,
    fuse_views,
    local_point,
    perceive,
    sphere_center,
)
from piper_reach.tasks.dual_ball.env_cfg import DualBallEnvCfg
from piper_reach.tasks.vision_pick_place.env_cfg import VisionPickPlaceEnvCfg


def test_two_identical_spheres_recovered_from_synthetic_optical_depth():
    v, u = np.indices((240, 320))
    k = np.array([[250.0, 0, 160.0], [0, 250.0, 120.0], [0, 0, 1.0]])
    rays = np.stack(((u + 0.5 - 160) / 250, -(v + 0.5 - 120) / 250, -np.ones_like(u)), axis=-1)
    origin = np.array([0.30, 0.25, 1.0])
    centers = np.array([[0.26, 0.10, 0.02], [0.34, 0.40, 0.02]])
    depth = np.zeros(u.shape, dtype=np.float32)
    rgb = np.zeros((*u.shape, 3), dtype=np.uint8)
    for center in centers:
        offset = center - origin
        a = (rays * rays).sum(-1)
        b = (rays * offset).sum(-1)
        discriminant = b * b - a * ((offset * offset).sum() - RADIUS**2)
        hit = discriminant > 0
        depth[hit] = ((b - np.sqrt(np.maximum(discriminant, 0))) / a)[hit]
        rgb[hit] = (240, 0, 0)
    found = perceive(rgb, depth, k, origin, [1, 0, 0, 0])
    assert len(found["balls"]) == 2
    for center in centers:
        assert min(np.linalg.norm(b.position - center) for b in found["balls"]) < 1e-5


def test_known_radius_sphere_fit_handles_partial_surface_and_small_noise():
    rng = np.random.default_rng(12)
    directions = rng.normal(size=(300, 3))
    directions[:, 2] = abs(directions[:, 2]) + 0.5
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    center = np.array([0.30, -0.10, 0.02])
    points = center + RADIUS * directions + rng.normal(0, 0.0001, (300, 3))
    fit = sphere_center(points)
    assert fit is not None
    assert np.linalg.norm(fit[0] - center) < 0.0005


def test_identical_balls_keep_workspaces_even_when_component_order_changes():
    left = BallDetection(np.array([0.3, 0.15, 0.1]), 100, (1, 1, 10, 10), 0.0)
    right = BallDetection(np.array([0.3, 0.35, 0.1]), 100, (1, 1, 10, 10), 0.0)
    for order in ([left, right], [right, left]):
        m = {"balls": order, "box": None}
        assert associate(m, 0) is left
        assert associate(m, 1) is right
    for a in range(2):
        point = np.array([0.3, -0.1, 0.12])
        world = BASE_ROTATIONS[a].apply(point) + BASES[a]
        np.testing.assert_allclose(local_point(world, a), point, atol=1e-8)


def test_both_arms_wait_without_visual_detections():
    for a in range(2):
        tcp = np.array([0.3, -0.1, 0.12])
        controller = BallController(tcp, a)
        for _ in range(190):
            controller.observe_scene({"balls": [], "box": None})
            command = controller.advance(1 / 60, tcp)
            np.testing.assert_allclose(command[:3], tcp)
            assert command[7] > 0.03
        assert controller.NAMES[controller.phase] == "failed"
        assert not controller.visual_success


def test_wrist_view_recovers_occluded_ball_and_cannot_replace_overview_box():
    left = BallDetection(np.array([0.30, -0.10, 0.02]), 100, (1, 1, 10, 10), 0.0)
    right = BallDetection(np.array([0.30, 0.60, 0.02]), 300, (1, 1, 20, 20), 0.0)
    head_box = object()
    head = {"balls": [left], "box": head_box}
    wrists = [{"balls": [left], "box": object()}, {"balls": [right], "box": object()}]
    fused = fuse_views(head, wrists)
    assert associate(fused, 0) is left
    assert associate(fused, 1) is right
    assert fused["box"] is head_box
    assert fused["sources"] == ["left_wrist", "right_wrist"]
    fused = fuse_views(head, [{"balls": [], "box": None}, {"balls": [], "box": None}])
    assert fused["sources"] == ["head", None]


def test_dual_scene_preserves_single_arm_configuration():
    dual = DualBallEnvCfg()
    single = VisionPickPlaceEnvCfg()
    assert dual.scene.cube is None
    assert single.scene.cube is not None
    assert single.scene.table.spawn.size == (0.9, 0.9, 0.04)
    assert dual.scene.ball_left.spawn.radius == dual.scene.ball_right.spawn.radius == RADIUS
    assert dual.scene.ball_left.spawn.mass_props.mass == dual.scene.ball_right.spawn.mass_props.mass
    assert dual.actions.right.asset_name == "robot_right"
    assert single.actions.manipulation.asset_name == "robot"
    original = ThreeCameraSceneCfg(num_envs=1, env_spacing=2.0)
    for name in ("robot", "robot_right"):
        current_robot = getattr(dual.scene, name)
        original_robot = getattr(original, name)
        assert current_robot.init_state.pos == original_robot.init_state.pos
        assert current_robot.init_state.rot == original_robot.init_state.rot
        assert current_robot.init_state.joint_pos == original_robot.init_state.joint_pos
    assert np.linalg.norm(BASES[1] - BASES[0]) == 0.65
    assert Rotation.from_quat(dual.scene.robot_right.init_state.rot).apply([1, 0, 0])[0] > 0.99


def test_shared_box_asset_contains_both_drop_targets_with_tcp_clearance():
    cfg = DualBallEnvCfg()
    stage = Usd.Stage.Open(cfg.scene.bucket.spawn.usd_path)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    outer = cache.ComputeWorldBound(stage.GetDefaultPrim()).ComputeAlignedRange()
    np.testing.assert_allclose(np.array(outer.GetSize()), BOX_SIZE, atol=1e-7)
    bounds = {
        name: cache.ComputeWorldBound(stage.GetPrimAtPath("/SharedBox/" + name)).ComputeAlignedRange()
        for name in ("Left", "Right", "Front", "Back")
    }
    inner_min = np.array([bounds["Left"].GetMax()[0], bounds["Front"].GetMax()[1]])
    inner_max = np.array([bounds["Right"].GetMin()[0], bounds["Back"].GetMin()[1]])
    drops = []
    for arm in range(2):
        controller = BallController(np.array([0.25, -0.10, 0.16]), arm)
        box = BallDetection(BOX_CENTER.copy(), 100, (0, 0, 10, 10), 0.0)
        controller.observe_scene({"balls": [], "box": box})
        target = BASE_ROTATIONS[arm].apply(controller.bucket) + BASES[arm]
        local = target - BOX_CENTER
        # Include the transport alignment tolerance, in addition to the ball radius.
        assert np.all(local[:2] - RADIUS - 0.014 > inner_min)
        assert np.all(local[:2] + RADIUS + 0.014 < inner_max)
        drops.append(target)
    assert np.linalg.norm(drops[0] - drops[1]) > 0.14
