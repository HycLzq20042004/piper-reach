"""An affordable-camera prototype: fixed overview and two rigid wrist mounts.

Optics are generic pinhole proxies, not a claim to model a particular commercial
camera. The right robot is an inspection fixture, not a trained bimanual policy.
"""

import math

import torch

import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import create_rotation_matrix_from_view, quat_from_matrix
from isaaclab.visualizers import VisualizerCfg
from isaaclab_newton.renderers import NewtonWarpRendererCfg

from piper_reach.tasks.pick_place.env_cfg import PICK_ROBOT, EventsCfg, PickSceneCfg, PiperPickPlaceEnvCfg

CAMERA_NAMES = ("head_camera", "left_wrist_camera", "right_wrist_camera")
RIGHT_BASE = (0.0, 0.65, 0.0)
HEAD_EYE = (0.95, 0.325, 1.15)
HEAD_TARGET = (0.25, 0.325, 0.08)
WRIST_EYE = (0.08, 0.04, 0.025)
WRIST_TARGET = (0.0, 0.0, 0.145)


def look_at_rotation(eye, target, up_axis="Z"):
    """OpenGL-camera-to-parent orientation, xyzw, following the official camera helper."""
    r = create_rotation_matrix_from_view(torch.tensor([eye]), torch.tensor([target]), up_axis=up_axis)
    return tuple(quat_from_matrix(r)[0].tolist())


def camera(path, eye, target, hfov, near, up_axis="Z"):
    # Horizontal aperture / focal length defines field of view; millimetres cancel.
    focal = 12.0
    return CameraCfg(
        prim_path=path,
        update_period=1.0 / 20.0,
        width=640,
        height=480,
        data_types=["rgb", "depth"],
        update_latest_camera_pose=True,
        offset=CameraCfg.OffsetCfg(pos=eye, rot=look_at_rotation(eye, target, up_axis), convention="opengl"),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=focal,
            horizontal_aperture=2 * focal * math.tan(math.radians(hfov) / 2),
            clipping_range=(near, 3.0),
        ),
        renderer_cfg=NewtonWarpRendererCfg(enable_shadows=True),
    )


RIGHT_ROBOT = PICK_ROBOT.copy()
RIGHT_ROBOT.prim_path = "{ENV_REGEX_NS}/RobotRight"
RIGHT_ROBOT.init_state.pos = RIGHT_BASE
RIGHT_CUBE = PickSceneCfg(num_envs=1, env_spacing=2.0).cube.copy()
RIGHT_CUBE.prim_path = "{ENV_REGEX_NS}/RightRedCube"
RIGHT_CUBE.init_state.pos = (0.30, 0.55, 0.021)


@configclass
class ThreeCameraSceneCfg(PickSceneCfg):
    robot_right: ArticulationCfg = RIGHT_ROBOT
    cube_right: RigidObjectCfg = RIGHT_CUBE
    head_camera: CameraCfg = camera("{ENV_REGEX_NS}/HeadCamera", HEAD_EYE, HEAD_TARGET, 80.0, 0.05)
    left_wrist_camera: CameraCfg = camera(
        "{ENV_REGEX_NS}/Robot/gripper_base/LeftWristCamera", WRIST_EYE, WRIST_TARGET, 90.0, 0.025, up_axis="Y"
    )
    right_wrist_camera: CameraCfg = camera(
        "{ENV_REGEX_NS}/RobotRight/gripper_base/RightWristCamera", WRIST_EYE, WRIST_TARGET, 90.0, 0.025, up_axis="Y"
    )

    def __post_init__(self):
        super().__post_init__()
        self.table.spawn.size = (0.9, 1.6, 0.04)
        self.table.init_state.pos = (0.20, 0.325, -0.02)


@configclass
class CameraEventsCfg(EventsCfg):
    camera = None
    reset_right = EventTermCfg(
        func=base_mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0), "asset_cfg": SceneEntityCfg("robot_right")},
    )


@configclass
class PiperThreeCameraEnvCfg(PiperPickPlaceEnvCfg):
    scene: ThreeCameraSceneCfg = ThreeCameraSceneCfg(num_envs=1, env_spacing=2.0)
    events: CameraEventsCfg = CameraEventsCfg()

    def __post_init__(self):
        super().__post_init__()
        # Avoid the single-arm startup camera override; leave other reset/reward functions intact.
        self.events.camera = None
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.25, -1.05, 1.10), lookat=(0.25, 0.30, 0.18))
