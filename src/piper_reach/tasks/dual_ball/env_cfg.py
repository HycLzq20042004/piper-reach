"""Original same-side PiPER layout (65 cm), two identical balls and a shared box."""

from pathlib import Path

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from piper_reach.tasks.camera_rig.env_cfg import HEAD_EYE, HEAD_TARGET, WRIST_EYE, WRIST_TARGET, camera
from piper_reach.tasks.pick_place.env_cfg import PICK_ROBOT
from piper_reach.tasks.vision_pick_place.env_cfg import (
    PoseGripperAction,
    VisionActionsCfg,
    VisionPickPlaceEnvCfg,
    VisionSceneCfg,
)

from .control import BASES, BOX_CENTER, RADIUS

RIGHT = PICK_ROBOT.copy()
RIGHT.prim_path = "{ENV_REGEX_NS}/RobotRight"
RIGHT.init_state.pos = tuple(BASES[1])
RIGHT.init_state.rot = PICK_ROBOT.init_state.rot


def ball(name, position):
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + name,
        spawn=sim_utils.SphereCfg(
            radius=RADIUS,
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.04),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0, restitution=0.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.92, 0.025, 0.02)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=position),
    )


@configclass
class DualSceneCfg(VisionSceneCfg):
    cube = None
    wrist_camera = None
    robot_right: ArticulationCfg = RIGHT
    ball_left = ball("LeftBall", (0.25, -0.10, 0.021))
    ball_right = ball("RightBall", (0.25, 0.55, 0.021))
    bucket = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/SharedBox",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(Path(__file__).resolve().parents[2] / "assets/data/piper/dual_ball_box.usda")
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(BOX_CENTER)),
    )
    head_camera = camera("{ENV_REGEX_NS}/HeadCamera", HEAD_EYE, HEAD_TARGET, 80.0, 0.025)
    left_wrist_camera = camera(
        "{ENV_REGEX_NS}/Robot/gripper_base/LeftCamera", WRIST_EYE, WRIST_TARGET, 90.0, 0.025, up_axis="Y"
    )
    right_wrist_camera = camera(
        "{ENV_REGEX_NS}/RobotRight/gripper_base/RightCamera", WRIST_EYE, WRIST_TARGET, 90.0, 0.025, up_axis="Y"
    )
    arm_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/[^/]*",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/RobotRight/[^/]*"],
        update_period=0.0,
        history_length=1,
    )

    def __post_init__(self):
        # VisionSceneCfg assumes wrist_camera exists; configure this independent rig directly.
        self.table.spawn.size = (0.90, 1.60, 0.04)
        self.table.init_state.pos = (0.20, 0.325, -0.02)
        for name in ("head_camera", "left_wrist_camera", "right_wrist_camera"):
            getattr(self, name).update_period = 0.0


@configclass
class DualActionsCfg:
    left = VisionActionsCfg().manipulation.copy()
    right = VisionActionsCfg().manipulation.copy()

    def __post_init__(self):
        self.left.class_type = PoseGripperAction
        self.right.class_type = PoseGripperAction
        self.right.asset_name = "robot_right"


def both_joints(env):
    return torch.cat([env.scene[name].data.joint_pos.torch for name in ("robot", "robot_right")], dim=-1)


@configclass
class DualBallEnvCfg(VisionPickPlaceEnvCfg):
    scene: DualSceneCfg = DualSceneCfg(num_envs=1, env_spacing=2.0)
    actions: DualActionsCfg = DualActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 32.0
        self.observations.policy.joints.func = both_joints
        self.sim.physics.newton_mjwarp.solver_cfg.njmax = 500
        self.sim.physics.newton_mjwarp.solver_cfg.nconmax = 160
