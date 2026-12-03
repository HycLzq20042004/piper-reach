"""Red 4 cm cube into a hollow green bucket using Newton/MuJoCo-Warp."""

import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from isaaclab_tasks.utils import PresetCfg

from piper_reach.assets.piper import PIPER_CFG

from . import mdp

PICK_ROBOT = PIPER_CFG.copy()
PICK_ROBOT.spawn.usd_path = PICK_ROBOT.spawn.usd_path.replace("piper.usdc", "piper_pick.usdc")
PICK_ROBOT.init_state.joint_pos = {
    "joint1": -0.32175,
    "joint2": 1.73,
    "joint3": -1.25,
    "joint4": 0.0,
    "joint5": 1.17,
    "joint6": -0.32175,
    "joint7": 0.033,
    "joint8": -0.033,
}
PICK_ROBOT.soft_joint_pos_limit_factor = 0.995
PICK_ROBOT.actuators = {
    "arm": ImplicitActuatorCfg(
        joint_names_expr=["joint[1-6]"],
        joint_effort_limit=100.0,
        stiffness={"joint[1-3]": 800.0, "joint[4-6]": 200.0},
        damping={"joint[1-3]": 40.0, "joint[4-6]": 12.0},
    ),
    "gripper": ImplicitActuatorCfg(
        joint_names_expr=["joint[78]"], joint_effort_limit=10.0, stiffness=600.0, damping=8.0
    ),
}


def bucket_part(name, size, pos):
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Bucket/" + name,
        spawn=sim_utils.CuboidCfg(
            size=size,
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.04, 0.65, 0.10)),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.7, dynamic_friction=0.6),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
    )


@configclass
class PickSceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = PICK_ROBOT
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=(0.9, 0.9, 0.04),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.21, 0.24, 0.28)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.20, 0, -0.02)),
    )
    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/RedCube",
        spawn=sim_utils.CuboidCfg(
            size=(0.04, 0.04, 0.04),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.04),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0, restitution=0.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.92, 0.025, 0.02)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.30, -0.10, 0.021)),
    )
    bucket_floor = bucket_part("Bottom", (0.172, 0.152, 0.008), (0.30, 0.12, 0.004))
    bucket_left = bucket_part("Left", (0.008, 0.152, 0.060), (0.218, 0.12, 0.030))
    bucket_right = bucket_part("Right", (0.008, 0.152, 0.060), (0.382, 0.12, 0.030))
    bucket_front = bucket_part("Front", (0.156, 0.008, 0.060), (0.30, 0.048, 0.030))
    bucket_back = bucket_part("Back", (0.156, 0.008, 0.060), (0.30, 0.192, 0.030))
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2500.0))


@configclass
class ActionsCfg:
    manipulation = base_mdp.DifferentialInverseKinematicsActionCfg(
        class_type=mdp.ResidualPickAction,
        asset_name="robot",
        joint_names=["joint[1-6]"],
        body_name="gripper_base",
        body_offset=base_mdp.DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=(0, 0, 0.12)),
        controller=DifferentialIKControllerCfg(
            command_type="pose", use_relative_mode=False, ik_method="dls", ik_params={"lambda_val": 0.015}
        ),
        scale=1.0,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        state = ObservationTermCfg(func=mdp.observation)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy = PolicyCfg()


@configclass
class EventsCfg:
    camera = EventTermCfg(func=mdp.focus_camera, mode="startup")
    reset_robot = EventTermCfg(
        func=base_mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)},
    )
    reset_cube = EventTermCfg(func=mdp.reset_cube, mode="reset")


@configclass
class RewardsCfg:
    manipulation = RewardTermCfg(func=mdp.task_reward, weight=1.0)
    smoothness = RewardTermCfg(func=base_mdp.action_rate_l2, weight=-0.01)


@configclass
class TerminationsCfg:
    time_out = TerminationTermCfg(func=base_mdp.time_out, time_out=True)


@configclass
class PhysicsCfg(PresetCfg):
    newton_mjwarp = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(njmax=250, nconmax=80, integrator="implicitfast", cone="elliptic"),
        num_substeps=2,
        use_cuda_graph=True,
    )
    default = newton_mjwarp


@configclass
class PiperPickPlaceEnvCfg(ManagerBasedRLEnvCfg):
    scene: PickSceneCfg = PickSceneCfg(num_envs=256, env_spacing=1.4)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        self.decimation = 2
        self.episode_length_s = 9.0
        self.sim.dt = 1.0 / 120.0
        self.sim.render_interval = 2
        self.sim.physics = PhysicsCfg()
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(0.95, -0.85, 0.70), lookat=(0.27, 0, 0.16))
