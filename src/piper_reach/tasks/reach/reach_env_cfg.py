"""A fixed-base, six-joint PiPER reaching task using Newton MJWarp."""

import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from isaaclab_tasks.utils import PresetCfg

from piper_reach.assets.piper import PIPER_CFG

from . import mdp


@configclass
class PiperPhysicsCfg(PresetCfg):
    newton_mjwarp = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(njmax=150, nconmax=40, integrator="implicitfast", cone="pyramidal"),
        num_substeps=2,
        use_cuda_graph=True,
    )
    default = newton_mjwarp


@configclass
class PiperSceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = PIPER_CFG
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.75)),
    )
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=(0.9, 0.9, 0.04),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.22, 0.25, 0.28)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.2, 0.0, -0.02)),
    )
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(intensity=2500.0, color=(0.8, 0.8, 0.8)),
    )


@configclass
class CommandsCfg:
    ee_pose = base_mdp.UniformPoseCommandCfg(
        class_type=mdp.TcpPositionCommand,
        asset_name="robot",
        body_name="gripper_base",
        resampling_time_range=(10.0, 10.0),
        debug_vis=True,
        position_success_threshold=0.03,
        orientation_success_threshold=None,
        ranges=base_mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.22, 0.40),
            pos_y=(-0.14, 0.14),
            pos_z=(0.16, 0.36),
            roll=(0.0, 0.0),
            pitch=(0.0, 0.0),
            yaw=(0.0, 0.0),
        ),
        goal_pose_visualizer_cfg=VisualizationMarkersCfg(
            prim_path="/Visuals/Piper/Goal",
            markers={
                "goal": sim_utils.SphereCfg(
                    radius=0.022,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.95, 0.2)),
                )
            },
        ),
        current_pose_visualizer_cfg=VisualizationMarkersCfg(
            prim_path="/Visuals/Piper/TCP",
            markers={
                "tcp": sim_utils.SphereCfg(
                    radius=0.012,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.45, 0.05)),
                )
            },
        ),
    )


@configclass
class ActionsCfg:
    arm = base_mdp.JointPositionActionCfg(
        class_type=mdp.PiperJointPositionAction,
        asset_name="robot",
        joint_names=["joint[1-6]"],
        use_default_offset=True,
        scale={"joint1": 0.85, "joint2": 0.65, "joint3": 0.9, "joint4": 1.0, "joint5": 0.7, "joint6": 1.2},
        clip={
            "joint1": (-0.85, 0.85),
            "joint2": (0.30, 1.60),
            "joint3": (-2.0, -0.20),
            "joint4": (-1.0, 1.0),
            "joint5": (-0.20, 1.20),
            "joint6": (-1.20, 1.20),
        },
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(
            func=base_mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=["joint[1-6]"])}
        )
        joint_vel = ObsTerm(
            func=base_mdp.joint_vel_rel,
            scale=0.1,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["joint[1-6]"])},
        )
        target = ObsTerm(func=mdp.target_position_b)
        error = ObsTerm(func=mdp.target_error_b, scale=5.0)
        last_action = ObsTerm(func=base_mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    observer_camera = EventTerm(func=mdp.focus_first_environment, mode="startup")
    reset_robot = EventTerm(
        func=base_mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (-0.08, 0.08),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=["joint[1-6]"]),
        },
    )
    reset_gripper = EventTerm(
        func=base_mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=["joint[78]"]),
        },
    )


@configclass
class RewardsCfg:
    distance = RewTerm(func=mdp.distance_to_target, weight=-2.0)
    tracking = RewTerm(func=mdp.tracking_reward, weight=4.0, params={"std": 0.10})
    precision = RewTerm(func=mdp.tracking_reward, weight=2.0, params={"std": 0.03})
    in_goal = RewTerm(func=mdp.within_goal, weight=1.0, params={"threshold": 0.03})
    action_rate = RewTerm(func=base_mdp.action_rate_l2, weight=-0.002)
    joint_velocity = RewTerm(
        func=base_mdp.joint_vel_l2,
        weight=-0.0005,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["joint[1-6]"])},
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)


@configclass
class PiperReachEnvCfg(ManagerBasedRLEnvCfg):
    scene: PiperSceneCfg = PiperSceneCfg(num_envs=512, env_spacing=1.4)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        self.decimation = 2
        self.episode_length_s = 4.0
        self.sim.dt = 1.0 / 120.0
        self.sim.render_interval = self.decimation
        self.sim.physics = PiperPhysicsCfg()
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.4, -1.4, 1.0), lookat=(0.25, 0.0, 0.25))
