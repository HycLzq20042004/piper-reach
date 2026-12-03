"""Single PiPER with actual RGB-D inputs and an independently movable green bin."""

from pathlib import Path

import torch

import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction
from isaaclab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg
from isaaclab.utils import configclass

from piper_reach.tasks.camera_rig.env_cfg import WRIST_EYE, WRIST_TARGET, camera
from piper_reach.tasks.pick_place.env_cfg import ActionsCfg, PickSceneCfg, PiperPickPlaceEnvCfg


class PoseGripperAction(DifferentialInverseKinematicsAction):
    @property
    def action_dim(self):
        return 8

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.fingers = self._asset.find_joints("joint[78]")[0]

    def process_actions(self, actions):
        self._raw_actions[:] = actions
        p, q = self._compute_frame_pose()
        self._ik_controller.set_command(actions[:, :7], p, q)

    def apply_actions(self):
        p, q = self._compute_frame_pose()
        joints = self._asset.data.joint_pos.torch[:, self._joint_ids]
        goal = self._ik_controller.compute(p, q, self._compute_frame_jacobian(), joints)
        limits = self._asset.data.soft_joint_pos_limits.torch[:, self._joint_ids]
        goal = (joints + (goal - joints).clamp(-0.06, 0.06)).clamp(limits[:, :, 0], limits[:, :, 1])
        self._asset.set_joint_position_target_index(target=goal, joint_ids=self._joint_ids)
        jaw = self._raw_actions[:, 7].clamp(0.002, 0.035)
        self._asset.set_joint_position_target_index(target=torch.stack((jaw, -jaw), -1), joint_ids=self.fingers)


def joint_observation(env):
    return env.scene["robot"].data.joint_pos.torch


@configclass
class VisionSceneCfg(PickSceneCfg):
    bucket_floor = None
    bucket_left = None
    bucket_right = None
    bucket_front = None
    bucket_back = None
    bucket = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/VisionBucket",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(Path(__file__).resolve().parents[2] / "assets/data/piper/vision_bucket.usda")
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.30, 0.12, 0.0)),
    )
    head_camera = camera("{ENV_REGEX_NS}/HeadCamera", (0.75, -0.35, 0.70), (0.30, 0.0, 0.04), 65.0, 0.025)
    wrist_camera = camera(
        "{ENV_REGEX_NS}/Robot/gripper_base/WristCamera", WRIST_EYE, WRIST_TARGET, 90.0, 0.025, up_axis="Y"
    )

    def __post_init__(self):
        super().__post_init__()
        self.head_camera.update_period = 0.0
        self.wrist_camera.update_period = 0.0


@configclass
class VisionActionsCfg(ActionsCfg):
    def __post_init__(self):
        self.manipulation.class_type = PoseGripperAction


@configclass
class VisionObservationsCfg:
    @configclass
    class StateCfg(ObservationGroupCfg):
        joints = ObservationTermCfg(func=joint_observation)

    policy = StateCfg()


@configclass
class VisionEventsCfg:
    reset = EventTermCfg(func=base_mdp.reset_scene_to_default, mode="reset")


@configclass
class EmptyCfg:
    pass


@configclass
class VisionPickPlaceEnvCfg(PiperPickPlaceEnvCfg):
    scene: VisionSceneCfg = VisionSceneCfg(num_envs=1, env_spacing=2.0)
    actions: VisionActionsCfg = VisionActionsCfg()
    observations: VisionObservationsCfg = VisionObservationsCfg()
    events: VisionEventsCfg = VisionEventsCfg()
    rewards: EmptyCfg = EmptyCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 30.0
