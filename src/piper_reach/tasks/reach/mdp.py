"""TCP observations, position-only commands, and rewards for PiPER reaching."""

import torch

from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.envs.mdp.commands import UniformPoseCommand
from isaaclab.utils.math import combine_frame_transforms, subtract_frame_transforms

from piper_reach.assets.piper import TCP_OFFSET


def focus_first_environment(env, env_ids):
    """Position the observer camera relative to the first cloned workcell."""
    origin = env.scene.env_origins[0].cpu().tolist()
    eye = tuple(origin[i] + offset for i, offset in enumerate((1.1, -1.1, 0.85)))
    target = tuple(origin[i] + offset for i, offset in enumerate((0.25, 0.0, 0.25)))
    env.sim.set_camera_view(eye, target)


class PiperJointPositionAction(JointPositionAction):
    """Control six arm joints while holding both jaws at their reset positions."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._finger_ids = self._asset.find_joints("joint[78]", as_proxy=True)[0].torch
        self._finger_targets = self._asset.data.default_joint_pos.torch[:, self._finger_ids].clone()

    def apply_actions(self):
        super().apply_actions()
        self._asset.set_joint_position_target_index(target=self._finger_targets, joint_ids=self._finger_ids)


def tcp_pose_w(env):
    """Return the jaw-center position and orientation in the world frame."""
    command = env.command_manager.get_term("ee_pose")
    robot = command.robot
    body_pos = robot.data.body_pos_w.torch[:, command.body_idx]
    body_quat = robot.data.body_quat_w.torch[:, command.body_idx]
    offset = body_pos.new_tensor(TCP_OFFSET).expand_as(body_pos)
    return combine_frame_transforms(body_pos, body_quat, offset)


def tcp_position_b(env):
    robot = env.scene["robot"]
    position, _ = tcp_pose_w(env)
    return subtract_frame_transforms(robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, position)[0]


def target_position_b(env):
    return env.command_manager.get_command("ee_pose")[:, :3]


def target_error_b(env):
    return target_position_b(env) - tcp_position_b(env)


def distance_to_target(env):
    return torch.linalg.vector_norm(target_error_b(env), dim=-1)


def tracking_reward(env, std):
    return 1.0 - torch.tanh(distance_to_target(env) / std)


def within_goal(env, threshold):
    return (distance_to_target(env) < threshold).float()


class TcpPositionCommand(UniformPoseCommand):
    """Uniform Cartesian targets evaluated at the jaw center, without orientation constraints."""

    def _compute_error(self):
        self.pose_command_w[:, :3], self.pose_command_w[:, 3:] = combine_frame_transforms(
            self.robot.data.root_pos_w.torch,
            self.robot.data.root_quat_w.torch,
            self.pose_command_b[:, :3],
            self.pose_command_b[:, 3:],
        )
        body_pos = self.robot.data.body_pos_w.torch[:, self.body_idx]
        body_quat = self.robot.data.body_quat_w.torch[:, self.body_idx]
        offset = body_pos.new_tensor(TCP_OFFSET).expand_as(body_pos)
        self.tcp_pos_w, self.tcp_quat_w = combine_frame_transforms(body_pos, body_quat, offset)
        error = torch.linalg.vector_norm(self.pose_command_w[:, :3] - self.tcp_pos_w, dim=-1)
        return error, torch.zeros_like(error)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        self._compute_error()
        ids = self._env.scene._ALL_INDICES
        self.goal_pose_visualizer.visualize(self.pose_command_w[:, :3], environment_ids=ids)
        self.current_pose_visualizer.visualize(self.tcp_pos_w, environment_ids=ids)
