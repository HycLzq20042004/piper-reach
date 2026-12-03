"""Contact-only manipulation: pose IK, phase guidance and four learned residual actions.

No object pose/velocity is written after episode reset, and no weld, spring, grasp
attachment or external object force is used. The policy is deliberately hierarchical,
not an end-to-end policy that discovers sequencing from scratch.
"""

import torch

from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_error_magnitude

BUCKET = (0.30, 0.12, 0.0)
DOWN = (0.0, 1.0, 0.0, 0.0)  # xyzw: tool +Z points downward; jaw closing axis is world Y.


def term(env):
    return env.action_manager.get_term("manipulation")


class ResidualPickAction(DifferentialInverseKinematicsAction):
    """XYZ corrections (15 mm) and jaw opening correction (12 mm per jaw)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.finger_ids = self._asset.find_joints("joint[78]")[0]
        self.goal = torch.zeros(self.num_envs, 7, device=self.device)
        self.goal[:, 3:] = torch.tensor(DOWN, device=self.device)
        self.cube_start = torch.zeros(self.num_envs, 3, device=self.device)
        self.phase = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.aperture = torch.full((self.num_envs,), 0.033, device=self.device)
        self.lifted = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.success_hold = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.success_ever = self.lifted.clone()
        self.desired = self.cube_start.clone()
        self._last_metric_step = -1
        self._export_IO_descriptor = False

    @property
    def action_dim(self):
        return 4

    def reference(self):
        t = self._env.episode_length_buf * self._env.step_dt
        self.phase[:] = torch.bucketize(t, t.new_tensor([1.2, 2.4, 3.4, 4.8, 6.4, 7.4]))
        p = self.cube_start.clone()
        # Hover, descend, close, lift, transport, release, retreat.
        z = torch.full_like(t, 0.115)
        z = torch.where((t >= 1.2) & (t < 2.4), 0.115 - (t - 1.2) / 1.2 * 0.088, z)
        z = torch.where((t >= 2.4) & (t < 3.4), 0.027, z)
        z = torch.where((t >= 3.4) & (t < 4.8), 0.027 + (t - 3.4) / 1.4 * 0.088, z)
        alpha = ((t - 4.8) / 1.6).clamp(0, 1)
        alpha = alpha * alpha * (3 - 2 * alpha)
        bucket = p.new_tensor(BUCKET)
        p[:, :2] = (1 - alpha[:, None]) * p[:, :2] + alpha[:, None] * bucket[:2]
        p[:, 2] = z
        # Move the fingers clear of the bucket after releasing, rather than resting on the object.
        p[:, 0] -= ((t - 7.4) / 1.0).clamp(0, 1) * 0.08
        self.desired[:] = p
        closed = (t >= 2.4) & (t < 6.4)
        opening = torch.where(closed, 0.010, 0.033)
        return p, opening

    def process_actions(self, actions):
        self._raw_actions[:] = actions.clamp(-1, 1)
        p, opening = self.reference()
        self.goal[:, :3] = p + self._raw_actions[:, :3] * 0.015
        self.goal[:, 2].clamp_(0.025, 0.115)
        self.aperture[:] = (opening + self._raw_actions[:, 3] * 0.012).clamp(0.002, 0.035)
        self._processed_actions[:, :3] = self.goal[:, :3]
        self._processed_actions[:, 3] = self.aperture
        current_pos, current_quat = self._compute_frame_pose()
        self._ik_controller.set_command(self.goal, current_pos, current_quat)

    def apply_actions(self):
        pos, quat = self._compute_frame_pose()
        q = self._asset.data.joint_pos.torch[:, self._joint_ids]
        wanted = self._ik_controller.compute(pos, quat, self._compute_frame_jacobian(), q)
        limits = self._asset.data.soft_joint_pos_limits.torch[:, self._joint_ids]
        wanted = (q + (wanted - q).clamp(-0.06, 0.06)).clamp(limits[:, :, 0], limits[:, :, 1])
        self._asset.set_joint_position_target_index(target=wanted, joint_ids=self._joint_ids)
        fingers = torch.stack((self.aperture, -self.aperture), dim=-1)
        self._asset.set_joint_position_target_index(target=fingers, joint_ids=self.finger_ids)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._raw_actions[ids] = 0
        if hasattr(self, "lifted"):
            self.lifted[ids] = False
            self.success_hold[ids] = 0
            self.success_ever[ids] = False
            self.aperture[ids] = 0.033


def cube_position(env):
    return env.scene["cube"].data.root_pos_w.torch - env.scene.env_origins


def reset_cube(env, env_ids):
    obj = env.scene["cube"]
    pose = obj.data.default_root_pose.torch[env_ids].clone()
    n = pose.shape[0]
    pose[:, :2] += (torch.rand(n, 2, device=env.device) * 2 - 1) * 0.015
    pose[:, :3] += env.scene.env_origins[env_ids]
    obj.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
    obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=env.device), env_ids=env_ids)
    term(env).cube_start[env_ids] = pose[:, :3] - env.scene.env_origins[env_ids]


def observation(env):
    a = term(env)
    pos, quat = a._compute_frame_pose()
    desired, opening = a.reference()
    robot = env.scene["robot"]
    q = robot.data.joint_pos.torch
    qv = robot.data.joint_vel.torch
    cube = cube_position(env)
    down_axis = quat_apply(quat, quat.new_tensor([0, 0, 1]).expand(env.num_envs, 3))
    phase = torch.nn.functional.one_hot(a.phase, num_classes=7).float()
    return torch.cat(
        (
            q,
            qv * 0.1,
            pos,
            cube,
            (cube - pos) * 5,
            (desired - pos) * 5,
            down_axis,
            env.scene["cube"].data.root_lin_vel_w.torch,
            phase,
            a.raw_actions,
            opening[:, None],
            a.lifted.float()[:, None],
        ),
        dim=-1,
    )


def metrics(env):
    a = term(env)
    cube = cube_position(env)
    pos, quat = a._compute_frame_pose()
    angles = quat_error_magnitude(quat, quat.new_tensor(DOWN).expand_as(quat))
    fingers = env.scene["robot"].data.joint_pos.torch[:, a.finger_ids].abs().mean(-1)
    velocity = env.scene["cube"].data.root_lin_vel_w.torch.norm(dim=-1)
    # World-axis extents of all eight rotated cube corners must fit inside the bucket.
    xy = (cube[:, :2] - cube.new_tensor(BUCKET[:2])).abs()
    extents = 0.020 * matrix_from_quat(env.scene["cube"].data.root_quat_w.torch).abs().sum(-1)
    contained = (
        (xy[:, 0] + extents[:, 0] < 0.077)
        & (xy[:, 1] + extents[:, 1] < 0.067)
        & (cube[:, 2] - extents[:, 2] > 0.003)
        & (cube[:, 2] + extents[:, 2] < 0.061)
    )
    released = (fingers > 0.027) & ((pos - cube).norm(dim=-1) > 0.06)
    valid = contained & released & (velocity < 0.05) & a.lifted
    if a._last_metric_step != env.common_step_counter:
        a.lifted |= (cube[:, 2] > 0.065) & ((pos - cube).norm(dim=-1) < 0.05) & (fingers < 0.027)
        a.success_hold[:] = torch.where(valid, a.success_hold + 1, 0)
        a.success_ever |= a.success_hold >= round(0.5 / env.step_dt)
        a._last_metric_step = env.common_step_counter
    return cube, pos, angles, contained, valid


def task_reward(env):
    a = term(env)
    cube, pos, angles, contained, valid = metrics(env)
    t = env.episode_length_buf * env.step_dt
    grasp = (t >= 2.4) & (t < 6.4)
    carried = (cube[:, 2] - 0.025).clamp(0, 0.08) / 0.08
    # Position error is measured against the physically meaningful phase target.
    tracking = 1 - torch.tanh((a.desired - pos).norm(dim=-1) / 0.025)
    alignment = torch.exp(-angles.square() / 0.05)
    grasp_distance = 1 - torch.tanh((cube - pos).norm(dim=-1) / 0.03)
    success = a.success_hold >= round(0.5 / env.step_dt)
    env.extras.setdefault("log", {}).update(
        {
            "PickPlace/lifted": a.lifted.float().mean(),
            "PickPlace/success": a.success_ever.float().mean(),
            "PickPlace/orientation_error_rad": angles.mean(),
        }
    )
    return (
        tracking
        + alignment
        + grasp.float() * (2 * grasp_distance + 4 * carried)
        + (t >= 6.4).float() * (10 * contained.float() + 15 * valid.float() + 20 * success.float())
        - 0.05 * a.raw_actions.square().sum(-1)
    )


def focus_camera(env, env_ids):
    o = env.scene.env_origins[0].cpu().tolist()
    env.sim.set_camera_view(
        tuple(o[i] + v for i, v in enumerate((0.95, -0.85, 0.70))),
        tuple(o[i] + v for i, v in enumerate((0.27, 0, 0.16))),
    )
