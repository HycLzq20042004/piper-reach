"""Independent dual PiPER camera-driven sphere collection task."""

import gymnasium as gym

gym.register(
    id="Isaac-PiPER-DualBall-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:DualBallEnvCfg"},
)
