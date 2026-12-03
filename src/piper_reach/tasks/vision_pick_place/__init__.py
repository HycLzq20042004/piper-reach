"""Register the new image-driven task without changing prior tasks."""

import gymnasium as gym

gym.register(
    id="Isaac-PiPER-VisionPickPlace-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:VisionPickPlaceEnvCfg"},
)
