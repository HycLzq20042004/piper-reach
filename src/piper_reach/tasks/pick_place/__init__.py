"""Independent contact-based pick and place task; Reach remains registered unchanged."""

import gymnasium as gym

gym.register(
    id="Isaac-PiPER-PickPlace-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:PiperPickPlaceEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:PiperPickPlacePPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
