"""Register the independent PiPER reach task."""

import gymnasium as gym

gym.register(
    id="Isaac-PiPER-Reach-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.reach_env_cfg:PiperReachEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:PiperReachPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
