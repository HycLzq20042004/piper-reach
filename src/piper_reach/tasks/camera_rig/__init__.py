"""Three-camera inspection scene, separate from the preserved training tasks."""

import gymnasium as gym

gym.register(
    id="Isaac-PiPER-ThreeCamera-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:PiperThreeCameraEnvCfg",
        "rsl_rl_cfg_entry_point": "piper_reach.tasks.pick_place.agents:PiperPickPlacePPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
