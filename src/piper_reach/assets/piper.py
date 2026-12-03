"""PiPER model copied from the user's existing project; units are meters and radians."""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg

from . import PIPER_REACH_ASSETS_DIR

ARM_JOINT_NAMES = [f"joint{i}" for i in range(1, 7)]
HOME_JOINT_POS = (0.0, 0.95, -1.1, 0.0, 0.5, 0.0)
TCP_OFFSET = (0.0, 0.0, 0.12)

PIPER_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(PIPER_REACH_ASSETS_DIR / "piper/piper.usdc"),
        fix_root_link=True,
        articulation_props=[NewtonArticulationCfg(self_collision_enabled=True)],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={**dict(zip(ARM_JOINT_NAMES, HOME_JOINT_POS, strict=True)), "joint7": 0.025, "joint8": -0.025},
        joint_vel={".*": 0.0},
    ),
    actuators={
        "arm": ImplicitActuatorCfg(
            joint_names_expr=["joint[1-6]"],
            joint_effort_limit=100.0,
            stiffness={"joint[1-3]": 100.0, "joint[4-6]": 30.0},
            damping={"joint[1-3]": 10.0, "joint[4-6]": 3.0},
        ),
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=["joint[78]"],
            joint_effort_limit=10.0,
            stiffness=200.0,
            damping=5.0,
        ),
    },
    soft_joint_pos_limit_factor=0.95,
)
