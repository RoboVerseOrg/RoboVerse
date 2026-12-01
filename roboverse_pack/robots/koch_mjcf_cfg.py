from __future__ import annotations

from typing import Literal

from metasim.scenario.robot import BaseActuatorCfg, RobotCfg
from metasim.utils import configclass


@configclass
class KochCfg(RobotCfg):
    """Cfg for the Universal Robots UR5e robot.

    Args:
        BaseRobotCfg (_type_): _description_
    """

    name: str = "koch_1"
    num_joints: int = 6
    fix_base_link: bool = True

    # usd_path: str = "roboverse_data/robots/ARX_Robotics_L5_Arm/usd/arx_l5.usd"
    # urdf_path: str = "roboverse_data/robots/Universal_Robots_UR5e/urdf/ur_description/urdf/ur5e.urdf"
    mjcf_path: str = "roboverse_data/robots/Koch_v1.1_Low-Cost_Robot/mjcf/low_cost_robot_arm.xml"

    enabled_gravity: bool = False
    enabled_self_collisions: bool = False

    actuators: dict[str, BaseActuatorCfg] = {
        "base_rotation": BaseActuatorCfg(velocity_limit=2.175),
        "pitch": BaseActuatorCfg(velocity_limit=2.175),
        "elbow": BaseActuatorCfg(velocity_limit=2.175),
        "wrist_pitch": BaseActuatorCfg(velocity_limit=2.175),
        "wrist_roll": BaseActuatorCfg(velocity_limit=2.61),
        "gripper": BaseActuatorCfg(velocity_limit=0.2, is_ee=True),
    }

    # The ranges the MJCF declares (``low_cost_robot_arm.xml``); the previous values were another arm's and put the
    # wrist_pitch default outside the reachable range (robot check, 2026-11-28).
    joint_limits: dict[str, tuple[float, float]] = {
        "base_rotation": (-2.2, 2.2),
        "pitch": (-1.57, 0.6),
        "elbow": (-1.57, 1.45),
        "wrist_pitch": (-2.0, 2.0),
        "wrist_roll": (-3.14, 3.14),
        "gripper": (-1.6, 0.032),
    }

    ee_body_name: str = "gripper_static_finger"  # the MJCF has no "tool0"; this is its last link before the tool (robot check, 2026-11-28)

    default_joint_positions: dict[str, float] = {
        "base_rotation": 0.0,
        "pitch": 0.0,  # upright; at -0.785 the arm's lowest geom sat 4 cm below the ground plane and the hold check measured that contact as a 0.22 rad sag (robot check, 2026-12-01)
        "elbow": 0.0,
        "wrist_pitch": -1.570796,  # the nearest right angle inside the MJCF range (-2.356 was unreachable)
        "wrist_roll": 0.0,
        "gripper": 0,
    }

    control_type: dict[str, Literal["position", "effort"]] = {
        "base_rotation": "position",
        "pitch": "position",
        "elbow": "position",
        "wrist_pitch": "position",
        "wrist_roll": "position",
        "gripper": "position",
    }

    gripper_open_q = [0.035, 0.035]
    gripper_close_q = [0.0, 0.0]

    # curobo_ref_cfg_name: str = "ur5e.yml"
    # curobo_tcp_rel_pos: tuple[float, float, float] = [0.0, 0.0, 0.0]
    # curobo_tcp_rel_rot: tuple[float, float, float] = [0.0, 0.0, 0.0]
