| robot | config | assets | kinematics | limits | actuators | hold | verdict |
|---|---|---|---|---|---|---|---|
| aloha_agilex | ok | n/a | ok | ok | ok | n/a | n/a |
| arx_l5 | ok | ok | ok | ok | ok | ok | pass |
| cartpole | ok | ok | ok | ok | ok | ok | pass |
| fetch | ok | n/a | ok | ok | ok | n/a | n/a |
| franka | ok | ok | ok | ok | ok | ok | pass |
| franka_with_gripper_extension | ok | n/a | ok | ok | ok | n/a | n/a |
| g1 | ok | ok | ok | ok | ok | ok | pass |
| g1_dof12 | ok | ok | ok | ok | ok | ok | pass |
| g1_dof23 | ok | n/a | ok | ok | ok | n/a | n/a |
| g1_dof27 | ok | n/a | ok | ok | ok | n/a | n/a |
| g1_dof29 | ok | ok | ok | ok | ok | ok | pass |
| g1_dof29_dex3 | ok | n/a | ok | ok | ok | n/a | n/a |
| g1_tracking | ok | ok | ok | ok | ok | ok | pass |
| gen3 | ok | ok | ok | ok | ok | ok | pass |
| go1 | ok | ok | ok | ok | ok | ok | pass |
| google_robot_static | ok | n/a | ok | ok | ok | n/a | n/a |
| h1 | ok | ok | ok | ok | ok | ok | pass |
| h1_hand | ok | ok | ok | ok | ok | ok | pass |
| h1_simple_hand | ok | ok | ok | ok | ok | ok | pass |
| h1_wrist | ok | ok | ok | ok | ok | ok | pass |
| iiwa14 | ok | ok | ok | ok | ok | ok | pass |
| kinova_gen3_robotiq_2f85 | ok | n/a | ok | ok | ok | n/a | n/a |
| koch_1 | ok | ok | ok | ok | ok | ok | pass |
| lite6 | ok | ok | ok | ok | ok | ok | pass |
| openarm_bimanual_wuji | ok | n/a | ok | ok | ok | n/a | n/a |
| openarm_wuji | ok | n/a | ok | ok | ok | n/a | n/a |
| sawyer | ok | n/a | ok | ok | ok | n/a | n/a |
| shadow_hand | ok | ok | ok | FAIL | FAIL | FAIL | FAIL |
| sharpa_wave_left | ok | ok | ok | ok | ok | ok | pass |
| sharpa_wave_right | ok | ok | ok | ok | ok | ok | pass |
| so_arm100 | ok | ok | ok | ok | ok | ok | pass |
| unitree_dex3_1_left | ok | n/a | ok | ok | ok | n/a | n/a |
| ur10e | ok | ok | ok | ok | ok | ok | pass |
| ur5e | ok | ok | ok | ok | ok | ok | pass |
| xhand_right | ok | n/a | ok | ok | ok | n/a | n/a |
| yam | ok | ok | ok | ok | ok | ok | pass |
| z1 | ok | ok | ok | ok | ok | ok | pass |

37 robot(s), 23 pass, 1 fail, 13 n/a (no asset for this backend)
- shadow_hand / limits: MJCF did not load: ValueError: XML Error: Schema violation: unrecognized attribute: 'apirate'
Element 'option', line 4

- shadow_hand / actuators: MJCF did not load: ValueError: XML Error: Schema violation: unrecognized attribute: 'apirate'
Element 'option', line 4

- shadow_hand / hold: could not build the robot on mujoco: AttributeError: Line 4: error while parsing element <option>: 'apirate' is not a valid attribute for <option>
