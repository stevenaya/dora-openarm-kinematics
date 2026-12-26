# dora-openarm-kinematics

Dora nodes for forward and inverse kinematics on the OpenArm bimanual robot, backed by MuJoCo and [mink](https://github.com/kevinzakka/mink). FK/IK logic and CLI defaults come from the [`openarm_control`](https://github.com/enactic/openarm_control) package.


## Install

```bash
uv sync
```

## Dora Nodes


### `dora-openarm-fk` — Forward Kinematics

Converts per-arm joint angles to end-effector poses via `mj_forward`.


| | |
|---|---|
| **Inputs** | `position_right`, `position_left` `[{"qpos": float32[8]}]` — joints 1–7 + gripper (flat `float32[8]` also accepted) |
| **Outputs** | `pose_right`, `pose_left` `[{"pose": float32[8]}]` — `[px, py, pz, qw, qx, qy, qz, gripper_value]` |

See [Model and coordinate frames](#model-and-coordinate-frames) for the shared FK/IK options. The node also emits `status: ["ready"]` at startup.

---

### `dora-openarm-ik` — Differential IK

Solves joint angles from EE pose targets using mink's QP-based differential IK. Both arms share one `mink.Configuration`; each internal iteration solves one QP for both arms. Non-arm DOFs (finger joints, lifter) are frozen within the QP, and gripper commands come from the target payloads.

| | |
|---|---|
| **Inputs** | `target_right`, `target_left` `[{"pose": float32[8]}]` — `[px, py, pz, qw, qx, qy, qz, gripper_value]` (flat arrays also accepted); optional `state_right`, `state_left` `[{"qpos": float32[8], ...}]` — measured arm state; optional `command_right`, `command_left` `[{"qpos": float32[8]}]` — the last command each arm took; optional `enable` `bool[1]`; `grip_right`, `grip_left` `float32[1]` and optional `force_state_sync` `bool[1]` — relative target mode only |
| **Outputs** | `position_right`, `position_left` `[{"qpos": float32[8]}]`; `solver_target_right`, `solver_target_left` `[{"pose": float32[8]}]` — the end-effector target given to the solver, `[px, py, pz, qw, qx, qy, qz, gripper_value]`; `active` `bool[1]` — true while the arms follow the controllers; `teleop_status` `string[1]` — `inactive`, `require_sync`, `syncing`, or `tracking` |

The node emits `status: ["ready"]` at startup. No `tick` input is needed. Limits use the internal IK configuration, and the measured state while `state_*` is connected and fresh.

Each solve whose solution is sent also sends the target of each arm that was given to the solver for that solve, as formed by `--target-mode` and in the frame of the target inputs. The target outputs are sent before the position outputs and carry the same metadata. No target is sent for an arm that is held, nor for a solve that fails.

#### Synchronization and tracking

The full description of the node is in [docs/ik.md](docs/ik.md).

The arms follow the controllers from a synchronization until a fault:

1. `require_sync`: no pose is solved.
2. A synchronization is completed only if every controller has a fresh pose. It takes the IK configuration from the arms, if `state_right` and `state_left` are connected:
   - from the commands, when both arms' commands and states are fresh and no arm joint's command differs from its state by more than 0.2 rad;
   - otherwise from the measured states, which must be fresh.

   With the arms not connected, the configuration remains as the solver left it; `--target-mode relative` requires them and does not start without them.
3. `tracking`: each new pose of every controller is solved.
4. Tracking ends, and a new synchronization is required, when the `start_epoch` on `state_*` or `command_*` differs from the preceding one: the arms have restarted. The position outputs carry the `start_epoch` last received.

`--sync-trigger` selects when a synchronization starts and ends:

- `none` (default): a synchronization occurs automatically as soon as one is required and can be completed. While it cannot, the node reports every 2 s what it waits for.
- `left`, `right` or `both`: a synchronization lasts while the sync trigger, a grip, is held (`syncing`); the arms hold their position and the controllers can be repositioned freely. It is completed when the trigger is released. A synchronization that is completed without a fresh pose of each controller sent during it, or without the fresh state it requires, returns to `require_sync`. With `--track-on press` the trigger's positions are exchanged: a synchronization lasts while the trigger is released, and the arms track while it is held.

`--target-mode` selects how the targets are formed:

- `absolute` (default): the controllers' poses are the targets. With a sync trigger, the arms do not move before the first synchronization and then approach the controllers' poses.
- `relative`: when a synchronization is completed, each controller pose becomes the reference of its end-effector pose. From then on, each controller's translation and rotation relative to its reference are applied to the end effector, and the gripper value is passed through. This mode requires a sync trigger.

Only the first synchronization after a restart of the arms or a reset takes the configuration from the arms; later ones retain the solved configuration, so that re-clutching changes only the references. Holding `force_state_sync` during a synchronization takes the configuration from the measured states again.

While tracking, a controller's pose is regarded as interrupted when it becomes older than `--pose-timeout` while the other controller continues to send, or when two successive poses of that controller are more than `--pose-timeout` apart. A controller whose pose was interrupted is tracked again only after a synchronization:

- With a sync trigger, tracking ends for both arms and the status returns to `require_sync`. The next synchronization retains the solved configuration.
- With `none`, the synchronization occurs as soon as the controller sends a pose. Until then its arm is held in place and the other arm continues to track; the node reports every 2 s which arm is held.

The first value of `enable`, and each change of it, resets the node to its initial configuration; while disabled, the status is `inactive`.

| Option | Purpose |
|---|---|
| `--target-mode` | `absolute` (default) or `relative`. |
| `--measured-state-timeout` | Period for which a state or a command is fresh, in seconds (default: 0.1). |
| `--pose-timeout` | Period for which a controller pose is fresh, in seconds (default: 0.1). |
| `--sync-trigger` | The grip that constitutes the sync trigger: `none` (default), `left`, `right`, or `both`. |
| `--track-on` | With a sync trigger: `release` (default) synchronizes while the trigger is held and tracks from its release; `press` synchronizes while it is released and tracks while it is held. |
| `--grip-engage-threshold`, `--grip-release-threshold` | With a sync trigger: grip values at which the trigger is regarded as pressed (default: 0.7) and as released (default: 0.5). |

## Configuration

The descriptions below follow `openarm-control` 0.4.0. Options and defaults are supplied by the installed control version; query the complete list instead of copying a fixed set of tuning values into every dataflow:

```bash
uv run dora-openarm-fk --help
uv run dora-openarm-ik --help
```

### Model and coordinate frames

These options are shared by FK and IK. Set them in the dataflow when selecting a different robot model or pose convention.

| Option | Purpose |
|---|---|
| `--mode` | Select `right`, `left`, or `bimanual`. The bundled examples use the default bimanual mode. |
| `--xml` | Path to the MuJoCo MJCF scene used for kinematics and joint limits. |
| `--keyframe` | Initial model configuration; also supplies the home reference for posture regularization. |
| `--frame-right`, `--frame-left` | End-effector frame names. Select their object types with `--frame-type-right` / `--frame-type-left` (`body`, `site`, or `geom`). |
| `--origin-frame`, `--origin-frame-type` | Reference frame for FK outputs and IK targets. `--origin-frame world` uses world coordinates. |

Connected FK and IK nodes must agree on the model, end-effector frames, and pose origin. An upstream pose producer must publish the same coordinate convention: translation in meters and quaternion in `qw, qx, qy, qz` order.

### Control rate and joint limits

Keep the nominal rate and explicit limit selection visible in the dataflow. For the dummy example's 4 ms source timer:

```yaml
args: "--tick-hz 250 --limit-velocity"
```

`--tick-hz` describes the nominal rate of complete target updates. It does not generate ticks, throttle events, or infer the rate from wiring. When changing the source timer or target producer rate, update this value too.

| Option | Purpose |
|---|---|
| `--tick-hz` | Nominal control rate in Hz; sets the outer control period to `1 / tick_hz` when `--dt` is omitted. |
| `--dt` | Explicit outer control period in seconds; overrides `--tick-hz`. This is not the per-iteration integration timestep. |
| `--max-iters` | Internal IK iterations per solve. Each iteration integrates `dt / max_iters`, so increasing this value does not increase the total control period. |
| `--limit-velocity` | Enable recoverable joint position and velocity constraints for the seven arm joints. Without it, joint position limits still apply, but these velocity caps are not enabled. |
| `--config` | YAML file overriding the built-in velocity caps, used only with `--limit-velocity`. Its `arm_velocity_limits` key must contain seven positive finite values in rad/s, ordered joint1 through joint7 and applied to both arms. |

For custom caps, append `--config velocity-limits.yaml` to the IK arguments. This option reads the velocity-limit list; it is not a general IK tuning configuration file. Gripper commands are separate from the seven-joint velocity limits.

### Advanced tuning

Start with control defaults and add individual overrides when needed. Keep rates and limit settings fixed while comparing solver weights.

| Option | Effect |
|---|---|
| `--pos-cost`, `--ori-cost` | Relative weights of end-effector position and orientation tracking. |
| `--damping` | Global Tikhonov regularization; penalizes large joint increments. |
| `--lm-damping` | Error-dependent Levenberg-Marquardt damping for frame tasks. |
| `--posture-cost` | Full-joint posture attraction toward the initial configuration; `0` disables this task. |
| `--nullspace-cost`, `--nullspace-return-rate` | Weight and return gain (1/s) for the 7-DoF arm's structural-nullspace home attraction. `--nullspace-cost 0` disables this task. |
| `--kinetic-energy-cost` | Inertia-weighted joint-motion penalty; `0` disables it. |
| `--frame-position-error-limit`, `--frame-orientation-error-limit` | Position (m) and orientation (rad) error-request budgets per outer solve, divided across iterations. `0` disables the corresponding bound. |
| `--joint-braking`, `--no-joint-braking` | Enable or disable preventive braking near joint position bounds; requires `--limit-velocity`. |
| `--joint-braking-distance` | Joint-space distance from a position bound at which preventive braking starts, in rad for arm joints. |
| `--singularity-max-approach-rate` | Maximum first-order decrease per second of the normalized Jacobian's `sigma_min / sigma_max` ratio, reduced near singularities. `0` disables this constraint. |
| `--solver` | QP backend name; the selected backend must be installed. |

Full posture attraction and nullspace attraction are separate tasks: `--posture-cost 0` does not disable nullspace regularization. Frame error-request limits bound what the task asks the solver to correct, not the final tracking error or physical end-effector speed. In control 0.4.0, position bounding is scheduled from target linear speed and accumulated lag; orientation bounding applies whenever its limit is positive.

## Quick Start

### FK — visualise leader arm poses

Reads joint angles from a dummy leader and publishes end-effector poses. No physical hardware is required. To use a real leader, replace the dummy node as indicated in the example dataflow.

```bash
uv run dora build example/dataflow-dummy-fk.yaml --uv
uv run dora run example/dataflow-dummy-fk.yaml --uv
```

---

### FK → IK roundtrip

Pipes a dummy leader's FK output into IK to inspect end-effector tracking. No physical hardware is required. A redundant arm may reach the same end-effector pose with different joint angles.

```bash
uv run dora build example/dataflow-dummy-ik.yaml --uv
uv run dora run example/dataflow-dummy-ik.yaml --uv
```

**Dataflow:** `leader` → `fk` (joints → poses) → `ik` (poses → joints) → `viewer`

The IK arguments keep the source rate and velocity-limit switch explicit; other settings use control defaults:

```yaml
args: "--tick-hz 250 --limit-velocity"
```

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.

Copyright 2026 Enactic, Inc.

## Code of Conduct

All participation in the OpenArm project is governed by our [Code of Conduct](CODE_OF_CONDUCT.md).
