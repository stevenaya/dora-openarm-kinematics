# The IK node

This document describes `dora-openarm-ik` in full: its interfaces and
messages, the conditions under which it solves, its synchronization with the
arms, the sync trigger, the targets of relative mode, its log messages, and
its tests. The options are listed in the
[README](../README.md#synchronization-and-tracking).

Code map:

| File | Contents |
| --- | --- |
| `ik.py` | the node: options, the event loop, solving and sending |
| `teleop.py` | the session: when poses are solved, from which configuration, and as what targets |
| `clutch.py` | the sync trigger and the four statuses; independent of Dora and of the kinematics |
| `relative_target.py` | the targets of relative mode, derived from the controllers' motion; independent of Dora and of the kinematics |
| `fk.py` | the FK node |

The kinematics themselves, mink's differential IK with its tasks and limits,
are provided by `openarm_control.Kinematics`; its options are registered by
`openarm-control` and described in the README.

## 1. Interfaces

Poses are `[px, py, pz, qw, qx, qy, qz, gripper]` in the IK origin frame
(`--origin-frame`), in metres and as a unit quaternion. Joint positions are
eight values per arm: joints 1 to 7, followed by the gripper.

| Direction | Name | Content |
| --- | --- | --- |
| input | `target_right`, `target_left` | `[{"pose": float32[8]}]`: a controller's pose and gripper value. A flat `float32[8]` array is accepted as well. |
| input | `state_right`, `state_left` | `[{"qpos": float32[8], ...}]`: an arm's measured joint positions. Optional in absolute mode, required in relative mode. |
| input | `command_right`, `command_left` | Optional. `[{"qpos": float32[8]}]`: the last command an arm accepted. |
| input | `enable` | Optional. `bool[1]`; when the input is not wired, the node is enabled. |
| input | `grip_right`, `grip_left` | With a sync trigger. `float32[1]`, from 0 (released) to 1 (pressed). |
| input | `force_state_sync` | Optional. `bool[1]`: the state of a button. |
| output | `position_right`, `position_left` | `[{"qpos": float32[8]}]`: the solved joint positions. |
| output | `solver_target_right`, `solver_target_left` | `[{"pose": float32[8]}]`: the target given to the solver for an arm (4.3) and its gripper value. |
| output | `status` | `["ready"]`, once at startup. |
| output | `active` | `bool[1]`: true while the status is `tracking`. Sent at startup and whenever it changes. |
| output | `teleop_status` | `inactive`, `require_sync`, `syncing` or `tracking`. Sent at startup and whenever it changes. |

Metadata read and written by the node:

| Message | Key | Meaning |
| --- | --- | --- |
| `state_*`, `command_*` | `start_epoch` | Read. The count of the arms' starts to which the message belongs (section 6). |
| `position_*`, `solver_target_*` | `start_epoch` | Written once one has been received: the start for which the solution was computed. |
| `position_*`, `solver_target_*` | `timestamp` | Written: the time at which the solution was sent, in Unix nanoseconds. |

```js
// position_right while tracking, the arms at their third start
value:    [{"qpos": [0.12, -0.03, 0.41, 1.20, 0.02, -0.35, 0.08, 0.0]}]
metadata: {"timestamp": 1766537207123456000, "start_epoch": 3}
```

## 2. Startup

1. The kinematics are constructed from the options: the model, the keyframe,
   the tasks and the limits. The IK configuration is initialized to the
   keyframe.
2. The options are validated and the wired inputs are read. The arms are
   regarded as connected when `state_right` and `state_left` (of the sides in
   `--mode`) are both wired. Relative mode requires them, and a sync trigger:
   without either the node terminates at this step with an error, having sent
   nothing.
3. `active: [false]` and `teleop_status: ["require_sync"]` are sent.
4. `status: ["ready"]` is sent.

## 3. The loop

The node is a single thread that processes one input at a time.

- A state, a command, a grip, a button or `enable` only updates what the node
  holds.
- A controller pose is stored. A solve is performed when the status is
  `tracking` and every controller whose arm is not held (4.4) has sent a pose
  since the previous solve: the node sets those arms' targets and gripper
  values, solves once, and sends the target of each of those arms, then both
  positions. A solve without a solution sends neither.

Positions are therefore sent at the rate at which complete sets of poses
arrive, and each solve uses the most recent state and command received before
it. While the state is fresh (`--measured-state-timeout`), it is supplied to
the kinematics' state-aware limits before each solve; once it is no longer
fresh, it is withdrawn.

## 4. Synchronization and tracking

The IK is differential: the node maintains a configuration, the joint
positions of both arms, advances it by one step toward the targets at each
solve, and sends it. A synchronization sets that configuration to the arms'
own before tracking starts, so that the first position sent coincides with
the arms' present position.

| Status | Meaning |
| --- | --- |
| `inactive` | Disabled by `enable`. No pose is solved. |
| `require_sync` | Awaiting a synchronization. No pose is solved. |
| `syncing` | With a sync trigger: a synchronization is in progress. No pose is solved. |
| `tracking` | Every complete set of poses is solved. |

Two options are independent of each other: `--sync-trigger` determines when a
synchronization starts and is completed (4.2), and `--target-mode` determines
what the controllers' poses mean (4.3). Relative mode requires a sync
trigger. What a synchronization does when it is completed is common to all
combinations:

1. Every controller must have a pose no older than `--pose-timeout`.
2. The configuration is determined (4.1).
3. In relative mode, the references are taken (4.3).
4. The status becomes `tracking`.

### 4.1 Source of the configuration

With the arms not connected, which only absolute mode permits, a
synchronization leaves the configuration as the solver left it. With the arms
connected, the configuration is taken from one of the following sources:

| Source | Condition |
| --- | --- |
| the commands | every arm's command and state is fresh, and $`\max_j \lvert q_{\mathrm{cmd},j} - q_{\mathrm{meas},j} \rvert \le 0.2\ \mathrm{rad}`$ over the arm joints $`j = 1, \dots, 7`$ of each arm |
| the measured states | the commands are not taken; every arm's state must be fresh |
| retained | a synchronization after the first one |

Here $`q_{\mathrm{cmd},j}`$ and $`q_{\mathrm{meas},j}`$ are the commanded and the
measured position of joint $`j`$; the gripper is excluded from the comparison.
A message is fresh for `--measured-state-timeout` after its reception. The
commands take precedence because they represent what the arms were last
instructed to do: starting from them continues the commanded trajectory
exactly, whereas the measured states contain the arms' tracking error and
noise. A command far from the state is one the arms have not reached, and
carries no information about their position.

The first synchronization after startup, `enable`, a restart of the arms or
a failed synchronization takes the configuration from the arms. Later ones
retain it: the configuration is the last position sent. A synchronization
during which `force_state_sync` is or becomes pressed takes the configuration
from the measured states.

### 4.2 Start and completion of a synchronization

With `--sync-trigger none`, the default, a synchronization occurs
automatically: in `require_sync`, each controller pose that arrives attempts
one. While it cannot be completed, the node retains what it has received,
attempts again at the next pose, and reports every 2 s what it waits for.
The set of poses that completes the synchronization is solved immediately.

With a sync trigger (section 5.1), a synchronization proceeds in three steps:

1. While it lasts, the status is `syncing`: no pose is solved and the
   controllers can be repositioned freely.
2. When it is completed, the node additionally verifies that every controller
   has sent a pose during it.
3. The poses sent during the synchronization are not solved; the first set
   after it is.

If a synchronization with a trigger cannot be completed, everything received
and the references are discarded, the status returns to `require_sync`, and
the node reports the reason.

### 4.3 The targets

In absolute mode the controllers' poses are the targets. With a sync trigger,
the arms therefore remain at rest until the first synchronization and then
approach the controllers' poses.

In relative mode the targets are the controllers' motion since a
synchronization, applied to the end effectors (section 5.2). When a
synchronization is completed, the node computes each end effector's pose
from the configuration by forward kinematics and stores each controller pose
together with its end-effector pose as references.

### 4.4 Interrupted poses

While tracking, a controller's pose is regarded as interrupted, on the
arrival of a pose, in two cases:

- the pose arrives more than `--pose-timeout` after the preceding pose of the
  same controller;
- the other controller's last pose is older than `--pose-timeout`, and the
  controller whose pose arrives had already sent one since the previous
  solve.

A controller whose pose was interrupted is tracked again only after a
synchronization:

| `--sync-trigger` | On an interruption | Tracking resumes |
| --- | --- | --- |
| `none` | The arm of that controller is held in place; the other arm continues to track. The status remains `tracking`. The node reports every 2 s which arm is held. | when that controller sends a pose |
| a grip | Tracking ends for both arms; the status returns to `require_sync`. | at the next synchronization, which retains the configuration |

An interruption is not a fault: nothing received is discarded, and the arms'
state is not read again.

## 5. The sync trigger and the relative targets

### 5.1 The sync trigger

`--sync-trigger` names the grip, or both grips, that constitute the trigger.
A grip is regarded as pressed from `--grip-engage-threshold` upward and as
released from `--grip-release-threshold` downward; between the two thresholds
it retains its previous state. With `both`, the trigger is held while both
grips are pressed.

The trigger has two positions, which `--track-on` assigns:

| `--track-on` | Synchronizing | Tracking | Tracking starts |
| --- | --- | --- | --- |
| `release` (default) | while held | while released | at the release |
| `press` | while released | while held | at the press |

After startup, `enable`, a restart of the arms or a failed synchronization,
the trigger is disregarded until it has been observed released: a grip held through any of these events does not
start a synchronization.

### 5.2 The targets of relative mode

For each arm, the references are the controller's pose
$`(\mathbf{p}_{c,0}, \mathbf{q}_{c,0})`$ and the end effector's pose
$`(\mathbf{p}_{e,0}, \mathbf{q}_{e,0})`$, taken when the synchronization is
completed, where $`\mathbf{p} \in \mathbb{R}^3`$ is a position in the origin
frame and $`\mathbf{q}`$ a unit quaternion. For a controller pose
$`(\mathbf{p}_c, \mathbf{q}_c)`$, the target $`(\mathbf{p}_t, \mathbf{q}_t)`$ is

$$\mathbf{p}_t = \mathbf{p}_{e,0} + (\mathbf{p}_c - \mathbf{p}_{c,0}) \tag{1}$$

$$\mathbf{q}_t = \mathbf{q}_{e,0} \otimes (\mathbf{q}_{c,0}^{*} \otimes \mathbf{q}_c) \tag{2}$$

where $`\otimes`$ denotes the quaternion product and $`{}^{*}`$ the conjugate.
The gripper value of the controller pose is passed through unchanged.

- Equation (1) adds the translation in the origin frame: the end effector is
  displaced by the hand's displacement, in the same direction.
- In equation (2), the rotation since the reference,
  $`\Delta\mathbf{q} = \mathbf{q}_{c,0}^{*} \otimes \mathbf{q}_c`$, is expressed
  in the controller's own frame and applied in the end effector's: a rotation
  of the controller about one of its own axes rotates the end effector about
  its corresponding axis.
- Quaternions are normalized, and $`\mathbf{q}_c`$ is replaced by
  $`-\mathbf{q}_c`$ when $`\mathbf{q}_{c,0} \cdot \mathbf{q}_c < 0`$, so that both
  signs of a rotation yield the same target.

A controller pose that is not finite, or whose quaternion is zero, ends the
tracking.

## 6. Restart of the arms

`start_epoch` on `state_*` and `command_*` counts the arms' starts. The node
stores the last one received and writes it on the positions it sends.

| The message's `start_epoch` | The node |
| --- | --- |
| equal to the stored one, or the first received | accepts the message |
| greater | stores it as the new one; requires a new synchronization |
| smaller | discards the message |
| absent after one has been received, or not a non-negative integer | discards the message; requires a new synchronization |

Requiring a new synchronization discards every pose, state and command
received, and the references. With `--sync-trigger none` the next
synchronization occurs automatically, from the arms' new state; with a sync
trigger it requires the trigger.

## 7. `enable`

The first value of `enable`, and each change of it, discards everything
received and the references, returns the configuration to the keyframe, and
clears the stored `start_epoch`. When enabled, the status is `require_sync`;
when disabled, `inactive`. With the arms connected, no solve starts from the
keyframe: the next synchronization takes the arms' configuration first.

## 8. Log messages

| Line | Occasion |
| --- | --- |
| `[ik] Configuration taken from the arms' command.` | A synchronization took the commands; likewise for `state`, with the reason the commands were not taken. |
| `[ik] Waiting: left controller pose is 0.412s old; ...` | An automatic synchronization cannot yet be completed. Reported every 2 s per reason. |
| `[ik] Holding the right arm until its controller sends a pose: ...` | Without a sync trigger, a controller's pose was interrupted. Reported every 2 s. |
| `[ik] The right arm follows its controller again.` | The held arm's controller sent a pose. |
| `[ik] Synchronization required: ...` | Tracking or a synchronization ended, with the reasons. |
| `[ik] Dropping state_right of start_epoch 2.` | A message of an earlier start was discarded. |
| `[ik] Teleoperation reset.` | `enable` changed. |
| `Warning: ... Skipping.` | An input of the wrong type or shape was skipped. |

## 9. Tests

| File | Covers |
| --- | --- |
| `test_relative_target.py` | the targets of 5.2: one worked case |
| `test_clutch.py` | the trigger: thresholds, a grip held from the start, `force_state_sync`, `--track-on press` |
| `test_ik.py` | the node's loop with the session, on a scripted Dora node and kinematics: fresh poses at the start, the sources of the configuration, a restart of the arms, interrupted poses without and with a sync trigger, relative targets across two synchronizations, the target outputs in both target modes |

Run them with `pytest tests`.
