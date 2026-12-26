# Copyright 2026 Enactic, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Dora node: mink-based differential IK solver for OpenArm.

Accepts end-effector pose targets and solves joint angles via mink's QP-based
differential IK. Both arms share one mink.Configuration and one QP solve per
step.

Pose convention:  float32[8] = [px, py, pz, qw, qx, qy, qz, gripper_angle]
Inputs:
  target_right – [{"pose": float32[8]}]  right EE target pose + gripper angle
  target_left  – [{"pose": float32[8]}]  left  EE target pose + gripper angle
  state_right, state_left     – optional [{"qpos": float32[8], ...}] measured
                                arm state; connected, the IK configuration is
                                taken from the arms at each synchronization
  command_right, command_left – optional [{"qpos": float32[8]}] last command
                                the arm took, preferred to the state
  enable           – optional bool[1]; absent means enabled
  grip_right, grip_left – float[1] grip values; the sync trigger named by
                          ``--sync-trigger``
  force_state_sync – optional bool[1] button; synchronize from the measured
                     state
  Flat float32 arrays are also accepted for targets, states and commands.

Outputs:
  position_right – [{"qpos": float32[8]}] solved right arm joint angles
  position_left  – [{"qpos": float32[8]}] solved left arm joint angles
  solver_target_right – [{"pose": float32[8]}] right EE target given to the solver
  solver_target_left  – [{"pose": float32[8]}] left  EE target given to the solver
  status         – ["ready"] on startup
  active         – bool[1], true while the arms follow the controllers
  teleop_status  – inactive, require_sync, syncing, or tracking

See teleop.py for when targets are solved and from which configuration.
"""

from __future__ import annotations

import argparse
import time

import dora
import numpy as np
import pyarrow as pa

from openarm_control import (
    Kinematics,
    register_common_args,
    register_ik_args,
    ik_params_from_args,
    setup_from_args,
)

from dora_openarm_kinematics.teleop import Teleop


_QPOS_STRUCT_TYPE = pa.struct({"qpos": pa.list_(pa.float32())})
_POSE_STRUCT_TYPE = pa.struct({"pose": pa.list_(pa.float32())})
_TARGET_SIDES = {"target_right": "right", "target_left": "left"}


def build_qpos_output(qpos: np.ndarray) -> pa.Array:
    """Wrap joint angles as a length-1 StructArray: [{"qpos": [...]}]."""
    return pa.array([{"qpos": qpos}], type=_QPOS_STRUCT_TYPE)


def build_pose_output(pose: np.ndarray) -> pa.Array:
    """Wrap a pose array as a length-1 StructArray: [{"pose": [...]}]."""
    return pa.array([{"pose": pose}], type=_POSE_STRUCT_TYPE)


def extract_values(value: pa.Array, key: str) -> np.ndarray:
    """Read `key` from a length-1 StructArray, or a flat array as-is."""
    if pa.types.is_struct(value.type):
        value = value.field(key)[0].values
    return np.array(value, dtype=np.float32)


def _run(args: argparse.Namespace) -> None:
    kin = Kinematics(setup_from_args(args), ik_params_from_args(args))

    node = dora.Node()
    teleop = Teleop(kin, node, args)
    node.send_output("status", pa.array(["ready"]))

    for event in node:
        if event["type"] != "INPUT":
            continue

        eid = event["id"]
        now = time.monotonic()

        if teleop.handle(event, now):
            continue

        side = _TARGET_SIDES.get(eid)
        if side is None or side not in kin.setup.sides:
            continue
        values = extract_values(event["value"], "pose")
        if values.shape != (8,):
            print(f"Warning: expected {eid}[8], got {values.shape}. Skipping.")
            continue
        targets = teleop.targets(side, values, now)
        if targets is None:
            continue
        for target_side, pose in targets.items():
            kin.set_target(target_side, pose[:7])
            kin.set_gripper(target_side, pose[7])

        teleop.before_solve(now)
        result = kin.solve()
        if result is None:
            continue

        ts = {"timestamp": time.time_ns(), **teleop.solved(result)}
        # What this solve was given, then what it gave.
        for target_side, pose in targets.items():
            node.send_output(
                f"solver_target_{target_side}", build_pose_output(pose), ts
            )
        node.send_output("position_right", build_qpos_output(result[:8]), ts)
        node.send_output("position_left", build_qpos_output(result[8:16]), ts)


def main() -> None:
    """Inverse kinematics for OpenArm."""
    parser = argparse.ArgumentParser(
        description="Mink IK dora node – OpenArm end-effector pose → joint angles"
    )
    register_common_args(parser)
    register_ik_args(parser)
    parser.add_argument(
        "--target-mode",
        choices=("absolute", "relative"),
        default="absolute",
        help=(
            "absolute: the controllers' poses are the targets. relative: the "
            "controllers' motion since the last synchronization is the "
            "targets'; needs a --sync-trigger (default: absolute)"
        ),
    )
    parser.add_argument(
        "--measured-state-timeout",
        type=float,
        default=0.1,
        help="Lifetime of a measured state or a command, in seconds (default: 0.1)",
    )
    parser.add_argument(
        "--pose-timeout",
        type=float,
        default=0.1,
        help=(
            "Lifetime of a controller pose, in seconds: an arm starts to "
            "track, and goes on tracking, only with a fresh one (default: 0.1)"
        ),
    )
    trigger = parser.add_argument_group("sync trigger")
    trigger.add_argument(
        "--sync-trigger",
        choices=("none", "left", "right", "both"),
        default="none",
        help=(
            "Grip(s) that start and end a synchronization. none: a "
            "synchronization happens by itself (default: none)"
        ),
    )
    trigger.add_argument(
        "--track-on",
        choices=("release", "press"),
        default="release",
        help=(
            "release: synchronize while the trigger is held and track from its "
            "release. press: synchronize while it is released and track while "
            "it is held (default: release)"
        ),
    )
    trigger.add_argument(
        "--grip-engage-threshold",
        type=float,
        default=0.7,
        help="Grip value from which the trigger is pressed (default: 0.7)",
    )
    trigger.add_argument(
        "--grip-release-threshold",
        type=float,
        default=0.5,
        help="Grip value down to which the trigger is released (default: 0.5)",
    )
    args = parser.parse_args()
    _run(args)


if __name__ == "__main__":
    main()
