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

"""Teleoperation session of the IK node: when to solve, from where, and what."""

from __future__ import annotations

import numbers

import numpy as np
import pyarrow as pa

from dora_openarm_kinematics.clutch import Clutch
from dora_openarm_kinematics.relative_target import RelativeTargetMapper

# A command further than this from the measured state, on any arm joint, is not
# taken as the arms' configuration (rad).
_COMMAND_STATE_MAX_DELTA = 0.2
_SLICES = {"right": slice(0, 8), "left": slice(8, 16)}


def _scalar(value: pa.Array, is_type, name: str):
    if len(value) != 1 or not is_type(value.type) or not value[0].is_valid:
        raise ValueError(f"expected one value on {name}")
    return value[0].as_py()


def _qpos(value: pa.Array, name: str) -> np.ndarray:
    if pa.types.is_struct(value.type):
        value = value.field("qpos")[0].values
    qpos = np.array(value, dtype=np.float32)
    if qpos.shape != (8,) or not np.all(np.isfinite(qpos)):
        raise ValueError(f"expected finite qpos[8] on {name}")
    return qpos


class Teleop:
    """Decide when controller poses are solved, from which configuration, and as what.

    Both target modes go the same way: a synchronization takes the IK
    configuration from the arms, then the arms track the controllers until
    something fails and a new synchronization is required.

    absolute - a synchronization happens by itself once every controller
               has sent a pose; the poses are the targets. Only a new start of
               the arms, or ``enable``, requires another.
    relative - a synchronization lasts while the sync trigger is held, or
               while it is released (``--track-on``); at its end each
               controller pose becomes the reference of its end-effector pose,
               and the controllers' motion is the targets'.

    The configuration is taken from the arms only if their ``state_*`` inputs
    are connected. Otherwise it stays where the solver left it; relative mode
    does not run that way.
    """

    def __init__(self, kin, node, args) -> None:
        """Start waiting for the first synchronization."""
        for name in ("measured_state_timeout", "relative_input_timeout"):
            value = getattr(args, name)
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"--{name.replace('_', '-')} must be positive")
        self._kin = kin
        self._node = node
        self._sides = list(kin.setup.sides)
        self._state_timeout = args.measured_state_timeout
        self._pose_timeout = args.relative_input_timeout
        relative = args.target_mode == "relative"
        self._mapper = RelativeTargetMapper() if relative else None
        self._clutch = Clutch(
            args.sync_trigger if relative else None,
            args.grip_engage_threshold,
            args.grip_release_threshold,
            args.track_on,
        )
        inputs = node.node_config()["inputs"]
        self._arms = all(f"state_{side}" in inputs for side in self._sides)
        if relative and not self._arms:
            # Its targets are counted from where the arms are.
            needed = " and ".join(f"state_{side}" for side in self._sides)
            raise ValueError(f"--target-mode relative needs {needed} connected")
        self._home = np.concatenate(
            [
                np.append(
                    *kin.setup.joint_resolver.get_driver(kin.setup.data.qpos, side)
                )
                for side in ("right", "left")
            ]
        ).astype(np.float32)
        self._state = self._home.copy()
        self._command = self._home.copy()
        self._configuration = self._home.copy()
        self._state_at: dict[str, float] = {}
        self._command_at: dict[str, float] = {}
        self._poses: dict[str, np.ndarray] = {}
        self._pose_at: dict[str, float] = {}
        # Sides whose pose arrived since the last solve.
        self._fresh: set[str] = set()
        self._sync_started_at = 0.0
        self._epoch: int | None = None
        self._enable_received = False
        # What an absolute synchronization last waited for, to say it once.
        self._waiting_for: list[str] = []
        self._published: dict[str, object] = {}
        self._publish()

    # ── inputs ───────────────────────────────────────────────────────────────

    def handle(self, event: dict, now: float) -> bool:
        """Take an input other than a target; False if it is none of them."""
        eid = event["id"]
        value = event["value"]
        try:
            if eid == "enable":
                self._enable(_scalar(value, pa.types.is_boolean, eid))
            elif eid == "force_state_sync":
                self._clutch.force_state(_scalar(value, pa.types.is_boolean, eid))
            elif eid in ("grip_right", "grip_left"):
                grip = _scalar(value, pa.types.is_floating, eid)
                if not np.isfinite(grip):
                    raise ValueError(f"expected a finite value on {eid}")
                change = self._clutch.grip(eid.removeprefix("grip_"), grip)
                if change == "started":
                    self._sync_started_at = now
                elif change == "ended":
                    self._end_trigger_sync(now)
            elif eid in ("state_right", "state_left"):
                self._measurement(event, self._state, self._state_at, now)
            elif eid in ("command_right", "command_left"):
                self._measurement(event, self._command, self._command_at, now)
            else:
                return False
        except ValueError as exc:
            print(f"Warning: {exc}. Skipping.", flush=True)
        self._publish()
        return True

    def targets(
        self, side: str, pose: np.ndarray, now: float
    ) -> dict[str, np.ndarray] | None:
        """Take a controller pose; return every arm's target when one is due."""
        self._poses[side] = pose.copy()
        self._pose_at[side] = now
        self._fresh.add(side)
        if self._mapper is None and self._clutch.status == "require_sync":
            self._sync_by_itself(now)
        targets = None
        if self._clutch.tracking and self._fresh.issuperset(self._sides):
            self._fresh.clear()
            targets = self._map_poses()
        self._publish()
        return targets

    def before_solve(self, now: float) -> None:
        """Give the measured state to the limits that follow it, while fresh."""
        if not self._state_at:
            return
        if self._stale(self._state_at, "measured state", now, self._state_timeout):
            self._kin.clear_measured_state()
        else:
            self._kin.update_measured_state(self._state)

    def solved(self, qpos: np.ndarray) -> dict:
        """Take the solution as the configuration; return its metadata."""
        self._configuration = qpos.copy()
        return {} if self._epoch is None else {"start_epoch": self._epoch}

    # ── synchronization ──────────────────────────────────────────────────────

    def _sync_by_itself(self, now: float) -> None:
        """Absolute mode: track as soon as the controllers and the arms allow."""
        if len(self._poses) < len(self._sides):
            return
        reasons = self._take_configuration("command", now)
        if not reasons:
            self._clutch.track()
        elif reasons != self._waiting_for:
            print("[ik] Waiting: " + "; ".join(reasons), flush=True)
        self._waiting_for = reasons

    def _end_trigger_sync(self, now: float) -> None:
        """Relative mode, the trigger moved to tracking: take the references."""
        reasons = []
        for side in self._sides:
            at = self._pose_at.get(side)
            if at is None or at < self._sync_started_at:
                reasons.append(f"no {side} controller pose during the synchronization")
            elif now - at > self._pose_timeout:
                reasons.append(f"{side} controller pose is {now - at:.3f}s old")
        reasons = reasons or self._take_configuration(self._clutch.sync_mode, now)
        if not reasons:
            try:
                self._take_references()
            except (RuntimeError, ValueError) as exc:
                reasons = [str(exc)]
        if reasons:
            self._fault(reasons)
            return
        # The poses shown during the synchronization are no targets.
        self._fresh.clear()
        self._clutch.track()

    def _take_configuration(self, mode: str, now: float) -> list[str]:
        """Take the IK configuration from the arms; say why if it cannot be.

        ``command`` gives way to ``state`` when the command is not where the
        arms are; ``reference`` keeps the configuration, as do arms that are
        not connected.
        """
        if not self._arms or mode == "reference":
            return []
        rejected: list[str] = []
        if mode == "command":
            rejected = self._command_rejections(now)
            if rejected:
                mode = "state"
        if mode == "state":
            reasons = self._stale(
                self._state_at, "measured state", now, self._state_timeout
            )
            if reasons:
                return reasons
        source = self._command if mode == "command" else self._state
        self._configuration = source.copy()
        self._kin.sync(self._configuration)
        note = f" (command not taken: {'; '.join(rejected)})" if rejected else ""
        print(f"[ik] Configuration taken from the arms' {mode}{note}.", flush=True)
        return []

    def _take_references(self) -> None:
        """Pair each controller pose with its end-effector pose."""
        right, left = self._configuration[:8], self._configuration[8:]
        if len(self._sides) == 2:
            fk = dict(zip(("right", "left"), self._kin.fk_bimanual(right, left)))
        else:
            side = self._sides[0]
            fk = {side: self._kin.fk(side, self._configuration[_SLICES[side]])}
        self._mapper.anchor(
            self._poses.get("right"),
            self._poses.get("left"),
            fk.get("right"),
            fk.get("left"),
        )

    def _map_poses(self) -> dict[str, np.ndarray] | None:
        """Turn the controllers' poses into the arms' targets."""
        if self._mapper is None:
            return {side: self._poses[side] for side in self._sides}
        try:
            return {
                side: self._mapper.map(side, self._poses[side]) for side in self._sides
            }
        except (RuntimeError, ValueError) as exc:
            self._fault([str(exc)])
            return None

    def _stale(
        self, received_at: dict[str, float], what: str, now: float, timeout: float
    ) -> list[str]:
        """Say which sides' `what` is missing or older than `timeout`."""
        reasons = []
        for side in self._sides:
            at = received_at.get(side)
            if at is None:
                reasons.append(f"no {side} {what}")
            elif now - at > timeout:
                reasons.append(f"{side} {what} is {now - at:.3f}s old")
        return reasons

    def _command_rejections(self, now: float) -> list[str]:
        """Say why the commands are not where the arms are, if they are not."""
        reasons = self._stale(self._command_at, "command", now, self._state_timeout)
        reasons += self._stale(
            self._state_at, "measured state", now, self._state_timeout
        )
        if reasons:
            return reasons
        for side in self._sides:
            arm = _SLICES[side]
            delta = float(np.max(np.abs(self._command[arm][:7] - self._state[arm][:7])))
            if delta > _COMMAND_STATE_MAX_DELTA:
                reasons.append(
                    f"{side} command is {delta:.3f}rad from the measured state"
                )
        return reasons

    # ── state, commands and their session ────────────────────────────────────

    def _measurement(
        self, event: dict, qpos: np.ndarray, received_at: dict[str, float], now: float
    ) -> None:
        """Keep an arm's state or command, if it is of the current start."""
        eid = event["id"]
        side = eid.rsplit("_", 1)[1]
        if side not in self._sides or not self._accept_epoch(event["metadata"], eid):
            return
        qpos[_SLICES[side]] = _qpos(event["value"], eid)
        received_at[side] = now

    def _accept_epoch(self, metadata: dict, eid: str) -> bool:
        """Keep state and commands to one start of the arms."""
        if "start_epoch" not in metadata:
            if self._epoch is None:
                return True
            self._fault([f"no start_epoch on {eid}"])
            return False
        epoch = metadata["start_epoch"]
        if (
            not isinstance(epoch, numbers.Integral)
            or isinstance(epoch, bool)
            or epoch < 0
        ):
            self._fault([f"malformed start_epoch on {eid}"])
            return False
        epoch = int(epoch)
        if self._epoch is not None and epoch < self._epoch:
            print(f"[ik] Dropping {eid} of start_epoch {epoch}.", flush=True)
            return False
        if self._epoch is not None and epoch > self._epoch:
            self._fault([f"start_epoch advanced to {epoch} on {eid}"])
        self._epoch = epoch
        return True

    def _enable(self, enabled: bool) -> None:
        """Start over from the home configuration when `enabled` changes."""
        # The first value resets too, whatever it is.
        if self._enable_received and enabled == self._clutch.enabled:
            return
        self._enable_received = True
        self._forget_inputs()
        self._state = self._home.copy()
        self._command = self._home.copy()
        self._configuration = self._home.copy()
        self._epoch = None
        self._kin.sync(self._home)
        self._clutch.reset(enabled=enabled)
        print("[ik] Teleoperation reset.", flush=True)

    def _fault(self, reasons: list[str]) -> None:
        """Drop what was received; a new synchronization is required."""
        print("[ik] Synchronization required: " + "; ".join(reasons), flush=True)
        self._forget_inputs()
        self._clutch.fault()

    def _forget_inputs(self) -> None:
        """Drop every pose, state and command received, and the references."""
        self._state_at.clear()
        self._command_at.clear()
        self._poses.clear()
        self._pose_at.clear()
        self._fresh.clear()
        if self._mapper is not None:
            self._mapper.reset()
        self._kin.clear_measured_state()

    def _publish(self) -> None:
        """Send `active` and `teleop_status` when they changed."""
        for output, value in (
            ("active", self._clutch.tracking),
            ("teleop_status", self._clutch.status),
        ):
            if self._published.get(output) != value:
                self._published[output] = value
                self._node.send_output(output, pa.array([value]))
