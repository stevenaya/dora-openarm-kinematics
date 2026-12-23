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

"""Tests for the IK node's event loop in both target modes."""

import argparse
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import pyarrow as pa

from dora_openarm_kinematics import ik

_POSE_TYPE = pa.struct({"pose": pa.list_(pa.float32())})
_QPOS_TYPE = pa.struct({"qpos": pa.list_(pa.float32())})

_FK = {"right": [10, 20, 30, 1, 0, 0, 0], "left": [-10, 20, 30, 1, 0, 0, 0]}
_RIGHT = [1, 2, 3, 1, 0, 0, 0, 0.1]
_LEFT = [-1, 2, 3, 1, 0, 0, 0, -0.1]
_RIGHT_MOVED = [1.5, 2, 3, 1, 0, 0, 0, 0.3]
_SOLUTION = np.arange(16, dtype=np.float32)


def _event(event_id: str, value: pa.Array, **metadata) -> dict:
    return {"type": "INPUT", "id": event_id, "value": value, "metadata": metadata}


def _target(side: str, values: list[float]) -> dict:
    return _event(f"target_{side}", pa.array([{"pose": values}], type=_POSE_TYPE))


def _grip(value: float) -> dict:
    return _event("grip_left", pa.array([value], type=pa.float32()))


def _arms(kind: str, value: float, **metadata) -> list[dict]:
    """Both arms' `kind` (state or command) with every joint at `value`."""
    qpos = pa.array([{"qpos": [value] * 8}], type=_QPOS_TYPE)
    return [_event(f"{kind}_{side}", qpos, **metadata) for side in ("right", "left")]


def _clutch_cycle() -> list[dict]:
    """Hold the trigger, show both controllers, release it."""
    return [_grip(1.0), _target("right", _RIGHT), _target("left", _LEFT), _grip(0.0)]


class _FakeNode:
    def __init__(self, events: list[dict]) -> None:
        self.events = events
        self.inputs = {event["id"]: "source/output" for event in events}
        self.outputs: list[tuple[str, object, dict]] = []

    def __iter__(self):
        return iter(self.events)

    def node_config(self) -> dict:
        return {"inputs": self.inputs, "outputs": []}

    def send_output(self, output_id, value, metadata=None) -> None:
        self.outputs.append((output_id, value[0].as_py(), metadata or {}))

    def sent(self, output_id: str) -> list:
        return [value for name, value, _ in self.outputs if name == output_id]


class _FakeKinematics:
    def __init__(self) -> None:
        self.setup = SimpleNamespace(
            sides=["right", "left"],
            joint_resolver=SimpleNamespace(
                get_driver=lambda _qpos, _side: (np.zeros(7), 0.0)
            ),
            data=SimpleNamespace(qpos=np.zeros(20)),
        )
        self.targets: dict[str, np.ndarray] = {}
        self.synced: list[list[float]] = []
        self.fk_of: list[list[float]] = []
        self.solved: list[dict[str, list[float]]] = []

    def sync(self, qpos: np.ndarray) -> None:
        self.synced.append(np.asarray(qpos).tolist())

    def fk_bimanual(self, right: np.ndarray, left: np.ndarray):
        self.fk_of.append(np.concatenate([right, left]).tolist())
        return np.array(_FK["right"], dtype=float), np.array(_FK["left"], dtype=float)

    def set_target(self, side: str, pose: np.ndarray) -> None:
        self.targets[side] = np.asarray(pose)

    def set_gripper(self, side: str, value: float) -> None:
        pass

    def update_measured_state(self, qpos: np.ndarray) -> None:
        pass

    def clear_measured_state(self) -> None:
        pass

    def solve(self) -> np.ndarray:
        self.solved.append(
            {side: np.round(pose, 6).tolist() for side, pose in self.targets.items()}
        )
        return _SOLUTION


def _run(
    events: list[dict],
    *,
    target_mode: str = "absolute",
    step: float = 0.005,
    pause_before: int | None = None,
):
    """Run the node over `events`, `step` seconds apart.

    `pause_before` is the index of an event that comes 0.2 s late.
    """
    kinematics = _FakeKinematics()
    node = _FakeNode(events)
    args = argparse.Namespace(
        target_mode=target_mode,
        sync_trigger="left" if target_mode == "relative" else "none",
        track_on="release",
        grip_engage_threshold=0.7,
        grip_release_threshold=0.5,
        measured_state_timeout=0.1,
        pose_timeout=0.1,
    )
    times = [i * step for i in range(len(events))]
    if pause_before is not None:
        times[pause_before:] = [time + 0.2 for time in times[pause_before:]]
    with (
        mock.patch.object(ik, "Kinematics", return_value=kinematics),
        mock.patch.object(ik, "setup_from_args"),
        mock.patch.object(ik, "ik_params_from_args"),
        mock.patch.object(ik.dora, "Node", return_value=node),
        mock.patch.object(ik.time, "monotonic", side_effect=times),
        mock.patch.object(ik.time, "time_ns", return_value=123),
    ):
        ik._run(args)
    return kinematics, node


class AbsoluteModeTest(unittest.TestCase):
    """The controllers' poses are the targets."""

    def test_each_pair_of_targets_is_solved_as_given(self) -> None:
        """Without arms connected, a solve only waits for both controllers."""
        kinematics, node = _run(
            [_target("right", _RIGHT), _target("left", _LEFT), _target("right", _RIGHT)]
        )

        self.assertEqual(kinematics.solved, [{"right": _RIGHT[:7], "left": _LEFT[:7]}])
        self.assertEqual(kinematics.synced, [])
        self.assertEqual(
            [(name, metadata) for name, _, metadata in node.outputs[-2:]],
            [
                ("position_right", {"timestamp": 123}),
                ("position_left", {"timestamp": 123}),
            ],
        )

    def test_connected_arms_give_the_configuration_at_each_of_their_starts(
        self,
    ) -> None:
        """Tracking waits for the arms' state; only a new start takes it again."""
        events = [
            # The arms have not shown themselves: not solved.
            _target("right", _RIGHT),
            _target("left", _LEFT),
            *_arms("state", 0.0, start_epoch=3),
            _target("right", _RIGHT),
            _target("left", _LEFT),
            # After a pause of the poses: solved from where the solver is.
            _target("right", _RIGHT_MOVED),
            _target("left", _LEFT),
            *_arms("state", 0.5, start_epoch=4),
            _target("right", _RIGHT),
            _target("left", _LEFT),
        ]
        kinematics, node = _run(events, pause_before=6)

        self.assertEqual(kinematics.synced, [[0.0] * 16, [0.5] * 16])
        self.assertEqual(len(kinematics.solved), 3)
        self.assertEqual(node.sent("active"), [False, True, False, True])
        self.assertEqual(node.outputs[-1][2], {"timestamp": 123, "start_epoch": 4})


class RelativeModeTest(unittest.TestCase):
    """Targets follow the controllers' motion since the trigger's release."""

    def run_node(self, events: list[dict], **kwargs):
        """Run in relative mode, the trigger released at first."""
        return _run([_grip(0.0), *events], target_mode="relative", **kwargs)

    def test_arms_follow_the_controllers_from_where_the_command_left_them(self) -> None:
        """The first release takes the command; motion is applied to its FK."""
        kinematics, node = self.run_node(
            [
                # Before any synchronization: not solved.
                _target("right", _RIGHT),
                _target("left", _LEFT),
                *_arms("state", 0.0, start_epoch=3),
                *_arms("command", 0.1, start_epoch=3),
                *_clutch_cycle(),
                _target("right", _RIGHT_MOVED),
                _target("left", _LEFT),
            ]
        )

        self.assertEqual(kinematics.synced, [[np.float32(0.1)] * 16])
        self.assertEqual(
            kinematics.solved,
            [{"right": [10.5, 20, 30, 1, 0, 0, 0], "left": _FK["left"]}],
        )
        self.assertEqual(
            node.sent("teleop_status"), ["require_sync", "syncing", "tracking"]
        )
        self.assertEqual(node.sent("active"), [False, True])
        self.assertEqual(
            node.outputs[-1],
            (
                "position_left",
                {"qpos": _SOLUTION[8:].tolist()},
                {"timestamp": 123, "start_epoch": 3},
            ),
        )

    def test_command_far_from_the_state_gives_way_to_the_state(self) -> None:
        """A command 0.2 rad off a joint is not where the arms are."""
        kinematics, node = self.run_node(
            [*_arms("state", 0.0), *_arms("command", 0.3), *_clutch_cycle()]
        )

        self.assertEqual(kinematics.synced, [[0.0] * 16])
        self.assertEqual(node.sent("active"), [False, True])

    def test_later_synchronization_keeps_the_solved_configuration(self) -> None:
        """Re-clutching moves the references, not the configuration."""
        kinematics, _ = self.run_node(
            [
                *_arms("state", 0.0),
                *_arms("command", 0.1),
                *_clutch_cycle(),
                _target("right", _RIGHT_MOVED),
                _target("left", _LEFT),
                # Hold, bring the right controller back, release, then move it.
                _grip(1.0),
                _target("right", _RIGHT),
                _target("left", _LEFT),
                _grip(0.0),
                _target("right", _RIGHT_MOVED),
                _target("left", _LEFT),
            ]
        )

        self.assertEqual(len(kinematics.synced), 1)
        self.assertEqual(kinematics.fk_of[1], _SOLUTION.tolist())
        self.assertEqual(kinematics.solved[1], kinematics.solved[0])

    def test_release_without_fresh_controller_poses_requires_a_new_one(self) -> None:
        """Poses from before the trigger was held are no reference."""
        kinematics, node = self.run_node(
            [
                *_arms("state", 0.0),
                *_arms("command", 0.1),
                _target("right", _RIGHT),
                _target("left", _LEFT),
                _grip(1.0),
                _grip(0.0),
                _target("right", _RIGHT_MOVED),
                _target("left", _LEFT),
            ]
        )

        self.assertEqual(kinematics.solved, [])
        self.assertEqual(
            node.sent("teleop_status"), ["require_sync", "syncing", "require_sync"]
        )
        self.assertEqual(node.sent("active"), [False])

    def test_release_without_fresh_state_requires_a_new_one(self) -> None:
        """Neither a stale command nor a stale state places the arms."""
        kinematics, node = self.run_node(
            [*_arms("state", 0.0), *_arms("command", 0.1), *_clutch_cycle()],
            step=0.03,
        )

        self.assertEqual(kinematics.synced, [])
        self.assertEqual(node.sent("teleop_status")[-1], "require_sync")

    def test_new_start_of_the_arms_ends_the_tracking(self) -> None:
        """What was synchronized with one start says nothing of the next."""
        kinematics, node = self.run_node(
            [
                *_arms("state", 0.0, start_epoch=3),
                *_arms("command", 0.1, start_epoch=3),
                *_clutch_cycle(),
                *_arms("state", 0.0, start_epoch=4),
                _target("right", _RIGHT_MOVED),
                _target("left", _LEFT),
            ]
        )

        self.assertEqual(kinematics.solved, [])
        self.assertEqual(node.sent("active"), [False, True, False])
        self.assertEqual(node.sent("teleop_status")[-1], "require_sync")

    def test_disabling_resets_to_the_home_configuration(self) -> None:
        """Disabled, the node tracks nothing and starts over from home."""
        kinematics, node = self.run_node(
            [
                *_arms("state", 0.0),
                *_arms("command", 0.1),
                *_clutch_cycle(),
                _event("enable", pa.array([False])),
                *_clutch_cycle(),
            ]
        )

        self.assertEqual(kinematics.synced[-1], [0.0] * 16)
        self.assertEqual(node.sent("teleop_status")[-1], "inactive")
        self.assertEqual(node.sent("active"), [False, True, False])

    def test_arms_not_connected_stop_the_node(self) -> None:
        """Relative targets are counted from where the arms are."""
        with self.assertRaisesRegex(ValueError, "state_right and state_left"):
            self.run_node(_clutch_cycle())


if __name__ == "__main__":
    unittest.main()
