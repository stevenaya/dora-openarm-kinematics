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

"""Tests for when the IK node solves, from which configuration, and what."""

import argparse
import itertools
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
_LEFT_MOVED = [-1.5, 2, 3, 1, 0, 0, 0, -0.3]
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
    solution: np.ndarray | None = _SOLUTION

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
        self.solved: list[dict[str, list[float]]] = []
        # For each solve, the pose and gripper value set since the one before.
        self.given: list[dict[str, list[float]]] = []
        self._poses: dict[str, list[float]] = {}
        self._grippers: dict[str, float] = {}

    def sync(self, qpos: np.ndarray) -> None:
        self.synced.append(np.asarray(qpos).tolist())

    def fk_bimanual(self, right: np.ndarray, left: np.ndarray):
        return np.array(_FK["right"], dtype=float), np.array(_FK["left"], dtype=float)

    def set_target(self, side: str, pose: np.ndarray) -> None:
        self.targets[side] = np.asarray(pose)
        self._poses[side] = np.asarray(pose).tolist()

    def set_gripper(self, side: str, value: float) -> None:
        self._grippers[side] = float(value)

    def update_measured_state(self, qpos: np.ndarray) -> None:
        pass

    def clear_measured_state(self) -> None:
        pass

    def solve(self) -> np.ndarray | None:
        self.solved.append(
            {side: np.round(pose, 6).tolist() for side, pose in self.targets.items()}
        )
        self.given.append(
            {side: [*pose, self._grippers[side]] for side, pose in self._poses.items()}
        )
        self._poses, self._grippers = {}, {}
        return self.solution


def _run(
    events: list,
    *,
    target_mode: str = "absolute",
    sync_trigger: str = "none",
    step: float = 0.005,
):
    """Run the node over `events`, `step` seconds apart.

    A number among the events is a pause of that many seconds.
    """
    inputs, times, now = [], [], 0.0
    for event in events:
        if isinstance(event, float):
            now += event
            continue
        inputs.append(event)
        times.append(now)
        now += step
    kinematics = _FakeKinematics()
    node = _FakeNode(inputs)
    args = argparse.Namespace(
        target_mode=target_mode,
        sync_trigger=sync_trigger,
        track_on="release",
        grip_engage_threshold=0.7,
        grip_release_threshold=0.5,
        measured_state_timeout=0.1,
        pose_timeout=0.1,
    )
    with (
        mock.patch.object(ik, "Kinematics", return_value=kinematics),
        mock.patch.object(ik, "setup_from_args"),
        mock.patch.object(ik, "ik_params_from_args"),
        mock.patch.object(ik.dora, "Node", return_value=node),
        mock.patch.object(ik.time, "monotonic", side_effect=times),
        # Each solve has a timestamp of its own.
        mock.patch.object(ik.time, "time_ns", side_effect=itertools.count(1)),
    ):
        ik._run(args)
    return kinematics, node


def _poses(right: list[float], left: list[float]) -> dict[str, list[float]]:
    return {"right": right[:7], "left": left[:7]}


class WithoutTriggerTest(unittest.TestCase):
    """Absolute targets; the node synchronizes by itself."""

    def test_poses_are_solved_as_given_once_every_controller_is_fresh(self) -> None:
        """Without arms connected, a solve only waits for the controllers."""
        kinematics, _ = _run(
            [
                _target("right", _RIGHT),
                # Too old by the time the left controller shows itself.
                0.2,
                _target("left", _LEFT),
                _target("right", _RIGHT_MOVED),
            ]
        )

        self.assertEqual(kinematics.solved, [_poses(_RIGHT_MOVED, _LEFT)])
        self.assertEqual(kinematics.synced, [])

    def test_first_solve_starts_from_where_the_arms_are(self) -> None:
        """From their commands if these are near their state, else from it."""
        state = _arms("state", 0.0)
        cases = {
            "command near the state": ([*state, *_arms("command", 0.1)], 0.1),
            "command far from the state": ([*state, *_arms("command", 0.3)], 0.0),
            "no command": (state, 0.0),
            "state too old": ([*state, 0.2], None),
        }
        for name, (arms, configuration) in cases.items():
            with self.subTest(name):
                kinematics, _ = _run(
                    [*arms, _target("right", _RIGHT), _target("left", _LEFT)]
                )

                if configuration is None:
                    self.assertEqual((kinematics.synced, kinematics.solved), ([], []))
                else:
                    np.testing.assert_allclose(
                        kinematics.synced, [[configuration] * 16]
                    )
                    self.assertEqual(len(kinematics.solved), 1)

    def test_new_start_of_the_arms_gives_the_configuration_again(self) -> None:
        """What was solved for one start says nothing of the next."""
        pair = [_target("right", _RIGHT), _target("left", _LEFT)]
        kinematics, node = _run(
            [
                *_arms("state", 0.0, start_epoch=3),
                *pair,
                *_arms("state", 0.5, start_epoch=4),
                *pair,
            ]
        )

        self.assertEqual(kinematics.synced, [[0.0] * 16, [0.5] * 16])
        self.assertEqual(node.outputs[-1][2]["start_epoch"], 4)

    def test_arm_of_a_controller_that_stopped_is_held_until_its_next_pose(
        self,
    ) -> None:
        """The other arm goes on, and nothing is synchronized again."""
        kinematics, node = _run(
            [
                _target("right", _RIGHT),
                _target("left", _LEFT),
                _target("left", _LEFT_MOVED),
                0.1,
                _target("left", _LEFT_MOVED),
                _target("right", _RIGHT_MOVED),
                _target("left", _LEFT),
            ]
        )

        self.assertEqual(
            kinematics.solved,
            [
                _poses(_RIGHT, _LEFT),
                _poses(_RIGHT, _LEFT_MOVED),
                _poses(_RIGHT_MOVED, _LEFT),
            ],
        )
        self.assertEqual(node.sent("teleop_status"), ["require_sync", "tracking"])


class WithTriggerTest(unittest.TestCase):
    """Relative targets; the left grip starts and ends the synchronizations."""

    def run_node(self, events: list):
        """Run with the arms shown and the trigger released at first."""
        arms = [*_arms("state", 0.0), *_arms("command", 0.1)]
        return _run(
            [_grip(0.0), *arms, *events], target_mode="relative", sync_trigger="left"
        )

    def test_targets_are_the_controllers_motion_since_the_synchronization(
        self,
    ) -> None:
        """A later synchronization moves the references, not the configuration."""
        moved = [_target("right", _RIGHT_MOVED), _target("left", _LEFT)]
        kinematics, node = self.run_node(
            # Twice: the right controller is brought back while the trigger is held.
            [*_clutch_cycle(), *moved, *_clutch_cycle(), *moved]
        )

        motion = np.subtract(_RIGHT_MOVED[:3], _RIGHT[:3])
        right = [*np.add(_FK["right"][:3], motion), *_FK["right"][3:]]
        self.assertEqual(kinematics.solved, [{"right": right, "left": _FK["left"]}] * 2)
        self.assertEqual(len(kinematics.synced), 1)
        self.assertEqual(
            node.sent("teleop_status"),
            ["require_sync", "syncing", "tracking", "syncing", "tracking"],
        )

    def test_interrupted_pose_ends_the_tracking_until_the_next_synchronization(
        self,
    ) -> None:
        """Which keeps the configuration: the arms have not restarted."""
        kinematics, node = self.run_node(
            [
                *_clutch_cycle(),
                0.2,
                _target("right", _RIGHT_MOVED),
                _target("left", _LEFT),
                *_clutch_cycle(),
            ]
        )

        self.assertEqual(kinematics.solved, [])
        self.assertEqual(len(kinematics.synced), 1)
        self.assertEqual(
            node.sent("teleop_status")[2:],
            ["tracking", "require_sync", "syncing", "tracking"],
        )


def _float32(pose: list[float]) -> list[float]:
    """`pose` as it reads once sent as float32."""
    return np.array(pose, dtype=np.float32).tolist()


class TargetOutputTest(unittest.TestCase):
    """Each solve sends the targets it was given with the positions it gave."""

    @staticmethod
    def sent(node) -> list:
        """Return the target and position outputs, in the order sent."""
        return [
            output
            for output in node.outputs
            if output[0].startswith(("solver_target_", "position_"))
        ]

    def assert_targets_sent_with_positions(self, kinematics, node) -> None:
        """For each solve: its arms' targets, then the positions, one metadata."""
        expected = []
        for number, given in enumerate(kinematics.given, start=1):
            metadata = {"timestamp": number, "start_epoch": 3}
            for side, pose in given.items():
                expected.append((f"solver_target_{side}", {"pose": pose}, metadata))
            for side, arm in (("right", slice(0, 8)), ("left", slice(8, 16))):
                qpos = {"qpos": _SOLUTION[arm].tolist()}
                expected.append((f"position_{side}", qpos, metadata))
        self.assertEqual(self.sent(node), expected)

    def test_absolute_target_is_the_pose_of_each_controller_that_is_followed(
        self,
    ) -> None:
        """With its gripper value; a held arm was given none, and sends none."""
        kinematics, node = _run(
            [
                *_arms("state", 0.0, start_epoch=3),
                _target("right", _RIGHT),
                _target("left", _LEFT),
                _target("left", _LEFT_MOVED),
                # The right controller stops: its arm is held.
                0.1,
                _target("left", _LEFT_MOVED),
            ]
        )

        self.assertEqual(
            kinematics.given,
            [
                {"right": _float32(_RIGHT), "left": _float32(_LEFT)},
                {"left": _float32(_LEFT_MOVED)},
            ],
        )
        self.assert_targets_sent_with_positions(kinematics, node)

    def test_relative_target_is_the_one_computed_from_the_controllers_motion(
        self,
    ) -> None:
        """Not the pose of the controller."""
        kinematics, node = _run(
            [
                _grip(0.0),
                *_arms("state", 0.0, start_epoch=3),
                *_clutch_cycle(),
                _target("right", _RIGHT_MOVED),
                _target("left", _LEFT_MOVED),
            ],
            target_mode="relative",
            sync_trigger="left",
        )

        (given,) = kinematics.given
        self.assertNotEqual(given["right"], _float32(_RIGHT_MOVED))
        self.assert_targets_sent_with_positions(kinematics, node)

    def test_no_target_is_sent_when_the_solver_finds_no_solution(self) -> None:
        """Nor a position."""
        with mock.patch.object(_FakeKinematics, "solution", None):
            kinematics, node = _run([_target("right", _RIGHT), _target("left", _LEFT)])

        self.assertEqual(len(kinematics.given), 1)
        self.assertEqual(self.sent(node), [])


if __name__ == "__main__":
    unittest.main()
