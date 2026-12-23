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

"""Tests for the clutch of relative teleoperation."""

import unittest

from dora_openarm_kinematics.clutch import Clutch


class ClutchTest(unittest.TestCase):
    """Verify when a synchronization starts and where it takes the arms from."""

    def setUp(self) -> None:
        """Create a clutch on the left grip."""
        self.clutch = Clutch("left", engage=0.7, release=0.5, track_on="release")

    def cycle(self) -> str:
        """Press and release the trigger; return the synchronization's mode."""
        self.assertEqual(self.clutch.grip("left", 1.0), "started")
        self.assertEqual(self.clutch.status, "syncing")
        self.assertEqual(self.clutch.grip("left", 0.0), "ended")
        mode = self.clutch.sync_mode
        self.clutch.track()
        return mode

    def test_trigger_held_from_the_start_starts_nothing_until_released(self) -> None:
        """A grip already held must be released before it can synchronize."""
        self.assertIsNone(self.clutch.grip("left", 1.0))
        self.assertEqual(self.clutch.status, "require_sync")
        self.assertIsNone(self.clutch.grip("left", 0.0))
        self.assertEqual(self.cycle(), "command")

    def test_grip_between_the_thresholds_changes_nothing(self) -> None:
        """Pressing needs the engage threshold, releasing the release one."""
        self.clutch.grip("left", 0.0)
        self.assertIsNone(self.clutch.grip("left", 0.6))
        self.assertEqual(self.clutch.grip("left", 0.7), "started")
        self.assertIsNone(self.clutch.grip("left", 0.6))
        self.assertEqual(self.clutch.grip("left", 0.5), "ended")

    def test_force_state_button_turns_the_synchronization_to_state(self) -> None:
        """The button counts when pressed during a synchronization or before."""
        self.clutch.grip("left", 0.0)
        self.cycle()
        self.clutch.grip("left", 1.0)
        self.assertEqual(self.clutch.sync_mode, "reference")
        self.clutch.force_state(True)
        self.assertEqual(self.clutch.sync_mode, "state")
        self.clutch.grip("left", 0.0)
        self.clutch.track()
        # Still held when the next synchronization starts.
        self.clutch.grip("left", 1.0)
        self.assertEqual(self.clutch.sync_mode, "state")


class TrackOnPressTest(unittest.TestCase):
    """The trigger's positions swap: released synchronizes, held tracks."""

    def test_synchronization_lasts_while_released_and_ends_at_the_press(self) -> None:
        """Tracking needs the trigger held, after a release since the reset."""
        clutch = Clutch("left", engage=0.7, release=0.5, track_on="press")
        # Held from the start: counts for nothing until it is released.
        self.assertIsNone(clutch.grip("left", 1.0))
        self.assertIsNone(clutch.grip("left", 0.0))
        self.assertEqual(clutch.grip("left", 0.0), "started")
        self.assertEqual(clutch.sync_mode, "command")
        self.assertEqual(clutch.grip("left", 1.0), "ended")
        clutch.track()
        self.assertIsNone(clutch.grip("left", 1.0))
        self.assertEqual(clutch.grip("left", 0.0), "started")
        self.assertEqual((clutch.status, clutch.sync_mode), ("syncing", "reference"))


if __name__ == "__main__":
    unittest.main()
