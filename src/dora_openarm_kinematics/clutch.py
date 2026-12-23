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

"""Clutch of teleoperation: when to synchronize and when to track."""

from __future__ import annotations

SIDES = ("right", "left")


class Clutch:
    """Follow the grips through synchronization and tracking.

    Statuses:
      inactive     - disabled
      require_sync - enabled, waiting for a synchronization
      syncing      - the arms do not move; the controllers can be placed
      tracking     - the synchronization is done; the arms follow the targets

    The trigger is in one of two positions, held or released. One of them is
    for synchronizing and the other for tracking (``track_on``):
      release - synchronize while it is held, track from its release
      press   - synchronize while it is released, track from its press

    Without a trigger no grip starts a synchronization; the owner does one
    by itself, in the mode ``choose_sync_mode()`` gives, and calls ``track()``.

    The start of a synchronization chooses where the arms' configuration is
    taken from at its end (``sync_mode``):
      command   - the first synchronization after a reset or a fault
      reference - later ones: the configuration is kept as it is
      state     - whenever the force-state button is, or becomes, pressed
    """

    def __init__(
        self, trigger: str | None, engage: float, release: float, track_on: str
    ) -> None:
        """Start enabled, waiting for a synchronization."""
        if track_on not in ("release", "press"):
            raise ValueError(f"unknown track_on: {track_on!r}")
        self._sync_while_held = track_on == "release"
        if trigger not in (*SIDES, "both", None):
            raise ValueError(f"unknown sync trigger: {trigger!r}")
        if not 0.0 <= release < engage <= 1.0:
            raise ValueError("grip thresholds must satisfy 0 <= release < engage <= 1")
        if trigger is None:
            self._trigger_sides: tuple[str, ...] = ()
        else:
            self._trigger_sides = SIDES if trigger == "both" else (trigger,)
        self._engage = engage
        self._release = release
        self._force_state = False
        self.reset(enabled=True)

    def reset(self, *, enabled: bool) -> None:
        """Forget the synchronization; the next one is a first one."""
        self.enabled = enabled
        self.status = "require_sync" if enabled else "inactive"
        self.sync_mode: str | None = None
        self._first = True
        # A trigger held through a reset counts for nothing until it is released.
        self._await_release = True
        self._pressed = dict.fromkeys(SIDES, False)

    def fault(self) -> None:
        """Give up the synchronization or the tracking; require a new one."""
        if self.enabled:
            self.reset(enabled=True)

    @property
    def tracking(self) -> bool:
        """Whether the arms follow the targets."""
        return self.status == "tracking"

    @property
    def has_trigger(self) -> bool:
        """Whether a grip starts and ends the synchronizations."""
        return bool(self._trigger_sides)

    def choose_sync_mode(self) -> str:
        """Say where a synchronization starting now takes the configuration from."""
        if self._force_state:
            return "state"
        return "command" if self._first else "reference"

    def grip(self, side: str, value: float) -> str | None:
        """Take a grip value; say when a synchronization ``started`` or ``ended``.

        After ``ended`` the caller answers with ``track()`` or ``fault()``.
        """
        if self._pressed[side]:
            self._pressed[side] = value > self._release
        else:
            self._pressed[side] = value >= self._engage
        if not self.enabled or not self._trigger_sides:
            return None
        held = all(self._pressed[side] for side in self._trigger_sides)
        if self._await_release:
            self._await_release = held
            return None
        synchronizing = held == self._sync_while_held
        if synchronizing and self.status != "syncing":
            self.sync_mode = self.choose_sync_mode()
            self.status = "syncing"
            return "started"
        if not synchronizing and self.status == "syncing":
            return "ended"
        return None

    def track(self) -> None:
        """Begin tracking: this synchronization is done."""
        self._first = False
        self.status = "tracking"

    def wait(self) -> None:
        """Stop tracking until the next synchronization, which is no first one."""
        self.status = "require_sync"

    def force_state(self, pressed: bool) -> None:
        """Take the force-state button; pressing it turns a synchronization to state."""
        if pressed and not self._force_state and self.status == "syncing":
            self.sync_mode = "state"
        self._force_state = pressed
