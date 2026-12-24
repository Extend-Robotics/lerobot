"""Sentry recording with operator-labeled episode boundaries."""

from __future__ import annotations

import logging
import math
import time
from queue import Empty, SimpleQueue
from typing import TYPE_CHECKING

import numpy as np

from lerobot.datasets import LeRobotDataset
from lerobot.utils.import_utils import _evdev_available, require_package
from lerobot.utils.keyboard_input import create_key_listener

from ..configs import PedalStrategyConfig, RolloutConfig
from ..context import RolloutContext
from .sentry import SentryStrategy

if TYPE_CHECKING or _evdev_available:
    from evdev import InputDevice, ecodes

logger = logging.getLogger(__name__)


class PedalStrategy(SentryStrategy):
    """Left ends a failed attempt. Right marks the final frame successful and ends it."""

    config: PedalStrategyConfig
    _pedal: InputDevice | None = None
    _listener = None

    def _setup_episode_rotation(self, ctx: RolloutContext) -> None:
        self._episode_duration_s = math.inf
        if self.config.input_device == "keyboard":
            self._keys: SimpleQueue[int] = SimpleQueue()
            self._last_key = ""
            self._last_press = 0.0
            # InteractiveSession owns stdin and forwards individual keys outside slash commands.
            if not ctx.runtime.cfg.interactive:
                self._listener = create_key_listener(self.handle_key)
                if self._listener is None:
                    raise RuntimeError("Keyboard pedal requires a focused terminal or keyboard listener")
            return
        require_package("evdev", extra="pynput-dep")
        self._outcomes = {
            ecodes.ecodes[self.config.left_key]: 0,
            ecodes.ecodes[self.config.right_key]: 1,
        }
        self._pedal = InputDevice(self.config.device_path)
        # The switch emulates a keyboard. Keep its letters out of the interactive prompt.
        self._pedal.grab()
        logger.info("Recording with pedal %s (left=failure, right=success)", self._pedal.name)

    def handle_key(self, key: str) -> None:
        """Called on the input thread. Terminals send repeats, without key-up events."""
        if key not in (self.config.left_key, self.config.right_key):
            return
        now = time.monotonic()
        repeated = key == self._last_key and now - self._last_press < 0.75
        self._last_key, self._last_press = key, now
        if not repeated:
            self._keys.put(int(key == self.config.right_key))

    def run(self, ctx: RolloutContext) -> None:
        # Ignore presses made while idle or resetting.
        if self._pedal is not None:
            while self._pedal.read_one() is not None:
                pass
        else:
            while not self._keys.empty():
                self._keys.get_nowait()
            self._last_key = ""
        super().run(ctx)

    def _poll_outcome(self) -> int | None:
        if self._pedal is None:
            try:
                return self._keys.get_nowait()
            except Empty:
                return None
        while (event := self._pedal.read_one()) is not None:
            if event.type == ecodes.EV_KEY and event.value == 1 and event.code in self._outcomes:
                return self._outcomes[event.code]
        return None

    def _prepare_frame(self, frame: dict) -> bool:
        outcome = self._poll_outcome()
        frame["success"] = np.array([outcome or 0], dtype=np.int64)  # [1] scalar label per frame
        return outcome is not None

    def _save_tail_episode(self, dataset: LeRobotDataset, cfg: RolloutConfig) -> None:
        # Only a pedal press can label an episode. An interrupted pick is not a failure.
        if not self._dataset_poisoned and dataset.has_pending_frames():
            logger.info("Discarding unfinished pick")
            dataset.clear_episode_buffer()

    def teardown(self, ctx: RolloutContext) -> None:
        try:
            if self._listener is not None:
                self._listener.stop()
                self._listener = None
            if self._pedal is not None:
                self._pedal.close()
                self._pedal = None
        finally:
            super().teardown(ctx)
