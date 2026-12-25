"""State and observation encoders for Tabular and DQN learners."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from gamemind.domain.state import (
    BOARD_HEIGHT,
    BOARD_WIDTH,
    CORE_A_BIT,
    CORE_B_BIT,
    HORIZON,
    MAX_BATTERY,
    Layout,
    State,
)

ENCODER_VERSION_TABULAR = "tabular-v1"
ENCODER_VERSION_DQN = "dqn-planes-v1"

NUM_PLANES = 7
PLANE_SIZE = BOARD_HEIGHT * BOARD_WIDTH  # 49
DQN_OBS_DIM = NUM_PLANES * PLANE_SIZE + 5  # 343 + 1 + 1 + 3 = 348

# Plane ordering contract (Section 7):
# 0: robot, 1: walls, 2: remaining A, 3: remaining B, 4: charger, 5: exit, 6: pulse floor
PLANE_ROBOT = 0
PLANE_WALLS = 1
PLANE_CORE_A = 2
PLANE_CORE_B = 3
PLANE_CHARGER = 4
PLANE_EXIT = 5
PLANE_PULSE = 6


def encode_tabular_key(state: State) -> tuple[int, int, int, int, int]:
    """Return the exact 5-tuple tabular state key."""
    return state.as_tuple()


def _static_layout_planes(layout: Layout) -> np.ndarray:
    """Build static planes (walls, charger, exit, pulse) plus A/B indices for fast encoding."""
    planes = np.zeros((NUM_PLANES, BOARD_HEIGHT, BOARD_WIDTH), dtype=np.float32)
    for y, row in enumerate(layout.rows):
        for x, ch in enumerate(row):
            if ch == "#":
                planes[PLANE_WALLS, y, x] = 1.0
            elif ch == "C":
                planes[PLANE_CHARGER, y, x] = 1.0
            elif ch == "E":
                planes[PLANE_EXIT, y, x] = 1.0
            elif ch == "P":
                planes[PLANE_PULSE, y, x] = 1.0
    return planes


class LayoutDQNEncoder:
    """Cached per-layout 348-float encoder for DQN inference and training."""

    encoder_version: str = ENCODER_VERSION_DQN
    obs_dim: int = DQN_OBS_DIM

    def __init__(self, layout: Layout) -> None:
        self.layout = layout
        self._base_planes = _static_layout_planes(layout).reshape(NUM_PLANES * PLANE_SIZE)
        ax, ay = layout.core_a_pos
        bx, by = layout.core_b_pos
        self._core_a_idx = PLANE_CORE_A * PLANE_SIZE + ay * BOARD_WIDTH + ax
        self._core_b_idx = PLANE_CORE_B * PLANE_SIZE + by * BOARD_WIDTH + bx

    def encode(self, state: State) -> np.ndarray:
        """Encode a single state into a 348-element float32 vector."""
        vec = np.empty(DQN_OBS_DIM, dtype=np.float32)
        vec[: NUM_PLANES * PLANE_SIZE] = self._base_planes

        # Robot position plane
        vec[PLANE_ROBOT * PLANE_SIZE + state.y * BOARD_WIDTH + state.x] = 1.0

        # Remaining cores (collected cores stay 0.0 -> behave like normal floor)
        if not (state.core_mask & CORE_A_BIT):
            vec[self._core_a_idx] = 1.0
        if not (state.core_mask & CORE_B_BIT):
            vec[self._core_b_idx] = 1.0

        # Scalar features: normalized battery, turns remaining, next pulse phase one-hot
        vec[343] = state.battery / float(MAX_BATTERY)
        vec[344] = max(0, HORIZON - state.turns_used) / float(HORIZON)
        vec[345] = 0.0
        vec[346] = 0.0
        vec[347] = 0.0
        vec[345 + state.next_pulse_phase] = 1.0
        return vec

    def encode_batch(self, states: Sequence[State]) -> np.ndarray:
        """Encode a sequence of states into shape (N, 348) float32 array."""
        n = len(states)
        out = np.zeros((n, DQN_OBS_DIM), dtype=np.float32)
        if n == 0:
            return out
        out[:, : NUM_PLANES * PLANE_SIZE] = self._base_planes
        for i, state in enumerate(states):
            out[i, PLANE_ROBOT * PLANE_SIZE + state.y * BOARD_WIDTH + state.x] = 1.0
            if not (state.core_mask & CORE_A_BIT):
                out[i, self._core_a_idx] = 1.0
            if not (state.core_mask & CORE_B_BIT):
                out[i, self._core_b_idx] = 1.0
            out[i, 343] = state.battery / float(MAX_BATTERY)
            out[i, 344] = max(0, HORIZON - state.turns_used) / float(HORIZON)
            out[i, 345 + state.next_pulse_phase] = 1.0
        return out


def encode_dqn_observation(layout: Layout, state: State) -> np.ndarray:
    """Stateless convenience helper returning the 348-float DQN observation vector."""
    return LayoutDQNEncoder(layout).encode(state)
