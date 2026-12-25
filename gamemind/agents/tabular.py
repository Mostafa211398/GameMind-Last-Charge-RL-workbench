"""Tabular reinforcement learning agents: Q-Learning (off-policy) and SARSA (on-policy)."""

from __future__ import annotations

from typing import Any

import numpy as np

from gamemind.agents.base import Agent, LearnDiagnostics, TransitionSample
from gamemind.agents.encoders import ENCODER_VERSION_TABULAR, encode_tabular_key
from gamemind.domain.state import Action, Layout, State


class TabularAgent(Agent):
    """Base sparse tabular Q-value learner associated with a single layout scope."""

    encoder_version = ENCODER_VERSION_TABULAR
    is_tabular = True

    def __init__(
        self,
        *,
        alpha: float = 0.2,
        gamma: float = 0.97,
        initial_q: float = 0.0,
        layout_id: str | None = None,
    ) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        if not (0.0 <= gamma <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {gamma}")
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.initial_q = float(initial_q)
        self.layout_id = layout_id
        self.q_table: dict[tuple[int, int, int, int, int], np.ndarray] = {}
        self.visit_counts: dict[tuple[int, int, int, int, int], int] = {}

    @property
    def table_size(self) -> int:
        return len(self.q_table)

    def values(
        self,
        state: State,
        obs: np.ndarray | None = None,
        layout: Layout | None = None,
    ) -> tuple[np.ndarray, bool]:
        """Pure side-effect-free lookup. Never inserts unseen states into q_table."""
        key = encode_tabular_key(state)
        row = self.q_table.get(key)
        if row is None:
            return np.full(5, self.initial_q, dtype=np.float64), True
        return row.copy(), False

    def visit_count(self, state: State) -> int:
        return self.visit_counts.get(encode_tabular_key(state), 0)

    def _ensure_row(self, key: tuple[int, int, int, int, int]) -> np.ndarray:
        row = self.q_table.get(key)
        if row is None:
            row = np.full(5, self.initial_q, dtype=np.float64)
            self.q_table[key] = row
        return row

    def set_q_value(self, state: State, action: Action | int, value: float) -> None:
        """Explicitly set one table entry (useful for unit tests and inspection)."""
        row = self._ensure_row(encode_tabular_key(state))
        row[int(action)] = float(value)

    def set_q_row(self, state: State, values: list[float] | np.ndarray) -> None:
        arr = np.asarray(values, dtype=np.float64)
        if arr.shape != (5,):
            raise ValueError(f"Expected 5 Q-values, got shape {arr.shape}")
        self.q_table[encode_tabular_key(state)] = arr.copy()

    def export_arrays(self) -> dict[str, np.ndarray]:
        """Serialize sparse table and visit counts into safe NumPy arrays (no pickle)."""
        n = len(self.q_table)
        if n == 0:
            return {
                "keys": np.zeros((0, 5), dtype=np.int16),
                "values": np.zeros((0, 5), dtype=np.float64),
                "visits": np.zeros((0,), dtype=np.int64),
            }
        sorted_keys = sorted(self.q_table.keys())
        keys = np.array(sorted_keys, dtype=np.int16)
        values = np.stack([self.q_table[k] for k in sorted_keys], axis=0).astype(
            np.float64, copy=False
        )
        visits = np.array(
            [self.visit_counts.get(k, 0) for k in sorted_keys],
            dtype=np.int64,
        )
        return {"keys": keys, "values": values, "visits": visits}

    def load_arrays(self, arrays: dict[str, np.ndarray]) -> None:
        """Restore sparse table from validated NumPy arrays."""
        keys = np.asarray(arrays["keys"])
        values = np.asarray(arrays["values"])
        visits = np.asarray(arrays["visits"]) if "visits" in arrays else None

        if keys.ndim != 2 or keys.shape[1] != 5:
            raise ValueError(f"Invalid tabular keys shape: {keys.shape}")
        if values.ndim != 2 or values.shape != (keys.shape[0], 5):
            raise ValueError(f"Invalid tabular values shape: {values.shape}")
        if not np.all(np.isfinite(values)):
            raise ValueError("Tabular checkpoint contains non-finite Q-values")

        new_table: dict[tuple[int, int, int, int, int], np.ndarray] = {}
        new_visits: dict[tuple[int, int, int, int, int], int] = {}
        for i in range(keys.shape[0]):
            k = (
                int(keys[i, 0]),
                int(keys[i, 1]),
                int(keys[i, 2]),
                int(keys[i, 3]),
                int(keys[i, 4]),
            )
            new_table[k] = values[i].astype(np.float64, copy=True)
            if visits is not None and i < len(visits):
                new_visits[k] = int(visits[i])
        self.q_table = new_table
        self.visit_counts = new_visits

    def frozen_copy(self) -> "TabularAgent":
        """Create an independent snapshot for frozen evaluation or inspection."""
        cls = type(self)
        copy_agent = cls(
            alpha=self.alpha,
            gamma=self.gamma,
            initial_q=self.initial_q,
            layout_id=self.layout_id,
        )
        copy_agent.q_table = {k: v.copy() for k, v in self.q_table.items()}
        copy_agent.visit_counts = dict(self.visit_counts)
        return copy_agent

    def config_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm_name,
            "alpha": self.alpha,
            "gamma": self.gamma,
            "initial_q": self.initial_q,
            "layout_id": self.layout_id,
        }


class QLearningAgent(TabularAgent):
    """Off-policy tabular Q-Learning: target = r + gamma * (1 - d) * max_b Q(s', b)."""

    algorithm_name = "q_learning"
    requires_next_action = False

    def learn(
        self,
        sample: TransitionSample,
        next_action: Action | None = None,
    ) -> LearnDiagnostics:
        key = encode_tabular_key(sample.state)
        a = int(sample.action)
        row = self._ensure_row(key)
        self.visit_counts[key] = self.visit_counts.get(key, 0) + 1

        q_before = float(row[a])
        if sample.terminated:
            target = float(sample.reward)
        else:
            next_row = self.q_table.get(encode_tabular_key(sample.next_state))
            max_next = float(np.max(next_row)) if next_row is not None else self.initial_q
            target = float(sample.reward) + self.gamma * max_next

        td_error = target - q_before
        q_after = q_before + self.alpha * td_error
        row[a] = q_after

        return LearnDiagnostics(
            updated=True,
            q_before=q_before,
            q_after=q_after,
            target=target,
            td_error=td_error,
            alpha=self.alpha,
        )


class SARSAAgent(TabularAgent):
    """On-policy tabular SARSA: target = r + gamma * (1 - d) * Q(s', a')."""

    algorithm_name = "sarsa"
    requires_next_action = True

    def learn(
        self,
        sample: TransitionSample,
        next_action: Action | None = None,
    ) -> LearnDiagnostics:
        if not sample.terminated and next_action is None:
            raise ValueError("SARSA requires next_action for non-terminal transitions")

        key = encode_tabular_key(sample.state)
        a = int(sample.action)
        row = self._ensure_row(key)
        self.visit_counts[key] = self.visit_counts.get(key, 0) + 1

        q_before = float(row[a])
        if sample.terminated:
            target = float(sample.reward)
        else:
            assert next_action is not None
            next_row = self.q_table.get(encode_tabular_key(sample.next_state))
            next_val = (
                float(next_row[int(next_action)])
                if next_row is not None
                else self.initial_q
            )
            target = float(sample.reward) + self.gamma * next_val

        td_error = target - q_before
        q_after = q_before + self.alpha * td_error
        row[a] = q_after

        return LearnDiagnostics(
            updated=True,
            q_before=q_before,
            q_after=q_after,
            target=target,
            td_error=td_error,
            alpha=self.alpha,
        )
