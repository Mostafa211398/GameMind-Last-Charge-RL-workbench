"""Base contracts for RL agents and reference policies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import random
from typing import Any

import numpy as np

from gamemind.domain.state import Action, Layout, State


@dataclass(frozen=True)
class Decision:
    """Rich decision record returned by agent.choose() for inspection and traces."""

    action: Action
    q_values: tuple[float, float, float, float, float]
    greedy_actions: tuple[Action, ...]
    explored: bool
    epsilon: float
    is_unknown_state: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": int(self.action),
            "action_label": self.action.label,
            "q_values": [float(v) for v in self.q_values],
            "greedy_actions": [int(a) for a in self.greedy_actions],
            "explored": self.explored,
            "epsilon": float(self.epsilon),
            "is_unknown_state": self.is_unknown_state,
        }


@dataclass(frozen=True)
class TransitionSample:
    """One transition handed to agent.learn()."""

    state: State
    action: Action
    reward: float
    next_state: State
    terminated: bool
    obs: np.ndarray | None = None
    next_obs: np.ndarray | None = None


@dataclass(frozen=True)
class LearnDiagnostics:
    """Diagnostics returned by agent.learn() for UI inspection and logging."""

    updated: bool
    q_before: float | None = None
    q_after: float | None = None
    target: float | None = None
    td_error: float | None = None
    alpha: float | None = None
    loss: float | None = None
    replay_size: int | None = None
    opt_steps: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "updated": self.updated,
            "q_before": self.q_before,
            "q_after": self.q_after,
            "target": self.target,
            "td_error": self.td_error,
            "alpha": self.alpha,
            "loss": self.loss,
            "replay_size": self.replay_size,
            "opt_steps": self.opt_steps,
        }


def select_action_from_values(
    q_values: np.ndarray | tuple[float, ...],
    epsilon: float,
    rng: random.Random | None,
    *,
    is_unknown_state: bool = False,
) -> Decision:
    """Canonical epsilon-greedy selection matching Section 7.

    - With probability epsilon, sample uniformly from all 5 actions.
    - Otherwise pick a max-value action:
      - During evaluation (epsilon == 0.0), break ties deterministically by lowest action ID.
      - During training (epsilon > 0.0), break ties randomly using `rng`.
    """
    vals = tuple(float(v) for v in q_values)
    if len(vals) != 5:
        raise ValueError(f"Expected 5 action values, got {len(vals)}")

    max_v = max(vals)
    greedy_ids = tuple(Action(i) for i, v in enumerate(vals) if v == max_v)

    if epsilon > 0.0:
        if rng is None:
            raise ValueError("rng must be provided when epsilon > 0")
        if rng.random() < epsilon:
            chosen = Action(rng.randrange(5))
            return Decision(
                action=chosen,
                q_values=vals,
                greedy_actions=greedy_ids,
                explored=True,
                epsilon=epsilon,
                is_unknown_state=is_unknown_state,
            )
        chosen = rng.choice(greedy_ids) if len(greedy_ids) > 1 else greedy_ids[0]
        return Decision(
            action=chosen,
            q_values=vals,
            greedy_actions=greedy_ids,
            explored=False,
            epsilon=epsilon,
            is_unknown_state=is_unknown_state,
        )

    # Evaluation mode (epsilon == 0.0): deterministic lowest action ID on ties.
    return Decision(
        action=greedy_ids[0],
        q_values=vals,
        greedy_actions=greedy_ids,
        explored=False,
        epsilon=0.0,
        is_unknown_state=is_unknown_state,
    )


class Agent(ABC):
    """Common interface implemented by Q-Learning, SARSA, DQN, and baselines."""

    algorithm_name: str
    encoder_version: str
    is_tabular: bool = False
    requires_next_action: bool = False

    @abstractmethod
    def values(
        self,
        state: State,
        obs: np.ndarray | None = None,
        layout: Layout | None = None,
    ) -> tuple[np.ndarray, bool]:
        """Return (five float Q-values, is_unknown_state) without mutating the learner."""

    def values_batch(
        self,
        states: list[State],
        obs_batch: np.ndarray | None = None,
        layout: Layout | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pure batched lookup returning (shape (N, 5) floats, shape (N,) bool unknown)."""
        n = len(states)
        vals = np.zeros((n, 5), dtype=np.float32)
        unknown = np.zeros(n, dtype=bool)
        for i, st in enumerate(states):
            o = obs_batch[i] if obs_batch is not None else None
            v, unk = self.values(st, obs=o, layout=layout)
            vals[i] = v
            unknown[i] = unk
        return vals, unknown

    def choose(
        self,
        state: State,
        epsilon: float = 0.0,
        rng: random.Random | None = None,
        *,
        obs: np.ndarray | None = None,
        layout: Layout | None = None,
    ) -> Decision:
        """Select an action using epsilon-greedy exploration without mutating learner."""
        q_vals, is_unknown = self.values(state, obs=obs, layout=layout)
        return select_action_from_values(
            q_vals,
            epsilon=epsilon,
            rng=rng,
            is_unknown_state=is_unknown,
        )

    @abstractmethod
    def learn(
        self,
        sample: TransitionSample,
        next_action: Action | None = None,
    ) -> LearnDiagnostics:
        """Update the learner from one transition."""

    def visit_count(self, state: State) -> int | None:
        """Optional visit count for heatmap overlay (tabular agents return int, DQN None)."""
        return None
