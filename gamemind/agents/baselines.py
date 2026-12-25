"""Reference baseline controllers: uniform Random and Nearest-Goal Greedy."""

from __future__ import annotations

import random

import numpy as np

from gamemind.agents.base import Agent, Decision, LearnDiagnostics, TransitionSample
from gamemind.domain.state import Action, Layout, State


class RandomAgent(Agent):
    """Uniform random action baseline across all 5 actions."""

    algorithm_name = "random"
    encoder_version = "none"
    is_tabular = False
    requires_next_action = False

    def values(
        self,
        state: State,
        obs: np.ndarray | None = None,
        layout: Layout | None = None,
    ) -> tuple[np.ndarray, bool]:
        return np.zeros(5, dtype=np.float32), False

    def choose(
        self,
        state: State,
        epsilon: float = 1.0,
        rng: random.Random | None = None,
        *,
        obs: np.ndarray | None = None,
        layout: Layout | None = None,
    ) -> Decision:
        if rng is None:
            rng = random.Random(0)
        act = Action(rng.randrange(5))
        return Decision(
            action=act,
            q_values=(0.0, 0.0, 0.0, 0.0, 0.0),
            greedy_actions=(Action.NORTH, Action.EAST, Action.SOUTH, Action.WEST, Action.WAIT),
            explored=True,
            epsilon=1.0,
            is_unknown_state=False,
        )

    def learn(
        self,
        sample: TransitionSample,
        next_action: Action | None = None,
    ) -> LearnDiagnostics:
        return LearnDiagnostics(updated=False)


class GreedyNearestAgent(Agent):
    """Heuristic baseline: move toward nearest remaining core (Manhattan), then Exit.

    Picks a walkable neighbor minimizing Manhattan distance to the target, breaking
    ties by lowest action ID (N, E, S, W). Waits if surrounded on all 4 sides.
    Intentionally ignores pulse timing and battery recharging per Section 9.
    """

    algorithm_name = "greedy_nearest"
    encoder_version = "heuristic-v1"
    is_tabular = False
    requires_next_action = False

    def __init__(self, layout: Layout | None = None) -> None:
        self._layout = layout

    def _target_for(self, layout: Layout, state: State) -> tuple[int, int]:
        candidates: list[tuple[int, int]] = []
        if not state.has_a:
            candidates.append(layout.core_a_pos)
        if not state.has_b:
            candidates.append(layout.core_b_pos)
        if not candidates:
            return layout.exit_pos
        if len(candidates) == 1:
            return candidates[0]
        # Nearest core by Manhattan distance; tie-break Core A before Core B.
        d_a = abs(state.x - candidates[0][0]) + abs(state.y - candidates[0][1])
        d_b = abs(state.x - candidates[1][0]) + abs(state.y - candidates[1][1])
        return candidates[0] if d_a <= d_b else candidates[1]

    def values(
        self,
        state: State,
        obs: np.ndarray | None = None,
        layout: Layout | None = None,
    ) -> tuple[np.ndarray, bool]:
        lay = layout or self._layout
        if lay is None:
            raise ValueError("GreedyNearestAgent requires a layout")
        tx, ty = self._target_for(lay, state)
        scores = np.full(5, -1e6, dtype=np.float32)
        has_free_neighbor = False
        for act_id in range(4):
            dx, dy = Action(act_id).delta
            nx, ny = state.x + dx, state.y + dy
            if lay.is_walkable(nx, ny):
                has_free_neighbor = True
                dist = abs(nx - tx) + abs(ny - ty)
                scores[act_id] = float(-dist)
        if not has_free_neighbor:
            scores[int(Action.WAIT)] = 0.0
        else:
            scores[int(Action.WAIT)] = -1e5
        return scores, False

    def choose(
        self,
        state: State,
        epsilon: float = 0.0,
        rng: random.Random | None = None,
        *,
        obs: np.ndarray | None = None,
        layout: Layout | None = None,
    ) -> Decision:
        q_vals, _ = self.values(state, obs=obs, layout=layout)
        vals = tuple(float(v) for v in q_vals)
        best_v = max(vals)
        greedy = tuple(Action(i) for i, v in enumerate(vals) if v == best_v)
        return Decision(
            action=greedy[0],
            q_values=vals,
            greedy_actions=greedy,
            explored=False,
            epsilon=0.0,
            is_unknown_state=False,
        )

    def learn(
        self,
        sample: TransitionSample,
        next_action: Action | None = None,
    ) -> LearnDiagnostics:
        return LearnDiagnostics(updated=False)
