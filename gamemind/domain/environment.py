"""Gymnasium-compatible environment adapter wrapping the authoritative station-v1 rules."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from gamemind.agents.encoders import DQN_OBS_DIM, LayoutDQNEncoder
from gamemind.domain.generator import generate_layout
from gamemind.domain.rules import initial_state, outcome_of, transition
from gamemind.domain.state import Layout, Outcome, State, StepResult


class GameMindEnv(gym.Env[np.ndarray, int]):
    """Single-robot station-v1 Gymnasium environment.

    Uses the exact same authoritative `transition` function as interactive play,
    replays, and the BFS validator. In-game deadline expiry is treated as
    `terminated=True` (`truncated=False`) per Section 7 terminal semantics.
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        layout: Layout | None = None,
        *,
        difficulty: str = "Standard",
        default_seed: int = 1,
    ) -> None:
        super().__init__()
        self.action_space = spaces.Discrete(5)
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(DQN_OBS_DIM,),
            dtype=np.float32,
        )
        self._difficulty = difficulty
        self._default_seed = default_seed
        self._layout: Layout | None = layout
        self._encoder: LayoutDQNEncoder | None = (
            LayoutDQNEncoder(layout) if layout is not None else None
        )
        self._state: State | None = None
        self._score_tenths: int = 0
        self._outcome: Outcome = Outcome.ONGOING

    @property
    def layout(self) -> Layout:
        if self._layout is None:
            raise RuntimeError("Environment must be reset before accessing layout")
        return self._layout

    @property
    def state(self) -> State:
        if self._state is None:
            raise RuntimeError("Environment must be reset before accessing state")
        return self._state

    @property
    def encoder(self) -> LayoutDQNEncoder:
        if self._encoder is None:
            raise RuntimeError("Environment must be reset before accessing encoder")
        return self._encoder

    @property
    def score_tenths(self) -> int:
        return self._score_tenths

    @property
    def outcome(self) -> Outcome:
        return self._outcome

    def restore_state(self, layout: Layout, state: State, score_tenths: int = 0) -> None:
        """Restore exact mid-episode environment state for deterministic resume."""
        self._layout = layout
        self._encoder = LayoutDQNEncoder(layout)
        self._state = state
        self._score_tenths = int(score_tenths)
        self._outcome = outcome_of(layout, state)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        opts = options or {}

        if "layout" in opts and opts["layout"] is not None:
            new_layout = opts["layout"]
            if not isinstance(new_layout, Layout):
                raise TypeError("options['layout'] must be a Layout instance")
            self._layout = new_layout
            self._encoder = LayoutDQNEncoder(new_layout)
        elif "generate" in opts and opts["generate"]:
            diff = str(opts.get("difficulty", self._difficulty))
            map_seed = seed if seed is not None else self._default_seed
            gen = generate_layout(diff, int(map_seed))
            self._layout = gen.layout
            self._encoder = LayoutDQNEncoder(gen.layout)
        elif self._layout is None:
            map_seed = seed if seed is not None else self._default_seed
            gen = generate_layout(self._difficulty, int(map_seed))
            self._layout = gen.layout
            self._encoder = LayoutDQNEncoder(gen.layout)

        assert self._layout is not None and self._encoder is not None
        self._state = initial_state(self._layout)
        self._score_tenths = 0
        self._outcome = Outcome.ONGOING
        obs = self._encoder.encode(self._state)
        info = {
            "map_id": self._layout.layout_id,
            "layout": self._layout,
            "state": self._state,
            "outcome": self._outcome,
            "score_tenths": self._score_tenths,
        }
        return obs, info

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._layout is None or self._state is None or self._encoder is None:
            raise RuntimeError("Environment must be reset before calling step()")

        result: StepResult = transition(self._layout, self._state, int(action))
        self._state = result.next_state
        self._score_tenths += result.reward_tenths
        self._outcome = result.outcome

        obs = self._encoder.encode(self._state)
        info = {
            "map_id": self._layout.layout_id,
            "state": self._state,
            "prev_state": result.prev_state,
            "step_result": result,
            "outcome": result.outcome,
            "events": result.events,
            "reward_tenths": result.reward_tenths,
            "score_tenths": self._score_tenths,
            "bumped": result.bumped,
            "pulse_hit": result.pulse_hit,
            "recharged": result.recharged,
            "picked_core": result.picked_core,
        }
        return obs, result.reward, result.terminated, False, info

    def render(self) -> str:
        if self._layout is None or self._state is None:
            return ""
        lines: list[str] = []
        for y, row in enumerate(self._layout.rows):
            chars = list(row)
            if y == self._state.y:
                chars[self._state.x] = "R"
            lines.append("".join(chars))
        return "\n".join(lines)
