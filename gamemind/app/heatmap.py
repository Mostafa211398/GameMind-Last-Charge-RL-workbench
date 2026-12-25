"""Pure, cached Q-value heatmap computation over frozen game variables (Section 8)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from gamemind.agents.base import Agent
from gamemind.agents.dqn import DQNAgent
from gamemind.domain.state import (
    ALL_CORES_MASK,
    BOARD_HEIGHT,
    BOARD_WIDTH,
    CORE_A_BIT,
    CORE_B_BIT,
    Action,
    Layout,
    State,
)

HeatmapMode = Literal["best", "action"]


@dataclass(frozen=True)
class HeatmapData:
    """Immutable computed 7x7 Q-value grid for a frozen (layout, battery, cores, turn, model)."""

    layout_id: str
    model_revision: str
    battery: int
    core_mask: int
    turns_used: int
    mode: HeatmapMode
    selected_action: Action | None
    values: np.ndarray          # (7, 7) float64; NaN for walls / impossible / unseen
    best_actions: np.ndarray    # (7, 7) int; -1 when N/A
    cell_status: tuple[tuple[str, ...], ...]  # "valid" | "wall" | "impossible" | "unseen"
    visit_counts: np.ndarray | None           # (7, 7) int for tabular, None for DQN
    vmin: float
    vmax: float
    is_dqn: bool
    has_valid_cells: bool
    all_values_equal: bool

    @property
    def header_summary(self) -> str:
        cores = []
        if self.core_mask & CORE_A_BIT:
            cores.append("A")
        if self.core_mask & CORE_B_BIT:
            cores.append("B")
        inv_str = "+".join(cores) if cores else "None"
        mode_str = (
            "Best max_a Q(s,a)"
            if self.mode == "best"
            else f"Action: {self.selected_action.label if self.selected_action is not None else '?'}"
        )
        kind = "DQN prediction" if self.is_dqn else "Tabular estimate"
        return (
            f"HYPOTHETICAL ({kind}) | {mode_str} | "
            f"Bat={self.battery}/10 Cores={inv_str} Turn={self.turns_used}"
        )


def is_impossible_hypothetical_cell(layout: Layout, x: int, y: int, core_mask: int) -> bool:
    """Exclude cells that cannot legally host the robot under `core_mask` (Section 8)."""
    tile = layout.tile_at(x, y)
    if tile == "A" and not (core_mask & CORE_A_BIT):
        return True
    if tile == "B" and not (core_mask & CORE_B_BIT):
        return True
    if tile == "E" and core_mask == ALL_CORES_MASK:
        return True
    return False


def compute_heatmap(
    agent: Agent,
    layout: Layout,
    *,
    battery: int,
    core_mask: int,
    turns_used: int,
    model_revision: str,
    mode: HeatmapMode = "best",
    selected_action: Action | None = None,
) -> HeatmapData:
    """Compute a 7x7 hypothetical Q-value heatmap without mutating `agent`."""
    if mode == "action" and selected_action is None:
        selected_action = Action.NORTH

    values = np.full((BOARD_HEIGHT, BOARD_WIDTH), np.nan, dtype=np.float64)
    best_actions = np.full((BOARD_HEIGHT, BOARD_WIDTH), -1, dtype=np.int32)
    status_grid = [["wall" for _ in range(BOARD_WIDTH)] for _ in range(BOARD_HEIGHT)]
    visit_counts = (
        np.zeros((BOARD_HEIGHT, BOARD_WIDTH), dtype=np.int64)
        if agent.is_tabular
        else None
    )

    candidates: list[State] = []
    candidate_coords: list[tuple[int, int]] = []

    for y in range(BOARD_HEIGHT):
        for x in range(BOARD_WIDTH):
            tile = layout.tile_at(x, y)
            if tile == "#":
                status_grid[y][x] = "wall"
            elif is_impossible_hypothetical_cell(layout, x, y, core_mask):
                status_grid[y][x] = "impossible"
            else:
                st = State(
                    x=x,
                    y=y,
                    battery=battery,
                    core_mask=core_mask,
                    turns_used=turns_used,
                )
                candidates.append(st)
                candidate_coords.append((x, y))

    if candidates:
        q_batch, unknown_mask = agent.values_batch(candidates, layout=layout)
        for idx, (x, y) in enumerate(candidate_coords):
            if agent.is_tabular and visit_counts is not None:
                vc = agent.visit_count(candidates[idx])
                visit_counts[y, x] = vc if vc is not None else 0

            if bool(unknown_mask[idx]):
                status_grid[y][x] = "unseen"
                continue

            status_grid[y][x] = "valid"
            row_q = q_batch[idx]
            if mode == "best":
                best_v = float(np.max(row_q))
                # Deterministic tie-breaking by lowest action ID
                best_a = int(np.argmax(row_q))
                values[y, x] = best_v
                best_actions[y, x] = best_a
            else:
                assert selected_action is not None
                values[y, x] = float(row_q[int(selected_action)])
                best_actions[y, x] = int(selected_action)

    finite_vals = values[np.isfinite(values)]
    has_valid = finite_vals.size > 0
    if has_valid:
        vmin = float(np.min(finite_vals))
        vmax = float(np.max(finite_vals))
        all_equal = abs(vmax - vmin) < 1e-9
    else:
        vmin, vmax, all_equal = 0.0, 0.0, True

    return HeatmapData(
        layout_id=layout.layout_id,
        model_revision=model_revision,
        battery=battery,
        core_mask=core_mask,
        turns_used=turns_used,
        mode=mode,
        selected_action=selected_action,
        values=values,
        best_actions=best_actions,
        cell_status=tuple(tuple(row) for row in status_grid),
        visit_counts=visit_counts,
        vmin=vmin,
        vmax=vmax,
        is_dqn=isinstance(agent, DQNAgent),
        has_valid_cells=has_valid,
        all_values_equal=all_equal,
    )


class HeatmapCache:
    """LRU-bounded cache keyed by (model_revision, layout_hash, frozen state vars, mode)."""

    def __init__(self, max_entries: int = 128) -> None:
        self._max_entries = max_entries
        self._cache: dict[tuple[object, ...], HeatmapData] = {}
        self._order: list[tuple[object, ...]] = []

    def get_or_compute(
        self,
        agent: Agent,
        layout: Layout,
        *,
        battery: int,
        core_mask: int,
        turns_used: int,
        model_revision: str,
        mode: HeatmapMode = "best",
        selected_action: Action | None = None,
    ) -> HeatmapData:
        key = (
            model_revision,
            layout.content_hash,
            battery,
            core_mask,
            turns_used,
            mode,
            int(selected_action) if selected_action is not None else -1,
        )
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        data = compute_heatmap(
            agent,
            layout,
            battery=battery,
            core_mask=core_mask,
            turns_used=turns_used,
            model_revision=model_revision,
            mode=mode,
            selected_action=selected_action,
        )
        self._cache[key] = data
        self._order.append(key)
        if len(self._order) > self._max_entries:
            oldest = self._order.pop(0)
            self._cache.pop(oldest, None)
        return data

    def clear(self) -> None:
        self._cache.clear()
        self._order.clear()
