"""Reachability check and exact breadth-first shortest-path solver for station-v1."""

from __future__ import annotations

from collections import deque

from gamemind.domain.rules import initial_state, simulate_actions, transition
from gamemind.domain.state import ACTION_DELTAS, HORIZON, Action, Layout, Outcome, State

_CARDINAL_DELTAS = ACTION_DELTAS[:4]
_ALL_ACTIONS = (
    Action.NORTH,
    Action.EAST,
    Action.SOUTH,
    Action.WEST,
    Action.WAIT,
)


def reachable_cells(layout: Layout, start: tuple[int, int] | None = None) -> set[tuple[int, int]]:
    """Flood-fill all walkable cells reachable from `start` (defaults to S)."""
    origin = start if start is not None else layout.start_pos
    visited: set[tuple[int, int]] = {origin}
    queue: deque[tuple[int, int]] = deque([origin])
    while queue:
        x, y = queue.popleft()
        for dx, dy in _CARDINAL_DELTAS:
            nx, ny = x + dx, y + dy
            if (nx, ny) not in visited and layout.is_walkable(nx, ny):
                visited.add((nx, ny))
                queue.append((nx, ny))
    return visited


def all_required_reachable(layout: Layout) -> bool:
    """Quick topological filter: S must reach A, B, C, and E over walkable cells."""
    reached = reachable_cells(layout)
    return (
        layout.core_a_pos in reached
        and layout.core_b_pos in reached
        and layout.charger_pos in reached
        and layout.exit_pos in reached
    )


def _min_remaining_steps_lower_bound(
    x: int,
    y: int,
    core_mask: int,
    ax: int,
    ay: int,
    bx: int,
    by: int,
    ex: int,
    ey: int,
    ab_dist: int,
    ae_dist: int,
    be_dist: int,
) -> int:
    """Exact admissible Manhattan lower bound on turns needed to collect remaining cores and reach E."""
    if core_mask == 3:
        return abs(x - ex) + abs(y - ey)
    if core_mask == 1:
        return abs(x - bx) + abs(y - by) + be_dist
    if core_mask == 2:
        return abs(x - ax) + abs(y - ay) + ae_dist
    # Need both A and B
    via_a = abs(x - ax) + abs(y - ay) + ab_dist + be_dist
    via_b = abs(x - bx) + abs(y - by) + ab_dist + ae_dist
    return via_a if via_a < via_b else via_b


def solve(
    layout: Layout,
    *,
    allow_recharge: bool = True,
    max_turns: int = HORIZON,
    verify: bool = True,
) -> tuple[Action, ...] | None:
    """Compute a shortest winning action sequence using exact transition rules.

    Uses an exact admissible Manhattan + battery reachability lower bound to prune
    provably unreachable states while executing the single authoritative `transition`.
    Returns a tuple of Actions with minimal length (<= max_turns), or None if no
    valid solution exists within `max_turns`.
    """
    if max_turns <= 0 or not all_required_reachable(layout):
        return None

    ax, ay = layout.core_a_pos
    bx, by = layout.core_b_pos
    cx, cy = layout.charger_pos
    ex, ey = layout.exit_pos
    ab_dist = abs(ax - bx) + abs(ay - by)
    ae_dist = abs(ax - ex) + abs(ay - ey)
    be_dist = abs(bx - ex) + abs(by - ey)

    start = initial_state(layout)
    if start.turns_used >= max_turns:
        return None
    if (
        _min_remaining_steps_lower_bound(
            start.x, start.y, start.core_mask, ax, ay, bx, by, ex, ey, ab_dist, ae_dist, be_dist
        )
        > max_turns
    ):
        return None

    # Parent pointers keep memory small and reconstruct exact action order.
    parent: dict[State, tuple[State | None, Action | None]] = {start: (None, None)}
    queue: deque[State] = deque([start])

    while queue:
        state = queue.popleft()
        if state.turns_used >= max_turns:
            continue

        for action in _ALL_ACTIONS:
            res = transition(
                layout,
                state,
                action,
                allow_recharge=allow_recharge,
                record_events=False,
            )
            if res.outcome is Outcome.WIN:
                actions_rev: list[Action] = [action]
                cursor: State | None = state
                while cursor is not None:
                    prev_state, prev_act = parent[cursor]
                    if prev_act is not None:
                        actions_rev.append(prev_act)
                    cursor = prev_state
                solution = tuple(reversed(actions_rev))
                if verify and allow_recharge:
                    _, _, outcome = simulate_actions(layout, solution)
                    if outcome is not Outcome.WIN:
                        raise RuntimeError("Solver reconstruction failed verification")
                return solution

            if res.outcome is Outcome.ONGOING:
                nxt = res.next_state
                rem_turns = max_turns - nxt.turns_used
                if rem_turns <= 0:
                    continue
                lb = _min_remaining_steps_lower_bound(
                    nxt.x, nxt.y, nxt.core_mask, ax, ay, bx, by, ex, ey, ab_dist, ae_dist, be_dist
                )
                if lb > rem_turns:
                    continue
                if lb > nxt.battery:
                    if not allow_recharge:
                        continue
                    # Must be able to reach charger C before battery hits zero
                    if abs(nxt.x - cx) + abs(nxt.y - cy) > nxt.battery:
                        continue
                if nxt not in parent:
                    parent[nxt] = (state, action)
                    queue.append(nxt)

    return None


def min_turns_to_win(
    layout: Layout,
    *,
    allow_recharge: bool = True,
    max_turns: int = HORIZON,
) -> int | None:
    """Return shortest winning turn count, or None if unsolvable within max_turns."""
    sol = solve(layout, allow_recharge=allow_recharge, max_turns=max_turns, verify=False)
    return len(sol) if sol is not None else None


def requires_recharge(layout: Layout) -> bool:
    """Return True if the layout is solvable normally but unsolvable without recharging."""
    if solve(layout, allow_recharge=True, verify=False) is None:
        return False
    return solve(layout, allow_recharge=False, verify=False) is None
