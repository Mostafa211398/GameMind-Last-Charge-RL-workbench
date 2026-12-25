"""Single authoritative pure transition function and reward accounting for station-v1."""

from __future__ import annotations

from gamemind.domain.state import (
    ALL_CORES_MASK,
    CORE_A_BIT,
    CORE_B_BIT,
    HORIZON,
    MAX_BATTERY,
    PULSE_DAMAGE,
    PULSE_PERIOD,
    PULSE_REMAINDER,
    Action,
    EventKind,
    Layout,
    Outcome,
    State,
    StepEvent,
    StepResult,
)

# Reward accounting in integer tenths to eliminate floating-point drift.
REWARD_STEP_TENTHS = -1
REWARD_BUMP_TENTHS = -4
REWARD_PULSE_TENTHS = -10
REWARD_CORE_TENTHS = 30
REWARD_WIN_TENTHS = 120
REWARD_FAIL_TENTHS = -60


class InvalidTransitionError(ValueError):
    """Base error raised when a requested transition violates ruleset contracts."""


class InvalidActionError(InvalidTransitionError):
    """Raised when an action ID is outside the fixed five-action space."""


class TerminalStateError(InvalidTransitionError):
    """Raised when attempting to step an already terminal state."""


def is_pulse_active(turn_number: int) -> bool:
    """Return True if pulse floors fire on completed turn `turn_number` (2, 5, 8, ...)."""
    return turn_number > 0 and (turn_number % PULSE_PERIOD) == PULSE_REMAINDER


def initial_state(layout: Layout) -> State:
    """Produce a clean reset state at S with full battery, empty inventory, turn 0."""
    sx, sy = layout.start_pos
    return State(x=sx, y=sy, battery=MAX_BATTERY, core_mask=0, turns_used=0)


def outcome_of(layout: Layout, state: State) -> Outcome:
    """Evaluate mission status for a state following exact station-v1 precedence."""
    tile = layout.tile_at(state.x, state.y)
    if tile == "E" and state.core_mask == ALL_CORES_MASK:
        return Outcome.WIN
    if state.battery <= 0:
        return Outcome.BATTERY_EMPTY
    if state.turns_used >= HORIZON:
        return Outcome.DEADLINE_EXPIRED
    return Outcome.ONGOING


def validate_action(action: int | Action) -> Action:
    """Validate and coerce an action into the fixed Action enum."""
    if isinstance(action, bool):
        raise InvalidActionError(f"Boolean is not a valid action ID: {action!r}")
    if isinstance(action, Action):
        return action
    if isinstance(action, int) and 0 <= action <= 4:
        return Action(action)
    raise InvalidActionError(f"Action ID must be an integer in 0..4, got {action!r}")


def transition(
    layout: Layout,
    state: State,
    action: int | Action,
    *,
    allow_recharge: bool = True,
    record_events: bool = True,
) -> StepResult:
    """Authoritative pure transition for station-v1.

    All interactive modes, RL agents, map validators, solvers, and replay
    checkers must call this function. Never mutates inputs.
    """
    act = validate_action(action)
    current_outcome = outcome_of(layout, state)
    if current_outcome.is_terminal:
        raise TerminalStateError(
            f"Cannot apply action {act.label} after terminal outcome {current_outcome.value}"
        )

    events: list[StepEvent] = []
    reward_tenths = REWARD_STEP_TENTHS
    next_turn = state.turns_used + 1
    energy = state.battery - 1
    core_mask = state.core_mask

    if record_events:
        events.append(
            StepEvent(
                kind=EventKind.STEP_COST,
                reward_tenths=REWARD_STEP_TENTHS,
                message=f"Turn {next_turn}: {act.label} (-1 charge, -0.1 score)",
            )
        )

    # 2. Resolve destination
    bumped = False
    x, y = state.x, state.y
    if act is Action.WAIT:
        if record_events:
            events.append(
                StepEvent(
                    kind=EventKind.WAIT,
                    reward_tenths=0,
                    message=f"Waited at ({x}, {y})",
                )
            )
    else:
        dx, dy = act.delta
        nx, ny = x + dx, y + dy
        if layout.is_walkable(nx, ny):
            x, y = nx, ny
            if record_events:
                events.append(
                    StepEvent(
                        kind=EventKind.MOVE,
                        reward_tenths=0,
                        message=f"Moved {act.label} to ({x}, {y})",
                    )
                )
        else:
            bumped = True
            reward_tenths += REWARD_BUMP_TENTHS
            if record_events:
                events.append(
                    StepEvent(
                        kind=EventKind.BUMP,
                        reward_tenths=REWARD_BUMP_TENTHS,
                        message=f"Blocked moving {act.label} from ({x}, {y}) (-0.4 score)",
                    )
                )

    # 3. Check final tile (mutually exclusive tile symbols)
    tile = layout.tile_at(x, y)
    pulse_hit = False
    recharged = False
    picked_core: str | None = None

    if tile == "P" and is_pulse_active(next_turn):
        pulse_hit = True
        energy = max(0, energy - PULSE_DAMAGE)
        reward_tenths += REWARD_PULSE_TENTHS
        if record_events:
            events.append(
                StepEvent(
                    kind=EventKind.PULSE_HIT,
                    reward_tenths=REWARD_PULSE_TENTHS,
                    message=(
                        f"Electrical pulse fired on turn {next_turn}! "
                        f"-{PULSE_DAMAGE} charge, -1.0 score"
                    ),
                )
            )
    elif tile == "C" and allow_recharge and (x, y) != (state.x, state.y):
        recharged = True
        energy = MAX_BATTERY
        if record_events:
            events.append(
                StepEvent(
                    kind=EventKind.RECHARGE,
                    reward_tenths=0,
                    message=f"Entered charger at ({x}, {y}): battery refilled to {MAX_BATTERY}/{MAX_BATTERY}",
                )
            )
    elif tile == "A" and not (core_mask & CORE_A_BIT):
        core_mask |= CORE_A_BIT
        picked_core = "A"
        reward_tenths += REWARD_CORE_TENTHS
        if record_events:
            events.append(
                StepEvent(
                    kind=EventKind.PICKUP_A,
                    reward_tenths=REWARD_CORE_TENTHS,
                    message="Collected Memory Core A (+3.0 score)",
                )
            )
    elif tile == "B" and not (core_mask & CORE_B_BIT):
        core_mask |= CORE_B_BIT
        picked_core = "B"
        reward_tenths += REWARD_CORE_TENTHS
        if record_events:
            events.append(
                StepEvent(
                    kind=EventKind.PICKUP_B,
                    reward_tenths=REWARD_CORE_TENTHS,
                    message="Collected Memory Core B (+3.0 score)",
                )
            )
    elif tile == "E" and core_mask != ALL_CORES_MASK:
        if record_events:
            missing = []
            if not (core_mask & CORE_A_BIT):
                missing.append("A")
            if not (core_mask & CORE_B_BIT):
                missing.append("B")
            events.append(
                StepEvent(
                    kind=EventKind.LOCKED_EXIT,
                    reward_tenths=0,
                    message=f"Exit locked — missing Core {' & '.join(missing)}",
                )
            )

    # 4. Resolve terminal outcome in exact precedence: Win -> Battery -> Deadline -> Ongoing
    if tile == "E" and core_mask == ALL_CORES_MASK:
        outcome = Outcome.WIN
        reward_tenths += REWARD_WIN_TENTHS
        if record_events:
            events.append(
                StepEvent(
                    kind=EventKind.EXTRACT_WIN,
                    reward_tenths=REWARD_WIN_TENTHS,
                    message=f"Extracted with both cores on turn {next_turn}! (+12.0 score)",
                )
            )
    elif energy == 0:
        outcome = Outcome.BATTERY_EMPTY
        reward_tenths += REWARD_FAIL_TENTHS
        if record_events:
            events.append(
                StepEvent(
                    kind=EventKind.BATTERY_FAILURE,
                    reward_tenths=REWARD_FAIL_TENTHS,
                    message="Battery depleted (-6.0 score)",
                )
            )
    elif next_turn == HORIZON:
        outcome = Outcome.DEADLINE_EXPIRED
        reward_tenths += REWARD_FAIL_TENTHS
        if record_events:
            events.append(
                StepEvent(
                    kind=EventKind.DEADLINE_FAILURE,
                    reward_tenths=REWARD_FAIL_TENTHS,
                    message=f"Mission deadline reached at turn {HORIZON} (-6.0 score)",
                )
            )
    else:
        outcome = Outcome.ONGOING

    next_state = State(
        x=x,
        y=y,
        battery=energy,
        core_mask=core_mask,
        turns_used=next_turn,
    )
    return StepResult(
        prev_state=state,
        action=act,
        next_state=next_state,
        reward_tenths=reward_tenths,
        outcome=outcome,
        events=tuple(events),
        bumped=bumped,
        pulse_hit=pulse_hit,
        recharged=recharged,
        picked_core=picked_core,
    )


def simulate_actions(
    layout: Layout,
    actions: list[Action] | tuple[Action, ...] | str,
) -> tuple[list[StepResult], int, Outcome]:
    """Replay an action sequence from initial_state(layout)."""
    from gamemind.domain.state import action_from_letter

    seq: list[Action] = (
        [action_from_letter(ch) for ch in actions]
        if isinstance(actions, str)
        else [validate_action(a) for a in actions]
    )
    state = initial_state(layout)
    steps: list[StepResult] = []
    total_tenths = 0
    outcome = Outcome.ONGOING
    for act in seq:
        res = transition(layout, state, act)
        steps.append(res)
        total_tenths += res.reward_tenths
        state = res.next_state
        outcome = res.outcome
        if outcome.is_terminal:
            break
    return steps, total_tenths, outcome
