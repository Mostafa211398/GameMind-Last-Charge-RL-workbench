"""Automated tests T01-T06: station-v1 game rules, rewards, terminal order, and Gym adapter."""

from __future__ import annotations

from pathlib import Path

import pytest

from gamemind.domain.environment import GameMindEnv
from gamemind.domain.rules import (
    InvalidActionError,
    TerminalStateError,
    initial_state,
    simulate_actions,
    transition,
)
from gamemind.domain.solver import solve
from gamemind.domain.state import Action, Layout, Outcome, State

RELAY_STATION = Layout.from_json_file(Path("maps/relay_station.json"))


def test_t01_reset_and_replay_all_five_relay_station_fixtures() -> None:
    """T01: Run all five Relay Station examples from Section 3 twice and verify exact match."""
    sol = solve(RELAY_STATION)
    assert sol is not None
    assert len(sol) == 14

    fixtures = [
        ("ENNSSEEEENNSSE", Outcome.WIN, 166, (6, 3), 3, 3),
        ("ENNEEEE", Outcome.BATTERY_EMPTY, -17, (5, 1), 0, 3),
        ("ENNEESSEENNSSE", Outcome.WIN, 156, (6, 3), 3, 3),
        ("EEEEEE", Outcome.ONGOING, -6, (6, 3), 4, 0),  # Wait: check battery on EEEEEE!
        ("WWWWWWWWWW", Outcome.BATTERY_EMPTY, -110, (0, 3), 0, 0),
    ]
    # Note on EEEEEE: S(0,3)->(1,3)[9]->(2,3)[8]->C(3,3)[refill->10]->(4,3)[9]->(5,3)[8]->E(6,3)[7]!
    fixtures[3] = ("EEEEEE", Outcome.ONGOING, -6, (6, 3), 7, 0)

    for path, exp_outcome, exp_tenths, exp_pos, exp_bat, exp_mask in fixtures:
        run1 = simulate_actions(RELAY_STATION, path)
        run2 = simulate_actions(RELAY_STATION, path)
        for steps, total_tenths, outcome in (run1, run2):
            assert outcome is exp_outcome
            assert total_tenths == exp_tenths
            final = steps[-1].next_state
            assert (final.x, final.y) == exp_pos
            assert final.battery == exp_bat
            assert final.core_mask == exp_mask
        assert [s.next_state for s in run1[0]] == [s.next_state for s in run2[0]]

    # Also verify exact Table 3 intermediate snapshots on the 14-turn winning path
    steps, _, _ = simulate_actions(RELAY_STATION, "ENNSSEEEENNSSE")
    assert steps[2].next_state == State(1, 1, 7, 1, 3)
    assert sum(s.reward_tenths for s in steps[:3]) == 27
    assert steps[6].next_state == State(3, 3, 10, 1, 7)
    assert sum(s.reward_tenths for s in steps[:7]) == 23
    assert steps[10].next_state == State(5, 1, 6, 3, 11)
    assert sum(s.reward_tenths for s in steps[:11]) == 49
    assert steps[13].next_state == State(6, 3, 3, 3, 14)
    assert sum(s.reward_tenths for s in steps[:14]) == 166


def test_t02_terminal_order_win_over_battery_and_battery_over_deadline() -> None:
    """T02: Win beats battery & deadline; battery beats deadline with single penalty."""
    # Position (5, 3) is one step west of E (6, 3).
    state_with_cores = State(x=5, y=3, battery=1, core_mask=3, turns_used=31)
    win_res = transition(RELAY_STATION, state_with_cores, Action.EAST)
    assert win_res.outcome is Outcome.WIN
    assert win_res.next_state.battery == 0
    assert win_res.next_state.turns_used == 32
    assert win_res.reward_tenths == 119  # -1 step + 120 win

    # Repeat without both cores: battery hits 0 AND turn hits 32 -> battery failure once.
    state_missing_core = State(x=5, y=3, battery=1, core_mask=1, turns_used=31)
    fail_res = transition(RELAY_STATION, state_missing_core, Action.EAST)
    assert fail_res.outcome is Outcome.BATTERY_EMPTY
    assert fail_res.reward_tenths == -61  # -1 step - 60 fail once (NOT -121!)

    # Terminal state rejects further actions without mutating.
    with pytest.raises(TerminalStateError):
        transition(RELAY_STATION, win_res.next_state, Action.WAIT)


def test_t03_hazard_pulse_timing() -> None:
    """T03: Enter, wait on, and leave a pulse tile around turns 2 and 5."""
    # Custom open board with P right next to S at (1, 3)
    lay = Layout(
        rows=(
            ".......",
            ".A...B.",
            ".......",
            "SP.C..E",
            ".......",
            ".......",
            ".......",
        ),
        layout_id="pulse-test",
    )
    s0 = initial_state(lay)
    # Turn 1: enter P -> turn 1 not active (no pulse hit)
    r1 = transition(lay, s0, Action.EAST)
    assert r1.next_state == State(1, 3, 9, 0, 1)
    assert not r1.pulse_hit
    assert r1.reward_tenths == -1

    # Turn 2: wait on P -> turn 2 IS active! (-1 move, -3 pulse => bat 5; reward -11 tenths)
    r2 = transition(lay, r1.next_state, Action.WAIT)
    assert r2.pulse_hit
    assert r2.next_state == State(1, 3, 5, 0, 2)
    assert r2.reward_tenths == -11

    # Turn 3: leave P to S -> not active, not on P
    r3 = transition(lay, r2.next_state, Action.WEST)
    assert not r3.pulse_hit
    assert r3.next_state == State(0, 3, 4, 0, 3)

    # Turn 4: enter P -> turn 4 not active
    r4 = transition(lay, r3.next_state, Action.EAST)
    assert not r4.pulse_hit
    assert r4.next_state == State(1, 3, 3, 0, 4)

    # Turn 5: leave P BEFORE pulse fires -> avoids pulse!
    r5 = transition(lay, r4.next_state, Action.WEST)
    assert not r5.pulse_hit
    assert r5.next_state == State(0, 3, 2, 0, 5)
    assert r5.reward_tenths == -1


def test_t04_charging_rules_and_no_wait_or_bump_refill() -> None:
    """T04: Enter C with 1 charge, wait there, leave, and re-enter -> 10, 9, 8, 10."""
    # On Relay Station, C is at (3, 3), walkable neighbor at (2, 3), wall at (3, 2)? No, (3, 2) is '.'.
    # Let's check Relay Station row 2: '#.#.#.#' -> (3, 2) is '.', (2, 2) is '#', (4, 2) is '#'.
    s_before = State(x=2, y=3, battery=1, core_mask=0, turns_used=5)

    r1 = transition(RELAY_STATION, s_before, Action.EAST)  # enter C on last charge -> 10
    assert r1.recharged
    assert r1.next_state.battery == 10
    assert r1.outcome is Outcome.ONGOING

    r2 = transition(RELAY_STATION, r1.next_state, Action.WAIT)  # wait on C -> 9 (no refill)
    assert not r2.recharged
    assert r2.next_state.battery == 9

    r3 = transition(RELAY_STATION, r2.next_state, Action.WEST)  # leave C -> 8
    assert not r3.recharged
    assert r3.next_state.battery == 8

    r4 = transition(RELAY_STATION, r3.next_state, Action.EAST)  # re-enter C -> 10
    assert r4.recharged
    assert r4.next_state.battery == 10

    # Also test bumping a wall while standing on C gives no refill
    bump_lay = Layout(
        rows=(
            ".......",
            ".A...B.",
            "...#...",
            "S..C..E",
            ".......",
            ".......",
            ".......",
        ),
        layout_id="bump-c-test",
    )
    on_c = State(x=3, y=3, battery=5, core_mask=0, turns_used=3)
    rb = transition(bump_lay, on_c, Action.NORTH)
    assert rb.bumped
    assert not rb.recharged
    assert rb.next_state.battery == 4
    assert rb.reward_tenths == -5


def test_t05_no_score_farming() -> None:
    """T05: Revisiting core, charger, or locked exit yields zero extra reward and no early win."""
    # Collect A at (1,1) -> move away -> re-enter A
    steps, total, outcome = simulate_actions(RELAY_STATION, "ENNNS")
    assert outcome is Outcome.ONGOING
    assert steps[2].picked_core == "A"
    assert steps[2].reward_tenths == 29  # -1 + 30
    assert steps[4].picked_core is None
    assert steps[4].reward_tenths == -1  # no duplicate core reward

    # Traverse charger repeatedly: zero extra reward
    c_steps, _, _ = simulate_actions(RELAY_STATION, "EEEWEWE")
    for s in c_steps:
        if s.recharged:
            assert s.reward_tenths == -1

    # Reach locked E without cores: zero extra reward, stays ongoing
    e_steps, e_total, e_out = simulate_actions(RELAY_STATION, "EEEEEE")
    assert e_out is Outcome.ONGOING
    assert e_total == -6
    assert any(ev.kind.value == "locked_exit" for ev in e_steps[-1].events)


def test_t06_deadline_terminal_and_gym_adapter() -> None:
    """T06: Start at turn 31 with enough charge away from E and Wait -> timeout, -6.1, terminal."""
    s31 = State(x=0, y=3, battery=8, core_mask=3, turns_used=31)
    res = transition(RELAY_STATION, s31, Action.WAIT)
    assert res.outcome is Outcome.DEADLINE_EXPIRED
    assert res.reward_tenths == -61
    assert res.reward == pytest.approx(-6.1)
    assert res.terminated

    # Verify Gymnasium adapter treats deadline as terminated=True, truncated=False
    env = GameMindEnv(layout=RELAY_STATION)
    obs, info = env.reset()
    assert obs.shape == (348,)
    assert info["map_id"] == "relay-station"
    env.restore_state(RELAY_STATION, s31, score_tenths=0)
    _, reward, terminated, truncated, step_info = env.step(int(Action.WAIT))
    assert reward == pytest.approx(-6.1)
    assert terminated is True
    assert truncated is False
    assert step_info["outcome"] is Outcome.DEADLINE_EXPIRED

    with pytest.raises(InvalidActionError):
        transition(RELAY_STATION, initial_state(RELAY_STATION), 99)
