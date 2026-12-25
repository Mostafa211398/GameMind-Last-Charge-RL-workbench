"""Automated tests T14 & T18: challenge race fairness, pause/invalid-action guards, and tutorial flow."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gamemind.agents.base import Agent, LearnDiagnostics, TransitionSample
from gamemind.app.sessions import ChallengeSession, PlaySession, TutorialSession
from gamemind.domain.state import Action, Layout, Outcome, State, action_from_letter

RELAY_STATION = Layout.from_json_file(Path("maps/relay_station.json"))


class ScriptedAgent(Agent):
    """Deterministic scripted controller for race fairness tests."""

    algorithm_name = "scripted"
    encoder_version = "none"
    is_tabular = True

    def __init__(self, script: str) -> None:
        self.actions = [action_from_letter(ch) for ch in script]

    def values(self, state: State, obs=None, layout=None):
        q = np.zeros(5, dtype=np.float32)
        idx = state.turns_used
        if idx < len(self.actions):
            q[int(self.actions[idx])] = 10.0
        return q, False

    def learn(self, sample: TransitionSample, next_action=None) -> LearnDiagnostics:
        return LearnDiagnostics(updated=False)


def test_t14_challenge_race_fairness_draw_and_early_finish_freeze() -> None:
    """T14: Identical scripted policies draw; finishing early freezes completed board while other continues."""
    win_script = "ENNSSEEEENNSSE"

    # 1. Identical winning play -> exact draw, hints disabled until both finish
    cs_draw = ChallengeSession(
        RELAY_STATION,
        ScriptedAgent(win_script),
        ai_label="Scripted Optimal",
        model_artifact_id="scripted-1",
    )
    assert cs_draw.hints_allowed is False
    for ch in win_script:
        assert cs_draw.hints_allowed is False
        h_res, a_res = cs_draw.apply_human_action(action_from_letter(ch))
        assert h_res is not None and a_res is not None
    assert cs_draw.both_finished is True
    assert cs_draw.hints_allowed is True
    summary = cs_draw.result_summary()
    assert summary["winner"] == "draw"
    assert summary["human"]["score_tenths"] == 166
    assert summary["ai"]["score_tenths"] == 166

    # Rematch must be labeled as practice (UC-35)
    rematch = cs_draw.rematch()
    assert rematch.is_practice is True
    assert rematch.shared_turn == 0

    # 2. Human finishes early (dies in 7 turns via shortcut), AI freezes human & continues to win!
    cs_early = ChallengeSession(
        RELAY_STATION,
        ScriptedAgent(win_script),
        ai_label="Scripted Optimal",
        model_artifact_id="scripted-1",
    )
    for ch in "ENNEEEE":
        cs_early.apply_human_action(action_from_letter(ch))
    assert cs_early.human_outcome is Outcome.BATTERY_EMPTY
    assert cs_early.ai_outcome is Outcome.ONGOING
    assert cs_early.human_finished_first is True
    frozen_human_state = cs_early.human_state
    frozen_human_steps = len(cs_early.human_steps)

    # Extra human inputs after finishing must be ignored cleanly
    h_extra, a_extra = cs_early.apply_human_action(Action.EAST)
    assert h_extra is None and a_extra is None
    assert cs_early.human_state == frozen_human_state

    # Skip AI remaining turns to completion
    rem = cs_early.skip_ai_to_completion()
    assert rem == 7
    assert cs_early.both_finished is True
    assert cs_early.human_state == frozen_human_state
    assert len(cs_early.human_steps) == frozen_human_steps
    assert cs_early.result_summary()["winner"] == "ai"

    # 3. AI finishes early (7-turn fail), human continues playing solo and wins!
    cs_ai_early = ChallengeSession(
        RELAY_STATION,
        ScriptedAgent("ENNEEEE"),
        ai_label="Scripted Shortcut",
        model_artifact_id="scripted-fail",
    )
    for ch in win_script:
        cs_ai_early.apply_human_action(action_from_letter(ch))
    assert cs_ai_early.both_finished is True
    assert len(cs_ai_early.ai_steps) == 7
    assert len(cs_ai_early.human_steps) == 14
    assert cs_ai_early.result_summary()["winner"] == "human"


def test_t18_input_handling_paused_and_invalid_action_ids() -> None:
    """T18: Paused actions and out-of-range/boolean action IDs cause zero mutation."""
    ps = PlaySession(RELAY_STATION)
    start_state = ps.state

    # Paused session ignores movement clicks/keys
    ps.paused = True
    assert ps.apply_action(Action.EAST) is None
    assert ps.state == start_state
    assert len(ps.steps) == 0

    # Unpaused out-of-range or boolean action IDs rejected without mutating state
    ps.paused = False
    assert ps.apply_action(-1) is None
    assert ps.apply_action(5) is None
    assert ps.apply_action(True) is None  # type: ignore[arg-type]
    assert ps.state == start_state
    assert len(ps.steps) == 0

    # Tutorial tracks move, wait, and core pickup cleanly (UC-02)
    tut = TutorialSession()
    tut.apply_action(Action.EAST)
    tut.apply_action(Action.WAIT)
    tut.apply_action(Action.EAST)
    assert tut.completed_objectives is True
