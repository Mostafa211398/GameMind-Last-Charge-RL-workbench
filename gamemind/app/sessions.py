"""Testable headless session controllers for Play, Tutorial, Challenge, and Watch/Replay."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any
import uuid

from gamemind.agents.base import Agent, Decision
from gamemind.agents.baselines import GreedyNearestAgent, RandomAgent
from gamemind.agents.encoders import LayoutDQNEncoder
from gamemind.domain.campaign import compute_star_rating
from gamemind.domain.rules import InvalidActionError, TerminalStateError, initial_state, simulate_actions, transition
from gamemind.domain.solver import solve
from gamemind.domain.state import (
    ACTION_DELTAS,
    BOARD_HEIGHT,
    BOARD_WIDTH,
    RULESET_VERSION,
    Action,
    Layout,
    Outcome,
    State,
    StepResult,
)
from gamemind.storage.traces import (
    EpisodeTrace,
    ReplayVerification,
    TraceStep,
    challenge_rank_key,
    determine_challenge_winner,
    verify_trace_replay,
)
from gamemind.training.evaluation import evaluate_policy


@dataclass
class PlaySession:
    """Single-board human play session with pause guard, fog-of-war, ghost pace, range finder & undo."""

    layout: Layout
    gamma: float = 0.97
    practice_mode: bool = False
    fog_of_war: bool = False
    ghost_mode: str = "none"  # "none" | "bfs" | "ai"
    ghost_label: str | None = None
    ghost_states: list[State] = field(default_factory=list)
    ghost_outcome: str | None = None
    state: State = field(init=False)
    score_tenths: int = 0
    discounted_return: float = 0.0
    outcome: Outcome = Outcome.ONGOING
    paused: bool = False
    steps: list[TraceStep] = field(default_factory=list)
    event_log: list[str] = field(default_factory=list)
    last_result: StepResult | None = None
    revealed_cells: set[tuple[int, int]] = field(default_factory=set)
    trace_id: str = field(default_factory=lambda: f"play_{uuid.uuid4().hex[:8]}")

    def __post_init__(self) -> None:
        self.reset()

    def _reveal_around(self, cx: int, cy: int, radius: int = 2) -> None:
        for y in range(BOARD_HEIGHT):
            for x in range(BOARD_WIDTH):
                if abs(x - cx) + abs(y - cy) <= radius:
                    self.revealed_cells.add((x, y))

    def reset(self) -> None:
        """Reset counters, energy, cores, phase, reward, fog scan, and trace while preserving layout."""
        self.state = initial_state(self.layout)
        self.score_tenths = 0
        self.discounted_return = 0.0
        self.outcome = Outcome.ONGOING
        self.paused = False
        self.steps = []
        self.last_result = None
        self.revealed_cells = set()
        self._reveal_around(self.state.x, self.state.y)
        self.trace_id = f"play_{uuid.uuid4().hex[:8]}"
        self.event_log = [
            f"Mission {self.layout.name} ready. Collect Cores A & B, then reach Exit E."
        ]

    @property
    def score(self) -> float:
        return self.score_tenths / 10.0

    @property
    def is_live(self) -> bool:
        return not self.outcome.is_terminal

    @property
    def pulse_hits(self) -> int:
        return sum(
            1 for s in self.steps if any(ev.kind.value == "pulse_hit" for ev in s.events)
        )

    @property
    def bumps(self) -> int:
        return sum(
            1 for s in self.steps if any(ev.kind.value == "bump" for ev in s.events)
        )

    @property
    def star_rating(self) -> int:
        return compute_star_rating(
            won=(self.outcome is Outcome.WIN),
            turns_used=len(self.steps),
            min_turns=self.layout.min_turns,
            pulse_hits=self.pulse_hits,
            bumps=self.bumps,
        )

    def apply_action(self, action: int | Action) -> StepResult | None:
        """Apply one human action if live and unpaused; safely reject invalid/paused inputs (T18)."""
        if self.paused or self.outcome.is_terminal:
            return None
        try:
            res = transition(self.layout, self.state, action)
        except (InvalidActionError, TerminalStateError):
            return None

        step_idx = len(self.steps)
        self.score_tenths += res.reward_tenths
        self.discounted_return += res.reward * (self.gamma**step_idx)
        self.state = res.next_state
        self.outcome = res.outcome
        self.last_result = res
        self._reveal_around(self.state.x, self.state.y)

        self.steps.append(TraceStep.from_step_result(res))
        for ev in res.events:
            self.event_log.append(ev.message)
        if len(self.event_log) > 60:
            self.event_log = self.event_log[-60:]
        return res

    def undo(self) -> bool:
        """Step back one turn in Practice Mode, cleanly recomputing state and fog scan."""
        if not self.practice_mode or self.paused or not self.steps:
            return False
        prior_actions = [s.action for s in self.steps[:-1]]
        self.reset()
        for act in prior_actions:
            self.apply_action(act)
        self.event_log.append("Practice Undo: stepped back 1 turn.")
        return True

    def reachable_cells(self) -> tuple[list[tuple[int, int]], bool]:
        """Compute all walkable cells reachable within remaining battery (Range Finder)."""
        budget = max(0, int(self.state.battery))
        origin = (self.state.x, self.state.y)
        dist: dict[tuple[int, int], int] = {origin: 0}
        q: deque[tuple[int, int]] = deque([origin])
        while q:
            cx, cy = q.popleft()
            d = dist[(cx, cy)]
            if d >= budget:
                continue
            for dx, dy in ACTION_DELTAS[:4]:
                nx, ny = cx + dx, cy + dy
                if (nx, ny) not in dist and self.layout.is_walkable(nx, ny):
                    dist[(nx, ny)] = d + 1
                    q.append((nx, ny))
        charger_pos = self.layout.charger_pos
        can_reach_charger = charger_pos in dist and (charger_pos != origin or budget > 0)
        return sorted(dist.keys()), can_reach_charger

    def ghost_snapshot(self) -> dict[str, Any] | None:
        """Return turn-aligned Ghost Shadow state & trail for BFS Optimal or Loaded AI."""
        if self.ghost_mode == "none" or not self.ghost_states:
            return None
        turn = len(self.steps)
        idx = min(turn, len(self.ghost_states) - 1)
        g_state = self.ghost_states[idx]
        g_trail = [[s.x, s.y] for s in self.ghost_states[: idx + 1]]
        return {
            "mode": self.ghost_mode,
            "label": self.ghost_label or self.ghost_mode.upper(),
            "state": g_state.to_dict(),
            "trail": g_trail,
            "total_turns": max(0, len(self.ghost_states) - 1),
            "outcome": self.ghost_outcome or "unknown",
        }

    def practice_hint(self, agent: Agent | None) -> Decision | None:
        """Allow frozen AI suggestions only in practice mode or after termination (Section 8)."""
        if agent is None:
            return None
        if not self.practice_mode and self.is_live:
            return None
        enc = LayoutDQNEncoder(self.layout)
        obs = enc.encode(self.state) if not agent.is_tabular else None
        return agent.choose(self.state, epsilon=0.0, rng=None, obs=obs, layout=self.layout)

    def to_trace(self) -> EpisodeTrace:
        return EpisodeTrace(
            trace_id=self.trace_id,
            layout_data=self.layout.to_dict(),
            initial_state=initial_state(self.layout),
            controller_name="human",
            model_revision="human",
            ruleset=RULESET_VERSION,
            gamma=self.gamma,
            steps=list(self.steps),
            total_score_tenths=self.score_tenths,
            discounted_return=self.discounted_return,
            outcome=self.outcome,
            metadata={"practice_mode": self.practice_mode},
        )


class TutorialSession:
    """Interactive How-to-Play mini-sandbox covering move, Wait, and core pickup (UC-02)."""

    TUTORIAL_LAYOUT = Layout(
        rows=(
            ".......",
            ".......",
            "...P...",
            "S.A.C.E",
            ".......",
            "....B..",
            ".......",
        ),
        layout_id="tutorial-sandbox",
        name="How to Play — Sandbox",
        difficulty="Training",
        min_turns=8,
        description="Practice moving, waiting for pulses, collecting cores, and recharging.",
    )

    def __init__(self) -> None:
        self.play = PlaySession(self.TUTORIAL_LAYOUT, practice_mode=True)
        self.moved = False
        self.waited = False
        self.picked_core = False

    def apply_action(self, action: int | Action) -> StepResult | None:
        res = self.play.apply_action(action)
        if res is None:
            return None
        if res.action is Action.WAIT:
            self.waited = True
        else:
            self.moved = True
        if res.picked_core is not None:
            self.picked_core = True
        return res

    @property
    def completed_objectives(self) -> bool:
        return self.moved and self.waited and self.picked_core

    def checklist(self) -> list[tuple[str, bool]]:
        return [
            ("1. Move with Arrow keys or WASD", self.moved),
            ("2. Wait one turn with Space (watch pulse P countdown)", self.waited),
            ("3. Pick up a Memory Core (A or B)", self.picked_core),
        ]


class ChallengeSession:
    """Lockstep Human vs Frozen AI race on two completely independent copies of the same map (UC-32–35, T14)."""

    def __init__(
        self,
        layout: Layout,
        ai_agent: Agent,
        *,
        ai_label: str,
        model_artifact_id: str,
        is_practice: bool = False,
        gamma: float = 0.97,
    ) -> None:
        self.layout = layout
        self.ai_agent = ai_agent
        self.ai_label = ai_label
        self.model_artifact_id = model_artifact_id
        self.is_practice = is_practice
        self.gamma = gamma
        self._encoder = LayoutDQNEncoder(layout)

        self.match_id = f"match_{uuid.uuid4().hex[:8]}"
        self.paused = False
        self.human_state = initial_state(layout)
        self.ai_state = initial_state(layout)
        self.human_score_tenths = 0
        self.ai_score_tenths = 0
        self.human_disc_return = 0.0
        self.ai_disc_return = 0.0
        self.human_outcome = Outcome.ONGOING
        self.ai_outcome = Outcome.ONGOING
        self.human_steps: list[TraceStep] = []
        self.ai_steps: list[TraceStep] = []
        self.shared_turn = 0
        self.last_human_result: StepResult | None = None
        self.last_ai_result: StepResult | None = None

    @property
    def both_finished(self) -> bool:
        return self.human_outcome.is_terminal and self.ai_outcome.is_terminal

    @property
    def hints_allowed(self) -> bool:
        """Disable AI hints, future paths, and value overlays until the competitive run ends (Section 2)."""
        return self.both_finished

    @property
    def human_finished_first(self) -> bool:
        return self.human_outcome.is_terminal and not self.ai_outcome.is_terminal

    def _step_ai_once(self) -> StepResult | None:
        if self.ai_outcome.is_terminal:
            return None
        obs = self._encoder.encode(self.ai_state) if not self.ai_agent.is_tabular else None
        # AI commits from its OWN pre-turn state, never reading the human move!
        decision = self.ai_agent.choose(
            self.ai_state,
            epsilon=0.0,
            rng=None,
            obs=obs,
            layout=self.layout,
        )
        res = transition(self.layout, self.ai_state, decision.action)
        step_idx = len(self.ai_steps)
        self.ai_score_tenths += res.reward_tenths
        self.ai_disc_return += res.reward * (self.gamma**step_idx)
        self.ai_state = res.next_state
        self.ai_outcome = res.outcome
        self.last_ai_result = res
        self.ai_steps.append(
            TraceStep.from_step_result(
                res,
                q_values=decision.q_values,
                greedy_actions=tuple(int(a) for a in decision.greedy_actions),
                explored=decision.explored,
                epsilon=0.0,
                is_unknown_state=decision.is_unknown_state,
            )
        )
        return res

    def apply_human_action(
        self, action: int | Action
    ) -> tuple[StepResult | None, StepResult | None]:
        """Advance both active boards by one turn in lockstep.

        AI computes its move from its pre-turn state before any state is mutated.
        If the AI has already finished, only the human advances.
        """
        if self.paused or self.human_outcome.is_terminal:
            return None, None

        # Pre-compute AI decision independently of human action!
        ai_decision: Decision | None = None
        if not self.ai_outcome.is_terminal:
            obs = self._encoder.encode(self.ai_state) if not self.ai_agent.is_tabular else None
            ai_decision = self.ai_agent.choose(
                self.ai_state,
                epsilon=0.0,
                rng=None,
                obs=obs,
                layout=self.layout,
            )

        try:
            h_res = transition(self.layout, self.human_state, action)
        except (InvalidActionError, TerminalStateError):
            return None, None

        h_idx = len(self.human_steps)
        self.human_score_tenths += h_res.reward_tenths
        self.human_disc_return += h_res.reward * (self.gamma**h_idx)
        self.human_state = h_res.next_state
        self.human_outcome = h_res.outcome
        self.last_human_result = h_res
        self.human_steps.append(TraceStep.from_step_result(h_res))

        a_res: StepResult | None = None
        if ai_decision is not None:
            a_res = transition(self.layout, self.ai_state, ai_decision.action)
            a_idx = len(self.ai_steps)
            self.ai_score_tenths += a_res.reward_tenths
            self.ai_disc_return += a_res.reward * (self.gamma**a_idx)
            self.ai_state = a_res.next_state
            self.ai_outcome = a_res.outcome
            self.last_ai_result = a_res
            self.ai_steps.append(
                TraceStep.from_step_result(
                    a_res,
                    q_values=ai_decision.q_values,
                    greedy_actions=tuple(int(a) for a in ai_decision.greedy_actions),
                    explored=ai_decision.explored,
                    epsilon=0.0,
                    is_unknown_state=ai_decision.is_unknown_state,
                )
            )

        self.shared_turn = max(len(self.human_steps), len(self.ai_steps))
        return h_res, a_res

    def advance_ai_remaining_step(self) -> StepResult | None:
        """Advance AI by one turn after human has already finished (UC-33)."""
        if self.paused or not self.human_outcome.is_terminal or self.ai_outcome.is_terminal:
            return None
        res = self._step_ai_once()
        self.shared_turn = max(len(self.human_steps), len(self.ai_steps))
        return res

    def skip_ai_to_completion(self) -> int:
        """Fast-forward remaining AI turns to completion after human finishes (UC-33)."""
        if not self.human_outcome.is_terminal:
            return 0
        count = 0
        while not self.ai_outcome.is_terminal:
            self._step_ai_once()
            count += 1
        self.shared_turn = max(len(self.human_steps), len(self.ai_steps))
        return count

    def rematch(self) -> "ChallengeSession":
        """Create a rematch on the same map, rules, and model revision labeled as practice (UC-35)."""
        return ChallengeSession(
            layout=self.layout,
            ai_agent=self.ai_agent,
            ai_label=self.ai_label,
            model_artifact_id=self.model_artifact_id,
            is_practice=True,
            gamma=self.gamma,
        )

    def build_traces(self) -> tuple[EpisodeTrace, EpisodeTrace]:
        h_trace = EpisodeTrace(
            trace_id=f"{self.match_id}_human",
            layout_data=self.layout.to_dict(),
            initial_state=initial_state(self.layout),
            controller_name="human",
            model_revision="human",
            ruleset=RULESET_VERSION,
            gamma=self.gamma,
            steps=list(self.human_steps),
            total_score_tenths=self.human_score_tenths,
            discounted_return=self.human_disc_return,
            outcome=self.human_outcome,
            metadata={"match_id": self.match_id, "is_practice": self.is_practice},
        )
        a_trace = EpisodeTrace(
            trace_id=f"{self.match_id}_ai",
            layout_data=self.layout.to_dict(),
            initial_state=initial_state(self.layout),
            controller_name=self.ai_label,
            model_revision=self.model_artifact_id,
            ruleset=RULESET_VERSION,
            gamma=self.gamma,
            steps=list(self.ai_steps),
            total_score_tenths=self.ai_score_tenths,
            discounted_return=self.ai_disc_return,
            outcome=self.ai_outcome,
            metadata={"match_id": self.match_id, "is_practice": self.is_practice},
        )
        return h_trace, a_trace

    def result_summary(self) -> dict[str, Any]:
        h_trace, a_trace = self.build_traces()
        h_sum = h_trace.summary()
        a_sum = a_trace.summary()
        winner = determine_challenge_winner(h_sum, a_sum) if self.both_finished else "ongoing"
        return {
            "match_id": self.match_id,
            "winner": winner,
            "is_practice": self.is_practice,
            "human": h_sum,
            "ai": a_sum,
        }


class WatchSession:
    """Inspect a frozen policy live or scrub any saved EpisodeTrace step-by-step (UC-28–31, UC-36)."""

    def __init__(
        self,
        trace: EpisodeTrace,
        *,
        agent: Agent | None = None,
        model_revision: str | None = None,
    ) -> None:
        self.trace = trace
        self.agent = agent
        self.model_revision = model_revision or trace.model_revision
        self.verification: ReplayVerification = verify_trace_replay(trace)
        self.layout: Layout | None = trace.layout_or_none()
        self.cursor: int = 0  # 0 = initial state (before step 0); len(steps) = terminal state
        self.playing: bool = False
        self.speed_steps_per_sec: float = 2.0
        self._accum_time: float = 0.0

    @property
    def total_steps(self) -> int:
        return len(self.trace.steps)

    @property
    def at_end(self) -> bool:
        return self.cursor >= self.total_steps

    @property
    def current_state(self) -> State:
        if self.cursor <= 0:
            return self.trace.initial_state
        idx = min(self.cursor, self.total_steps) - 1
        return self.trace.steps[idx].next_state

    @property
    def inspected_step(self) -> TraceStep | None:
        """Return the step originating from `current_state` (or the last executed step at terminal)."""
        if self.total_steps == 0:
            return None
        if self.cursor < self.total_steps:
            return self.trace.steps[self.cursor]
        return self.trace.steps[-1]

    @property
    def running_score_tenths(self) -> int:
        return sum(s.reward_tenths for s in self.trace.steps[: self.cursor])

    def step_forward(self) -> bool:
        if self.cursor >= self.total_steps:
            self.playing = False
            return False
        self.cursor += 1
        if self.cursor >= self.total_steps:
            self.playing = False
        return True

    def step_back(self) -> bool:
        if self.cursor <= 0:
            return False
        self.cursor -= 1
        return True

    def seek(self, index: int) -> None:
        self.cursor = max(0, min(self.total_steps, int(index)))
        if self.cursor >= self.total_steps:
            self.playing = False

    def update(self, dt: float) -> bool:
        """Advance playback timer; returns True if cursor moved."""
        if not self.playing or self.at_end:
            return False
        self._accum_time += dt
        period = 1.0 / max(0.25, self.speed_steps_per_sec)
        if self._accum_time >= period:
            self._accum_time -= period
            return self.step_forward()
        return False

    def trail_positions(self) -> list[tuple[int, int]]:
        pts = [(self.trace.initial_state.x, self.trace.initial_state.y)]
        for st in self.trace.steps[: self.cursor]:
            pts.append((st.next_state.x, st.next_state.y))
        return pts


def _evaluate_ai_duel_contender(
    layout: Layout,
    *,
    contender_id: str,
    label: str,
    agent: Agent | None,
    gamma: float = 0.97,
) -> tuple[EpisodeTrace, dict[str, Any], bool | None]:
    """Run one frozen AI or built-in baseline contender on `layout` without mutating state."""
    import random as _random

    if contender_id == "builtin:bfs":
        sol = solve(layout, verify=False)
        if sol is None:
            raise ValueError(f"Exact BFS could not find a solution for {layout.name}.")
        step_results, total_tenths, outcome = simulate_actions(layout, sol)
        disc = sum(res.reward * (gamma**idx) for idx, res in enumerate(step_results))
        trace_steps = [TraceStep.from_step_result(r) for r in step_results]
        trace = EpisodeTrace(
            trace_id=f"aiduel_bfs_{uuid.uuid4().hex[:8]}",
            layout_data=layout.to_dict(),
            initial_state=initial_state(layout),
            controller_name=label,
            model_revision="builtin:bfs",
            ruleset=RULESET_VERSION,
            gamma=gamma,
            steps=trace_steps,
            total_score_tenths=total_tenths,
            discounted_return=disc,
            outcome=outcome,
            metadata={"is_eval": True, "builtin": "bfs"},
        )
        return trace, trace.summary(), None

    if contender_id == "builtin:greedy":
        ctrl = GreedyNearestAgent(layout)
        ev = evaluate_policy(ctrl, layout, gamma=gamma, model_revision="builtin:greedy", controller_name=label)
        return ev.trace, ev.trace.summary(), False

    if contender_id == "builtin:random":
        ctrl = RandomAgent()
        ev = evaluate_policy(
            ctrl,
            layout,
            gamma=gamma,
            model_revision="builtin:random",
            controller_name=label,
            rng=_random.Random(11),
            epsilon=1.0,
        )
        return ev.trace, ev.trace.summary(), False

    if agent is None:
        raise ValueError(f"Contender {contender_id!r} requires a loaded Agent instance.")

    ev = evaluate_policy(
        agent,
        layout,
        gamma=gamma,
        model_revision=contender_id,
        controller_name=label,
    )
    return ev.trace, ev.trace.summary(), bool(agent.is_tabular)


def _explain_duel_winner(
    winner: str,
    left_sum: dict[str, Any],
    right_sum: dict[str, Any],
) -> str:
    if winner == "draw":
        return "Exact tie on extraction, cores, score, turns, and remaining battery."
    w = left_sum if winner == "left" else right_sum
    l = right_sum if winner == "left" else left_sum
    if w["won"] and not l["won"]:
        return f"Extracted in {w['turns_used']}T while opponent ended with {l['outcome'].replace('_', ' ')}."
    if w["cores_collected"] != l["cores_collected"]:
        return f"Collected more cores ({w['cores_collected']}/2 vs {l['cores_collected']}/2)."
    if w["score_tenths"] != l["score_tenths"]:
        return f"Higher undiscounted score ({w['score']:+.1f} vs {l['score']:+.1f})."
    if w["turns_used"] != l["turns_used"]:
        return f"Faster route ({w['turns_used']}T vs {l['turns_used']}T)."
    if w["final_battery"] != l["final_battery"]:
        return f"More battery remaining ({w['final_battery']}/10 vs {l['final_battery']}/10)."
    return "Won on canonical tie-break criteria."


def run_ai_vs_ai_duel(
    layout: Layout,
    *,
    left_id: str,
    left_label: str,
    left_agent: Agent | None,
    right_id: str,
    right_label: str,
    right_agent: Agent | None,
    gamma: float = 0.97,
) -> dict[str, Any]:
    """Execute an authoritative, zero-mutation head-to-head duel between two frozen AIs."""
    left_trace, left_sum, left_tabular = _evaluate_ai_duel_contender(
        layout,
        contender_id=left_id,
        label=left_label,
        agent=left_agent,
        gamma=gamma,
    )
    right_trace, right_sum, right_tabular = _evaluate_ai_duel_contender(
        layout,
        contender_id=right_id,
        label=right_label,
        agent=right_agent,
        gamma=gamma,
    )

    left_ver = verify_trace_replay(left_trace)
    right_ver = verify_trace_replay(right_trace)

    l_key = challenge_rank_key(left_sum)
    r_key = challenge_rank_key(right_sum)
    winner = "left" if l_key > r_key else ("right" if r_key > l_key else "draw")
    win_reason = _explain_duel_winner(winner, left_sum, right_sum)

    # Detect the first 1-indexed turn where the two contenders diverge in chosen action.
    first_divergence_turn: int | None = None
    max_turns = max(len(left_trace.steps), len(right_trace.steps))
    for i in range(max_turns):
        la = left_trace.steps[i].action if i < len(left_trace.steps) else None
        ra = right_trace.steps[i].action if i < len(right_trace.steps) else None
        if la != ra:
            first_divergence_turn = i + 1
            break

    return {
        "duel_id": f"aiduel_{uuid.uuid4().hex[:8]}",
        "layout": layout.to_dict(),
        "winner": winner,
        "win_reason": win_reason,
        "first_divergence_turn": first_divergence_turn,
        "max_turns": max_turns,
        "left": {
            "contender_id": left_id,
            "label": left_label,
            "is_tabular": left_tabular,
            "summary": left_sum,
            "trace": left_trace.to_dict(),
            "verified": left_ver.matches,
        },
        "right": {
            "contender_id": right_id,
            "label": right_label,
            "is_tabular": right_tabular,
            "summary": right_sum,
            "trace": right_trace.to_dict(),
            "verified": right_ver.matches,
        },
    }
