"""Replay traces, match records, JSONL episode logs, and replay verification."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from gamemind.domain.rules import initial_state, transition
from gamemind.domain.state import (
    RULESET_VERSION,
    Action,
    Layout,
    Outcome,
    State,
    StepEvent,
    StepResult,
)


@dataclass
class TraceStep:
    """Recorded single-turn snapshot including frozen Q-values at recording time."""

    turn: int
    prev_state: State
    action: Action
    next_state: State
    reward_tenths: int
    outcome: Outcome
    events: tuple[StepEvent, ...]
    q_values: tuple[float, float, float, float, float] | None = None
    greedy_actions: tuple[int, ...] | None = None
    explored: bool | None = None
    epsilon: float | None = None
    is_unknown_state: bool = False
    td_update: dict[str, Any] | None = None

    @classmethod
    def from_step_result(
        cls,
        res: StepResult,
        *,
        q_values: tuple[float, float, float, float, float] | None = None,
        greedy_actions: tuple[int, ...] | None = None,
        explored: bool | None = None,
        epsilon: float | None = None,
        is_unknown_state: bool = False,
        td_update: dict[str, Any] | None = None,
    ) -> "TraceStep":
        return cls(
            turn=res.next_state.turns_used,
            prev_state=res.prev_state,
            action=res.action,
            next_state=res.next_state,
            reward_tenths=res.reward_tenths,
            outcome=res.outcome,
            events=res.events,
            q_values=q_values,
            greedy_actions=greedy_actions,
            explored=explored,
            epsilon=epsilon,
            is_unknown_state=is_unknown_state,
            td_update=td_update,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "prev_state": self.prev_state.to_dict(),
            "action": int(self.action),
            "action_label": self.action.label,
            "next_state": self.next_state.to_dict(),
            "reward_tenths": self.reward_tenths,
            "reward": self.reward_tenths / 10.0,
            "outcome": self.outcome.value,
            "events": [e.to_dict() for e in self.events],
            "q_values": list(self.q_values) if self.q_values is not None else None,
            "greedy_actions": (
                list(self.greedy_actions) if self.greedy_actions is not None else None
            ),
            "explored": self.explored,
            "epsilon": self.epsilon,
            "is_unknown_state": self.is_unknown_state,
            "td_update": self.td_update,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TraceStep":
        q_raw = data.get("q_values")
        q_vals = tuple(float(v) for v in q_raw) if q_raw is not None else None
        greedy_raw = data.get("greedy_actions")
        greedy = tuple(int(a) for a in greedy_raw) if greedy_raw is not None else None
        return cls(
            turn=int(data["turn"]),
            prev_state=State.from_dict(data["prev_state"]),
            action=Action(int(data["action"])),
            next_state=State.from_dict(data["next_state"]),
            reward_tenths=int(data["reward_tenths"]),
            outcome=Outcome(data["outcome"]),
            events=tuple(StepEvent.from_dict(e) for e in data.get("events", [])),
            q_values=q_vals,  # type: ignore[arg-type]
            greedy_actions=greedy,
            explored=data.get("explored"),
            epsilon=float(data["epsilon"]) if data.get("epsilon") is not None else None,
            is_unknown_state=bool(data.get("is_unknown_state", False)),
            td_update=data.get("td_update"),
        )


@dataclass
class EpisodeTrace:
    """Complete reproducible replay of one episode."""

    trace_id: str
    layout_data: dict[str, Any]
    initial_state: State
    controller_name: str
    model_revision: str
    ruleset: str = RULESET_VERSION
    gamma: float = 0.97
    steps: list[TraceStep] = field(default_factory=list)
    total_score_tenths: int = 0
    discounted_return: float = 0.0
    outcome: Outcome = Outcome.ONGOING
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_score(self) -> float:
        return self.total_score_tenths / 10.0

    @property
    def turns_used(self) -> int:
        return len(self.steps)

    @property
    def final_state(self) -> State:
        return self.steps[-1].next_state if self.steps else self.initial_state

    def layout_or_none(self) -> Layout | None:
        try:
            return Layout.from_dict(self.layout_data)
        except Exception:
            return None

    def summary(self) -> dict[str, Any]:
        final = self.final_state
        pulse_hits = sum(
            1 for st in self.steps if any(ev.kind.value == "pulse_hit" for ev in st.events)
        )
        bumps = sum(
            1 for st in self.steps if any(ev.kind.value == "bump" for ev in st.events)
        )
        recharges = sum(
            1 for st in self.steps if any(ev.kind.value == "recharge" for ev in st.events)
        )
        unknown_lookups = sum(1 for st in self.steps if st.is_unknown_state)
        return {
            "trace_id": self.trace_id,
            "controller": self.controller_name,
            "model_revision": self.model_revision,
            "outcome": self.outcome.value,
            "won": self.outcome is Outcome.WIN,
            "cores_collected": final.cores_collected,
            "score_tenths": self.total_score_tenths,
            "score": self.total_score,
            "discounted_return": round(self.discounted_return, 6),
            "turns_used": self.turns_used,
            "final_battery": final.battery,
            "pulse_hits": pulse_hits,
            "bumps": bumps,
            "recharges": recharges,
            "unknown_lookups": unknown_lookups,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "ruleset": self.ruleset,
            "layout": self.layout_data,
            "initial_state": self.initial_state.to_dict(),
            "controller_name": self.controller_name,
            "model_revision": self.model_revision,
            "gamma": self.gamma,
            "total_score_tenths": self.total_score_tenths,
            "total_score": self.total_score,
            "discounted_return": self.discounted_return,
            "outcome": self.outcome.value,
            "metadata": self.metadata,
            "steps": [s.to_dict() for s in self.steps],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EpisodeTrace":
        return cls(
            trace_id=str(data["trace_id"]),
            layout_data=dict(data["layout"]),
            initial_state=State.from_dict(data["initial_state"]),
            controller_name=str(data.get("controller_name", "unknown")),
            model_revision=str(data.get("model_revision", "none")),
            ruleset=str(data.get("ruleset", RULESET_VERSION)),
            gamma=float(data.get("gamma", 0.97)),
            steps=[TraceStep.from_dict(s) for s in data.get("steps", [])],
            total_score_tenths=int(data.get("total_score_tenths", 0)),
            discounted_return=float(data.get("discounted_return", 0.0)),
            outcome=Outcome(data.get("outcome", "ongoing")),
            metadata=dict(data.get("metadata", {})),
        )

    def save_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        tmp.replace(target)
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> "EpisodeTrace":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)


@dataclass(frozen=True)
class ReplayVerification:
    """Result of verifying a saved trace against current transition rules (UC-36, UC-42)."""

    matches: bool
    ruleset_mismatch: bool
    first_diff_turn: int | None
    message: str


def verify_trace_replay(trace: EpisodeTrace) -> ReplayVerification:
    """Re-simulate a trace under authoritative station-v1 rules and check exact agreement."""
    if trace.ruleset != RULESET_VERSION:
        return ReplayVerification(
            matches=False,
            ruleset_mismatch=True,
            first_diff_turn=0,
            message=(
                f"Ruleset mismatch: trace recorded under {trace.ruleset!r}, "
                f"current engine is {RULESET_VERSION!r}. Displaying saved snapshots."
            ),
        )

    try:
        layout = Layout.from_dict(trace.layout_data)
    except Exception as exc:
        return ReplayVerification(
            matches=False,
            ruleset_mismatch=True,
            first_diff_turn=0,
            message=f"Saved layout incompatible with current engine: {exc}",
        )

    state = initial_state(layout)
    if state != trace.initial_state:
        return ReplayVerification(
            matches=False,
            ruleset_mismatch=False,
            first_diff_turn=0,
            message=f"Initial state differs: expected {state}, trace had {trace.initial_state}",
        )

    total_tenths = 0
    for idx, rec in enumerate(trace.steps, start=1):
        res = transition(layout, state, rec.action)
        total_tenths += res.reward_tenths
        if (
            res.next_state != rec.next_state
            or res.reward_tenths != rec.reward_tenths
            or res.outcome is not rec.outcome
        ):
            return ReplayVerification(
                matches=False,
                ruleset_mismatch=False,
                first_diff_turn=idx,
                message=(
                    f"First mismatch at turn {idx}: simulated {res.next_state} "
                    f"(reward {res.reward_tenths}/10, {res.outcome.value}) vs saved "
                    f"{rec.next_state} (reward {rec.reward_tenths}/10, {rec.outcome.value})."
                ),
            )
        state = res.next_state

    if total_tenths != trace.total_score_tenths:
        return ReplayVerification(
            matches=False,
            ruleset_mismatch=False,
            first_diff_turn=len(trace.steps),
            message=(
                f"Total score mismatch: simulated {total_tenths / 10.0:.1f} "
                f"vs saved {trace.total_score_tenths / 10.0:.1f}"
            ),
        )

    return ReplayVerification(
        matches=True,
        ruleset_mismatch=False,
        first_diff_turn=None,
        message=f"Verified exact match across {len(trace.steps)} turns ({RULESET_VERSION}).",
    )


def challenge_rank_key(summary: dict[str, Any]) -> tuple[int, int, int, int, int]:
    """Canonical Human-vs-AI ranking tuple (higher is better) per Section 2.

    Order:
    1. Successful extraction (1 > 0)
    2. Cores collected (2 > 1 > 0)
    3. Undiscounted score in integer tenths
    4. Fewer actions (-turns_used)
    5. Remaining battery
    """
    won = 1 if (summary.get("won") or summary.get("outcome") == Outcome.WIN.value) else 0
    cores = int(summary.get("cores_collected", 0))
    score_tenths = int(summary.get("score_tenths", round(float(summary.get("score", 0.0)) * 10)))
    turns = int(summary.get("turns_used", 0))
    battery = int(summary.get("final_battery", 0))
    return (won, cores, score_tenths, -turns, battery)


def determine_challenge_winner(
    human_summary: dict[str, Any],
    ai_summary: dict[str, Any],
) -> str:
    """Return 'human', 'ai', or 'draw' using exact Section 2 ranking rules."""
    h_key = challenge_rank_key(human_summary)
    a_key = challenge_rank_key(ai_summary)
    if h_key > a_key:
        return "human"
    if a_key > h_key:
        return "ai"
    return "draw"


def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    target = Path(path)
    if not target.exists():
        return []
    records: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records
