"""Isolated frozen policy evaluation and reference baseline benchmarking."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any
import uuid

import numpy as np

from gamemind.agents.base import Agent
from gamemind.agents.baselines import GreedyNearestAgent, RandomAgent
from gamemind.agents.encoders import LayoutDQNEncoder
from gamemind.domain.rules import initial_state, simulate_actions, transition
from gamemind.domain.solver import solve
from gamemind.domain.state import HORIZON, RULESET_VERSION, Layout, Outcome
from gamemind.storage.traces import EpisodeTrace, TraceStep


@dataclass
class EpisodeEvalResult:
    """Complete result of one frozen policy evaluation."""

    trace: EpisodeTrace
    outcome: Outcome
    won: bool
    turns_used: int
    score_tenths: int
    score: float
    discounted_return: float
    cores_collected: int
    pulse_hits: int
    bumps: int
    recharges: int
    final_battery: int
    unknown_lookups: int
    min_turns: int | None
    route_gap: int | None
    relative_efficiency: float | None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace.trace_id,
            "outcome": self.outcome.value,
            "won": self.won,
            "turns_used": self.turns_used,
            "score_tenths": self.score_tenths,
            "score": self.score,
            "discounted_return": round(self.discounted_return, 6),
            "cores_collected": self.cores_collected,
            "pulse_hits": self.pulse_hits,
            "bumps": self.bumps,
            "recharges": self.recharges,
            "final_battery": self.final_battery,
            "unknown_lookups": self.unknown_lookups,
            "min_turns": self.min_turns,
            "route_gap": self.route_gap,
            "relative_efficiency": (
                round(self.relative_efficiency, 6)
                if self.relative_efficiency is not None
                else None
            ),
        }


def evaluate_policy(
    agent: Agent,
    layout: Layout,
    *,
    gamma: float = 0.97,
    model_revision: str = "frozen",
    trace_id: str | None = None,
    encoder: LayoutDQNEncoder | None = None,
    controller_name: str | None = None,
    rng: random.Random | None = None,
    epsilon: float = 0.0,
) -> EpisodeEvalResult:
    """Evaluate a policy in a fresh environment without mutating learner state.

    By default runs deterministic frozen greedy inference (epsilon=0.0, lowest action ID
    on ties). Never calls agent.learn() and never inserts unseen states into a Q-table.
    """
    enc = encoder if encoder is not None else LayoutDQNEncoder(layout)
    start = initial_state(layout)
    state = start

    steps: list[TraceStep] = []
    total_tenths = 0
    discounted_return = 0.0
    pulse_hits = 0
    bumps = 0
    recharges = 0
    unknown_lookups = 0
    outcome = Outcome.ONGOING

    for step_idx in range(HORIZON):
        obs = enc.encode(state) if not agent.is_tabular else None
        decision = agent.choose(
            state,
            epsilon=epsilon,
            rng=rng,
            obs=obs,
            layout=layout,
        )
        if decision.is_unknown_state:
            unknown_lookups += 1

        res = transition(layout, state, decision.action)
        total_tenths += res.reward_tenths
        discounted_return += res.reward * (gamma**step_idx)
        if res.pulse_hit:
            pulse_hits += 1
        if res.bumped:
            bumps += 1
        if res.recharged:
            recharges += 1

        steps.append(
            TraceStep.from_step_result(
                res,
                q_values=decision.q_values,
                greedy_actions=tuple(int(a) for a in decision.greedy_actions),
                explored=decision.explored,
                epsilon=decision.epsilon,
                is_unknown_state=decision.is_unknown_state,
            )
        )
        state = res.next_state
        outcome = res.outcome
        if outcome.is_terminal:
            break

    min_turns = layout.min_turns
    if min_turns is None:
        sol = solve(layout, verify=False)
        min_turns = len(sol) if sol is not None else None

    won = outcome is Outcome.WIN
    turns_used = len(steps)
    route_gap = (turns_used - min_turns) if (won and min_turns is not None) else None
    rel_eff = (min_turns / turns_used) if (won and min_turns is not None and turns_used > 0) else None

    tid = trace_id or f"eval_{agent.algorithm_name}_{layout.layout_id}_{uuid.uuid4().hex[:8]}"
    trace = EpisodeTrace(
        trace_id=tid,
        layout_data=layout.to_dict(),
        initial_state=start,
        controller_name=controller_name or agent.algorithm_name,
        model_revision=model_revision,
        ruleset=RULESET_VERSION,
        gamma=gamma,
        steps=steps,
        total_score_tenths=total_tenths,
        discounted_return=discounted_return,
        outcome=outcome,
        metadata={
            "is_eval": True,
            "unknown_lookups": unknown_lookups,
            "min_turns": min_turns,
            "route_gap": route_gap,
        },
    )

    return EpisodeEvalResult(
        trace=trace,
        outcome=outcome,
        won=won,
        turns_used=turns_used,
        score_tenths=total_tenths,
        score=total_tenths / 10.0,
        discounted_return=discounted_return,
        cores_collected=state.cores_collected,
        pulse_hits=pulse_hits,
        bumps=bumps,
        recharges=recharges,
        final_battery=state.battery,
        unknown_lookups=unknown_lookups,
        min_turns=min_turns,
        route_gap=route_gap,
        relative_efficiency=rel_eff,
    )


def evaluate_baselines(
    layout: Layout,
    *,
    gamma: float = 0.97,
    random_seed_count: int = 30,
) -> list[dict[str, Any]]:
    """Evaluate Random (30 seeds), Nearest-Goal Greedy, and BFS solver on `layout`."""
    sol = solve(layout, verify=True)
    if sol is None:
        raise ValueError(f"Layout {layout.layout_id!r} has no valid BFS solution")

    bfs_steps, bfs_tenths, bfs_outcome = simulate_actions(layout, sol)
    bfs_disc = sum((s.reward * (gamma**i)) for i, s in enumerate(bfs_steps))
    bfs_pulses = sum(1 for s in bfs_steps if s.pulse_hit)
    min_turns = len(sol)

    # Random baseline over N independent recorded action seeds (Section 9: 30 seeds).
    rand_agent = RandomAgent()
    rand_results: list[EpisodeEvalResult] = []
    for s in range(random_seed_count):
        res = evaluate_policy(
            rand_agent,
            layout,
            gamma=gamma,
            model_revision=f"random-seed-{s}",
            rng=random.Random(1000 + s),
            epsilon=1.0,
        )
        rand_results.append(res)

    rand_wins = sum(1 for r in rand_results if r.won)
    rand_gaps = [r.route_gap for r in rand_results if r.route_gap is not None]

    # Nearest-goal greedy baseline (deterministic).
    greedy_agent = GreedyNearestAgent(layout)
    greedy_res = evaluate_policy(
        greedy_agent,
        layout,
        gamma=gamma,
        model_revision="greedy-nearest-v1",
        epsilon=0.0,
    )

    return [
        {
            "map_id": layout.layout_id,
            "controller": "bfs_shortest",
            "seeds": 1,
            "success_fraction": 1.0 if bfs_outcome is Outcome.WIN else 0.0,
            "wins": 1 if bfs_outcome is Outcome.WIN else 0,
            "mean_score": bfs_tenths / 10.0,
            "mean_discounted_return": round(bfs_disc, 6),
            "mean_turns": float(min_turns),
            "min_turns": min_turns,
            "mean_route_gap": 0.0,
            "mean_pulse_hits": float(bfs_pulses),
            "outcome": bfs_outcome.value,
            "notes": "Exact breadth-first shortest path (path-length reference only).",
        },
        {
            "map_id": layout.layout_id,
            "controller": "greedy_nearest",
            "seeds": 1,
            "success_fraction": 1.0 if greedy_res.won else 0.0,
            "wins": 1 if greedy_res.won else 0,
            "mean_score": greedy_res.score,
            "mean_discounted_return": round(greedy_res.discounted_return, 6),
            "mean_turns": float(greedy_res.turns_used),
            "min_turns": min_turns,
            "mean_route_gap": (
                float(greedy_res.route_gap) if greedy_res.route_gap is not None else None
            ),
            "mean_pulse_hits": float(greedy_res.pulse_hits),
            "outcome": greedy_res.outcome.value,
            "notes": "Manhattan nearest remaining core then exit; ignores pulses and charging.",
        },
        {
            "map_id": layout.layout_id,
            "controller": "random",
            "seeds": random_seed_count,
            "success_fraction": rand_wins / float(random_seed_count),
            "wins": rand_wins,
            "mean_score": round(float(np.mean([r.score for r in rand_results])), 4),
            "mean_discounted_return": round(
                float(np.mean([r.discounted_return for r in rand_results])), 6
            ),
            "mean_turns": round(float(np.mean([r.turns_used for r in rand_results])), 3),
            "min_turns": min_turns,
            "mean_route_gap": round(float(np.mean(rand_gaps)), 3) if rand_gaps else None,
            "mean_pulse_hits": round(
                float(np.mean([r.pulse_hits for r in rand_results])), 3
            ),
            "outcome": f"{rand_wins}/{random_seed_count} wins",
            "notes": f"Uniform random actions averaged across {random_seed_count} seeds.",
        },
    ]
