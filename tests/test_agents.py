"""Automated tests T08-T11: tabular Bellman math, SARSA on-policy behavior, DQN batch, frozen eval/heatmap."""

from __future__ import annotations

from pathlib import Path
import random

import numpy as np
import pytest
import torch

from gamemind.agents.base import TransitionSample
from gamemind.agents.dqn import DQNAgent
from gamemind.agents.encoders import DQN_OBS_DIM, LayoutDQNEncoder
from gamemind.agents.tabular import QLearningAgent, SARSAAgent
from gamemind.app.heatmap import compute_heatmap
from gamemind.domain.rules import initial_state, transition
from gamemind.domain.state import Action, Layout, State
from gamemind.training.evaluation import evaluate_policy

RELAY_STATION = Layout.from_json_file(Path("maps/relay_station.json"))


def test_t08_worked_bellman_updates_for_q_learning_and_sarsa() -> None:
    """T08: Worked example from Section 7 -> Q-Learning = 1.168, SARSA = 0.877."""
    s = State(0, 3, 10, 0, 0)
    s_next = State(1, 3, 9, 0, 1)

    ql = QLearningAgent(alpha=0.2, gamma=0.97, initial_q=0.0, layout_id="relay-station")
    ql.set_q_value(s, Action.EAST, 1.0)
    ql.set_q_row(s_next, [0.5, 2.0, -0.2, 0.1, 0.0])

    sarsa = SARSAAgent(alpha=0.2, gamma=0.97, initial_q=0.0, layout_id="relay-station")
    sarsa.set_q_value(s, Action.EAST, 1.0)
    sarsa.set_q_row(s_next, [0.5, 2.0, -0.2, 0.1, 0.0])

    sample = TransitionSample(
        state=s,
        action=Action.EAST,
        reward=-0.1,
        next_state=s_next,
        terminated=False,
    )
    ql_diag = ql.learn(sample)
    sarsa_diag = sarsa.learn(sample, next_action=Action.NORTH)  # action 0 has Q=0.5

    assert ql_diag.target == pytest.approx(1.84, abs=1e-9)
    assert ql_diag.q_after == pytest.approx(1.168, abs=1e-9)
    assert ql.values(s)[0][int(Action.EAST)] == pytest.approx(1.168, abs=1e-9)

    assert sarsa_diag.target == pytest.approx(0.385, abs=1e-9)
    assert sarsa_diag.q_after == pytest.approx(0.877, abs=1e-9)
    assert sarsa.values(s)[0][int(Action.EAST)] == pytest.approx(0.877, abs=1e-9)

    # Terminal transition uses ONLY immediate reward (no bootstrap)
    term_sample = TransitionSample(s, Action.EAST, -6.1, s_next, terminated=True)
    td_q = ql.learn(term_sample)
    assert td_q.target == pytest.approx(-6.1, abs=1e-9)


def test_t09_sarsa_executes_exact_sampled_non_greedy_next_action() -> None:
    """T09: Force a non-greedy next action and verify update and execution use the same action."""
    sarsa = SARSAAgent(alpha=0.2, gamma=0.97, layout_id="relay-station")
    s0 = initial_state(RELAY_STATION)
    r1 = transition(RELAY_STATION, s0, Action.EAST)
    s1 = r1.next_state

    # Make SOUTH the unique greedy action at s1 (+5.0), NORTH non-greedy (-2.0)
    sarsa.set_q_row(s1, [-2.0, 0.0, 5.0, 0.0, 0.0])

    # Search for a seed that triggers exploration choosing non-greedy Action.NORTH (0)
    forced_rng = None
    for candidate_seed in range(1000):
        rng = random.Random(candidate_seed)
        dec = sarsa.choose(s1, epsilon=0.9, rng=rng)
        if dec.explored and dec.action is Action.NORTH:
            forced_rng = random.Random(candidate_seed)
            break
    assert forced_rng is not None

    # Now follow exact SARSA loop step: sample a' -> learn with a' -> execute a'
    next_dec = sarsa.choose(s1, epsilon=0.9, rng=forced_rng)
    assert next_dec.action is Action.NORTH
    assert Action.SOUTH in next_dec.greedy_actions

    diag = sarsa.learn(
        TransitionSample(s0, Action.EAST, r1.reward, s1, terminated=False),
        next_action=next_dec.action,
    )
    # Target MUST use Q(s1, NORTH) = -2.0, NOT max Q(s1) = +5.0!
    assert diag.target == pytest.approx(r1.reward + 0.97 * (-2.0), abs=1e-9)

    # Next executed step uses that exact same sampled action
    r2 = transition(RELAY_STATION, s1, next_dec.action)
    assert r2.action is next_dec.action

    # Non-terminal SARSA without next_action must raise
    with pytest.raises(ValueError):
        sarsa.learn(TransitionSample(s0, Action.EAST, -0.1, s1, terminated=False), next_action=None)


def test_t10_dqn_batch_shapes_terminal_masking_and_target_sync() -> None:
    """T10: Batch of 64 observations (with terminals) -> (64, 5), finite loss, exact terminal targets, target unchanged until sync."""
    enc = LayoutDQNEncoder(RELAY_STATION)
    s0 = initial_state(RELAY_STATION)
    obs0 = enc.encode(s0)
    assert obs0.shape == (DQN_OBS_DIM,)
    assert obs0.dtype == np.float32
    # Check next pulse phase one-hot at turn 0 -> (0 + 1) % 3 = 1 -> index 346 == 1.0
    assert obs0[345] == 0.0 and obs0[346] == 1.0 and obs0[347] == 0.0

    agent = DQNAgent(device="cpu", network_seed=11, replay_seed=11, batch_size=64)
    target_before = {
        k: v.detach().clone() for k, v in agent.target_net.state_dict().items()
    }

    rng = np.random.default_rng(7)
    obs_b = np.repeat(obs0[None, :], 64, axis=0)
    next_obs_b = obs_b.copy()
    actions_b = rng.integers(0, 5, size=64, dtype=np.int64)
    rewards_b = rng.uniform(-6.1, 12.0, size=64).astype(np.float32)
    dones_b = np.zeros(64, dtype=np.float32)
    dones_b[:16] = 1.0  # First 16 transitions are terminal

    loss, q_all, targets = agent.optimize_batch(obs_b, actions_b, rewards_b, next_obs_b, dones_b)
    assert q_all.shape == (64, 5)
    assert np.isfinite(loss)
    # Terminal transitions must have target == immediate reward exactly (zero bootstrap)
    assert np.allclose(targets[:16].numpy(), rewards_b[:16], atol=1e-6)

    # Target parameters MUST remain identical until explicit sync_target()
    for k, v in agent.target_net.state_dict().items():
        assert torch.equal(v, target_before[k])

    # Online parameters changed after step, and sync_target copies them over
    online_after = {k: v.detach().clone() for k, v in agent.online_net.state_dict().items()}
    any_changed = any(not torch.equal(online_after[k], target_before[k]) for k in target_before)
    assert any_changed
    agent.sync_target()
    for k, v in agent.target_net.state_dict().items():
        assert torch.equal(v, online_after[k])


def test_t11_frozen_evaluation_and_heatmap_never_mutate_learners() -> None:
    """T11: Compare model, RNG, and table size before & after evaluation and heatmap."""
    # Tabular check
    ql = QLearningAgent(layout_id="relay-station")
    s0 = initial_state(RELAY_STATION)
    ql.set_q_row(s0, [0.1, 1.5, 0.0, -0.4, -0.2])
    size_before = ql.table_size
    snapshot_before = {k: v.copy() for k, v in ql.q_table.items()}
    train_rng = random.Random(123)
    rng_before = train_rng.getstate()

    eval_res = evaluate_policy(ql, RELAY_STATION)
    assert eval_res.unknown_lookups > 0  # Subsequent states were unseen!
    assert ql.table_size == size_before
    for k, v in ql.q_table.items():
        assert np.array_equal(v, snapshot_before[k])

    hm = compute_heatmap(
        ql,
        RELAY_STATION,
        battery=10,
        core_mask=0,
        turns_used=0,
        model_revision="test-rev",
        mode="best",
    )
    # Uncollected cores A (1,1) and B (5,1) must be excluded as impossible!
    assert hm.cell_status[1][1] == "impossible"
    assert hm.cell_status[1][5] == "impossible"
    assert hm.cell_status[3][0] == "valid"
    assert hm.cell_status[3][1] == "unseen"
    assert ql.table_size == size_before
    assert train_rng.getstate() == rng_before

    # DQN check
    dqn = DQNAgent(device="cpu", network_seed=19)
    dqn_before = {k: v.copy() for k, v in dqn.export_online_arrays().items()}
    dqn_eval = evaluate_policy(dqn, RELAY_STATION)
    assert dqn_eval.unknown_lookups == 0
    dqn_hm = compute_heatmap(
        dqn,
        RELAY_STATION,
        battery=10,
        core_mask=0,
        turns_used=0,
        model_revision="dqn-rev",
        mode="best",
    )
    assert dqn_hm.is_dqn is True
    assert dqn_hm.has_valid_cells is True
    for k, v in dqn.export_online_arrays().items():
        assert np.array_equal(v, dqn_before[k])
