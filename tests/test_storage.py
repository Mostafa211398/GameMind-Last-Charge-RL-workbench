"""Automated tests T12-T13: exact save/resume determinism and incompatible artifact guards."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from gamemind.agents.dqn import DQNAgent
from gamemind.agents.tabular import QLearningAgent, SARSAAgent
from gamemind.domain.generator import generate_layout
from gamemind.domain.state import Layout, State
from gamemind.storage.checkpoints import (
    ArtifactCompatibilityError,
    load_snapshot,
    save_snapshot,
)
from gamemind.storage.registry import StorageRegistry
from gamemind.storage.traces import verify_trace_replay
from gamemind.training.evaluation import evaluate_policy
from gamemind.training.runner import TrainingConfig, TrainingControl, TrainingRunner

RELAY_STATION = Layout.from_json_file(Path("maps/relay_station.json"))


@pytest.mark.parametrize("algorithm", ["q_learning", "sarsa", "dqn"])
def test_t12_exact_cpu_save_and_resume_determinism(tmp_path: Path, algorithm: str) -> None:
    """T12: Uninterrupted vs mid-episode save/resume CPU run agree identically (including pending SARSA action)."""
    total_steps = 150
    split_step = 73  # Mid-episode split!

    cfg_full = TrainingConfig(
        mission="relay-station",
        algorithm=algorithm,
        seed=11,
        environment_steps=total_steps,
        evaluation_every_steps=150,
        checkpoint_every_steps=500,
        dqn_warmup_steps=32,
        dqn_batch_size=16,
        dqn_replay_capacity=256,
        dqn_update_every_steps=4,
        dqn_target_copy_every_steps=40,
        device="cpu",
    )

    # 1. Uninterrupted baseline run
    reg_full = StorageRegistry(tmp_path / "full")
    full_runner = TrainingRunner(config=cfg_full, layout=RELAY_STATION, registry=reg_full, run_id="run_full")
    full_res = full_runner.run()
    assert full_res.status == "completed"

    # 2. Run until split_step, stop cleanly (writing full checkpoint mid-episode), then resume to total_steps
    reg_res = StorageRegistry(tmp_path / "resumed")
    ctrl = TrainingControl(speed_mode="max")

    def stop_at_split(payload: dict) -> None:
        if payload["step"] >= split_step:
            ctrl.stop_requested = True

    # Use step-exact hook via speed != max? Better: force publish every step by checking inside runner?
    # Actually we can run first runner with budget=total_steps and trigger stop at split_step by subclassing or using slow=False:
    # Even cleaner: let's set a tiny wrapper runner that stops cleanly right after step == split_step!
    part1_runner = TrainingRunner(
        config=cfg_full,
        layout=RELAY_STATION,
        registry=reg_res,
        run_id="run_part",
        control=ctrl,
    )
    # Hook epsilon_at? No! Hook agent.learn to request stop at exact step split_step without altering RNG/updates!
    orig_build = part1_runner._init_or_restore

    def hooked_init() -> None:
        orig_build()
        orig_learn = part1_runner.agent.learn

        def wrapped_learn(sample, next_action=None):
            diag = orig_learn(sample, next_action=next_action)
            # step_count will increment by 1 right after learn
            if part1_runner.step_count + 1 == split_step:
                ctrl.stop_requested = True
            return diag

        part1_runner.agent.learn = wrapped_learn  # type: ignore[method-assign]

    part1_runner._init_or_restore = hooked_init  # type: ignore[method-assign]
    p1_res = part1_runner.run()
    assert p1_res.status == "stopped"
    assert p1_res.step_count == split_step
    assert p1_res.last_checkpoint_id is not None

    # Resume from that exact checkpoint to budget=total_steps
    part2_runner = TrainingRunner(
        config=cfg_full,
        layout=RELAY_STATION,
        registry=reg_res,
        resume_from_artifact=p1_res.last_checkpoint_id,
    )
    p2_res = part2_runner.run()
    assert p2_res.status == "completed"
    assert p2_res.step_count == total_steps
    assert p2_res.episodes_completed == full_res.episodes_completed

    # Verify learned parameters and frozen evaluation trajectories match!
    assert full_res.final_eval is not None and p2_res.final_eval is not None
    assert [s.action for s in p2_res.final_eval.trace.steps] == [
        s.action for s in full_res.final_eval.trace.steps
    ]
    assert p2_res.final_eval.score_tenths == full_res.final_eval.score_tenths

    if algorithm in ("q_learning", "sarsa"):
        assert isinstance(full_res.agent, (QLearningAgent, SARSAAgent))
        assert isinstance(p2_res.agent, (QLearningAgent, SARSAAgent))
        assert set(full_res.agent.q_table.keys()) == set(p2_res.agent.q_table.keys())
        for k in full_res.agent.q_table:
            assert np.allclose(full_res.agent.q_table[k], p2_res.agent.q_table[k], atol=1e-12)
    else:
        assert isinstance(full_res.agent, DQNAgent) and isinstance(p2_res.agent, DQNAgent)
        arr_full = full_res.agent.export_online_arrays()
        arr_res = p2_res.agent.export_online_arrays()
        for k in arr_full:
            assert np.allclose(arr_full[k], arr_res[k], atol=1e-6)

    reg_full.close()
    reg_res.close()


def test_t13_incompatible_corrupt_and_mismatched_artifacts(tmp_path: Path) -> None:
    """T13: Wrong map, reversed action order, incomplete snapshot, malformed data, and inference resume."""
    reg = StorageRegistry(tmp_path / "store")
    ql = QLearningAgent(layout_id="relay-station")
    ql.set_q_row(State(0, 3, 10, 0, 0), [0.0, 2.0, 0.0, 0.0, 0.0])

    aid, art_dir = save_snapshot(
        agent=ql,
        layout=RELAY_STATION,
        run_id="r1",
        step=100,
        kind="inference",
        dest_root=tmp_path / "store" / "r1" / "artifacts",
        registry=reg,
    )

    # 1. Wrong map rejected clearly
    other_map = generate_layout("Training", 55).layout
    with pytest.raises(ArtifactCompatibilityError, match="Map compatibility conflict"):
        load_snapshot(aid, purpose="play", expected_layout=other_map, registry=reg)

    # 2. Exact resume rejected on inference-only export (UC-25)
    with pytest.raises(ArtifactCompatibilityError, match="Inference-only"):
        load_snapshot(aid, purpose="resume", expected_layout=RELAY_STATION, registry=reg)

    # 3. Reversed action order rejected
    bad_order_dir = tmp_path / "bad_order"
    bad_order_dir.mkdir()
    for f in art_dir.iterdir():
        (bad_order_dir / f.name).write_bytes(f.read_bytes())
    m = json.loads((bad_order_dir / "manifest.json").read_text(encoding="utf-8"))
    m["action_order"] = [4, 3, 2, 1, 0]
    (bad_order_dir / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ArtifactCompatibilityError, match="action order"):
        load_snapshot(bad_order_dir, purpose="play", expected_layout=RELAY_STATION)

    # 4. Incomplete snapshot (missing weights.npz) rejected
    incomplete_dir = tmp_path / "incomplete"
    incomplete_dir.mkdir()
    (incomplete_dir / "manifest.json").write_text((art_dir / "manifest.json").read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ArtifactCompatibilityError, match="Incomplete snapshot"):
        load_snapshot(incomplete_dir, purpose="play", expected_layout=RELAY_STATION)

    # 5. Malformed manifest JSON rejected
    malformed_dir = tmp_path / "malformed"
    malformed_dir.mkdir()
    (malformed_dir / "manifest.json").write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ArtifactCompatibilityError, match="Malformed manifest"):
        load_snapshot(malformed_dir, purpose="play", expected_layout=RELAY_STATION)

    # 6. Original valid artifact still loads cleanly and temporary storage mode works (UC-01)
    loaded = load_snapshot(aid, purpose="play", expected_layout=RELAY_STATION, registry=reg)
    assert loaded.artifact_id == aid

    # 7. Ruleset mismatch warning in replay verification (UC-36)
    ev = evaluate_policy(loaded.agent, RELAY_STATION)
    assert verify_trace_replay(ev.trace).matches is True
    ev.trace.ruleset = "station-v99"
    vr = verify_trace_replay(ev.trace)
    assert not vr.matches and vr.ruleset_mismatch

    # 8. In-use artifact cannot be deleted; un-used artifact removal preserves runs (UC-26)
    reg.in_use_artifacts.add(aid)
    ok, _ = reg.remove_artifact(aid)
    assert not ok
    reg.in_use_artifacts.discard(aid)
    ok, _ = reg.remove_artifact(aid)
    assert ok

    # 9. Temporary mode & invalid settings fallback (UC-01, UC-13)
    temp_reg = StorageRegistry(tmp_path / "temp", force_temporary=True)
    assert temp_reg.storage_available is False
    assert temp_reg.storage_notice is not None
    temp_reg.close()
    reg.close()


@pytest.mark.parametrize("algorithm", ["q_learning", "dqn"])
def test_continue_training_extends_completed_checkpoint_budget(tmp_path: Path, algorithm: str) -> None:
    """Resuming a completed checkpoint with a higher budget trains the additional steps."""
    reg = StorageRegistry(tmp_path / f"extend_{algorithm}")
    cfg1 = TrainingConfig(
        mission="relay-station",
        algorithm=algorithm,
        seed=11,
        environment_steps=100,
        evaluation_every_steps=100,
        checkpoint_every_steps=100,
        dqn_warmup_steps=16,
        dqn_batch_size=8,
        dqn_replay_capacity=128,
        dqn_update_every_steps=4,
        dqn_target_copy_every_steps=40,
        device="cpu",
    )
    r1 = TrainingRunner(config=cfg1, layout=RELAY_STATION, registry=reg, run_id=f"run_{algorithm}").run()
    assert r1.status == "completed"
    assert r1.step_count == 100
    assert r1.last_checkpoint_id is not None

    # Continue training the finished checkpoint from 100 -> 180 steps
    cfg2 = TrainingConfig(
        mission="relay-station",
        algorithm=algorithm,
        seed=11,
        environment_steps=180,
        evaluation_every_steps=100,
        checkpoint_every_steps=100,
        device="cpu",
    )
    r2 = TrainingRunner(
        config=cfg2,
        layout=RELAY_STATION,
        registry=reg,
        resume_from_artifact=r1.last_checkpoint_id,
    ).run()
    assert r2.status == "completed"
    assert r2.step_count == 180
    assert r2.episodes_completed > r1.episodes_completed
    assert r2.final_inference_artifact_id is not None
    assert r2.final_inference_artifact_id != r1.final_inference_artifact_id

    run_row = reg.get_run(r1.run_id)
    assert run_row is not None
    assert run_row["status"] == "completed"
    assert run_row["step_count"] == 180
    assert run_row["budget"] == 180
    reg.close()
