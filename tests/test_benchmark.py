"""Automated tests T15-T17 plus multiprocessing worker lifecycle verification."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import time

import numpy as np

from gamemind.agents.tabular import QLearningAgent
from gamemind.domain.state import Layout, Outcome
from gamemind.storage.export import compute_protocol_metrics, export_evidence
from gamemind.storage.registry import StorageRegistry
from gamemind.training.benchmark import BenchmarkSpec, run_benchmark
from gamemind.training.runner import TrainingConfig, TrainingRunner
from gamemind.training.worker import TrainingWorkerClient

RELAY_STATION = Layout.from_json_file(Path("maps/relay_station.json"))


def test_t15_speed_control_preserves_exact_learning_trajectory(tmp_path: Path) -> None:
    """T15: Fixed-seed tabular training in 5x vs Max modes produces identical Q-values and transitions."""
    budget = 25
    cfg_max = TrainingConfig(
        mission="relay-station",
        algorithm="q_learning",
        seed=11,
        environment_steps=budget,
        evaluation_every_steps=budget,
        checkpoint_every_steps=budget,
        speed_mode="max",
    )
    cfg_paced = TrainingConfig(
        mission="relay-station",
        algorithm="q_learning",
        seed=11,
        environment_steps=budget,
        evaluation_every_steps=budget,
        checkpoint_every_steps=budget,
        speed_mode="5x",
    )

    reg1 = StorageRegistry(tmp_path / "max_run")
    reg2 = StorageRegistry(tmp_path / "paced_run")

    res_max = TrainingRunner(config=cfg_max, layout=RELAY_STATION, registry=reg1, run_id="r_max").run()
    res_paced = TrainingRunner(config=cfg_paced, layout=RELAY_STATION, registry=reg2, run_id="r_paced").run()

    assert res_max.status == "completed" and res_paced.status == "completed"
    assert res_paced.elapsed_sec > res_max.elapsed_sec  # Wall time differs
    assert res_max.episodes_completed == res_paced.episodes_completed
    assert isinstance(res_max.agent, QLearningAgent) and isinstance(res_paced.agent, QLearningAgent)
    assert set(res_max.agent.q_table.keys()) == set(res_paced.agent.q_table.keys())
    for k in res_max.agent.q_table:
        assert np.array_equal(res_max.agent.q_table[k], res_paced.agent.q_table[k])

    reg1.close()
    reg2.close()


def test_t16_and_t17_benchmark_recovery_and_export_consistency(tmp_path: Path) -> None:
    """T16: Cancel batch after 1 job, restart -> keeps done job, finishes rest without duplicates.
    T17: Recompute chart metrics from exported raw CSVs and assert exact match with UI metrics.
    """
    reg = StorageRegistry(tmp_path / "bench_runs")
    spec = BenchmarkSpec(
        protocol_id="proto-test-v1",
        algorithms=["q_learning", "sarsa"],
        seeds=[11, 22],
        map_paths=["maps/relay_station.json"],
        base_config={
            "ruleset": "station-v1",
            "environment_steps": 200,
            "evaluation_every_steps": 100,
            "checkpoint_every_steps": 200,
            "gamma": 0.97,
            "epsilon": {"start": 1.0, "end": 0.05, "linear_decay_fraction": 0.75},
            "tabular": {"alpha": 0.2, "initial_q": 0.0},
        },
        export_dir=str(tmp_path / "export_out"),
    )

    # First pass: cancel after completing 1 of 4 jobs (T16)
    first = run_benchmark(spec, reg, max_jobs=1, do_export=False)
    assert first["completed_in_call"] == 1
    assert first["cancelled"] is True
    assert len(reg.list_runs(protocol_id="proto-test-v1")) == 1

    # Second pass: retry missing combinations -> skips 1, runs 3, exports evidence
    second = run_benchmark(spec, reg, do_export=True)
    assert second["skipped_already_done"] == 1
    assert second["completed_in_call"] == 3
    assert second["failed_in_call"] == 0
    assert len(reg.list_runs(protocol_id="proto-test-v1")) == 4  # No duplicate jobs!

    # T17: Recompute metrics from exported raw CSV and compare with UI metrics_summary.json
    export_dir = Path(second["export_path"])
    for fname in (
        "manifest.json",
        "metrics_summary.json",
        "runs_summary.csv",
        "evaluations.csv",
        "training_episodes.csv",
        "baselines.csv",
        "frozen_success_vs_steps.png",
        "training_score_vs_steps.png",
        "final_route_gaps.png",
        "terminal_outcomes.png",
    ):
        assert (export_dir / fname).exists(), f"Missing exported file {fname}"

    ui_metrics = compute_protocol_metrics(reg, protocol_id="proto-test-v1")["by_algorithm"]
    exported_summary = json.loads((export_dir / "metrics_summary.json").read_text(encoding="utf-8"))
    assert ui_metrics == exported_summary

    with (export_dir / "runs_summary.csv").open("r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 4

    for algo in ("q_learning", "sarsa"):
        sub = [r for r in csv_rows if r["agent"] == algo]
        completed = [r for r in sub if r["status"] == "completed"]
        wins = [r for r in completed if r["outcome"] == Outcome.WIN.value]
        assert len(completed) == exported_summary[algo]["completed_runs"]
        assert len(wins) == exported_summary[algo]["wins"]
        expected_sf = len(wins) / len(completed)
        assert abs(expected_sf - exported_summary[algo]["success_fraction"]) < 1e-12
        mean_sc = sum(float(r["score"]) for r in completed) / len(completed)
        assert abs(mean_sc - exported_summary[algo]["mean_score"]) < 1e-9

    reg.close()


def test_spawned_training_worker_lifecycle(tmp_path: Path) -> None:
    """Verify spawned worker handles start, progress, save, and completion cleanly."""
    worker = TrainingWorkerClient(str(tmp_path / "worker_runs"))
    cfg = TrainingConfig(
        mission="relay-station",
        algorithm="q_learning",
        seed=11,
        environment_steps=400,
        evaluation_every_steps=200,
        checkpoint_every_steps=200,
        speed_mode="max",
    )
    try:
        worker.start(config=cfg, layout=RELAY_STATION)
        seen_types: set[str] = set()
        deadline = time.perf_counter() + 20.0
        while time.perf_counter() < deadline:
            for ev in worker.poll_events():
                seen_types.add(ev["type"])
            if "completed" in seen_types or "error" in seen_types:
                break
            time.sleep(0.05)
        assert "started" in seen_types
        assert "completed" in seen_types
        assert "error" not in seen_types
    finally:
        worker.shutdown()
