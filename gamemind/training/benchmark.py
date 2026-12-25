"""Reproducible multi-algorithm, multi-map, multi-seed benchmark orchestrator."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json
import multiprocessing as mp
from pathlib import Path
import time
from typing import Any, Callable

import yaml

from gamemind.domain.state import Layout
from gamemind.storage.export import compute_protocol_metrics, export_evidence
from gamemind.storage.registry import StorageRegistry
from gamemind.training.evaluation import evaluate_baselines
from gamemind.training.runner import TrainingConfig, TrainingRunner, TrainingRunResult


@dataclass
class BenchmarkSpec:
    """Frozen protocol definition for fair algorithm comparison (Section 9)."""

    protocol_id: str
    algorithms: list[str]
    seeds: list[int]
    map_paths: list[str]
    base_config: dict[str, Any]
    export_dir: str | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "BenchmarkSpec":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Benchmark config {path} must be a YAML mapping")
        return cls(
            protocol_id=str(raw.get("protocol_id", "benchmark-v1")),
            algorithms=[str(a) for a in raw.get("algorithms", ["q_learning", "sarsa", "dqn"])],
            seeds=[int(s) for s in raw.get("seeds", [11, 22, 33])],
            map_paths=[str(m) for m in raw.get("maps", ["maps/relay_station.json"])],
            base_config=dict(raw.get("training", {})),
            export_dir=raw.get("export_dir"),
        )


def load_layouts_for_benchmark(map_paths: list[str], root_dir: Path | None = None) -> list[Layout]:
    """Load maps from explicit JSON paths or a benchmark_manifest.json file."""
    base = root_dir or Path.cwd()
    layouts: list[Layout] = []
    for raw_p in map_paths:
        p = Path(raw_p)
        if not p.is_absolute():
            p = (base / p).resolve()
        data = json.loads(p.read_text(encoding="utf-8"))
        if "maps" in data and isinstance(data["maps"], list):
            for m in data["maps"]:
                layouts.append(Layout.from_dict(m))
        else:
            layouts.append(Layout.from_dict(data))
    return layouts


def _run_single_benchmark_job(
    base_dir: str,
    protocol_id: str,
    jkey: str,
    algo: str,
    seed: int,
    layout_dict: dict[str, Any],
    base_config: dict[str, Any],
) -> dict[str, Any]:
    """Execute one benchmark job inside a worker process (spawn-safe)."""
    reg = StorageRegistry(base_dir)
    try:
        lay = Layout.from_dict(layout_dict)
        run_id = f"{protocol_id}__{jkey}"
        cfg_dict = dict(base_config)
        cfg_dict["algorithm"] = algo
        cfg_dict["mission"] = lay.layout_id
        cfg_dict["seed"] = seed
        cfg_dict["protocol_id"] = protocol_id
        cfg_dict["speed_mode"] = "max"
        cfg = TrainingConfig.from_dict(cfg_dict)

        reg.upsert_batch_job(
            protocol_id=protocol_id,
            job_key=jkey,
            algorithm=algo,
            layout_id=lay.layout_id,
            seed=seed,
            status="running",
            run_id=run_id,
        )
        runner = TrainingRunner(config=cfg, layout=lay, registry=reg, run_id=run_id)
        res = runner.run()
        if res.status == "completed":
            reg.upsert_batch_job(
                protocol_id=protocol_id,
                job_key=jkey,
                algorithm=algo,
                layout_id=lay.layout_id,
                seed=seed,
                status="completed",
                run_id=run_id,
            )
        else:
            reg.upsert_batch_job(
                protocol_id=protocol_id,
                job_key=jkey,
                algorithm=algo,
                layout_id=lay.layout_id,
                seed=seed,
                status="failed",
                run_id=run_id,
                error_message=res.error_message or res.status,
            )
        return {
            "job_key": jkey,
            "run_id": run_id,
            "status": res.status,
            "elapsed_sec": res.elapsed_sec,
            "final_eval": res.final_eval.to_summary_dict() if res.final_eval else None,
            "error": res.error_message,
        }
    except Exception as exc:
        reg.upsert_batch_job(
            protocol_id=protocol_id,
            job_key=jkey,
            algorithm=algo,
            layout_id=layout_dict.get("layout_id", ""),
            seed=seed,
            status="failed",
            run_id=f"{protocol_id}__{jkey}",
            error_message=str(exc),
        )
        return {
            "job_key": jkey,
            "run_id": f"{protocol_id}__{jkey}",
            "status": "failed",
            "elapsed_sec": 0.0,
            "final_eval": None,
            "error": str(exc),
        }
    finally:
        reg.close()


def run_benchmark(
    spec: BenchmarkSpec,
    registry: StorageRegistry,
    *,
    root_dir: Path | None = None,
    max_jobs: int | None = None,
    workers: int = 1,
    on_job_event: Callable[[dict[str, Any]], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    do_export: bool = True,
) -> dict[str, Any]:
    """Execute or resume a benchmark protocol sequentially (or with optional parallel workers) with partial-failure recovery (UC-37, T16)."""
    layouts = load_layouts_for_benchmark(spec.map_paths, root_dir=root_dir)
    for lay in layouts:
        registry.register_mission(lay)

    # Evaluate reference baselines once per map.
    all_baselines: list[dict[str, Any]] = []
    for lay in layouts:
        all_baselines.extend(
            evaluate_baselines(
                lay,
                gamma=float(spec.base_config.get("gamma", 0.97)),
                random_seed_count=30,
            )
        )

    # Build deterministic job grid and inspect existing completed jobs to avoid duplication.
    existing = {
        j["job_key"]: j for j in registry.list_batch_jobs(spec.protocol_id)
    }
    job_grid: list[tuple[str, str, Layout, int]] = []
    for lay in layouts:
        for algo in spec.algorithms:
            for seed in spec.seeds:
                jkey = f"{algo}__{lay.layout_id}__s{seed}"
                job_grid.append((jkey, algo, lay, seed))
                if jkey not in existing:
                    registry.upsert_batch_job(
                        protocol_id=spec.protocol_id,
                        job_key=jkey,
                        algorithm=algo,
                        layout_id=lay.layout_id,
                        seed=seed,
                        status="pending",
                    )

    completed_in_call = 0
    skipped_already_done = 0
    failed_in_call = 0
    cancelled = False

    pending_jobs: list[tuple[int, str, str, Layout, int]] = []
    for idx, (jkey, algo, lay, seed) in enumerate(job_grid, start=1):
        prev = existing.get(jkey)
        if prev is not None and prev["status"] == "completed":
            skipped_already_done += 1
            if on_job_event is not None:
                on_job_event(
                    {
                        "event": "skipped",
                        "index": idx,
                        "total": len(job_grid),
                        "job_key": jkey,
                        "run_id": prev["run_id"],
                    }
                )
            continue
        pending_jobs.append((idx, jkey, algo, lay, seed))

    if workers > 1 and registry.storage_available and max_jobs is None and should_cancel is None:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            future_map = {}
            for idx, jkey, algo, lay, seed in pending_jobs:
                if on_job_event is not None:
                    on_job_event(
                        {
                            "event": "started",
                            "index": idx,
                            "total": len(job_grid),
                            "job_key": jkey,
                            "run_id": f"{spec.protocol_id}__{jkey}",
                        }
                    )
                fut = pool.submit(
                    _run_single_benchmark_job,
                    str(registry.base_dir),
                    spec.protocol_id,
                    jkey,
                    algo,
                    seed,
                    lay.to_dict(),
                    spec.base_config,
                )
                future_map[fut] = (idx, jkey)

            for fut in as_completed(future_map):
                idx, jkey = future_map[fut]
                out = fut.result()
                if out["status"] == "completed":
                    completed_in_call += 1
                else:
                    failed_in_call += 1
                if on_job_event is not None:
                    on_job_event(
                        {
                            "event": "finished" if out["status"] == "completed" else "failed",
                            "index": idx,
                            "total": len(job_grid),
                            "job_key": jkey,
                            "run_id": out["run_id"],
                            "status": out["status"],
                            "elapsed_sec": out["elapsed_sec"],
                            "final_eval": out["final_eval"],
                            "error": out.get("error"),
                        }
                    )
    else:
        for idx, jkey, algo, lay, seed in pending_jobs:
            if should_cancel is not None and should_cancel():
                cancelled = True
                break
            if max_jobs is not None and completed_in_call >= max_jobs:
                cancelled = True
                break

            run_id = f"{spec.protocol_id}__{jkey}"
            cfg_dict = dict(spec.base_config)
            cfg_dict["algorithm"] = algo
            cfg_dict["mission"] = lay.layout_id
            cfg_dict["seed"] = seed
            cfg_dict["protocol_id"] = spec.protocol_id
            cfg_dict["speed_mode"] = "max"
            cfg = TrainingConfig.from_dict(cfg_dict)

            registry.upsert_batch_job(
                protocol_id=spec.protocol_id,
                job_key=jkey,
                algorithm=algo,
                layout_id=lay.layout_id,
                seed=seed,
                status="running",
                run_id=run_id,
            )
            if on_job_event is not None:
                on_job_event(
                    {
                        "event": "started",
                        "index": idx,
                        "total": len(job_grid),
                        "job_key": jkey,
                        "run_id": run_id,
                    }
                )

            try:
                runner = TrainingRunner(
                    config=cfg,
                    layout=lay,
                    registry=registry,
                    run_id=run_id,
                )
                res: TrainingRunResult = runner.run()
                if res.status == "completed":
                    completed_in_call += 1
                    registry.upsert_batch_job(
                        protocol_id=spec.protocol_id,
                        job_key=jkey,
                        algorithm=algo,
                        layout_id=lay.layout_id,
                        seed=seed,
                        status="completed",
                        run_id=run_id,
                    )
                else:
                    failed_in_call += 1
                    registry.upsert_batch_job(
                        protocol_id=spec.protocol_id,
                        job_key=jkey,
                        algorithm=algo,
                        layout_id=lay.layout_id,
                        seed=seed,
                        status="failed",
                        run_id=run_id,
                        error_message=res.error_message or res.status,
                    )
                if on_job_event is not None:
                    on_job_event(
                        {
                            "event": "finished",
                            "index": idx,
                            "total": len(job_grid),
                            "job_key": jkey,
                            "run_id": run_id,
                            "status": res.status,
                            "elapsed_sec": res.elapsed_sec,
                            "final_eval": (
                                res.final_eval.to_summary_dict() if res.final_eval else None
                            ),
                        }
                    )
            except Exception as exc:
                failed_in_call += 1
                registry.upsert_batch_job(
                    protocol_id=spec.protocol_id,
                    job_key=jkey,
                    algorithm=algo,
                    layout_id=lay.layout_id,
                    seed=seed,
                    status="failed",
                    run_id=run_id,
                    error_message=str(exc),
                )
                if on_job_event is not None:
                    on_job_event(
                        {
                            "event": "failed",
                            "index": idx,
                            "total": len(job_grid),
                            "job_key": jkey,
                            "error": str(exc),
                        }
                    )

    metrics = compute_protocol_metrics(registry, protocol_id=spec.protocol_id)
    export_path: Path | None = None
    if do_export and registry.storage_available:
        out_dir = (
            Path(spec.export_dir)
            if spec.export_dir
            else (registry.base_dir / "exports" / spec.protocol_id)
        )
        export_path = export_evidence(
            registry,
            out_dir,
            protocol_id=spec.protocol_id,
            baselines=all_baselines,
        )

    return {
        "protocol_id": spec.protocol_id,
        "total_jobs": len(job_grid),
        "completed_in_call": completed_in_call,
        "skipped_already_done": skipped_already_done,
        "failed_in_call": failed_in_call,
        "cancelled": cancelled,
        "export_path": str(export_path) if export_path else None,
        "metrics": metrics["by_algorithm"],
        "baselines": all_baselines,
    }


def run_timing_pilot(
    layout: Layout,
    registry: StorageRegistry,
    *,
    steps: int = 10000,
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """Time a short pilot of Q-Learning, SARSA, and DQN before scheduling full batches (Section 9)."""
    results: list[dict[str, Any]] = []
    for algo in ("q_learning", "sarsa", "dqn"):
        cfg = TrainingConfig(
            mission=layout.layout_id,
            algorithm=algo,
            seed=11,
            environment_steps=steps,
            evaluation_every_steps=steps,
            checkpoint_every_steps=steps,
            device=device,
            speed_mode="max",
        )
        t0 = time.perf_counter()
        runner = TrainingRunner(
            config=cfg,
            layout=layout,
            registry=registry,
            run_id=f"pilot_{algo}_{steps}",
        )
        res = runner.run()
        dt = time.perf_counter() - t0
        results.append(
            {
                "algorithm": algo,
                "steps": steps,
                "device": res.device_used,
                "elapsed_sec": round(dt, 3),
                "steps_per_sec": round(steps / dt, 1) if dt > 0 else 0.0,
                "projected_150k_sec": round((dt / steps) * 150000.0, 1),
            }
        )
    return results
