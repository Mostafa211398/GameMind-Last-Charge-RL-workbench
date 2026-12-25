"""Export experiment manifests, CSV tables, Matplotlib charts, and representative replays."""

from __future__ import annotations

import csv
import json
import platform
from pathlib import Path
import shutil
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gamemind.domain.state import RULESET_VERSION, Outcome
from gamemind.storage.registry import StorageRegistry, utc_now_iso


class ExportError(OSError):
    """Raised when writing exported evidence fails (original data remains untouched)."""


ALGO_LABELS = {
    "q_learning": "Q-Learning",
    "sarsa": "SARSA",
    "dqn": "DQN",
}
ALGO_COLORS = {
    "q_learning": "#2563eb",
    "sarsa": "#d97706",
    "dqn": "#16a34a",
}


def compute_learning_speed(eval_rows: list[dict[str, Any]]) -> int | None:
    """First checkpoint with three consecutive winning frozen evaluations (3rd checkpoint step)."""
    ordered = sorted(eval_rows, key=lambda r: int(r["training_step"]))
    streak = 0
    for row in ordered:
        if row["outcome"] == Outcome.WIN.value:
            streak += 1
            if streak >= 3:
                return int(row["training_step"])
        else:
            streak = 0
    return None


def compute_protocol_metrics(
    registry: StorageRegistry,
    *,
    run_ids: list[str] | None = None,
    protocol_id: str | None = None,
) -> dict[str, Any]:
    """Compute exact aggregate and per-run metrics from stored raw records."""
    if run_ids is not None:
        runs = [r for rid in run_ids if (r := registry.get_run(rid)) is not None]
    elif protocol_id is not None:
        runs = registry.list_runs(protocol_id=protocol_id)
    else:
        runs = registry.list_runs()

    missions_by_id = {m.layout_id: m for m in registry.list_missions()}

    run_rows: list[dict[str, Any]] = []
    eval_rows_all: list[dict[str, Any]] = []
    train_rows_all: list[dict[str, Any]] = []

    for run in runs:
        rid = run["run_id"]
        algo = run["algorithm"]
        layout_id = run["layout_id"]
        mission = missions_by_id.get(layout_id)
        min_turns = mission.min_turns if mission is not None else run["summary"].get("min_turns")

        eval_eps = registry.list_episodes(rid, is_eval=True)
        train_eps = registry.list_episodes(rid, is_eval=False)

        for ep in eval_eps:
            eval_rows_all.append(
                {
                    "run_id": rid,
                    "algorithm": algo,
                    "map_id": layout_id,
                    "seed": run["seed"],
                    "training_step": int(ep["training_step"]),
                    "outcome": ep["outcome"],
                    "won": 1 if ep["outcome"] == Outcome.WIN.value else 0,
                    "score": int(ep["raw_score_tenths"]) / 10.0,
                    "discounted_return": float(ep["discounted_return"]),
                    "turns": int(ep["completed_steps"]),
                    "pulse_hits": int(ep["pulse_hits"]),
                    "bumps": int(ep["bumps"]),
                    "recharges": int(ep["recharges"]),
                    "final_battery": int(ep["final_battery"]),
                    "unknown_lookups": int(ep["unknown_lookups"]),
                    "trace_path": ep["trace_path"] or "",
                }
            )

        for ep in train_eps:
            train_rows_all.append(
                {
                    "run_id": rid,
                    "algorithm": algo,
                    "map_id": layout_id,
                    "seed": run["seed"],
                    "episode_number": int(ep["episode_number"]),
                    "training_step": int(ep["training_step"]),
                    "outcome": ep["outcome"],
                    "won": 1 if ep["outcome"] == Outcome.WIN.value else 0,
                    "score": int(ep["raw_score_tenths"]) / 10.0,
                    "discounted_return": float(ep["discounted_return"]),
                    "turns": int(ep["completed_steps"]),
                    "pulse_hits": int(ep["pulse_hits"]),
                    "bumps": int(ep["bumps"]),
                    "recharges": int(ep["recharges"]),
                    "final_battery": int(ep["final_battery"]),
                }
            )

        final_eval = eval_eps[-1] if eval_eps else None
        if final_eval is not None:
            outcome = str(final_eval["outcome"])
            won = outcome == Outcome.WIN.value
            turns = int(final_eval["completed_steps"])
            score = int(final_eval["raw_score_tenths"]) / 10.0
            disc_ret = float(final_eval["discounted_return"])
            pulse_hits = int(final_eval["pulse_hits"])
            bumps = int(final_eval["bumps"])
            recharges = int(final_eval["recharges"])
            final_battery = int(final_eval["final_battery"])
            unknown_lookups = int(final_eval["unknown_lookups"])
            trace_path = final_eval["trace_path"] or ""
        else:
            outcome = run["status"]
            won = False
            turns = 0
            score = 0.0
            disc_ret = 0.0
            pulse_hits = 0
            bumps = 0
            recharges = 0
            final_battery = 0
            unknown_lookups = 0
            trace_path = ""

        route_gap = (turns - min_turns) if (won and min_turns is not None) else None
        rel_eff = (min_turns / turns) if (won and min_turns is not None and turns > 0) else None
        learning_speed = compute_learning_speed(eval_eps)

        summary = run["summary"]
        runtime_sec = float(summary.get("elapsed_sec", 0.0))
        steps_per_sec = float(summary.get("steps_per_sec", 0.0))

        run_rows.append(
            {
                "run_id": rid,
                "agent": algo,
                "map_id": layout_id,
                "seed": int(run["seed"]),
                "steps": int(run["step_count"]),
                "budget": int(run["budget"]),
                "status": run["status"],
                "outcome": outcome,
                "won": won,
                "score": score,
                "discounted_return": round(disc_ret, 6),
                "turns": turns,
                "min_turns": min_turns,
                "route_gap": route_gap,
                "relative_efficiency": round(rel_eff, 6) if rel_eff is not None else None,
                "learning_speed_step": learning_speed,
                "pulse_hits": pulse_hits,
                "bumps": bumps,
                "recharges": recharges,
                "final_battery": final_battery,
                "unknown_lookups": unknown_lookups,
                "runtime_sec": round(runtime_sec, 4),
                "steps_per_sec": round(steps_per_sec, 2),
                "device": run["device"],
                "trace_path": trace_path,
            }
        )

    # Aggregate by algorithm
    by_algorithm: dict[str, dict[str, Any]] = {}
    for algo in sorted({r["agent"] for r in run_rows}):
        sub = [r for r in run_rows if r["agent"] == algo]
        completed = [r for r in sub if r["status"] == "completed"]
        wins = [r for r in completed if r["won"]]
        gaps = [r["route_gap"] for r in wins if r["route_gap"] is not None]
        effs = [r["relative_efficiency"] for r in wins if r["relative_efficiency"] is not None]
        scores = [r["score"] for r in completed]
        disc_rets = [r["discounted_return"] for r in completed]
        outcome_counts = {
            Outcome.WIN.value: sum(1 for r in completed if r["outcome"] == Outcome.WIN.value),
            Outcome.BATTERY_EMPTY.value: sum(
                1 for r in completed if r["outcome"] == Outcome.BATTERY_EMPTY.value
            ),
            Outcome.DEADLINE_EXPIRED.value: sum(
                1 for r in completed if r["outcome"] == Outcome.DEADLINE_EXPIRED.value
            ),
        }
        denom = len(completed)
        by_algorithm[algo] = {
            "total_runs": len(sub),
            "completed_runs": denom,
            "missing_or_incomplete": len(sub) - denom,
            "wins": len(wins),
            "success_fraction": (len(wins) / denom) if denom > 0 else 0.0,
            "mean_score": float(np.mean(scores)) if scores else 0.0,
            "min_score": float(np.min(scores)) if scores else 0.0,
            "max_score": float(np.max(scores)) if scores else 0.0,
            "mean_discounted_return": float(np.mean(disc_rets)) if disc_rets else 0.0,
            "mean_route_gap": float(np.mean(gaps)) if gaps else None,
            "route_gaps": gaps,
            "mean_relative_efficiency": float(np.mean(effs)) if effs else None,
            "total_pulse_hits": sum(r["pulse_hits"] for r in completed),
            "total_bumps": sum(r["bumps"] for r in completed),
            "outcome_counts": outcome_counts,
            "mean_runtime_sec": (
                float(np.mean([r["runtime_sec"] for r in completed])) if completed else 0.0
            ),
            "mean_steps_per_sec": (
                float(np.mean([r["steps_per_sec"] for r in completed])) if completed else 0.0
            ),
        }

    return {
        "protocol_id": protocol_id,
        "generated_at": utc_now_iso(),
        "ruleset": RULESET_VERSION,
        "runs": run_rows,
        "evaluations": eval_rows_all,
        "training_episodes": train_rows_all,
        "by_algorithm": by_algorithm,
    }


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def _plot_frozen_success(metrics: dict[str, Any], out_path: Path) -> None:
    evals = metrics["evaluations"]
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=140)
    algos = sorted({r["algorithm"] for r in evals})
    for algo in algos:
        sub = [r for r in evals if r["algorithm"] == algo]
        steps = sorted({r["training_step"] for r in sub})
        ys = []
        for s in steps:
            at_s = [r["won"] for r in sub if r["training_step"] == s]
            ys.append(float(np.mean(at_s)) if at_s else 0.0)
        ax.plot(
            steps,
            ys,
            marker="o",
            markersize=3.5,
            linewidth=2.0,
            label=ALGO_LABELS.get(algo, algo),
            color=ALGO_COLORS.get(algo),
        )
    ax.set_title("Frozen Greedy Evaluation: Success Fraction vs Training Steps")
    ax.set_xlabel("Environment Interactions (Training Steps)")
    ax.set_ylabel("Frozen Evaluation Success Fraction")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    if algos:
        ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_training_score(metrics: dict[str, Any], out_path: Path) -> None:
    eps = metrics["training_episodes"]
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=140)
    algos = sorted({r["algorithm"] for r in eps})
    for algo in algos:
        sub = [r for r in eps if r["algorithm"] == algo]
        if not sub:
            continue
        max_step = max(r["training_step"] for r in sub)
        bin_size = max(1000, ((max_step + 29) // 30 + 999) // 1000 * 1000)
        bins: dict[int, list[float]] = {}
        for r in sub:
            step_val = max(1, int(r["training_step"]))
            b = ((step_val - 1) // bin_size + 1) * bin_size
            bins.setdefault(b, []).append(float(r["score"]))
        xs = sorted(bins.keys())
        means = [float(np.mean(bins[x])) for x in xs]
        stds = [float(np.std(bins[x])) for x in xs]
        color = ALGO_COLORS.get(algo)
        ax.plot(xs, means, linewidth=2.0, label=ALGO_LABELS.get(algo, algo), color=color)
        ax.fill_between(
            xs,
            [m - s for m, s in zip(means, stds)],
            [m + s for m, s in zip(means, stds)],
            alpha=0.14,
            color=color,
        )
    ax.set_title("Exploratory Training: Binned Episode Score vs Training Steps")
    ax.set_xlabel("Environment Interactions (Training Steps)")
    ax.set_ylabel("Exploratory Episode Score (mean +/- 1 std)")
    ax.grid(True, alpha=0.3)
    if algos:
        ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_route_gaps(metrics: dict[str, Any], out_path: Path) -> None:
    runs = metrics["runs"]
    maps = sorted({r["map_id"] for r in runs})
    algos = sorted({r["agent"] for r in runs})

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=140)
    x_positions = np.arange(len(maps))
    width = 0.25 if algos else 0.5
    for idx, algo in enumerate(algos):
        offset = (idx - (len(algos) - 1) / 2.0) * width
        means: list[float] = []
        scatter_x: list[float] = []
        scatter_y: list[float] = []
        for m_i, map_id in enumerate(maps):
            gaps = [
                r["route_gap"]
                for r in runs
                if r["agent"] == algo and r["map_id"] == map_id and r["route_gap"] is not None
            ]
            if gaps:
                means.append(float(np.mean(gaps)))
                for g in gaps:
                    scatter_x.append(float(x_positions[m_i] + offset))
                    scatter_y.append(float(g))
            else:
                means.append(0.0)
        color = ALGO_COLORS.get(algo)
        ax.bar(
            x_positions + offset,
            means,
            width=width * 0.85,
            label=ALGO_LABELS.get(algo, algo),
            color=color,
            alpha=0.75,
        )
        if scatter_x:
            ax.scatter(scatter_x, scatter_y, color="#111827", s=24, zorder=4)

    ax.set_title("Final Frozen Evaluation: Route Gap (Turns Above Shortest Path, Wins Only)")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(maps, rotation=12, ha="right")
    ax.set_ylabel("Route Gap (Extra Actions)")
    ax.grid(True, axis="y", alpha=0.3)
    if algos:
        ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_terminal_outcomes(metrics: dict[str, Any], out_path: Path) -> None:
    by_algo = metrics["by_algorithm"]
    algos = sorted(by_algo.keys())
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=140)
    x = np.arange(len(algos))

    wins = [by_algo[a]["outcome_counts"].get(Outcome.WIN.value, 0) for a in algos]
    battery = [by_algo[a]["outcome_counts"].get(Outcome.BATTERY_EMPTY.value, 0) for a in algos]
    deadline = [by_algo[a]["outcome_counts"].get(Outcome.DEADLINE_EXPIRED.value, 0) for a in algos]

    ax.bar(x, wins, label="Win", color="#16a34a")
    ax.bar(x, battery, bottom=wins, label="Battery Depleted", color="#dc2626")
    ax.bar(
        x,
        deadline,
        bottom=[w + b for w, b in zip(wins, battery)],
        label="Deadline Expired",
        color="#d97706",
    )
    ax.set_title("Final Frozen Evaluation: Terminal Outcome Counts by Algorithm")
    ax.set_xticks(x)
    ax.set_xticklabels([ALGO_LABELS.get(a, a) for a in algos])
    ax.set_ylabel("Completed Final Evaluations")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def export_evidence(
    registry: StorageRegistry,
    output_dir: str | Path,
    *,
    run_ids: list[str] | None = None,
    protocol_id: str | None = None,
    baselines: list[dict[str, Any]] | None = None,
) -> Path:
    """Export manifests, raw CSV tables, Matplotlib figures, and representative replays (UC-41)."""
    out_path = Path(output_dir).resolve()
    try:
        out_path.mkdir(parents=True, exist_ok=True)
        replays_dir = out_path / "replays"
        replays_dir.mkdir(parents=True, exist_ok=True)

        metrics = compute_protocol_metrics(
            registry,
            run_ids=run_ids,
            protocol_id=protocol_id,
        )

        # 1. Manifest JSON
        manifest = {
            "exported_at": utc_now_iso(),
            "protocol_id": protocol_id,
            "ruleset": RULESET_VERSION,
            "environment": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "processor": platform.processor(),
            },
            "run_count": len(metrics["runs"]),
            "by_algorithm": metrics["by_algorithm"],
            "baselines": baselines or [],
        }
        (out_path / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        (out_path / "metrics_summary.json").write_text(
            json.dumps(metrics["by_algorithm"], indent=2, sort_keys=True),
            encoding="utf-8",
        )

        # 2. CSV tables
        _write_csv(
            out_path / "runs_summary.csv",
            [
                "run_id",
                "agent",
                "map_id",
                "seed",
                "steps",
                "budget",
                "status",
                "outcome",
                "won",
                "score",
                "discounted_return",
                "turns",
                "min_turns",
                "route_gap",
                "relative_efficiency",
                "learning_speed_step",
                "pulse_hits",
                "bumps",
                "recharges",
                "final_battery",
                "unknown_lookups",
                "runtime_sec",
                "steps_per_sec",
                "device",
            ],
            metrics["runs"],
        )
        _write_csv(
            out_path / "evaluations.csv",
            [
                "run_id",
                "algorithm",
                "map_id",
                "seed",
                "training_step",
                "outcome",
                "won",
                "score",
                "discounted_return",
                "turns",
                "pulse_hits",
                "bumps",
                "recharges",
                "final_battery",
                "unknown_lookups",
            ],
            metrics["evaluations"],
        )
        _write_csv(
            out_path / "training_episodes.csv",
            [
                "run_id",
                "algorithm",
                "map_id",
                "seed",
                "episode_number",
                "training_step",
                "outcome",
                "won",
                "score",
                "discounted_return",
                "turns",
                "pulse_hits",
                "bumps",
                "recharges",
                "final_battery",
            ],
            metrics["training_episodes"],
        )
        if baselines:
            _write_csv(
                out_path / "baselines.csv",
                sorted({k for b in baselines for k in b.keys()}),
                baselines,
            )

        # 3. Four required charts
        _plot_frozen_success(metrics, out_path / "frozen_success_vs_steps.png")
        _plot_training_score(metrics, out_path / "training_score_vs_steps.png")
        _plot_route_gaps(metrics, out_path / "final_route_gaps.png")
        _plot_terminal_outcomes(metrics, out_path / "terminal_outcomes.png")

        # 4. Copy representative final evaluation replays
        for r in metrics["runs"]:
            tp = r.get("trace_path")
            if tp:
                src = Path(tp)
                if not src.is_absolute():
                    src = registry.base_dir / src
                if src.exists():
                    dst = replays_dir / f"{r['run_id']}_final_eval.json"
                    shutil.copy2(src, dst)

    except Exception as exc:
        raise ExportError(f"Failed to export evidence to {out_path}: {exc}") from exc

    return out_path
