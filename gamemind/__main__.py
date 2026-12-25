"""CLI and Next.js + FastAPI local launcher for GameMind: Last Charge.

Supported commands:
  python -m gamemind                       # Launch FastAPI backend + Next.js Mission Control UI
  python -m gamemind --dev                 # Launch with Next.js dev server (hot reload)
  python -m gamemind serve                 # Run only the local FastAPI + WebSocket backend
  python -m gamemind train --config configs/default.yaml
  python -m gamemind benchmark --config configs/benchmark.yaml
  python -m gamemind eval --artifact <id-or-path> --map maps/relay_station.json
  python -m gamemind export --protocol <protocol_id> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from typing import Any
import urllib.request
import webbrowser


def _resolve_layout(mission_ref: str, project_root: Path, registry: Any) -> Any:
    from gamemind.domain.state import Layout

    p = Path(mission_ref)
    if p.exists():
        return Layout.from_json_file(p)
    cand = project_root / "maps" / f"{mission_ref.replace('-', '_')}.json"
    if cand.exists():
        return Layout.from_json_file(cand)
    found = registry.get_mission(mission_ref)
    if found is not None:
        return found
    manifest = project_root / "maps" / "benchmark_manifest.json"
    if manifest.exists():
        raw = json.loads(manifest.read_text(encoding="utf-8"))
        for m in raw.get("maps", []):
            if m.get("layout_id") == mission_ref:
                return Layout.from_dict(m)
    raise FileNotFoundError(f"Could not resolve mission {mission_ref!r}")


def _cmd_train(args: argparse.Namespace) -> int:
    from gamemind.storage.registry import StorageRegistry
    from gamemind.training.runner import TrainingConfig, TrainingRunner

    root = Path.cwd().resolve()
    registry = StorageRegistry(args.runs_dir)
    try:
        cfg = TrainingConfig.from_yaml(args.config)
        if args.algorithm:
            cfg.algorithm = args.algorithm
        if args.seed is not None:
            cfg.seed = args.seed
        if args.steps is not None:
            cfg.environment_steps = args.steps
        if args.device:
            cfg.device = args.device
        if args.mission:
            cfg.mission = args.mission
        cfg.validate()

        layout = _resolve_layout(cfg.mission, root, registry)
        runner = TrainingRunner(
            config=cfg,
            layout=layout,
            registry=registry,
            run_id=args.run_id,
            resume_from_artifact=args.resume,
        )
        result = runner.run()
        print(
            json.dumps(
                {
                    "run_id": result.run_id,
                    "status": result.status,
                    "steps": result.step_count,
                    "episodes": result.episodes_completed,
                    "elapsed_sec": round(result.elapsed_sec, 3),
                    "steps_per_sec": round(result.steps_per_sec, 1),
                    "device": result.device_used,
                    "final_inference_artifact_id": result.final_inference_artifact_id,
                    "last_checkpoint_id": result.last_checkpoint_id,
                    "final_eval": (
                        result.final_eval.to_summary_dict() if result.final_eval else None
                    ),
                },
                indent=2,
            )
        )
        return 0 if result.status == "completed" else 1
    finally:
        registry.close()


def _cmd_benchmark(args: argparse.Namespace) -> int:
    from gamemind.storage.registry import StorageRegistry
    from gamemind.training.benchmark import BenchmarkSpec, run_benchmark, run_timing_pilot

    root = Path.cwd().resolve()
    registry = StorageRegistry(args.runs_dir)
    try:
        if args.pilot:
            layout = _resolve_layout("relay-station", root, registry)
            res = run_timing_pilot(
                layout, registry, steps=args.pilot_steps, device=args.device or "cpu"
            )
            print(json.dumps(res, indent=2))
            return 0

        spec = BenchmarkSpec.from_yaml(args.config)
        if args.device:
            spec.base_config["device"] = args.device

        def on_ev(ev: dict) -> None:
            e = ev["event"]
            if e == "started":
                print(f"[{ev['index']}/{ev['total']}] START {ev['job_key']}", flush=True)
            elif e == "skipped":
                print(f"[{ev['index']}/{ev['total']}] SKIP (done) {ev['job_key']}", flush=True)
            elif e == "finished":
                fe = ev.get("final_eval") or {}
                print(
                    f"[{ev['index']}/{ev['total']}] DONE {ev['job_key']} -> "
                    f"{fe.get('outcome')} ({fe.get('turns_used')}T, score {fe.get('score')}) "
                    f"in {ev.get('elapsed_sec', 0):.1f}s",
                    flush=True,
                )
            elif e == "failed":
                print(
                    f"[{ev['index']}/{ev['total']}] FAIL {ev['job_key']}: {ev.get('error')}",
                    flush=True,
                )

        summary = run_benchmark(
            spec,
            registry,
            root_dir=root,
            max_jobs=args.max_jobs,
            workers=args.workers,
            on_job_event=on_ev,
        )
        print(json.dumps(summary["metrics"], indent=2))
        if summary.get("export_path"):
            print(f"Exported evidence to: {summary['export_path']}")
        return 0 if summary["failed_in_call"] == 0 else 1
    finally:
        registry.close()


def _cmd_eval(args: argparse.Namespace) -> int:
    from gamemind.storage.checkpoints import load_snapshot
    from gamemind.storage.registry import StorageRegistry
    from gamemind.training.evaluation import evaluate_policy

    root = Path.cwd().resolve()
    registry = StorageRegistry(args.runs_dir)
    try:
        layout = _resolve_layout(args.map, root, registry)
        loaded = load_snapshot(
            args.artifact,
            purpose="play",
            expected_layout=layout,
            registry=registry,
        )
        res = evaluate_policy(loaded.agent, layout, model_revision=loaded.artifact_id)
        print(json.dumps(res.to_summary_dict(), indent=2))
        return 0
    finally:
        registry.close()


def _cmd_export(args: argparse.Namespace) -> int:
    from gamemind.storage.export import export_evidence
    from gamemind.storage.registry import StorageRegistry

    registry = StorageRegistry(args.runs_dir)
    try:
        out = export_evidence(registry, args.out, protocol_id=args.protocol)
        print(f"Exported evidence to {out}")
        return 0
    finally:
        registry.close()


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from gamemind.api.server import create_app

    app = create_app(
        project_root=Path.cwd().resolve(),
        runs_dir=Path(args.runs_dir),
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def _wait_http(url: str, timeout: float = 20.0) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status < 500:
                    return True
        except Exception:
            time.sleep(0.25)
    return False


def _pick_available_port(host: str, preferred: int, max_tries: int = 20) -> int:
    for offset in range(max_tries):
        port = preferred + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    return preferred


def _launch_fullstack(args: argparse.Namespace) -> int:
    root = Path.cwd().resolve()
    web_dir = root / "web"
    if not web_dir.exists():
        print("Error: web/ Next.js frontend directory not found.", file=sys.stderr)
        return 1

    npm_bin = shutil.which("npm.cmd") or shutil.which("npm")
    if npm_bin is None:
        print("Error: npm not found on PATH. Install Node.js 20+ to run the Next.js UI.", file=sys.stderr)
        return 1

    api_port = _pick_available_port("127.0.0.1", args.api_port)
    ui_port = _pick_available_port("127.0.0.1", args.ui_port)
    if api_port != args.api_port:
        print(f"Port {args.api_port} is busy; using API port {api_port}.", flush=True)
    if ui_port != args.ui_port:
        print(f"Port {args.ui_port} is busy; using UI port {ui_port}.", flush=True)
    api_url = f"http://127.0.0.1:{api_port}"
    ui_url = f"http://127.0.0.1:{ui_port}"

    has_build = (web_dir / ".next" / "BUILD_ID").exists()
    next_script = "dev" if (args.dev or not has_build) else "start"

    print(f"Starting GameMind FastAPI backend on {api_url} ...", flush=True)
    api_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "gamemind",
            "--runs-dir",
            str(args.runs_dir),
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(api_port),
        ],
        cwd=str(root),
    )

    ui_proc: subprocess.Popen[bytes] | None = None
    try:
        if not _wait_http(f"{api_url}/api/health", timeout=45.0):
            print("Error: FastAPI backend failed to start in time.", file=sys.stderr)
            return 1

        env = os.environ.copy()
        env["GAMEMIND_API_URL"] = api_url
        env["PORT"] = str(ui_port)
        print(f"Starting Next.js Mission Control UI ({next_script}) on {ui_url} ...", flush=True)
        ui_proc = subprocess.Popen(
            [npm_bin, "run", next_script, "--", "--hostname", "127.0.0.1", "--port", str(ui_port)],
            cwd=str(web_dir),
            env=env,
        )

        if _wait_http(ui_url, timeout=30.0):
            print(f"\nGameMind Mission Control ready at {ui_url}  (Press Ctrl+C to stop)\n", flush=True)
            if not args.no_browser:
                webbrowser.open(ui_url)
        else:
            print(f"Next.js server starting at {ui_url} ...", flush=True)

        while True:
            if api_proc.poll() is not None:
                print("Backend process exited unexpectedly.", file=sys.stderr)
                return 1
            if ui_proc.poll() is not None:
                print("Next.js process exited.", file=sys.stderr)
                return ui_proc.returncode or 0
            time.sleep(0.4)
    except KeyboardInterrupt:
        print("\nShutting down GameMind servers...", flush=True)
        return 0
    finally:
        for proc in (ui_proc, api_proc):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="gamemind",
        description="GameMind: Last Charge — Next.js + FastAPI RL Game & Experiment Lab",
    )
    parser.add_argument("--runs-dir", default="runs", help="Local storage directory (default: runs)")
    parser.add_argument("--dev", action="store_true", help="Launch Next.js in dev mode")
    parser.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--ui-port", type=int, default=3000)
    sub = parser.add_subparsers(dest="command")

    p_serve = sub.add_parser("serve", help="Run only the local FastAPI backend")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    p_train = sub.add_parser("train", help="Run headless RL training from YAML config")
    p_train.add_argument("--config", default="configs/default.yaml")
    p_train.add_argument("--algorithm", choices=["q_learning", "sarsa", "dqn"])
    p_train.add_argument("--mission", help="Override mission ID or JSON path")
    p_train.add_argument("--seed", type=int)
    p_train.add_argument("--steps", type=int)
    p_train.add_argument("--device", choices=["cpu", "cuda"])
    p_train.add_argument("--run-id", help="Explicit run ID")
    p_train.add_argument("--resume", help="Checkpoint artifact ID or path to resume")

    p_bench = sub.add_parser("benchmark", help="Run reproducible multi-algorithm benchmark")
    p_bench.add_argument("--config", default="configs/benchmark.yaml")
    p_bench.add_argument("--device", choices=["cpu", "cuda"])
    p_bench.add_argument("--max-jobs", type=int, help="Optional cap on jobs per invocation")
    p_bench.add_argument("--workers", type=int, default=1, help="Parallel worker processes (default: 1 sequential)")
    p_bench.add_argument("--pilot", action="store_true", help="Run timing pilot only")
    p_bench.add_argument("--pilot-steps", type=int, default=10000)

    p_eval = sub.add_parser("eval", help="Evaluate a saved policy artifact on a map")
    p_eval.add_argument("--artifact", required=True)
    p_eval.add_argument("--map", default="maps/relay_station.json")

    p_export = sub.add_parser("export", help="Export manifests, CSVs, charts, and replays")
    p_export.add_argument("--protocol", default=None)
    p_export.add_argument("--out", required=True)

    args = parser.parse_args(argv)

    if args.command == "serve":
        return _cmd_serve(args)
    if args.command == "train":
        return _cmd_train(args)
    if args.command == "benchmark":
        return _cmd_benchmark(args)
    if args.command == "eval":
        return _cmd_eval(args)
    if args.command == "export":
        return _cmd_export(args)

    return _launch_fullstack(args)


if __name__ == "__main__":
    mp.freeze_support()
    sys.exit(main())
