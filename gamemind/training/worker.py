"""Spawn-safe multiprocessing background training worker and UI message client."""

from __future__ import annotations

import multiprocessing as mp
import queue
import threading
import time
from typing import Any
import uuid

from gamemind.domain.state import Layout
from gamemind.storage.registry import StorageRegistry
from gamemind.training.runner import TrainingConfig, TrainingControl, TrainingRunner


def _worker_main(
    cmd_queue: mp.Queue,
    event_queue: mp.Queue,
    base_dir: str,
    job_id: str,
    config_dict: dict[str, Any],
    layout_dict: dict[str, Any],
    resume_artifact: str | None,
) -> None:
    """Entry point executed inside the spawned child process."""
    registry = StorageRegistry(base_dir)
    control = TrainingControl(speed_mode=str(config_dict.get("speed_mode", "max")))
    stop_listener = threading.Event()

    def listen_commands() -> None:
        while not stop_listener.is_set():
            try:
                msg = cmd_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if not isinstance(msg, dict) or msg.get("job_id") != job_id:
                continue
            cmd = msg.get("cmd")
            if cmd == "pause":
                control.paused = True
            elif cmd == "resume":
                control.paused = False
            elif cmd == "set_speed":
                sp = str(msg.get("speed_mode", "max"))
                control.speed_mode = sp
            elif cmd == "save":
                control.save_requested_kind = str(msg.get("kind", "checkpoint"))
                control.save_requested_label = msg.get("label")
            elif cmd == "stop":
                control.stop_requested = True
                control.paused = False
                break

    listener = threading.Thread(target=listen_commands, daemon=True)
    listener.start()

    try:
        config = TrainingConfig.from_dict(config_dict)
        layout = Layout.from_dict(layout_dict)

        def on_progress(payload: dict[str, Any]) -> None:
            event_queue.put(
                {
                    "type": "progress",
                    "job_id": job_id,
                    "step": int(payload["step"]),
                    "payload": payload,
                }
            )

        def on_saved(artifact_id: str, kind: str, step: int) -> None:
            event_queue.put(
                {
                    "type": "saved",
                    "job_id": job_id,
                    "step": int(step),
                    "artifact_id": artifact_id,
                    "kind": kind,
                }
            )

        def on_paused(step: int) -> None:
            event_queue.put(
                {
                    "type": "paused",
                    "job_id": job_id,
                    "step": int(step),
                }
            )

        runner = TrainingRunner(
            config=config,
            layout=layout,
            registry=registry,
            control=control,
            on_progress=on_progress,
            on_saved=on_saved,
            on_paused=on_paused,
            resume_from_artifact=resume_artifact,
        )
        event_queue.put(
            {
                "type": "started",
                "job_id": job_id,
                "run_id": runner.run_id,
                "step": 0,
            }
        )
        result = runner.run()
        if result.status == "failed":
            event_queue.put(
                {
                    "type": "error",
                    "job_id": job_id,
                    "run_id": result.run_id,
                    "step": result.step_count,
                    "message": result.error_message or "Training failed",
                }
            )
        else:
            event_queue.put(
                {
                    "type": "completed",
                    "job_id": job_id,
                    "run_id": result.run_id,
                    "status": result.status,
                    "step": result.step_count,
                    "episodes_completed": result.episodes_completed,
                    "final_inference_artifact_id": result.final_inference_artifact_id,
                    "last_checkpoint_id": result.last_checkpoint_id,
                    "final_eval": (
                        result.final_eval.to_summary_dict() if result.final_eval else None
                    ),
                    "elapsed_sec": result.elapsed_sec,
                    "steps_per_sec": result.steps_per_sec,
                    "first_success_trace_path": result.first_success_trace_path,
                    "recent_episode_trace_path": result.recent_episode_trace_path,
                }
            )
    except Exception as exc:
        event_queue.put(
            {
                "type": "error",
                "job_id": job_id,
                "step": 0,
                "message": str(exc),
            }
        )
    finally:
        stop_listener.set()
        listener.join(timeout=0.5)
        registry.close()


class TrainingWorkerClient:
    """Main-process controller for one active spawned training worker."""

    def __init__(self, base_dir: str) -> None:
        self.base_dir = base_dir
        self._ctx = mp.get_context("spawn")
        self._process: mp.Process | None = None
        self._cmd_queue: mp.Queue | None = None
        self._event_queue: mp.Queue | None = None
        self.active_job_id: str | None = None
        self.last_step_seen: int = -1

    @property
    def is_running(self) -> bool:
        return self._process is not None and self._process.is_alive()

    def start(
        self,
        *,
        config: TrainingConfig,
        layout: Layout,
        resume_artifact: str | None = None,
    ) -> str:
        """Start a new training worker after validating config."""
        config.validate()
        if self.is_running:
            raise RuntimeError("A training job is already active; stop it before starting another.")

        job_id = f"job_{uuid.uuid4().hex[:8]}"
        self.active_job_id = job_id
        self.last_step_seen = -1
        self._cmd_queue = self._ctx.Queue()
        self._event_queue = self._ctx.Queue()
        self._process = self._ctx.Process(
            target=_worker_main,
            args=(
                self._cmd_queue,
                self._event_queue,
                self.base_dir,
                job_id,
                config.to_dict(),
                layout.to_dict(),
                resume_artifact,
            ),
            daemon=True,
        )
        self._process.start()
        return job_id

    def send_command(self, cmd: str, **kwargs: Any) -> bool:
        if not self.is_running or self._cmd_queue is None or self.active_job_id is None:
            return False
        self._cmd_queue.put({"cmd": cmd, "job_id": self.active_job_id, **kwargs})
        return True

    def pause(self) -> bool:
        return self.send_command("pause")

    def resume(self) -> bool:
        return self.send_command("resume")

    def set_speed(self, speed_mode: str) -> bool:
        return self.send_command("set_speed", speed_mode=speed_mode)

    def save(self, kind: str = "checkpoint", label: str | None = None) -> bool:
        return self.send_command("save", kind=kind, label=label)

    def stop(self) -> bool:
        return self.send_command("stop")

    def poll_events(self) -> list[dict[str, Any]]:
        """Drain pending events, dropping stale progress messages while preserving acks."""
        if self._event_queue is None:
            return []

        ack_events: list[dict[str, Any]] = []
        latest_progress: dict[str, Any] | None = None

        while True:
            try:
                ev = self._event_queue.get_nowait()
            except queue.Empty:
                break
            if not isinstance(ev, dict):
                continue
            # Ignore events belonging to previous jobs.
            if ev.get("job_id") != self.active_job_id:
                continue

            ev_type = ev.get("type")
            step = int(ev.get("step", 0))
            if ev_type == "progress":
                if step >= self.last_step_seen:
                    self.last_step_seen = step
                    latest_progress = ev
            else:
                if step > self.last_step_seen:
                    self.last_step_seen = step
                ack_events.append(ev)

        events: list[dict[str, Any]] = []
        if latest_progress is not None:
            events.append(latest_progress)
        events.extend(ack_events)
        return events

    def shutdown(self, timeout: float = 4.0) -> None:
        """Cooperatively stop the child worker process."""
        if self.is_running:
            self.stop()
            deadline = time.perf_counter() + timeout
            while self._process is not None and self._process.is_alive() and time.perf_counter() < deadline:
                time.sleep(0.05)
        if self._process is not None:
            if self._process.is_alive():
                self._process.terminate()
            self._process.join(timeout=1.0)
        self._process = None
        self._cmd_queue = None
        self._event_queue = None
