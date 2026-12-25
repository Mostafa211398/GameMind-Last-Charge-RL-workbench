"""Deterministic RL training runner supporting Q-Learning, SARSA, DQN, pause, speed, and exact resume."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path
import random
import time
from typing import Any, Callable
import uuid

import numpy as np
import torch
import yaml

from gamemind.agents.base import Agent, Decision, LearnDiagnostics, TransitionSample
from gamemind.agents.dqn import DQNAgent, NonFiniteLossError
from gamemind.agents.encoders import LayoutDQNEncoder
from gamemind.agents.tabular import QLearningAgent, SARSAAgent
from gamemind.domain.rules import initial_state, transition
from gamemind.domain.state import RULESET_VERSION, Action, Layout, Outcome, State
from gamemind.storage.checkpoints import (
    deserialize_py_rng_state,
    load_snapshot,
    save_snapshot,
    serialize_py_rng_state,
)
from gamemind.storage.naming import friendly_model_label
from gamemind.storage.registry import StorageRegistry
from gamemind.storage.traces import EpisodeTrace, TraceStep, append_jsonl
from gamemind.training.evaluation import EpisodeEvalResult, evaluate_policy

SPEED_DELAYS: dict[str, float] = {
    "slow": 1.0,    # 1 transition / sec
    "1x": 0.2,      # 5 transitions / sec
    "5x": 0.04,     # 25 transitions / sec
    "max": 0.0,     # Full hardware speed
}


class ConfigValidationError(ValueError):
    """Raised when training hyperparameters or settings fail Section 7 validation."""


@dataclass
class TrainingConfig:
    """Validated training run configuration matching Section 7 YAML contract."""

    ruleset: str = RULESET_VERSION
    mission: str = "relay-station"
    algorithm: str = "q_learning"
    seed: int = 11
    environment_steps: int = 150000
    gamma: float = 0.97
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_fraction: float = 0.75
    alpha: float = 0.2
    initial_q: float = 0.0
    dqn_hidden_units: tuple[int, ...] = (128, 128)
    dqn_optimizer: str = "adam"
    dqn_learning_rate: float = 0.0005
    dqn_replay_capacity: int = 30000
    dqn_warmup_steps: int = 1000
    dqn_batch_size: int = 64
    dqn_update_every_steps: int = 4
    dqn_target_copy_every_steps: int = 1000
    dqn_gradient_norm_limit: float = 10.0
    evaluation_every_steps: int = 5000
    checkpoint_every_steps: int = 25000
    device: str = "cpu"
    protocol_id: str | None = None
    speed_mode: str = "max"
    action_seed: int | None = None
    network_seed: int | None = None
    replay_seed: int | None = None

    def validate(self) -> "TrainingConfig":
        if self.ruleset != RULESET_VERSION:
            raise ConfigValidationError(
                f"Unsupported ruleset {self.ruleset!r}; expected {RULESET_VERSION!r}"
            )
        if self.algorithm not in ("q_learning", "sarsa", "dqn"):
            raise ConfigValidationError(
                f"Unsupported algorithm {self.algorithm!r}; choose q_learning, sarsa, or dqn"
            )
        if self.environment_steps <= 0:
            raise ConfigValidationError("environment_steps must be positive")
        if self.evaluation_every_steps <= 0:
            raise ConfigValidationError("evaluation_every_steps must be positive")
        if self.checkpoint_every_steps <= 0:
            raise ConfigValidationError("checkpoint_every_steps must be positive")
        if not (0.0 <= self.gamma <= 1.0):
            raise ConfigValidationError(f"gamma must be in [0, 1], got {self.gamma}")
        if not (0.0 <= self.epsilon_end <= self.epsilon_start <= 1.0):
            raise ConfigValidationError(
                f"Require 0 <= epsilon_end ({self.epsilon_end}) <= epsilon_start ({self.epsilon_start}) <= 1"
            )
        if not (0.0 < self.epsilon_decay_fraction <= 1.0):
            raise ConfigValidationError(
                f"epsilon_decay_fraction must be in (0, 1], got {self.epsilon_decay_fraction}"
            )
        if not (0.0 < self.alpha <= 1.0):
            raise ConfigValidationError(f"alpha must be in (0, 1], got {self.alpha}")
        if self.dqn_replay_capacity <= 0 or self.dqn_batch_size <= 0:
            raise ConfigValidationError("DQN replay_capacity and batch_size must be positive")
        if self.dqn_batch_size > self.dqn_replay_capacity:
            raise ConfigValidationError(
                f"DQN batch_size ({self.dqn_batch_size}) exceeds replay_capacity ({self.dqn_replay_capacity})"
            )
        if self.dqn_warmup_steps < 0:
            raise ConfigValidationError("DQN warmup_steps cannot be negative")
        if self.dqn_learning_rate <= 0:
            raise ConfigValidationError("DQN learning_rate must be positive")
        if self.dqn_update_every_steps <= 0 or self.dqn_target_copy_every_steps <= 0:
            raise ConfigValidationError("DQN update and target copy intervals must be positive")
        if self.dqn_gradient_norm_limit <= 0:
            raise ConfigValidationError("DQN gradient_norm_limit must be positive")
        if self.speed_mode not in SPEED_DELAYS:
            raise ConfigValidationError(
                f"Unsupported speed_mode {self.speed_mode!r}; choose {list(SPEED_DELAYS)}"
            )
        return self

    def effective_seeds(self) -> dict[str, int]:
        base = int(self.seed)
        return {
            "seed": base,
            "action_seed": int(self.action_seed if self.action_seed is not None else base),
            "network_seed": int(self.network_seed if self.network_seed is not None else base + 1009),
            "replay_seed": int(self.replay_seed if self.replay_seed is not None else base + 2027),
        }

    def epsilon_at(self, step_index: int) -> float:
        decay_steps = max(1.0, self.epsilon_decay_fraction * float(self.environment_steps))
        progress = min(1.0, max(0.0, float(step_index) / decay_steps))
        val = self.epsilon_start - (self.epsilon_start - self.epsilon_end) * progress
        return max(self.epsilon_end, min(self.epsilon_start, val))

    def to_dict(self) -> dict[str, Any]:
        return {
            "ruleset": self.ruleset,
            "mission": self.mission,
            "algorithm": self.algorithm,
            "seed": int(self.seed),
            "environment_steps": int(self.environment_steps),
            "gamma": float(self.gamma),
            "epsilon": {
                "start": float(self.epsilon_start),
                "end": float(self.epsilon_end),
                "linear_decay_fraction": float(self.epsilon_decay_fraction),
            },
            "tabular": {
                "alpha": float(self.alpha),
                "initial_q": float(self.initial_q),
            },
            "dqn": {
                "hidden_units": list(self.dqn_hidden_units),
                "optimizer": self.dqn_optimizer,
                "learning_rate": float(self.dqn_learning_rate),
                "replay_capacity": int(self.dqn_replay_capacity),
                "warmup_steps": int(self.dqn_warmup_steps),
                "batch_size": int(self.dqn_batch_size),
                "update_every_steps": int(self.dqn_update_every_steps),
                "target_copy_every_steps": int(self.dqn_target_copy_every_steps),
                "gradient_norm_limit": float(self.dqn_gradient_norm_limit),
            },
            "evaluation_every_steps": int(self.evaluation_every_steps),
            "checkpoint_every_steps": int(self.checkpoint_every_steps),
            "device": self.device,
            "protocol_id": self.protocol_id,
            "speed_mode": self.speed_mode,
            "seeds": self.effective_seeds(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainingConfig":
        eps = data.get("epsilon", {}) or {}
        tab = data.get("tabular", {}) or {}
        dqn = data.get("dqn", {}) or {}
        seeds = data.get("seeds", {}) or {}
        cfg = cls(
            ruleset=str(data.get("ruleset", RULESET_VERSION)),
            mission=str(data.get("mission", "relay-station")),
            algorithm=str(data.get("algorithm", "q_learning")),
            seed=int(data.get("seed", 11)),
            environment_steps=int(data.get("environment_steps", 150000)),
            gamma=float(data.get("gamma", 0.97)),
            epsilon_start=float(eps.get("start", data.get("epsilon_start", 1.0))),
            epsilon_end=float(eps.get("end", data.get("epsilon_end", 0.05))),
            epsilon_decay_fraction=float(
                eps.get("linear_decay_fraction", data.get("epsilon_decay_fraction", 0.75))
            ),
            alpha=float(tab.get("alpha", data.get("alpha", 0.2))),
            initial_q=float(tab.get("initial_q", data.get("initial_q", 0.0))),
            dqn_hidden_units=tuple(int(h) for h in dqn.get("hidden_units", [128, 128])),
            dqn_optimizer=str(dqn.get("optimizer", "adam")),
            dqn_learning_rate=float(dqn.get("learning_rate", 0.0005)),
            dqn_replay_capacity=int(dqn.get("replay_capacity", 30000)),
            dqn_warmup_steps=int(dqn.get("warmup_steps", 1000)),
            dqn_batch_size=int(dqn.get("batch_size", 64)),
            dqn_update_every_steps=int(dqn.get("update_every_steps", 4)),
            dqn_target_copy_every_steps=int(dqn.get("target_copy_every_steps", 1000)),
            dqn_gradient_norm_limit=float(dqn.get("gradient_norm_limit", 10.0)),
            evaluation_every_steps=int(data.get("evaluation_every_steps", 5000)),
            checkpoint_every_steps=int(data.get("checkpoint_every_steps", 25000)),
            device=str(data.get("device", "cpu")),
            protocol_id=data.get("protocol_id"),
            speed_mode=str(data.get("speed_mode", "max")),
            action_seed=seeds.get("action_seed"),
            network_seed=seeds.get("network_seed"),
            replay_seed=seeds.get("replay_seed"),
        )
        return cfg.validate()

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainingConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ConfigValidationError(f"YAML config {path} must define a mapping")
        return cls.from_dict(raw)


def build_agent(config: TrainingConfig, layout: Layout) -> Agent:
    """Instantiate a fresh Q-Learning, SARSA, or DQN agent from validated config."""
    seeds = config.effective_seeds()
    if config.algorithm == "q_learning":
        return QLearningAgent(
            alpha=config.alpha,
            gamma=config.gamma,
            initial_q=config.initial_q,
            layout_id=layout.layout_id,
        )
    if config.algorithm == "sarsa":
        return SARSAAgent(
            alpha=config.alpha,
            gamma=config.gamma,
            initial_q=config.initial_q,
            layout_id=layout.layout_id,
        )
    if config.algorithm == "dqn":
        return DQNAgent(
            hidden_units=config.dqn_hidden_units,
            gamma=config.gamma,
            learning_rate=config.dqn_learning_rate,
            replay_capacity=config.dqn_replay_capacity,
            warmup_steps=config.dqn_warmup_steps,
            batch_size=config.dqn_batch_size,
            update_every_steps=config.dqn_update_every_steps,
            target_copy_every_steps=config.dqn_target_copy_every_steps,
            gradient_norm_limit=config.dqn_gradient_norm_limit,
            device=config.device,
            network_seed=seeds["network_seed"],
            replay_seed=seeds["replay_seed"],
            layout_id=layout.layout_id,
            layout_scope="single",
        )
    raise ConfigValidationError(f"Unknown algorithm: {config.algorithm!r}")


@dataclass
class TrainingControl:
    """Mutable command bridge allowing worker/UI to pause, change speed, save, or stop."""

    speed_mode: str = "max"
    paused: bool = False
    stop_requested: bool = False
    save_requested_kind: str | None = None
    save_requested_label: str | None = None


@dataclass
class TrainingRunResult:
    """Summary returned when a training session finishes, stops, or fails."""

    run_id: str
    status: str
    step_count: int
    episodes_completed: int
    final_inference_artifact_id: str | None
    last_checkpoint_id: str | None
    final_eval: EpisodeEvalResult | None
    elapsed_sec: float
    steps_per_sec: float
    run_dir: Path
    error_message: str | None = None
    agent: Agent | None = None
    first_success_trace_path: str | None = None
    recent_episode_trace_path: str | None = None
    device_used: str = "cpu"


class TrainingRunner:
    """Executes one deterministic training run (fresh or resumed from checkpoint)."""

    def __init__(
        self,
        *,
        config: TrainingConfig,
        layout: Layout,
        registry: StorageRegistry,
        run_id: str | None = None,
        control: TrainingControl | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        on_saved: Callable[[str, str, int], None] | None = None,
        on_paused: Callable[[int], None] | None = None,
        resume_from_artifact: str | Path | None = None,
    ) -> None:
        self.config = config.validate()
        self.layout = layout
        self.registry = registry
        self.control = control or TrainingControl(speed_mode=self.config.speed_mode)
        self.on_progress = on_progress
        self.on_saved = on_saved
        self.on_paused = on_paused
        self.resume_from_artifact = resume_from_artifact

        self.encoder = LayoutDQNEncoder(layout)
        self.run_id = run_id or f"run_{self.config.algorithm}_{layout.layout_id}_s{self.config.seed}_{uuid.uuid4().hex[:6]}"
        self.run_dir = (self.registry.base_dir / self.run_id).resolve()

        # Live training state (initialized fresh or restored from checkpoint)
        self.agent: Agent
        self.action_rng: random.Random
        self.step_count: int = 0
        self.episodes_completed: int = 0
        self.state: State = initial_state(layout)
        self.obs: np.ndarray | None = None
        self.ep_step_idx: int = 0
        self.ep_score_tenths: int = 0
        self.ep_disc_return: float = 0.0
        self.ep_pulse_hits: int = 0
        self.ep_bumps: int = 0
        self.ep_recharges: int = 0
        self.ep_trace_steps: list[TraceStep] = []
        self.pending_decision: Decision | None = None

        self.recent_scores: deque[float] = deque(maxlen=100)
        self.recent_wins: deque[int] = deque(maxlen=100)
        self.recent_battery_fails: deque[int] = deque(maxlen=100)
        self.first_success_saved: bool = False
        self.first_success_trace_path: str | None = None
        self.recent_episode_trace_path: str | None = None
        self.last_eval: EpisodeEvalResult | None = None
        self.last_checkpoint_id: str | None = None
        self.final_inference_artifact_id: str | None = None
        self.eval_history: list[dict[str, Any]] = []
        self.last_step_snapshot: dict[str, Any] | None = None
        self.device_used: str = "cpu"
        self.device_warning: str | None = None

    def _init_or_restore(self) -> None:
        self.registry.register_mission(self.layout)

        if self.resume_from_artifact is not None:
            requested_steps = int(self.config.environment_steps)
            requested_speed = self.config.speed_mode
            loaded = load_snapshot(
                self.resume_from_artifact,
                purpose="resume",
                expected_layout=self.layout,
                registry=self.registry,
                device=self.config.device,
            )
            assert loaded.training_state is not None
            ts = loaded.training_state
            self.agent = loaded.agent
            self.config = TrainingConfig.from_dict(ts["config"])
            self.config.speed_mode = requested_speed
            # Allow continuing training beyond a completed checkpoint's original budget
            # while preserving exact T12 resume when requested_steps <= original budget.
            if requested_steps > self.config.environment_steps:
                self.config.environment_steps = requested_steps
            self.run_id = str(ts["run_id"])
            self.run_dir = (self.registry.base_dir / self.run_id).resolve()
            self.run_dir.mkdir(parents=True, exist_ok=True)
            if self.registry.storage_available:
                (self.run_dir / "run_manifest.json").write_text(
                    json.dumps(
                        {
                            "run_id": self.run_id,
                            "config": self.config.to_dict(),
                            "layout": self.layout.to_dict(),
                        },
                        indent=2,
                        sort_keys=True,
                    ),
                    encoding="utf-8",
                )

            self.action_rng = random.Random()
            self.action_rng.setstate(deserialize_py_rng_state(ts["action_rng_state"]))

            if isinstance(self.agent, DQNAgent) and "_torch_cpu_rng_state" in ts:
                rng_arr = np.asarray(ts["_torch_cpu_rng_state"], dtype=np.uint8)
                torch.set_rng_state(torch.from_numpy(rng_arr.copy()))

            self.step_count = int(ts["step_count"])
            self.episodes_completed = int(ts["episodes_completed"])
            self.state = State.from_dict(ts["env_state"])
            self.obs = self.encoder.encode(self.state) if not self.agent.is_tabular else None
            self.ep_step_idx = int(ts["ep_step_idx"])
            self.ep_score_tenths = int(ts["ep_score_tenths"])
            self.ep_disc_return = float(ts["ep_disc_return"])
            self.ep_pulse_hits = int(ts["ep_pulse_hits"])
            self.ep_bumps = int(ts["ep_bumps"])
            self.ep_recharges = int(ts["ep_recharges"])
            self.ep_trace_steps = [TraceStep.from_dict(s) for s in ts.get("ep_trace_steps", [])]

            pend = ts.get("pending_decision")
            if pend is not None:
                self.pending_decision = Decision(
                    action=Action(int(pend["action"])),
                    q_values=tuple(float(v) for v in pend["q_values"]),  # type: ignore[arg-type]
                    greedy_actions=tuple(Action(int(a)) for a in pend["greedy_actions"]),
                    explored=bool(pend["explored"]),
                    epsilon=float(pend["epsilon"]),
                    is_unknown_state=bool(pend.get("is_unknown_state", False)),
                )
            else:
                self.pending_decision = None

            self.recent_scores = deque(
                [float(x) for x in ts.get("recent_scores", [])], maxlen=100
            )
            self.recent_wins = deque(
                [int(x) for x in ts.get("recent_wins", [])], maxlen=100
            )
            self.recent_battery_fails = deque(
                [int(x) for x in ts.get("recent_battery_fails", [])], maxlen=100
            )
            self.first_success_saved = bool(ts.get("first_success_saved", False))
            self.first_success_trace_path = ts.get("first_success_trace_path")
            self.recent_episode_trace_path = ts.get("recent_episode_trace_path")
            self.eval_history = list(ts.get("eval_history", []))
            self.last_checkpoint_id = loaded.artifact_id

            # Ensure no double-counting of episodes written after the committed step (Section 11).
            self.registry.truncate_episodes_after_step(self.run_id, self.step_count)
            existing_run = self.registry.get_run(self.run_id)
            if existing_run is None:
                self.registry.create_run(
                    run_id=self.run_id,
                    algorithm=self.config.algorithm,
                    layout_id=self.layout.layout_id,
                    config=self.config.to_dict(),
                    seed=self.config.seed,
                    budget=self.config.environment_steps,
                    device=str(getattr(self.agent, "device", "cpu")),
                    run_dir=self.run_dir,
                    protocol_id=self.config.protocol_id,
                    status="running",
                )
            else:
                self.registry.update_run_status(
                    self.run_id,
                    status="running",
                    step_count=self.step_count,
                    budget=self.config.environment_steps,
                    config=self.config.to_dict(),
                )
        else:
            self.agent = build_agent(self.config, self.layout)
            seeds = self.config.effective_seeds()
            self.action_rng = random.Random(seeds["action_seed"])
            self.step_count = 0
            self.episodes_completed = 0
            self._reset_episode()

            if self.registry.storage_available:
                self.run_dir.mkdir(parents=True, exist_ok=True)
                manifest_path = self.run_dir / "run_manifest.json"
                manifest_path.write_text(
                    json.dumps(
                        {
                            "run_id": self.run_id,
                            "config": self.config.to_dict(),
                            "layout": self.layout.to_dict(),
                        },
                        indent=2,
                        sort_keys=True,
                    ),
                    encoding="utf-8",
                )

            dev_str = str(getattr(self.agent, "device", "cpu"))
            self.registry.create_run(
                run_id=self.run_id,
                algorithm=self.config.algorithm,
                layout_id=self.layout.layout_id,
                config=self.config.to_dict(),
                seed=self.config.seed,
                budget=self.config.environment_steps,
                device=dev_str,
                run_dir=self.run_dir,
                protocol_id=self.config.protocol_id,
                status="running",
            )

        self.device_used = str(getattr(self.agent, "device", "cpu"))
        self.device_warning = getattr(self.agent, "device_warning", None)

    def _reset_episode(self) -> None:
        self.state = initial_state(self.layout)
        self.obs = self.encoder.encode(self.state) if not self.agent.is_tabular else None
        self.ep_step_idx = 0
        self.ep_score_tenths = 0
        self.ep_disc_return = 0.0
        self.ep_pulse_hits = 0
        self.ep_bumps = 0
        self.ep_recharges = 0
        self.ep_trace_steps = []
        self.pending_decision = None

    def _build_training_state_payload(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "config": self.config.to_dict(),
            "step_count": self.step_count,
            "episodes_completed": self.episodes_completed,
            "action_rng_state": serialize_py_rng_state(self.action_rng),
            "env_state": self.state.to_dict(),
            "ep_step_idx": self.ep_step_idx,
            "ep_score_tenths": self.ep_score_tenths,
            "ep_disc_return": self.ep_disc_return,
            "ep_pulse_hits": self.ep_pulse_hits,
            "ep_bumps": self.ep_bumps,
            "ep_recharges": self.ep_recharges,
            "ep_trace_steps": [s.to_dict() for s in self.ep_trace_steps],
            "pending_decision": (
                self.pending_decision.to_dict() if self.pending_decision is not None else None
            ),
            "recent_scores": list(self.recent_scores),
            "recent_wins": list(self.recent_wins),
            "recent_battery_fails": list(self.recent_battery_fails),
            "first_success_saved": self.first_success_saved,
            "first_success_trace_path": self.first_success_trace_path,
            "recent_episode_trace_path": self.recent_episode_trace_path,
            "eval_history": self.eval_history,
        }

    def _run_frozen_eval(self) -> EpisodeEvalResult:
        eval_res = evaluate_policy(
            self.agent,
            self.layout,
            gamma=self.config.gamma,
            model_revision=f"{self.run_id}@step{self.step_count}",
            encoder=self.encoder,
        )
        trace_rel: str | None = None
        if self.registry.storage_available:
            trace_file = self.run_dir / "traces" / f"eval_step_{self.step_count:07d}.json"
            eval_res.trace.save_json(trace_file)
            try:
                trace_rel = str(trace_file.relative_to(self.registry.base_dir))
            except ValueError:
                trace_rel = str(trace_file)

        self.registry.record_episode(
            run_id=self.run_id,
            episode_number=self.episodes_completed,
            is_eval=True,
            training_step=self.step_count,
            completed_steps=eval_res.turns_used,
            raw_score_tenths=eval_res.score_tenths,
            discounted_return=eval_res.discounted_return,
            pickups=eval_res.cores_collected,
            pulse_hits=eval_res.pulse_hits,
            bumps=eval_res.bumps,
            recharges=eval_res.recharges,
            final_battery=eval_res.final_battery,
            outcome=eval_res.outcome.value,
            unknown_lookups=eval_res.unknown_lookups,
            trace_path=trace_rel,
        )
        self.last_eval = eval_res
        self.eval_history.append(
            {
                "step": self.step_count,
                "won": eval_res.won,
                "outcome": eval_res.outcome.value,
                "score": eval_res.score,
                "turns": eval_res.turns_used,
                "route_gap": eval_res.route_gap,
                "unknown_lookups": eval_res.unknown_lookups,
            }
        )
        return eval_res

    def _commit_snapshot(
        self,
        kind: str,
        *,
        label: str | None = None,
        pinned: bool = False,
    ) -> str | None:
        if not self.registry.storage_available:
            return None
        metrics_payload: dict[str, Any] = {
            "step": self.step_count,
            "episodes_completed": self.episodes_completed,
            "recent_mean_score": (
                float(np.mean(self.recent_scores)) if self.recent_scores else 0.0
            ),
            "recent_success_rate": (
                float(np.mean(self.recent_wins)) if self.recent_wins else 0.0
            ),
        }
        if self.last_eval is not None:
            metrics_payload["last_eval"] = self.last_eval.to_summary_dict()

        ts_payload = self._build_training_state_payload() if kind == "checkpoint" else None
        resolved_label = label or friendly_model_label(
            algorithm=self.config.algorithm,
            layout_name=self.layout.name or self.layout.layout_id,
            step=self.step_count,
            kind=kind,
            seed=self.config.seed,
            is_final=(kind == "inference"),
        )
        aid, _ = save_snapshot(
            agent=self.agent,
            layout=self.layout,
            run_id=self.run_id,
            step=self.step_count,
            kind=kind,  # type: ignore[arg-type]
            dest_root=self.run_dir / "artifacts",
            registry=self.registry,
            display_label=resolved_label,
            metrics=metrics_payload,
            training_state=ts_payload,
            pinned=pinned,
        )
        if kind == "checkpoint":
            self.last_checkpoint_id = aid
        else:
            self.final_inference_artifact_id = aid
        if self.on_saved is not None:
            self.on_saved(aid, kind, self.step_count)
        return aid

    def _build_progress_payload(
        self,
        elapsed_sec: float,
        steps_in_session: int,
    ) -> dict[str, Any]:
        eps = self.config.epsilon_at(min(self.step_count, self.config.environment_steps))
        n_recent = len(self.recent_scores)
        sps = steps_in_session / elapsed_sec if elapsed_sec > 1e-6 else 0.0
        payload: dict[str, Any] = {
            "run_id": self.run_id,
            "algorithm": self.config.algorithm,
            "layout_id": self.layout.layout_id,
            "step": self.step_count,
            "budget": self.config.environment_steps,
            "episodes_completed": self.episodes_completed,
            "epsilon": eps,
            "recent_denominator": n_recent,
            "recent_mean_score": float(np.mean(self.recent_scores)) if n_recent else None,
            "recent_success_rate": float(np.mean(self.recent_wins)) if n_recent else None,
            "recent_battery_fail_rate": (
                float(np.mean(self.recent_battery_fails)) if n_recent else None
            ),
            "steps_per_sec": sps,
            "elapsed_sec": elapsed_sec,
            "speed_mode": self.control.speed_mode,
            "paused": self.control.paused,
            "last_eval": self.last_eval.to_summary_dict() if self.last_eval else None,
            "eval_history": self.eval_history[-40:],
            "last_step": self.last_step_snapshot,
            "first_success_trace_path": self.first_success_trace_path,
            "recent_episode_trace_path": self.recent_episode_trace_path,
            "device": self.device_used,
            "device_warning": self.device_warning,
        }
        if isinstance(self.agent, DQNAgent):
            payload["dqn_loss"] = self.agent.last_loss
            payload["replay_size"] = len(self.agent.replay_buffer)
            payload["replay_capacity"] = self.agent.replay_capacity
            payload["opt_steps"] = self.agent.opt_steps
        else:
            payload["table_size"] = getattr(self.agent, "table_size", 0)
        return payload

    def run(self) -> TrainingRunResult:
        """Execute training until budget, stop request, or error."""
        self._init_or_restore()
        start_time = time.perf_counter()
        last_publish_time = 0.0
        steps_in_session = 0
        pending_db_episodes: list[tuple[Any, ...]] = []
        pending_jsonl_lines: list[str] = []
        episodes_jsonl_path = self.run_dir / "episodes.jsonl"

        def flush_db_episodes() -> None:
            if pending_db_episodes:
                self.registry.record_episodes_bulk(pending_db_episodes)
                pending_db_episodes.clear()
            if pending_jsonl_lines and self.registry.storage_available:
                episodes_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                with episodes_jsonl_path.open("a", encoding="utf-8") as fh:
                    fh.writelines(pending_jsonl_lines)
                pending_jsonl_lines.clear()

        try:
            # Step-zero frozen evaluation for fresh runs (Section 9).
            if self.step_count == 0:
                self._run_frozen_eval()
                if self.on_progress is not None:
                    self.on_progress(self._build_progress_payload(0.0, 0))
            elif self.on_progress is not None:
                self.on_progress(self._build_progress_payload(0.0, 0))

            while self.step_count < self.config.environment_steps:
                # Honor pause / save / stop requests at coherent step boundaries.
                if self.control.save_requested_kind is not None:
                    flush_db_episodes()
                    req_kind = self.control.save_requested_kind
                    req_label = self.control.save_requested_label
                    self.control.save_requested_kind = None
                    self.control.save_requested_label = None
                    self._commit_snapshot(req_kind, label=req_label, pinned=True)

                if self.control.stop_requested:
                    flush_db_episodes()
                    self._commit_snapshot("checkpoint")
                    elapsed = time.perf_counter() - start_time
                    sps = steps_in_session / elapsed if elapsed > 1e-6 else 0.0
                    self.registry.update_run_status(
                        self.run_id,
                        status="stopped",
                        step_count=self.step_count,
                        summary={
                            "elapsed_sec": elapsed,
                            "steps_per_sec": sps,
                            "episodes_completed": self.episodes_completed,
                            "min_turns": self.layout.min_turns,
                        },
                        finished=True,
                    )
                    return TrainingRunResult(
                        run_id=self.run_id,
                        status="stopped",
                        step_count=self.step_count,
                        episodes_completed=self.episodes_completed,
                        final_inference_artifact_id=self.final_inference_artifact_id,
                        last_checkpoint_id=self.last_checkpoint_id,
                        final_eval=self.last_eval,
                        elapsed_sec=elapsed,
                        steps_per_sec=sps,
                        run_dir=self.run_dir,
                        agent=self.agent,
                        first_success_trace_path=self.first_success_trace_path,
                        recent_episode_trace_path=self.recent_episode_trace_path,
                        device_used=self.device_used,
                    )

                if self.control.paused:
                    flush_db_episodes()
                    if self.on_paused is not None:
                        self.on_paused(self.step_count)
                    while self.control.paused and not self.control.stop_requested:
                        if self.control.save_requested_kind is not None:
                            req_kind = self.control.save_requested_kind
                            req_label = self.control.save_requested_label
                            self.control.save_requested_kind = None
                            self.control.save_requested_label = None
                            self._commit_snapshot(req_kind, label=req_label, pinned=True)
                        time.sleep(0.05)
                    continue

                step_t0 = time.perf_counter()
                eps = self.config.epsilon_at(self.step_count)

                # Select behavior action (preserving SARSA's previously sampled action).
                keep_trace = (
                    self.control.speed_mode != "max"
                    or not self.first_success_saved
                    or (self.episodes_completed % 50 == 0)
                )
                if self.pending_decision is not None:
                    decision = self.pending_decision
                    self.pending_decision = None
                elif isinstance(self.agent, DQNAgent):
                    decision = self.agent.choose_training_fast(
                        self.state,
                        epsilon=eps,
                        rng=self.action_rng,
                        obs=self.obs,
                        layout=self.layout,
                        need_q_values=keep_trace,
                    )
                else:
                    decision = self.agent.choose(
                        self.state,
                        epsilon=eps,
                        rng=self.action_rng,
                        obs=self.obs,
                        layout=self.layout,
                    )

                # Apply action exactly once via authoritative transition.
                res = transition(
                    self.layout,
                    self.state,
                    decision.action,
                    record_events=(self.control.speed_mode != "max" or not self.first_success_saved),
                )
                next_obs = (
                    self.encoder.encode(res.next_state)
                    if not self.agent.is_tabular
                    else None
                )

                # SARSA: sample next behavior action on-policy BEFORE updating, and carry it forward.
                next_decision: Decision | None = None
                if self.agent.requires_next_action and not res.terminated:
                    next_decision = self.agent.choose(
                        res.next_state,
                        epsilon=eps,
                        rng=self.action_rng,
                        obs=next_obs,
                        layout=self.layout,
                    )

                sample = TransitionSample(
                    state=self.state,
                    action=decision.action,
                    reward=res.reward,
                    next_state=res.next_state,
                    terminated=res.terminated,
                    obs=self.obs,
                    next_obs=next_obs,
                )
                diag: LearnDiagnostics = self.agent.learn(
                    sample,
                    next_action=next_decision.action if next_decision is not None else None,
                )

                # Accumulate episode metrics.
                self.ep_score_tenths += res.reward_tenths
                self.ep_disc_return += res.reward * (self.config.gamma**self.ep_step_idx)
                self.ep_step_idx += 1
                if res.pulse_hit:
                    self.ep_pulse_hits += 1
                if res.bumped:
                    self.ep_bumps += 1
                if res.recharged:
                    self.ep_recharges += 1

                # Keep lightweight episode trace when paced or until first win (for live inspector).
                if keep_trace:
                    td_dict = (
                        {
                            "q_before": diag.q_before,
                            "q_after": diag.q_after,
                            "target": diag.target,
                            "td_error": diag.td_error,
                            "alpha": diag.alpha,
                        }
                        if self.agent.is_tabular and diag.updated
                        else None
                    )
                    self.ep_trace_steps.append(
                        TraceStep.from_step_result(
                            res,
                            q_values=decision.q_values,
                            greedy_actions=tuple(int(a) for a in decision.greedy_actions),
                            explored=decision.explored,
                            epsilon=decision.epsilon,
                            is_unknown_state=decision.is_unknown_state,
                            td_update=td_dict,
                        )
                    )

                # Advance global interaction counter.
                self.step_count += 1
                steps_in_session += 1

                # Update live visual snapshot when needed.
                now = time.perf_counter()
                should_publish = (
                    self.control.speed_mode != "max"
                    or (now - last_publish_time) >= 0.2
                    or self.step_count == self.config.environment_steps
                )
                if should_publish:
                    self.last_step_snapshot = {
                        "prev_state": self.state.to_dict(),
                        "next_state": res.next_state.to_dict(),
                        "action": int(decision.action),
                        "action_label": decision.action.label,
                        "reward": res.reward,
                        "outcome": res.outcome.value,
                        "q_values": list(decision.q_values),
                        "greedy_actions": [int(a) for a in decision.greedy_actions],
                        "explored": decision.explored,
                        "epsilon": decision.epsilon,
                        "diagnostics": diag.to_dict(),
                        "events": [e.to_dict() for e in res.events],
                    }

                # Record completed episode or advance state.
                if res.terminated:
                    self.episodes_completed += 1
                    ep_score = self.ep_score_tenths / 10.0
                    won = res.outcome is Outcome.WIN
                    self.recent_scores.append(ep_score)
                    self.recent_wins.append(1 if won else 0)
                    self.recent_battery_fails.append(
                        1 if res.outcome is Outcome.BATTERY_EMPTY else 0
                    )

                    trace_rel: str | None = None
                    if self.registry.storage_available and self.ep_trace_steps:
                        ep_trace = EpisodeTrace(
                            trace_id=f"{self.run_id}_ep{self.episodes_completed}",
                            layout_data=self.layout.to_dict(),
                            initial_state=initial_state(self.layout),
                            controller_name=self.config.algorithm,
                            model_revision=f"{self.run_id}@step{self.step_count}",
                            ruleset=RULESET_VERSION,
                            gamma=self.config.gamma,
                            steps=list(self.ep_trace_steps),
                            total_score_tenths=self.ep_score_tenths,
                            discounted_return=self.ep_disc_return,
                            outcome=res.outcome,
                            metadata={
                                "is_eval": False,
                                "episode_number": self.episodes_completed,
                                "training_step": self.step_count,
                            },
                        )
                        if won and not self.first_success_saved:
                            self.first_success_saved = True
                            fs_path = self.run_dir / "traces" / "first_success.json"
                            ep_trace.save_json(fs_path)
                            try:
                                trace_rel = str(fs_path.relative_to(self.registry.base_dir))
                            except ValueError:
                                trace_rel = str(fs_path)
                            self.first_success_trace_path = trace_rel
                        elif self.control.speed_mode != "max" or (self.episodes_completed % 50 == 0):
                            rec_path = self.run_dir / "traces" / "recent_episode.json"
                            ep_trace.save_json(rec_path)
                            try:
                                trace_rel = str(rec_path.relative_to(self.registry.base_dir))
                            except ValueError:
                                trace_rel = str(rec_path)
                            self.recent_episode_trace_path = trace_rel

                    pending_db_episodes.append(
                        (
                            self.run_id,
                            self.episodes_completed,
                            0,
                            self.step_count,
                            self.ep_step_idx,
                            self.ep_score_tenths,
                            self.ep_disc_return,
                            res.next_state.cores_collected,
                            self.ep_pulse_hits,
                            self.ep_bumps,
                            self.ep_recharges,
                            res.next_state.battery,
                            res.outcome.value,
                            0,
                            trace_rel,
                        )
                    )
                    if self.registry.storage_available:
                        pending_jsonl_lines.append(
                            json.dumps(
                                {
                                    "episode": self.episodes_completed,
                                    "step": self.step_count,
                                    "turns": self.ep_step_idx,
                                    "score_tenths": self.ep_score_tenths,
                                    "discounted_return": round(self.ep_disc_return, 6),
                                    "outcome": res.outcome.value,
                                    "pulse_hits": self.ep_pulse_hits,
                                    "bumps": self.ep_bumps,
                                    "recharges": self.ep_recharges,
                                    "final_battery": res.next_state.battery,
                                    "epsilon": round(eps, 6),
                                },
                                sort_keys=True,
                            )
                            + "\n"
                        )
                    if len(pending_db_episodes) >= 100:
                        flush_db_episodes()

                    # Clear pending SARSA action and reset episode cleanly.
                    self._reset_episode()
                else:
                    self.state = res.next_state
                    self.obs = next_obs
                    self.pending_decision = next_decision

                # Periodic frozen evaluation (outside training budget & RNG).
                if self.step_count % self.config.evaluation_every_steps == 0:
                    flush_db_episodes()
                    self._run_frozen_eval()
                    should_publish = True

                # Periodic resumable checkpoint.
                if (
                    self.step_count % self.config.checkpoint_every_steps == 0
                    and self.step_count < self.config.environment_steps
                ):
                    flush_db_episodes()
                    self._commit_snapshot("checkpoint")

                if should_publish and self.on_progress is not None:
                    last_publish_time = now
                    self.on_progress(
                        self._build_progress_payload(
                            now - start_time,
                            steps_in_session,
                        )
                    )

                # Playback speed pacing (pure sleep; never touches RNG or updates).
                delay = SPEED_DELAYS.get(self.control.speed_mode, 0.0)
                if delay > 0.0:
                    remaining = delay - (time.perf_counter() - step_t0)
                    while remaining > 0.0 and not self.control.stop_requested and not self.control.paused:
                        sleep_chunk = min(remaining, 0.05)
                        time.sleep(sleep_chunk)
                        delay = SPEED_DELAYS.get(self.control.speed_mode, 0.0)
                        remaining = delay - (time.perf_counter() - step_t0)

            # Budget reached (UC-22): flush, run final frozen evaluation if not just run, commit final artifacts.
            flush_db_episodes()
            if (
                self.last_eval is None
                or not self.eval_history
                or self.eval_history[-1]["step"] != self.step_count
            ):
                self._run_frozen_eval()

            self._commit_snapshot("checkpoint")
            self._commit_snapshot("inference")

            elapsed = time.perf_counter() - start_time
            sps = steps_in_session / elapsed if elapsed > 1e-6 else 0.0
            summary = {
                "elapsed_sec": round(elapsed, 4),
                "steps_per_sec": round(sps, 2),
                "episodes_completed": self.episodes_completed,
                "min_turns": self.layout.min_turns,
                "final_eval": self.last_eval.to_summary_dict() if self.last_eval else None,
                "final_inference_artifact_id": self.final_inference_artifact_id,
                "last_checkpoint_id": self.last_checkpoint_id,
                "incomplete_trailing_episode": self.ep_step_idx > 0,
            }
            self.registry.update_run_status(
                self.run_id,
                status="completed",
                step_count=self.step_count,
                last_checkpoint_id=self.last_checkpoint_id,
                summary=summary,
                finished=True,
            )
            if self.on_progress is not None:
                self.on_progress(self._build_progress_payload(elapsed, steps_in_session))

            return TrainingRunResult(
                run_id=self.run_id,
                status="completed",
                step_count=self.step_count,
                episodes_completed=self.episodes_completed,
                final_inference_artifact_id=self.final_inference_artifact_id,
                last_checkpoint_id=self.last_checkpoint_id,
                final_eval=self.last_eval,
                elapsed_sec=elapsed,
                steps_per_sec=sps,
                run_dir=self.run_dir,
                agent=self.agent,
                first_success_trace_path=self.first_success_trace_path,
                recent_episode_trace_path=self.recent_episode_trace_path,
                device_used=self.device_used,
            )

        except NonFiniteLossError as exc:
            flush_db_episodes()
            elapsed = time.perf_counter() - start_time
            sps = steps_in_session / elapsed if elapsed > 1e-6 else 0.0
            self.registry.update_run_status(
                self.run_id,
                status="failed",
                step_count=self.step_count,
                summary={"error": str(exc), "elapsed_sec": elapsed},
                finished=True,
            )
            return TrainingRunResult(
                run_id=self.run_id,
                status="failed",
                step_count=self.step_count,
                episodes_completed=self.episodes_completed,
                final_inference_artifact_id=self.final_inference_artifact_id,
                last_checkpoint_id=self.last_checkpoint_id,
                final_eval=self.last_eval,
                elapsed_sec=elapsed,
                steps_per_sec=sps,
                run_dir=self.run_dir,
                error_message=str(exc),
                agent=self.agent,
                device_used=self.device_used,
            )
        except Exception as exc:
            flush_db_episodes()
            elapsed = time.perf_counter() - start_time
            sps = steps_in_session / elapsed if elapsed > 1e-6 else 0.0
            self.registry.update_run_status(
                self.run_id,
                status="failed",
                step_count=self.step_count,
                summary={"error": str(exc), "elapsed_sec": elapsed},
                finished=True,
            )
            raise
