"""Stateful backend controller bridging Next.js UI with authoritative GameMind sessions & worker."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Any

from gamemind.agents.base import Agent
from gamemind.app.heatmap import HeatmapCache, HeatmapData, HeatmapMode
from gamemind.app.sessions import ChallengeSession, PlaySession, TutorialSession
from gamemind.domain.campaign import CAMPAIGN_SECTORS, get_next_campaign_sector
from gamemind.domain.generator import generate_layout, get_fallback_layout
from gamemind.domain.rules import initial_state, simulate_actions
from gamemind.domain.solver import solve
from gamemind.domain.state import Action, Layout, Outcome, State
from gamemind.storage.checkpoints import (
    ArtifactCompatibilityError,
    check_layout_compatibility,
    load_snapshot,
)
from gamemind.storage.naming import friendly_map_name, migrate_existing_names
from gamemind.storage.registry import StorageRegistry, UserSettings
from gamemind.storage.traces import EpisodeTrace, verify_trace_replay
from gamemind.training.evaluation import evaluate_policy
from gamemind.training.runner import TrainingConfig
from gamemind.training.worker import TrainingWorkerClient


def load_builtin_maps(project_root: Path) -> list[Layout]:
    """Load all 8 Campaign Sectors plus any maps declared in maps/benchmark_manifest.json."""
    layouts: list[Layout] = []
    seen: set[str] = set()

    # Campaign sectors S01..S08 first (includes Relay Station, Starter Deck, Split Corridor, Vault Gauntlet).
    for sector in CAMPAIGN_SECTORS:
        if sector.layout.content_hash not in seen:
            layouts.append(sector.layout)
            seen.add(sector.layout.content_hash)

    relay_path = project_root / "maps" / "relay_station.json"
    if relay_path.exists():
        try:
            lay = Layout.from_json_file(relay_path)
            if lay.content_hash not in seen:
                layouts.append(lay)
                seen.add(lay.content_hash)
        except Exception:
            pass

    manifest_path = project_root / "maps" / "benchmark_manifest.json"
    if manifest_path.exists():
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in raw.get("maps", []):
                lay = Layout.from_dict(item)
                if lay.content_hash not in seen:
                    layouts.append(lay)
                    seen.add(lay.content_hash)
            opt_exp = raw.get("optional_expert_map")
            if isinstance(opt_exp, dict):
                lay = Layout.from_dict(opt_exp)
                if lay.content_hash not in seen:
                    layouts.append(lay)
                    seen.add(lay.content_hash)
        except Exception:
            pass

    if not layouts:
        layouts.append(get_fallback_layout("Standard", seed=0))
    return layouts


def serialize_heatmap(hm: HeatmapData) -> dict[str, Any]:
    """Convert HeatmapData into RFC-8259 compliant JSON (NaN -> null)."""
    values_grid: list[list[float | None]] = []
    for y in range(hm.values.shape[0]):
        row: list[float | None] = []
        for x in range(hm.values.shape[1]):
            v = float(hm.values[y, x])
            row.append(None if not math.isfinite(v) else round(v, 5))
        values_grid.append(row)

    visits_grid: list[list[int]] | None = None
    if hm.visit_counts is not None:
        visits_grid = [
            [int(hm.visit_counts[y, x]) for x in range(hm.visit_counts.shape[1])]
            for y in range(hm.visit_counts.shape[0])
        ]

    return {
        "layout_id": hm.layout_id,
        "model_revision": hm.model_revision,
        "battery": hm.battery,
        "core_mask": hm.core_mask,
        "turns_used": hm.turns_used,
        "mode": hm.mode,
        "selected_action": int(hm.selected_action) if hm.selected_action is not None else None,
        "values": values_grid,
        "best_actions": [
            [int(hm.best_actions[y, x]) for x in range(hm.best_actions.shape[1])]
            for y in range(hm.best_actions.shape[0])
        ],
        "cell_status": [list(row) for row in hm.cell_status],
        "visit_counts": visits_grid,
        "vmin": round(hm.vmin, 5),
        "vmax": round(hm.vmax, 5),
        "is_dqn": hm.is_dqn,
        "has_valid_cells": hm.has_valid_cells,
        "all_values_equal": hm.all_values_equal,
        "header_summary": hm.header_summary,
    }


class AppBackendState:
    """In-process state manager owned by the FastAPI application lifespan."""

    def __init__(
        self,
        *,
        project_root: Path | None = None,
        runs_dir: Path | None = None,
        force_temporary: bool = False,
    ) -> None:
        self.project_root = (project_root or Path.cwd()).resolve()
        self.registry = StorageRegistry(
            runs_dir or (self.project_root / "runs"),
            force_temporary=force_temporary,
        )
        self.builtin_maps = load_builtin_maps(self.project_root)
        deleted_ids = self.registry.list_deleted_mission_ids()
        for lay in self.builtin_maps:
            if lay.layout_id not in deleted_ids:
                self.registry.register_mission(lay)
        # Ensure at least one mission always exists even if all were somehow removed externally.
        if not self.registry.list_missions() and self.builtin_maps:
            self.registry.register_mission(self.builtin_maps[0])
        # Upgrade any legacy mission names & auto-generated model labels idempotently.
        migrate_existing_names(self.registry)

        self.settings: UserSettings = self.registry.settings
        self.current_layout: Layout = self._resolve_initial_layout()

        # Loaded frozen model for Watch / Challenge / Practice Hint
        self.loaded_artifact_id: str | None = None
        self.loaded_artifact_label: str | None = None
        self.loaded_artifact_algorithm: str | None = None
        self.loaded_agent: Agent | None = None
        self.loaded_transfer_warning: str | None = None
        self._agent_cache: dict[str, tuple[Agent, str]] = {}

        # Active sessions
        self.gauntlet: dict[str, Any] | None = None
        self.play_session = PlaySession(self.current_layout)
        self.tutorial_session = TutorialSession()
        self.challenge_session: ChallengeSession | None = None
        self.ai_duel_result: dict[str, Any] | None = None
        self.heatmap_cache = HeatmapCache()
        self.last_result: dict[str, Any] | None = None

        # Background training worker & live telemetry
        self.worker = TrainingWorkerClient(str(self.registry.base_dir))
        self.train_status: str = "idle"
        self.train_paused: bool = False
        self.train_active_run_id: str | None = None
        self.train_progress: dict[str, Any] | None = None
        self.train_score_curve: list[dict[str, float]] = []
        self.train_eval_curve: list[dict[str, Any]] = []
        self.train_last_saved: dict[str, Any] | None = None
        self.train_error: str | None = None

        self._autoload_first_compatible_model()

    def _resolve_initial_layout(self) -> Layout:
        if self.settings.last_mission_id:
            found = self.registry.get_mission(self.settings.last_mission_id)
            if found is not None:
                return found
        # Default to Relay Station when present so first-time launch stays canonical.
        relay = self.registry.get_mission("relay-station")
        if relay is not None:
            return relay
        indexed = self.registry.list_missions()
        if indexed:
            return indexed[0]
        return self.builtin_maps[0]

    def _autoload_first_compatible_model(self) -> None:
        # Prefer final inference models first, then fallback to compatible checkpoints.
        for kind in ("inference", "checkpoint"):
            for art in self.registry.list_artifacts(kind=kind):
                ok, _ = check_layout_compatibility(art, self.current_layout)
                if ok:
                    try:
                        self.load_model_for_play(art["artifact_id"])
                        return
                    except Exception:
                        continue

    def build_play_session(
        self,
        layout: Layout,
        *,
        practice_mode: bool = False,
        fog_of_war: bool = False,
        ghost_mode: str = "none",
    ) -> PlaySession:
        """Create a PlaySession with optional BFS Optimal or Loaded AI Ghost Shadow trajectory."""
        resolved_ghost_mode = ghost_mode if ghost_mode in ("none", "bfs", "ai") else "none"
        ghost_label: str | None = None
        ghost_states: list[State] = []
        ghost_outcome: str | None = None

        if resolved_ghost_mode == "bfs":
            sol = solve(layout, verify=False)
            if sol is not None:
                steps, _, out = simulate_actions(layout, sol)
                ghost_states = [initial_state(layout)] + [s.next_state for s in steps]
                ghost_label = f"BFS Optimal ({len(sol)}T)"
                ghost_outcome = out.value
            else:
                resolved_ghost_mode = "none"
        elif resolved_ghost_mode == "ai":
            agent: Agent | None = None
            label: str | None = None
            if self.loaded_artifact_id is not None:
                art = self.registry.get_artifact(self.loaded_artifact_id)
                if art is not None and check_layout_compatibility(art, layout)[0]:
                    agent = self.loaded_agent
                    label = self.loaded_artifact_label
            if agent is None:
                for kind in ("inference", "checkpoint"):
                    for art in self.registry.list_artifacts(kind=kind):
                        if check_layout_compatibility(art, layout)[0]:
                            try:
                                loaded = load_snapshot(
                                    art["artifact_id"],
                                    purpose="play",
                                    expected_layout=layout,
                                    registry=self.registry,
                                    device="cpu",
                                )
                                agent = loaded.agent
                                label = str(art["display_label"])
                                break
                            except Exception:
                                continue
                    if agent is not None:
                        break
            if agent is not None:
                ev = evaluate_policy(agent, layout, controller_name=label or agent.algorithm_name)
                ghost_states = [ev.trace.initial_state] + [s.next_state for s in ev.trace.steps]
                ghost_label = label or agent.algorithm_name.upper()
                ghost_outcome = ev.outcome.value
            else:
                resolved_ghost_mode = "none"

        return PlaySession(
            layout=layout,
            practice_mode=practice_mode,
            fog_of_war=fog_of_war,
            ghost_mode=resolved_ghost_mode,
            ghost_label=ghost_label,
            ghost_states=ghost_states,
            ghost_outcome=ghost_outcome,
        )

    def start_gauntlet(
        self,
        *,
        seed: int | None = None,
        fog_of_war: bool = False,
        ghost_mode: str = "none",
    ) -> dict[str, Any]:
        """Start an Endless Gauntlet streak run escalating Training -> Standard -> Expert."""
        seed_base = int(seed) if seed is not None else random.randint(1000, 99999)
        gen = generate_layout("Training", seed_base)
        layout = gen.layout
        self.registry.register_mission(layout)
        self.current_layout = layout
        self.settings.last_mission_id = layout.layout_id
        self.registry.save_settings(self.settings)
        self.challenge_session = None
        self.heatmap_cache.clear()
        self.gauntlet = {
            "active": True,
            "seed_base": seed_base,
            "stage_number": 1,
            "streak": 0,
            "total_score": 0.0,
            "tier": "Training",
            "fog_of_war": fog_of_war,
            "ghost_mode": ghost_mode,
            "finished": False,
            "stage_won": False,
        }
        self.play_session = self.build_play_session(
            layout,
            practice_mode=False,
            fog_of_war=fog_of_war,
            ghost_mode=ghost_mode,
        )
        return self.serialize_play()

    def advance_gauntlet(self) -> dict[str, Any]:
        """Advance a won Endless Gauntlet stage to the next procedurally generated map."""
        if not self.gauntlet or not self.gauntlet.get("active") or self.gauntlet.get("finished"):
            raise ValueError("No active Gauntlet streak ready to advance.")
        if not self.gauntlet.get("stage_won"):
            raise ValueError("Win the current Gauntlet sector before advancing.")
        next_stage = int(self.gauntlet["stage_number"]) + 1
        streak = int(self.gauntlet["streak"])
        tier = "Training" if streak < 2 else ("Standard" if streak < 5 else "Expert")
        next_seed = int(self.gauntlet["seed_base"]) + next_stage * 17
        gen = generate_layout(tier, next_seed)
        layout = gen.layout
        self.registry.register_mission(layout)
        self.current_layout = layout
        self.settings.last_mission_id = layout.layout_id
        self.registry.save_settings(self.settings)
        self.challenge_session = None
        self.heatmap_cache.clear()
        self.gauntlet["stage_number"] = next_stage
        self.gauntlet["tier"] = tier
        self.gauntlet["stage_won"] = False
        self.play_session = self.build_play_session(
            layout,
            practice_mode=False,
            fog_of_war=bool(self.gauntlet.get("fog_of_war", False)),
            ghost_mode=str(self.gauntlet.get("ghost_mode", "none")),
        )
        return self.serialize_play()

    def shutdown(self) -> None:
        self.worker.shutdown()
        self.registry.close()

    # ------------------------------------------------------------------
    # Missions & Models
    # ------------------------------------------------------------------
    def select_layout(self, layout: Layout) -> dict[str, Any]:
        self.current_layout = layout
        self.registry.register_mission(layout)
        self.settings.last_mission_id = layout.layout_id
        self.registry.save_settings(self.settings)
        self.gauntlet = None
        self.challenge_session = None
        self.ai_duel_result = None
        self.play_session = self.build_play_session(layout)
        self.heatmap_cache.clear()

        compat_warning: str | None = None
        if self.loaded_artifact_id is not None:
            art = self.registry.get_artifact(self.loaded_artifact_id)
            if art is not None:
                ok, reason = check_layout_compatibility(art, layout)
                if not ok:
                    compat_warning = reason
        if compat_warning is not None or self.loaded_artifact_id is None:
            # Automatically pick a compatible model for this map if one already exists.
            prev_id = self.loaded_artifact_id
            self._autoload_first_compatible_model()
            if self.loaded_artifact_id != prev_id:
                compat_warning = None
        return {
            "layout": layout.to_dict(),
            "compatibility_warning": compat_warning,
        }

    def delete_mission(self, layout_id: str) -> dict[str, Any]:
        """Remove a built-in or indexed mission from the mission list while preserving run logs."""
        target = self.registry.get_mission(layout_id)
        if target is None:
            raise KeyError(f"Mission {layout_id!r} not found.")

        all_missions = self.registry.list_missions()
        if len(all_missions) <= 1:
            raise ValueError(
                "Cannot delete the last remaining mission. Generate a new map or restore built-ins first."
            )

        if self.worker.is_running:
            active_train_layout = (
                self.train_progress.get("layout_id")
                if isinstance(self.train_progress, dict)
                else None
            )
            if active_train_layout == layout_id or self.current_layout.layout_id == layout_id:
                raise ValueError("Cannot delete a mission while a training run is active on it.")

        builtin_ids = {m.layout_id for m in self.builtin_maps}
        is_builtin = layout_id in builtin_ids
        self.registry.remove_mission(layout_id, record_tombstone=is_builtin)

        if self.current_layout.layout_id == layout_id:
            remaining = self.registry.list_missions()
            self.select_layout(remaining[0])

        deleted_builtins = len(self.registry.list_deleted_mission_ids() & builtin_ids)
        return {
            "removed": True,
            "layout_id": layout_id,
            "message": f"Removed mission \"{target.name}\".",
            "current_layout": self.current_layout.to_dict(),
            "deleted_builtin_count": deleted_builtins,
        }

    def restore_builtin_missions(self) -> dict[str, Any]:
        """Restore all built-in campaign/fixture missions that were previously deleted."""
        self.registry.clear_deleted_missions()
        for lay in self.builtin_maps:
            self.registry.register_mission(lay)
        migrate_existing_names(self.registry)
        return {
            "restored": len(self.builtin_maps),
            "deleted_builtin_count": 0,
        }

    def load_model_for_play(self, artifact_id: str) -> dict[str, Any]:
        loaded = load_snapshot(
            artifact_id,
            purpose="play",
            expected_layout=self.current_layout,
            registry=self.registry,
            device="cpu",
        )
        if self.loaded_artifact_id is not None:
            self.registry.in_use_artifacts.discard(self.loaded_artifact_id)

        self.loaded_artifact_id = loaded.artifact_id
        self.loaded_artifact_label = str(
            loaded.manifest.get("display_label", loaded.artifact_id)
        )
        self.loaded_artifact_algorithm = str(loaded.manifest.get("algorithm", "unknown"))
        self.loaded_agent = loaded.agent
        self.loaded_transfer_warning = loaded.transfer_warning
        self._agent_cache[loaded.artifact_id] = (loaded.agent, self.loaded_artifact_label)
        self.registry.in_use_artifacts.add(loaded.artifact_id)
        self.heatmap_cache.clear()
        return self.loaded_model_summary()

    def get_agent_for_artifact(
        self,
        artifact_id: str | None,
        layout: Layout,
    ) -> tuple[Agent, str, str | None]:
        """Resolve an Agent by artifact_id (or currently loaded model) with strict compatibility check."""
        if artifact_id is None:
            if self.loaded_agent is None or self.loaded_artifact_id is None:
                raise ArtifactCompatibilityError(
                    "No model is currently loaded. Select a compatible policy in Setup or Model Library."
                )
            art = self.registry.get_artifact(self.loaded_artifact_id)
            if art is not None:
                ok, reason = check_layout_compatibility(art, layout)
                if not ok:
                    raise ArtifactCompatibilityError(reason)
            return self.loaded_agent, self.loaded_artifact_id, self.loaded_transfer_warning

        if artifact_id == self.loaded_artifact_id and self.loaded_agent is not None:
            art = self.registry.get_artifact(artifact_id)
            if art is not None:
                ok, reason = check_layout_compatibility(art, layout)
                if not ok:
                    raise ArtifactCompatibilityError(reason)
            return self.loaded_agent, artifact_id, self.loaded_transfer_warning

        loaded = load_snapshot(
            artifact_id,
            purpose="play",
            expected_layout=layout,
            registry=self.registry,
            device="cpu",
        )
        self._agent_cache[loaded.artifact_id] = (
            loaded.agent,
            str(loaded.manifest.get("display_label", loaded.artifact_id)),
        )
        return loaded.agent, loaded.artifact_id, loaded.transfer_warning

    def loaded_model_summary(self) -> dict[str, Any]:
        compatible = False
        compat_msg = "No model loaded"
        if self.loaded_artifact_id is not None:
            art = self.registry.get_artifact(self.loaded_artifact_id)
            if art is not None:
                compatible, compat_msg = check_layout_compatibility(art, self.current_layout)
        return {
            "artifact_id": self.loaded_artifact_id,
            "display_label": self.loaded_artifact_label,
            "algorithm": self.loaded_artifact_algorithm,
            "compatible": compatible,
            "compatibility_message": compat_msg,
            "transfer_warning": self.loaded_transfer_warning,
        }

    # ------------------------------------------------------------------
    # Session serialization helpers
    # ------------------------------------------------------------------
    def serialize_play(self) -> dict[str, Any]:
        ps = self.play_session
        trail = [[initial_state(ps.layout).x, initial_state(ps.layout).y]] + [
            [s.next_state.x, s.next_state.y] for s in ps.steps
        ]
        last_res = ps.last_result.to_dict() if ps.last_result is not None else None
        reachable, can_reach_charger = ps.reachable_cells()
        next_sec = get_next_campaign_sector(ps.layout.layout_id)
        gauntlet_payload: dict[str, Any] | None = None
        if self.gauntlet is not None:
            gstats = self.registry.get_gauntlet_stats()
            gauntlet_payload = {
                **self.gauntlet,
                "best_streak": gstats["best_streak"],
                "best_total_score": gstats["best_total_score"],
            }
        return {
            "trace_id": ps.trace_id,
            "layout": ps.layout.to_dict(),
            "state": ps.state.to_dict(),
            "score_tenths": ps.score_tenths,
            "score": ps.score,
            "discounted_return": round(ps.discounted_return, 6),
            "outcome": ps.outcome.value,
            "outcome_label": ps.outcome.display_name,
            "paused": ps.paused,
            "is_live": ps.is_live,
            "practice_mode": ps.practice_mode,
            "fog_of_war": ps.fog_of_war,
            "revealed_cells": [[x, y] for (x, y) in sorted(ps.revealed_cells)],
            "ghost_mode": ps.ghost_mode,
            "ghost": ps.ghost_snapshot(),
            "reachable_cells": [[x, y] for (x, y) in reachable],
            "can_reach_charger": can_reach_charger,
            "can_undo": ps.practice_mode and not ps.paused and len(ps.steps) > 0,
            "pulse_hits": ps.pulse_hits,
            "bumps": ps.bumps,
            "star_rating": ps.star_rating,
            "record": self.registry.get_play_record(ps.layout.layout_id),
            "next_sector": (
                {
                    "code": next_sec.code,
                    "layout_id": next_sec.layout.layout_id,
                    "name": next_sec.layout.name,
                }
                if next_sec is not None
                else None
            ),
            "gauntlet": gauntlet_payload,
            "turns_used": ps.state.turns_used,
            "turns_until_pulse": ps.state.turns_until_pulse,
            "pulse_fires_next_turn": ps.state.pulse_fires_next_turn,
            "trail": trail,
            "event_log": list(ps.event_log[-25:]),
            "last_result": last_res,
            "can_hint": (ps.practice_mode or not ps.is_live) and self.loaded_agent is not None,
        }

    def serialize_tutorial(self) -> dict[str, Any]:
        ts = self.tutorial_session
        ps = ts.play
        return {
            "layout": ps.layout.to_dict(),
            "state": ps.state.to_dict(),
            "score": ps.score,
            "outcome": ps.outcome.value,
            "turns_until_pulse": ps.state.turns_until_pulse,
            "pulse_fires_next_turn": ps.state.pulse_fires_next_turn,
            "event_log": list(ps.event_log[-8:]),
            "last_result": ps.last_result.to_dict() if ps.last_result is not None else None,
            "completed_objectives": ts.completed_objectives,
            "checklist": [
                {"label": lbl, "done": done} for lbl, done in ts.checklist()
            ],
        }

    def serialize_challenge(self) -> dict[str, Any] | None:
        cs = self.challenge_session
        if cs is None:
            return None
        init = initial_state(cs.layout)
        h_trail = [[init.x, init.y]] + [[s.next_state.x, s.next_state.y] for s in cs.human_steps]
        a_trail = [[init.x, init.y]] + [[s.next_state.x, s.next_state.y] for s in cs.ai_steps]
        summary = cs.result_summary() if cs.both_finished else None
        return {
            "match_id": cs.match_id,
            "layout": cs.layout.to_dict(),
            "ai_label": cs.ai_label,
            "model_artifact_id": cs.model_artifact_id,
            "is_practice": cs.is_practice,
            "paused": cs.paused,
            "shared_turn": cs.shared_turn,
            "both_finished": cs.both_finished,
            "hints_allowed": cs.hints_allowed,
            "human_finished_first": cs.human_finished_first,
            "human": {
                "state": cs.human_state.to_dict(),
                "score_tenths": cs.human_score_tenths,
                "score": cs.human_score_tenths / 10.0,
                "outcome": cs.human_outcome.value,
                "outcome_label": cs.human_outcome.display_name,
                "turns_used": len(cs.human_steps),
                "turns_until_pulse": cs.human_state.turns_until_pulse,
                "pulse_fires_next_turn": cs.human_state.pulse_fires_next_turn,
                "trail": h_trail,
                "last_result": cs.last_human_result.to_dict() if cs.last_human_result else None,
                "steps": [s.to_dict() for s in cs.human_steps],
            },
            "ai": {
                "state": cs.ai_state.to_dict(),
                "score_tenths": cs.ai_score_tenths,
                "score": cs.ai_score_tenths / 10.0,
                "outcome": cs.ai_outcome.value,
                "outcome_label": cs.ai_outcome.display_name,
                "turns_used": len(cs.ai_steps),
                "turns_until_pulse": cs.ai_state.turns_until_pulse,
                "pulse_fires_next_turn": cs.ai_state.pulse_fires_next_turn,
                "trail": a_trail,
                "last_result": cs.last_ai_result.to_dict() if cs.last_ai_result else None,
                "steps": [s.to_dict() for s in cs.ai_steps] if cs.both_finished else [],
            },
            "summary": summary,
        }

    def finalize_play_if_terminal(self) -> None:
        ps = self.play_session
        if not ps.outcome.is_terminal:
            return
        trace = ps.to_trace()
        trace_path: str | None = None
        if self.registry.storage_available:
            saved = trace.save_json(self.registry.base_dir / "replays" / f"{trace.trace_id}.json")
            trace_path = str(saved.relative_to(self.registry.base_dir))
            if not ps.practice_mode:
                self.registry.record_play_outcome(
                    layout_id=ps.layout.layout_id,
                    won=(ps.outcome is Outcome.WIN),
                    stars=ps.star_rating,
                    turns_used=len(ps.steps),
                    score=ps.score,
                )
        if self.gauntlet is not None and self.gauntlet.get("active") and not self.gauntlet.get("finished"):
            if ps.outcome is Outcome.WIN:
                self.gauntlet["streak"] = int(self.gauntlet["streak"]) + 1
                self.gauntlet["total_score"] = round(
                    float(self.gauntlet["total_score"]) + ps.score, 1
                )
                self.gauntlet["stage_won"] = True
                if self.registry.storage_available:
                    self.registry.record_gauntlet_progress(
                        streak=int(self.gauntlet["streak"]),
                        total_score=float(self.gauntlet["total_score"]),
                        run_finished=False,
                    )
            else:
                self.gauntlet["finished"] = True
                self.gauntlet["stage_won"] = False
                if self.registry.storage_available:
                    self.registry.record_gauntlet_progress(
                        streak=int(self.gauntlet["streak"]),
                        total_score=float(self.gauntlet["total_score"]),
                        run_finished=True,
                    )
        summary = trace.summary()
        summary["stars"] = ps.star_rating
        self.last_result = {
            "kind": "play",
            "summary": summary,
            "layout": ps.layout.to_dict(),
            "trace": trace.to_dict(),
            "trace_path": trace_path,
            "gauntlet": dict(self.gauntlet) if self.gauntlet is not None else None,
        }

    def finalize_challenge_if_complete(self) -> None:
        cs = self.challenge_session
        if cs is None or not cs.both_finished:
            return
        summary = cs.result_summary()
        h_trace, a_trace = cs.build_traces()
        if self.registry.storage_available:
            mdir = self.registry.base_dir / "matches"
            hp = h_trace.save_json(mdir / f"{cs.match_id}_human.json")
            ap = a_trace.save_json(mdir / f"{cs.match_id}_ai.json")
            self.registry.register_match(
                match_id=cs.match_id,
                layout_id=cs.layout.layout_id,
                model_artifact_id=cs.model_artifact_id,
                human_trace_path=str(hp),
                ai_trace_path=str(ap),
                winner=summary["winner"],
                is_practice=cs.is_practice,
                human_summary=summary["human"],
                ai_summary=summary["ai"],
            )
        self.last_result = {
            "kind": "challenge",
            "summary": summary,
            "layout": cs.layout.to_dict(),
            "human_trace": h_trace.to_dict(),
            "ai_trace": a_trace.to_dict(),
        }

    # ------------------------------------------------------------------
    # Worker polling & Training Lab status
    # ------------------------------------------------------------------
    def start_training(
        self,
        *,
        config: TrainingConfig,
        layout: Layout,
        resume_artifact: str | None = None,
    ) -> dict[str, Any]:
        config.validate()
        if self.worker.is_running:
            raise RuntimeError("A training run is already active; stop it before starting another.")

        if resume_artifact is not None:
            load_snapshot(
                resume_artifact,
                purpose="resume",
                expected_layout=layout,
                registry=self.registry,
            )

        self.train_score_curve = []
        self.train_eval_curve = []
        self.train_progress = None
        self.train_paused = False
        self.train_last_saved = None
        self.train_error = None
        self.train_status = "running"

        job_id = self.worker.start(
            config=config,
            layout=layout,
            resume_artifact=resume_artifact,
        )
        return {"job_id": job_id, "status": "running"}

    def poll_worker_events(self) -> list[dict[str, Any]]:
        events = self.worker.poll_events()
        for ev in events:
            etype = ev.get("type")
            if etype == "started":
                self.train_active_run_id = ev.get("run_id")
                self.train_status = "running"
            elif etype == "progress":
                payload = ev["payload"]
                self.train_progress = payload
                step = float(payload["step"])
                if payload.get("recent_mean_score") is not None:
                    self.train_score_curve.append(
                        {
                            "step": step,
                            "score": round(float(payload["recent_mean_score"]), 4),
                            "win_rate": round(float(payload.get("recent_success_rate") or 0.0), 4),
                        }
                    )
                    if len(self.train_score_curve) > 300:
                        self.train_score_curve = self.train_score_curve[-300:]
                ev_hist = payload.get("eval_history") or []
                self.train_eval_curve = [
                    {
                        "step": int(item["step"]),
                        "score": float(item["score"]),
                        "won": bool(item["won"]),
                        "turns": int(item["turns"]),
                    }
                    for item in ev_hist
                ]
            elif etype == "paused":
                self.train_paused = True
                self.train_status = "paused"
            elif etype == "saved":
                self.train_last_saved = {
                    "artifact_id": ev.get("artifact_id"),
                    "kind": ev.get("kind"),
                    "step": ev.get("step"),
                }
            elif etype == "completed":
                self.train_paused = False
                self.train_status = str(ev.get("status", "completed"))
                aid = ev.get("final_inference_artifact_id")
                if aid:
                    try:
                        self.load_model_for_play(aid)
                    except Exception:
                        pass
            elif etype == "error":
                self.train_paused = False
                self.train_status = "error"
                self.train_error = str(ev.get("message", "Training error"))
        return events

    def training_status_snapshot(self) -> dict[str, Any]:
        self.poll_worker_events()
        return {
            "is_running": self.worker.is_running,
            "status": self.train_status,
            "paused": self.train_paused,
            "run_id": self.train_active_run_id,
            "progress": self.train_progress,
            "score_curve": self.train_score_curve,
            "eval_curve": self.train_eval_curve,
            "last_saved": self.train_last_saved,
            "error": self.train_error,
        }

    # ------------------------------------------------------------------
    # Replays listing & lookup
    # ------------------------------------------------------------------
    def list_replays(self, limit: int = 60) -> list[dict[str, Any]]:
        if not self.registry.storage_available:
            return []
        base = self.registry.base_dir
        candidates: list[Path] = []
        for pattern in (
            "replays/*.json",
            "matches/*.json",
            "*/traces/*.json",
            "exports/*/replays/*.json",
        ):
            candidates.extend(base.glob(pattern))
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)

        seen_ids: set[str] = set()
        items: list[dict[str, Any]] = []
        for p in candidates:
            if len(items) >= limit:
                break
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                tid = str(raw.get("trace_id") or p.stem)
                if tid in seen_ids:
                    continue
                seen_ids.add(tid)
                rel = str(p.relative_to(base)).replace("\\", "/")
                items.append(
                    {
                        "trace_id": tid,
                        "path": rel,
                        "controller_name": raw.get("controller_name", "unknown"),
                        "model_revision": raw.get("model_revision", "none"),
                        "layout_id": raw.get("layout", {}).get("layout_id", "unknown"),
                        "outcome": raw.get("outcome", "ongoing"),
                        "total_score": raw.get("total_score", 0.0),
                        "turns_used": len(raw.get("steps", [])),
                    }
                )
            except Exception:
                continue
        return items

    def load_replay_by_path(self, rel_path: str) -> dict[str, Any]:
        base = self.registry.base_dir.resolve()
        target = (base / rel_path).resolve()
        if base not in target.parents and target != base:
            raise ValueError("Invalid replay path outside runs directory")
        if not target.exists():
            raise FileNotFoundError(f"Replay file not found: {rel_path}")
        trace = EpisodeTrace.load_json(target)
        ver = verify_trace_replay(trace)
        return {
            "trace": trace.to_dict(),
            "verification": {
                "matches": ver.matches,
                "ruleset_mismatch": ver.ruleset_mismatch,
                "first_diff_turn": ver.first_diff_turn,
                "message": ver.message,
            },
        }
