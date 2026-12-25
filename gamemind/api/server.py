"""FastAPI application exposing all GameMind game, RL, training, heatmap, and benchmark endpoints."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from gamemind.api.schemas import (
    ActionStepRequest,
    AiDuelStartRequest,
    ChallengeStartRequest,
    CustomMapSaveRequest,
    ExportRequest,
    GauntletStartRequest,
    HeatmapRequest,
    MapGenerateRequest,
    MapSelectRequest,
    MapValidateRequest,
    ModelPatchRequest,
    PauseRequest,
    PlayStartRequest,
    SettingsPatchRequest,
    TrainCommandRequest,
    TrainStartRequest,
    WatchEvaluateRequest,
)
from gamemind.api.state import AppBackendState, serialize_heatmap
from gamemind.app.sessions import ChallengeSession, PlaySession, TutorialSession, run_ai_vs_ai_duel
from gamemind.domain.campaign import CAMPAIGN_SECTORS, serialize_campaign_sector
from gamemind.domain.generator import generate_layout
from gamemind.domain.rules import initial_state, simulate_actions
from gamemind.domain.solver import requires_recharge, solve
from gamemind.domain.state import Action, Layout, compute_layout_hash
from gamemind.storage.checkpoints import ArtifactCompatibilityError, check_layout_compatibility
from gamemind.storage.export import ExportError, compute_protocol_metrics, export_evidence
from gamemind.storage.naming import friendly_map_name
from gamemind.storage.registry import UserSettings
from gamemind.storage.traces import verify_trace_replay
from gamemind.training.evaluation import evaluate_baselines, evaluate_policy
from gamemind.training.runner import ConfigValidationError, TrainingConfig


def create_app(
    *,
    project_root: Path | None = None,
    runs_dir: Path | None = None,
    force_temporary: bool = False,
) -> FastAPI:
    backend = AppBackendState(
        project_root=project_root,
        runs_dir=runs_dir,
        force_temporary=force_temporary,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            backend.shutdown()

    app = FastAPI(
        title="GameMind: Last Charge API",
        version="2.0.0",
        lifespan=lifespan,
    )
    app.state.backend = backend

    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------
    # Bootstrap & Settings (UC-01, UC-13, UC-27)
    # ------------------------------------------------------------------
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "storage_available": backend.registry.storage_available}

    @app.get("/api/bootstrap")
    def bootstrap(request: Request) -> dict[str, Any]:
        training_active = backend.worker.is_running
        # Never treat the currently active training job as a crashed/interrupted run.
        unfinished = [] if training_active else backend.registry.list_unfinished_runs()
        host = request.url.hostname or "127.0.0.1"
        port = request.url.port or 8000
        ws_scheme = "wss" if request.url.scheme == "https" else "ws"
        return {
            "current_layout": backend.current_layout.to_dict(),
            "settings": backend.settings.to_dict(),
            "storage_available": backend.registry.storage_available,
            "storage_notice": backend.registry.storage_notice,
            "loaded_model": backend.loaded_model_summary(),
            "counts": {
                "models": len(backend.registry.list_artifacts()),
                "inference_models": len(backend.registry.list_artifacts(kind="inference")),
                "runs": len(backend.registry.list_runs()),
                "missions": len(backend.registry.list_missions()),
            },
            "unfinished_runs": unfinished[:5],
            "training_active": training_active,
            "last_result": backend.last_result,
            "ws_train_url": f"{ws_scheme}://{host}:{port}/ws/train",
        }

    @app.patch("/api/settings")
    def patch_settings(req: SettingsPatchRequest) -> dict[str, Any]:
        cur = backend.settings
        if req.reduced_motion is not None:
            cur.reduced_motion = req.reduced_motion
        if req.high_contrast is not None:
            cur.high_contrast = req.high_contrast
        if req.show_control_hints is not None:
            cur.show_control_hints = req.show_control_hints
        if req.sound_enabled is not None:
            cur.sound_enabled = req.sound_enabled
        if req.color_mode is not None:
            cur.color_mode = req.color_mode
        if req.last_mission_id is not None:
            cur.last_mission_id = req.last_mission_id
        if req.default_device is not None:
            cur.default_device = req.default_device
        saved = backend.registry.save_settings(cur)
        return {"settings": cur.to_dict(), "saved": saved}

    @app.post("/api/settings/reset")
    def reset_settings() -> dict[str, Any]:
        backend.settings = UserSettings()
        backend.registry.save_settings(backend.settings)
        return {"settings": backend.settings.to_dict()}

    # ------------------------------------------------------------------
    # Missions & Seeded Random Map Generator (UC-03, UC-04, UC-05)
    # ------------------------------------------------------------------
    @app.get("/api/maps")
    def list_maps() -> dict[str, Any]:
        missions = backend.registry.list_missions()
        builtin_ids = {m.layout_id for m in backend.builtin_maps}
        deleted_builtins = len(backend.registry.list_deleted_mission_ids() & builtin_ids)
        return {
            "current_layout_id": backend.current_layout.layout_id,
            "deleted_builtin_count": deleted_builtins,
            "maps": [
                {**m.to_dict(), "is_builtin": m.layout_id in builtin_ids}
                for m in missions
            ],
        }

    @app.post("/api/maps/restore-builtins")
    def restore_builtin_maps() -> dict[str, Any]:
        return backend.restore_builtin_missions()

    @app.delete("/api/maps/{layout_id}")
    def delete_map(layout_id: str) -> dict[str, Any]:
        try:
            return backend.delete_mission(layout_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/maps/select")
    def select_map(req: MapSelectRequest) -> dict[str, Any]:
        found = backend.registry.get_mission(req.layout_id)
        if found is None:
            for m in backend.builtin_maps:
                if m.layout_id == req.layout_id:
                    found = m
                    break
        if found is None:
            raise HTTPException(status_code=404, detail=f"Mission {req.layout_id!r} not found.")
        return backend.select_layout(found)

    @app.post("/api/maps/generate")
    async def generate_map(req: MapGenerateRequest) -> dict[str, Any]:
        raw_seed = req.seed
        if isinstance(raw_seed, bool):
            raise HTTPException(status_code=400, detail="Malformed seed: must be an integer.")
        if isinstance(raw_seed, str):
            s = raw_seed.strip()
            if not s or not (s.isdigit() or (s.startswith("-") and s[1:].isdigit())):
                raise HTTPException(
                    status_code=400,
                    detail="Malformed seed: please enter a valid integer seed (e.g. 42).",
                )
            seed_int = int(s)
        else:
            seed_int = int(raw_seed)

        # Generate outside the event loop so concurrent UI requests remain responsive.
        res = await asyncio.to_thread(generate_layout, req.difficulty, seed_int)
        sel = backend.select_layout(res.layout)
        return {
            "layout": res.layout.to_dict(),
            "accepted": res.accepted,
            "used_fallback": res.used_fallback,
            "attempts": res.attempts,
            "rejected_count": res.rejected_count,
            "seed": res.seed,
            "difficulty": res.difficulty,
            "solution_length": res.solution_length,
            "compatibility_warning": sel["compatibility_warning"],
        }

    @app.post("/api/maps/validate")
    async def validate_custom_map(req: MapValidateRequest) -> dict[str, Any]:
        def _validate() -> dict[str, Any]:
            try:
                rows = tuple(str(r) for r in req.rows)
                lay = Layout(rows=rows, layout_id="architect-preview", name="Architect Preview")
            except Exception as exc:
                return {
                    "valid": False,
                    "solvable": False,
                    "min_turns": None,
                    "requires_recharge": False,
                    "solution_trail": [],
                    "error": str(exc),
                }
            sol = solve(lay, verify=False)
            if sol is None:
                return {
                    "valid": True,
                    "solvable": False,
                    "min_turns": None,
                    "requires_recharge": False,
                    "solution_trail": [],
                    "error": "No winning route exists within the 32-turn deadline.",
                }
            req_chg = requires_recharge(lay)
            steps, _, _ = simulate_actions(lay, sol)
            init = initial_state(lay)
            trail = [[init.x, init.y]] + [[s.next_state.x, s.next_state.y] for s in steps]
            return {
                "valid": True,
                "solvable": True,
                "min_turns": len(sol),
                "requires_recharge": req_chg,
                "solution_trail": trail,
                "error": None,
            }

        return await asyncio.to_thread(_validate)

    @app.post("/api/maps/custom")
    async def save_custom_map(req: CustomMapSaveRequest) -> dict[str, Any]:
        clean_name = req.name.strip()
        if not clean_name:
            raise HTTPException(status_code=400, detail="Please enter a name for your custom station.")

        def _build() -> Layout:
            rows = tuple(str(r) for r in req.rows)
            try:
                preview = Layout(rows=rows, layout_id="architect-check", name=clean_name)
            except Exception as exc:
                raise ValueError(str(exc)) from exc
            sol = solve(preview, verify=False)
            if sol is None:
                raise ValueError("Custom map must be solvable within 32 turns before saving.")
            min_t = len(sol)
            req_chg = requires_recharge(preview)
            difficulty = "Expert" if (min_t >= 19 or req_chg) else ("Training" if min_t <= 10 else "Standard")
            chash = compute_layout_hash(rows)
            return Layout(
                rows=rows,
                layout_id=f"custom-{chash[:8]}",
                name=clean_name,
                difficulty=difficulty,
                seed=None,
                generator_version="architect-v1",
                attempt_number=0,
                is_fallback=False,
                min_turns=min_t,
                description=req.description.strip()
                or f"Custom Architect station (par {min_t}T{', recharge mandatory' if req_chg else ''}).",
            )

        try:
            layout = await asyncio.to_thread(_build)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        backend.registry.register_mission(layout)
        compat_warn: str | None = None
        if req.select:
            sel = backend.select_layout(layout)
            compat_warn = sel["compatibility_warning"]
        return {
            "layout": layout.to_dict(),
            "compatibility_warning": compat_warn,
        }

    # ------------------------------------------------------------------
    # Human Play, Campaign, Endless Gauntlet & Interactive Tutorial
    # ------------------------------------------------------------------
    @app.get("/api/play")
    def get_play() -> dict[str, Any]:
        return backend.serialize_play()

    @app.get("/api/play/campaign")
    def get_play_campaign() -> dict[str, Any]:
        records = backend.registry.list_play_records()
        sectors = [
            serialize_campaign_sector(sec, records.get(sec.layout.layout_id))
            for sec in CAMPAIGN_SECTORS
        ]
        total_stars = sum(int(s["best_stars"]) for s in sectors)
        return {
            "sectors": sectors,
            "total_stars": total_stars,
            "max_stars": len(CAMPAIGN_SECTORS) * 3,
            "gauntlet_stats": backend.registry.get_gauntlet_stats(),
        }

    @app.post("/api/play/start")
    def start_play(req: PlayStartRequest) -> dict[str, Any]:
        if req.layout_id:
            found = backend.registry.get_mission(req.layout_id)
            if found is None:
                raise HTTPException(status_code=404, detail=f"Mission {req.layout_id!r} not found.")
            backend.select_layout(found)
        backend.gauntlet = None
        backend.play_session = backend.build_play_session(
            backend.current_layout,
            practice_mode=req.practice_mode,
            fog_of_war=req.fog_of_war,
            ghost_mode=req.ghost_mode,
        )
        return backend.serialize_play()

    @app.post("/api/play/undo")
    def undo_play() -> dict[str, Any]:
        undone = backend.play_session.undo()
        if not undone:
            raise HTTPException(
                status_code=400,
                detail="Undo is only available in Practice Mode when unpaused with at least 1 turn taken.",
            )
        return {"undone": True, "session": backend.serialize_play()}

    @app.post("/api/play/gauntlet/start")
    async def start_gauntlet(req: GauntletStartRequest) -> dict[str, Any]:
        return await asyncio.to_thread(
            backend.start_gauntlet,
            seed=req.seed,
            fog_of_war=req.fog_of_war,
            ghost_mode=req.ghost_mode,
        )

    @app.post("/api/play/gauntlet/next")
    async def next_gauntlet() -> dict[str, Any]:
        try:
            return await asyncio.to_thread(backend.advance_gauntlet)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/play/step")
    def step_play(req: ActionStepRequest) -> dict[str, Any]:
        ps = backend.play_session
        res = ps.apply_action(req.action)
        if res is not None and res.terminated:
            backend.finalize_play_if_terminal()
        return {
            "accepted": res is not None,
            "session": backend.serialize_play(),
            "result": backend.last_result if (res is not None and res.terminated) else None,
        }

    @app.post("/api/play/pause")
    def pause_play(req: PauseRequest) -> dict[str, Any]:
        ps = backend.play_session
        ps.paused = (not ps.paused) if req.paused is None else bool(req.paused)
        return backend.serialize_play()

    @app.get("/api/play/hint")
    def play_hint() -> dict[str, Any]:
        dec = backend.play_session.practice_hint(backend.loaded_agent)
        if dec is None:
            raise HTTPException(
                status_code=400,
                detail="Hints are only available in practice mode (or after finish) with a loaded model.",
            )
        return {"hint": dec.to_dict(), "model": backend.loaded_artifact_label}

    @app.post("/api/tutorial/start")
    def start_tutorial() -> dict[str, Any]:
        backend.tutorial_session = TutorialSession()
        return backend.serialize_tutorial()

    @app.get("/api/tutorial")
    def get_tutorial() -> dict[str, Any]:
        return backend.serialize_tutorial()

    @app.post("/api/tutorial/step")
    def step_tutorial(req: ActionStepRequest) -> dict[str, Any]:
        res = backend.tutorial_session.apply_action(req.action)
        return {
            "accepted": res is not None,
            "tutorial": backend.serialize_tutorial(),
        }

    # ------------------------------------------------------------------
    # Human vs AI Challenge (UC-32..UC-35, T14)
    # ------------------------------------------------------------------
    @app.get("/api/challenge")
    def get_challenge() -> dict[str, Any]:
        return {"session": backend.serialize_challenge()}

    @app.post("/api/challenge/start")
    def start_challenge(req: ChallengeStartRequest) -> dict[str, Any]:
        try:
            agent, aid, transfer_warn = backend.get_agent_for_artifact(
                req.artifact_id,
                backend.current_layout,
            )
            # Keep the globally loaded model synced with the explicitly chosen Duel opponent.
            if req.artifact_id is not None and aid != backend.loaded_artifact_id:
                backend.load_model_for_play(aid)
        except ArtifactCompatibilityError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        art = backend.registry.get_artifact(aid)
        label = str(art["display_label"]) if art is not None else aid
        backend.challenge_session = ChallengeSession(
            layout=backend.current_layout,
            ai_agent=agent,
            ai_label=label,
            model_artifact_id=aid,
            is_practice=req.practice,
        )
        return {
            "session": backend.serialize_challenge(),
            "transfer_warning": transfer_warn,
        }

    @app.post("/api/challenge/step")
    def step_challenge(req: ActionStepRequest) -> dict[str, Any]:
        cs = backend.challenge_session
        if cs is None:
            raise HTTPException(status_code=400, detail="No active challenge session.")
        h_res, a_res = cs.apply_human_action(req.action)
        if cs.both_finished:
            backend.finalize_challenge_if_complete()
        return {
            "accepted": h_res is not None,
            "human_stepped": h_res is not None,
            "ai_stepped": a_res is not None,
            "session": backend.serialize_challenge(),
        }

    @app.post("/api/challenge/ai-step")
    def step_challenge_ai() -> dict[str, Any]:
        cs = backend.challenge_session
        if cs is None:
            raise HTTPException(status_code=400, detail="No active challenge session.")
        a_res = cs.advance_ai_remaining_step()
        if cs.both_finished:
            backend.finalize_challenge_if_complete()
        return {
            "stepped": a_res is not None,
            "session": backend.serialize_challenge(),
        }

    @app.post("/api/challenge/ai-skip")
    def skip_challenge_ai() -> dict[str, Any]:
        cs = backend.challenge_session
        if cs is None:
            raise HTTPException(status_code=400, detail="No active challenge session.")
        skipped = cs.skip_ai_to_completion()
        if cs.both_finished:
            backend.finalize_challenge_if_complete()
        return {
            "skipped_turns": skipped,
            "session": backend.serialize_challenge(),
        }

    @app.post("/api/challenge/pause")
    def pause_challenge(req: PauseRequest) -> dict[str, Any]:
        cs = backend.challenge_session
        if cs is None:
            raise HTTPException(status_code=400, detail="No active challenge session.")
        cs.paused = (not cs.paused) if req.paused is None else bool(req.paused)
        return {"session": backend.serialize_challenge()}

    @app.post("/api/challenge/rematch")
    def rematch_challenge() -> dict[str, Any]:
        cs = backend.challenge_session
        if cs is None:
            raise HTTPException(status_code=400, detail="No active challenge session.")
        backend.challenge_session = cs.rematch()
        return {"session": backend.serialize_challenge()}

    # ------------------------------------------------------------------
    # AI vs AI Head-to-Head Duel Arena
    # ------------------------------------------------------------------
    _BUILTIN_AI_LABELS = {
        "builtin:bfs": "Exact BFS Shortest Path",
        "builtin:greedy": "Nearest-Goal Greedy",
        "builtin:random": "Uniform Random (Seed 11)",
    }

    @app.get("/api/challenge/ai-duel")
    def get_ai_duel() -> dict[str, Any]:
        res = backend.ai_duel_result
        if res is not None and res.get("layout", {}).get("layout_id") != backend.current_layout.layout_id:
            res = None
        return {"duel": res}

    @app.post("/api/challenge/ai-duel")
    def start_ai_duel(req: AiDuelStartRequest) -> dict[str, Any]:
        layout = backend.current_layout
        if req.layout_id:
            found = backend.registry.get_mission(req.layout_id)
            if found is None:
                raise HTTPException(status_code=404, detail=f"Mission {req.layout_id!r} not found.")
            layout = found

        def resolve_side(cid: str) -> tuple[str, str, Any]:
            if cid in _BUILTIN_AI_LABELS:
                return cid, _BUILTIN_AI_LABELS[cid], None
            agent, aid, _ = backend.get_agent_for_artifact(cid, layout)
            art = backend.registry.get_artifact(aid)
            label = str(art["display_label"]) if art is not None else aid
            return aid, label, agent

        try:
            lid, llabel, lagent = resolve_side(req.left_id)
            rid, rlabel, ragent = resolve_side(req.right_id)
            duel = run_ai_vs_ai_duel(
                layout,
                left_id=lid,
                left_label=llabel,
                left_agent=lagent,
                right_id=rid,
                right_label=rlabel,
                right_agent=ragent,
            )
        except (ArtifactCompatibilityError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        backend.ai_duel_result = duel
        return {"duel": duel}

    # ------------------------------------------------------------------
    # Watch, Decision Inspector, Replays & Q-Value Heatmap (UC-28..31, 36, 42)
    # ------------------------------------------------------------------
    @app.post("/api/watch/evaluate-model")
    def watch_evaluate_model(req: WatchEvaluateRequest) -> dict[str, Any]:
        layout = backend.current_layout
        if req.layout_id:
            found = backend.registry.get_mission(req.layout_id)
            if found is None:
                raise HTTPException(status_code=404, detail=f"Mission {req.layout_id!r} not found.")
            layout = found
        try:
            agent, aid, transfer_warn = backend.get_agent_for_artifact(req.artifact_id, layout)
        except ArtifactCompatibilityError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        art = backend.registry.get_artifact(aid)
        label = str(art["display_label"]) if art is not None else aid
        res = evaluate_policy(
            agent,
            layout,
            model_revision=aid,
            controller_name=label,
        )
        ver = verify_trace_replay(res.trace)
        return {
            "artifact_id": aid,
            "controller_label": label,
            "is_tabular": agent.is_tabular,
            "transfer_warning": transfer_warn,
            "summary": res.to_summary_dict(),
            "trace": res.trace.to_dict(),
            "verification": {
                "matches": ver.matches,
                "ruleset_mismatch": ver.ruleset_mismatch,
                "first_diff_turn": ver.first_diff_turn,
                "message": ver.message,
            },
        }

    @app.get("/api/replays")
    def list_replays() -> dict[str, Any]:
        return {"replays": backend.list_replays()}

    @app.get("/api/replays/load")
    def load_replay(path: str = Query(..., description="Relative trace path inside runs/")) -> dict[str, Any]:
        try:
            return backend.load_replay_by_path(path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/heatmap")
    def compute_board_heatmap(req: HeatmapRequest) -> dict[str, Any]:
        layout = backend.current_layout
        if req.layout_id:
            found = backend.registry.get_mission(req.layout_id)
            if found is not None:
                layout = found
        try:
            agent, aid, _ = backend.get_agent_for_artifact(req.artifact_id, layout)
        except ArtifactCompatibilityError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        sel_act = Action(req.selected_action) if req.selected_action is not None else None
        hm = backend.heatmap_cache.get_or_compute(
            agent,
            layout,
            battery=req.battery,
            core_mask=req.core_mask,
            turns_used=req.turns_used,
            model_revision=aid,
            mode=req.mode,
            selected_action=sel_act,
        )
        return serialize_heatmap(hm)

    # ------------------------------------------------------------------
    # Training Lab & Live WebSocket Stream (UC-14..UC-22, UC-25, UC-27)
    # ------------------------------------------------------------------
    @app.get("/api/train/status")
    def get_train_status() -> dict[str, Any]:
        return backend.training_status_snapshot()

    @app.post("/api/train/start")
    def start_training(req: TrainStartRequest) -> dict[str, Any]:
        layout = backend.current_layout
        if req.layout_id:
            found = backend.registry.get_mission(req.layout_id)
            if found is None:
                raise HTTPException(status_code=404, detail=f"Mission {req.layout_id!r} not found.")
            layout = found
            backend.select_layout(found)

        steps = req.environment_steps
        eval_every = max(500, min(5000, steps // 10 if steps >= 5000 else steps))
        ckpt_every = max(1000, min(25000, steps // 3 if steps >= 3000 else steps))
        try:
            cfg = TrainingConfig(
                mission=layout.layout_id,
                algorithm=req.algorithm,
                seed=req.seed,
                environment_steps=steps,
                gamma=req.gamma,
                alpha=req.alpha,
                dqn_learning_rate=req.dqn_learning_rate,
                evaluation_every_steps=eval_every,
                checkpoint_every_steps=ckpt_every,
                device=req.device,
                speed_mode=req.speed_mode,
            ).validate()
            return backend.start_training(
                config=cfg,
                layout=layout,
                resume_artifact=req.resume_artifact,
            )
        except (ConfigValidationError, ArtifactCompatibilityError, ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/train/command")
    def train_command(req: TrainCommandRequest) -> dict[str, Any]:
        if not backend.worker.is_running:
            raise HTTPException(status_code=400, detail="No active training worker.")
        if req.cmd == "pause":
            ok = backend.worker.pause()
        elif req.cmd == "resume":
            backend.train_paused = False
            backend.train_status = "running"
            ok = backend.worker.resume()
        elif req.cmd == "set_speed":
            if not req.speed_mode:
                raise HTTPException(status_code=400, detail="speed_mode is required for set_speed.")
            ok = backend.worker.set_speed(req.speed_mode)
        elif req.cmd == "save":
            ok = backend.worker.save(kind=req.kind, label=req.label)
        elif req.cmd == "stop":
            ok = backend.worker.stop()
        else:
            raise HTTPException(status_code=400, detail=f"Unknown command {req.cmd!r}")
        return {"ok": ok, "status": backend.training_status_snapshot()}

    @app.websocket("/ws/train")
    async def ws_train(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            await websocket.send_json(
                {"type": "snapshot", "data": backend.training_status_snapshot()}
            )
            while True:
                events = backend.poll_worker_events()
                for ev in events:
                    await websocket.send_json(
                        {
                            "type": "event",
                            "event": ev,
                            "snapshot": backend.training_status_snapshot(),
                        }
                    )
                await asyncio.sleep(0.1)
        except WebSocketDisconnect:
            return
        except Exception:
            return

    # ------------------------------------------------------------------
    # Model Library (UC-23..UC-26, T13)
    # ------------------------------------------------------------------
    @app.get("/api/models")
    def list_models(
        algorithm: str | None = None,
        current_map_only: bool = False,
        kind: str | None = None,
    ) -> dict[str, Any]:
        arts = backend.registry.list_artifacts(
            algorithm=None if (not algorithm or algorithm == "all") else algorithm,
            layout_id=backend.current_layout.layout_id if current_map_only else None,
            kind=kind,
        )
        mission_names = {m.layout_id: m.name for m in backend.registry.list_missions()}
        enriched = []
        for art in arts:
            ok, msg = check_layout_compatibility(art, backend.current_layout)
            lid = str(art.get("layout_id") or "")
            enriched.append(
                {
                    **art,
                    "layout_name": mission_names.get(lid) or friendly_map_name(layout_id=lid),
                    "compatible": ok,
                    "compatibility_message": msg,
                    "is_loaded": art["artifact_id"] == backend.loaded_artifact_id,
                    "in_use": art["artifact_id"] in backend.registry.in_use_artifacts,
                }
            )
        # Keep inference finals ahead of checkpoints (preserving newest/highest step first within each).
        enriched.sort(key=lambda a: (0 if a["kind"] == "inference" else 1))
        return {
            "loaded_model": backend.loaded_model_summary(),
            "current_layout_id": backend.current_layout.layout_id,
            "current_layout_name": backend.current_layout.name,
            "models": enriched,
        }

    @app.post("/api/models/{artifact_id}/load")
    def load_model(artifact_id: str) -> dict[str, Any]:
        try:
            summary = backend.load_model_for_play(artifact_id)
            return {"loaded_model": summary}
        except ArtifactCompatibilityError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.patch("/api/models/{artifact_id}")
    def patch_model(artifact_id: str, req: ModelPatchRequest) -> dict[str, Any]:
        art = backend.registry.get_artifact(artifact_id)
        if art is None:
            raise HTTPException(status_code=404, detail=f"Artifact {artifact_id!r} not found.")
        if req.display_label is not None:
            if not backend.registry.rename_artifact(artifact_id, req.display_label):
                raise HTTPException(status_code=400, detail="Display label cannot be empty.")
            if artifact_id == backend.loaded_artifact_id:
                backend.loaded_artifact_label = req.display_label.strip()
        if req.pinned is not None:
            backend.registry.pin_artifact(artifact_id, req.pinned)
        updated = backend.registry.get_artifact(artifact_id)
        return {"model": updated}

    @app.delete("/api/models/{artifact_id}")
    def delete_model(artifact_id: str) -> dict[str, Any]:
        ok, msg = backend.registry.remove_artifact(artifact_id)
        if not ok:
            raise HTTPException(status_code=400, detail=msg)
        return {"removed": True, "message": msg}

    # ------------------------------------------------------------------
    # Compare & Evidence Export (UC-37..UC-41)
    # ------------------------------------------------------------------
    @app.get("/api/compare")
    def get_compare(protocol_id: str | None = None) -> dict[str, Any]:
        protocols = backend.registry.list_protocols()
        selected_proto = protocol_id if protocol_id else (protocols[0] if protocols else None)
        metrics = compute_protocol_metrics(backend.registry, protocol_id=selected_proto)

        # Build aligned Recharts-friendly curve rows keyed by training_step
        evals = metrics["evaluations"]
        algos = sorted({r["algorithm"] for r in evals})
        steps = sorted({int(r["training_step"]) for r in evals})
        aligned_curves: list[dict[str, Any]] = []
        for s in steps:
            row: dict[str, Any] = {"step": s}
            for algo in algos:
                vals_win = [
                    float(r["won"])
                    for r in evals
                    if r["algorithm"] == algo and int(r["training_step"]) == s
                ]
                vals_score = [
                    float(r["score"])
                    for r in evals
                    if r["algorithm"] == algo and int(r["training_step"]) == s
                ]
                if vals_win:
                    row[f"{algo}_success"] = round(sum(vals_win) / len(vals_win), 4)
                    row[f"{algo}_score"] = round(sum(vals_score) / len(vals_score), 3)
                    row[f"{algo}_score_min"] = round(min(vals_score), 3)
                    row[f"{algo}_score_max"] = round(max(vals_score), 3)
            aligned_curves.append(row)

        # Per-map baselines for maps represented in this protocol (or current layout)
        mission_names = {m.layout_id: m.name for m in backend.registry.list_missions()}
        enriched_runs = [
            {
                **r,
                "map_name": mission_names.get(r["map_id"]) or friendly_map_name(layout_id=r["map_id"]),
            }
            for r in metrics["runs"]
        ]
        map_ids = sorted({r["map_id"] for r in metrics["runs"]}) or [backend.current_layout.layout_id]
        baselines: list[dict[str, Any]] = []
        for mid in map_ids:
            lay = backend.registry.get_mission(mid)
            if lay is not None:
                try:
                    for b in evaluate_baselines(lay, random_seed_count=30):
                        baselines.append({**b, "map_name": lay.name})
                except Exception:
                    continue

        # Check already-exported figure files for this protocol
        exported_plots: list[str] = []
        if selected_proto and backend.registry.storage_available:
            exp_dir = backend.registry.base_dir / "exports" / selected_proto
            if exp_dir.exists():
                exported_plots = sorted(p.name for p in exp_dir.glob("*.png"))

        return {
            "protocols": protocols,
            "selected_protocol": selected_proto,
            "algorithms": algos,
            "by_algorithm": metrics["by_algorithm"],
            "runs": enriched_runs,
            "aligned_curves": aligned_curves,
            "baselines": baselines,
            "exported_plots": exported_plots,
        }

    @app.post("/api/compare/export")
    def post_export(req: ExportRequest) -> dict[str, Any]:
        protocols = backend.registry.list_protocols()
        selected_proto = req.protocol_id or (protocols[0] if protocols else None)
        tag = selected_proto or "custom_export"
        out_dir = (
            Path(req.output_dir)
            if req.output_dir
            else (backend.registry.base_dir / "exports" / tag)
        )
        metrics = compute_protocol_metrics(backend.registry, protocol_id=selected_proto)
        map_ids = sorted({r["map_id"] for r in metrics["runs"]}) or [backend.current_layout.layout_id]
        baselines: list[dict[str, Any]] = []
        for mid in map_ids:
            lay = backend.registry.get_mission(mid)
            if lay is not None:
                try:
                    baselines.extend(evaluate_baselines(lay, random_seed_count=30))
                except Exception:
                    continue
        try:
            dest = export_evidence(
                backend.registry,
                out_dir,
                protocol_id=selected_proto,
                baselines=baselines,
            )
            files = sorted(p.name for p in dest.iterdir() if p.is_file())
            return {"export_path": str(dest), "files": files, "protocol_id": selected_proto}
        except ExportError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/exports/{protocol_id}/{filename}")
    def get_export_file(protocol_id: str, filename: str) -> FileResponse:
        if "/" in protocol_id or "\\" in protocol_id or ".." in protocol_id:
            raise HTTPException(status_code=400, detail="Invalid protocol ID.")
        if "/" in filename or "\\" in filename or ".." in filename:
            raise HTTPException(status_code=400, detail="Invalid filename.")
        target = (backend.registry.base_dir / "exports" / protocol_id / filename).resolve()
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="Exported file not found.")
        return FileResponse(target)

    # ------------------------------------------------------------------
    # Results endpoint
    # ------------------------------------------------------------------
    @app.get("/api/results/latest")
    def get_latest_result() -> dict[str, Any]:
        return {"result": backend.last_result}

    return app
