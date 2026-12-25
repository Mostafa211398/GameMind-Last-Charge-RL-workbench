"""End-to-end FastAPI + WebSocket backend tests powering the Next.js UI."""

from __future__ import annotations

from pathlib import Path
import time

from fastapi.testclient import TestClient

from gamemind.agents.tabular import QLearningAgent
from gamemind.api.server import create_app
from gamemind.domain.state import Layout, State
from gamemind.storage.checkpoints import save_snapshot


def test_api_bootstrap_play_tutorial_maps_models_heatmap_challenge_and_ws(tmp_path: Path) -> None:
    app = create_app(project_root=Path.cwd(), runs_dir=tmp_path / "api_runs")
    with TestClient(app) as client:
        # 1. Bootstrap & Settings
        bs = client.get("/api/bootstrap")
        assert bs.status_code == 200
        body = bs.json()
        assert body["current_layout"]["layout_id"] == "relay-station"
        assert body["storage_available"] is True

        p_set = client.patch(
            "/api/settings",
            json={"high_contrast": True, "reduced_motion": True, "color_mode": "night"},
        )
        assert p_set.status_code == 200
        assert p_set.json()["settings"]["high_contrast"] is True
        assert p_set.json()["settings"]["color_mode"] == "night"
        reset_s = client.post("/api/settings/reset").json()["settings"]
        assert reset_s["high_contrast"] is False
        assert reset_s["color_mode"] == "day"

        # 2. Seeded map generation & malformed seed rejection (UC-04, UC-05)
        bad_seed = client.post("/api/maps/generate", json={"difficulty": "Training", "seed": "abc"})
        assert bad_seed.status_code == 400

        gen = client.post("/api/maps/generate", json={"difficulty": "Training", "seed": 77})
        assert gen.status_code == 200
        assert gen.json()["solution_length"] <= 10

        # Switch back to Relay Station
        sel = client.post("/api/maps/select", json={"layout_id": "relay-station"})
        assert sel.status_code == 200

        # 3. Play + T18 paused / invalid action rejection
        assert client.post("/api/play/start", json={"practice_mode": False}).status_code == 200
        assert client.post("/api/play/pause", json={"paused": True}).json()["paused"] is True
        paused_step = client.post("/api/play/step", json={"action": 1}).json()
        assert paused_step["accepted"] is False
        assert paused_step["session"]["turns_used"] == 0

        assert client.post("/api/play/pause", json={"paused": False}).json()["paused"] is False
        bad_act = client.post("/api/play/step", json={"action": 99}).json()
        assert bad_act["accepted"] is False
        assert bad_act["session"]["turns_used"] == 0

        ok_act = client.post("/api/play/step", json={"action": 1}).json()
        assert ok_act["accepted"] is True
        assert ok_act["session"]["state"]["x"] == 1

        # 4. Tutorial flow (UC-02)
        assert client.post("/api/tutorial/start").status_code == 200
        client.post("/api/tutorial/step", json={"action": 1})
        client.post("/api/tutorial/step", json={"action": 4})
        tut_res = client.post("/api/tutorial/step", json={"action": 1}).json()
        assert tut_res["tutorial"]["completed_objectives"] is True

        # 5. Seed a valid tabular model & test Models, Watch, Heatmap (T11), and Challenge (T14)
        backend = app.state.backend
        relay = Layout.from_json_file(Path("maps/relay_station.json"))
        ql = QLearningAgent(layout_id="relay-station")
        ql.set_q_row(State(0, 3, 10, 0, 0), [0.0, 2.5, 0.0, -1.0, 0.0])
        aid, _ = save_snapshot(
            agent=ql,
            layout=relay,
            run_id="api_test_run",
            step=100,
            kind="inference",
            dest_root=backend.registry.base_dir / "api_test_run" / "artifacts",
            registry=backend.registry,
            display_label="API Test Q-Table",
        )

        # Load model & rename
        assert client.post(f"/api/models/{aid}/load").status_code == 200
        assert client.patch(f"/api/models/{aid}", json={"display_label": "Renamed Q-Table"}).status_code == 200
        # In-use model cannot be removed (UC-26)
        assert client.delete(f"/api/models/{aid}").status_code == 400

        # Watch frozen eval & Heatmap (zero mutation)
        ev = client.post("/api/watch/evaluate-model", json={"artifact_id": aid})
        assert ev.status_code == 200
        assert ev.json()["verification"]["matches"] is True

        hm = client.post(
            "/api/heatmap",
            json={
                "artifact_id": aid,
                "layout_id": "relay-station",
                "battery": 10,
                "core_mask": 0,
                "turns_used": 0,
                "mode": "best",
            },
        )
        assert hm.status_code == 200
        hm_json = hm.json()
        assert hm_json["cell_status"][1][1] == "impossible"
        assert hm_json["cell_status"][3][0] == "valid"
        assert hm_json["values"][3][0] == 2.5

        # Challenge lockstep + skip AI + rematch
        ch_start = client.post("/api/challenge/start", json={"artifact_id": aid})
        assert ch_start.status_code == 200
        assert ch_start.json()["session"]["hints_allowed"] is False
        ch_step = client.post("/api/challenge/step", json={"action": 1}).json()
        assert ch_step["human_stepped"] is True
        assert ch_step["ai_stepped"] is True
        rem = client.post("/api/challenge/rematch").json()
        assert rem["session"]["is_practice"] is True

        # 6. Training Lab validation + short live worker run + WebSocket stream
        bad_train = client.post(
            "/api/train/start",
            json={"algorithm": "q_learning", "environment_steps": -10, "seed": 11},
        )
        assert bad_train.status_code == 400

        start_tr = client.post(
            "/api/train/start",
            json={
                "algorithm": "q_learning",
                "environment_steps": 300,
                "seed": 11,
                "alpha": 0.2,
                "dqn_learning_rate": 0.0005,
                "gamma": 0.97,
                "device": "cpu",
                "speed_mode": "max",
            },
        )
        assert start_tr.status_code == 200

        seen_complete = False
        with client.websocket_connect("/ws/train") as ws:
            deadline = time.perf_counter() + 20.0
            while time.perf_counter() < deadline:
                msg = ws.receive_json()
                if msg.get("type") == "snapshot" and msg["data"]["status"] == "completed":
                    seen_complete = True
                    break
                if msg.get("type") == "event" and msg["event"].get("type") == "completed":
                    seen_complete = True
                    break
        assert seen_complete is True

        # 7. Compare & Export
        cmp = client.get("/api/compare")
        assert cmp.status_code == 200
        exp = client.post("/api/compare/export", json={})
        assert exp.status_code == 200
        assert "runs_summary.csv" in exp.json()["files"]


def test_bootstrap_hides_unfinished_recovery_while_training_active(tmp_path: Path) -> None:
    app = create_app(project_root=Path.cwd(), runs_dir=tmp_path / "active_runs")
    with TestClient(app) as client:
        start_tr = client.post(
            "/api/train/start",
            json={
                "algorithm": "q_learning",
                "environment_steps": 5000,
                "seed": 11,
                "alpha": 0.2,
                "dqn_learning_rate": 0.0005,
                "gamma": 0.97,
                "device": "cpu",
                "speed_mode": "slow",
            },
        )
        assert start_tr.status_code == 200
        try:
            # Wait briefly until worker registers the running job in SQLite
            deadline = time.perf_counter() + 10.0
            saw_active = False
            while time.perf_counter() < deadline:
                bs = client.get("/api/bootstrap").json()
                if bs["training_active"]:
                    assert bs["unfinished_runs"] == []
                    saw_active = True
                    if app.state.backend.registry.list_unfinished_runs():
                        break
                time.sleep(0.1)
            assert saw_active is True
            # Even when SQLite has status='running', bootstrap suppresses recovery modal
            bs_now = client.get("/api/bootstrap").json()
            assert bs_now["training_active"] is True
            assert bs_now["unfinished_runs"] == []
        finally:
            client.post("/api/train/command", json={"command": "stop"})
