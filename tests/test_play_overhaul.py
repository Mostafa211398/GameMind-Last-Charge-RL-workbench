"""Automated tests for Play Overhaul (Campaign, Gauntlet, Fog, Ghost, Undo, Architect), Naming & Duel switching."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from gamemind.agents.tabular import QLearningAgent, SARSAAgent
from gamemind.api.server import create_app
from gamemind.domain.campaign import CAMPAIGN_SECTORS, compute_star_rating
from gamemind.domain.solver import requires_recharge, solve
from gamemind.domain.state import Layout, State
from gamemind.storage.checkpoints import save_snapshot
from gamemind.storage.naming import (
    friendly_generated_map_name,
    friendly_model_label,
    is_legacy_model_label,
    migrate_existing_names,
)
from gamemind.storage.registry import StorageRegistry


def test_all_eight_campaign_sectors_bfs_verified_and_star_ratings() -> None:
    assert len(CAMPAIGN_SECTORS) == 8
    seen_ids: set[str] = set()
    for idx, sec in enumerate(CAMPAIGN_SECTORS, start=1):
        assert sec.sector_number == idx
        assert sec.layout.layout_id not in seen_ids
        seen_ids.add(sec.layout.layout_id)
        sol = solve(sec.layout, verify=True)
        assert sol is not None, f"Campaign sector {sec.code} is unsolvable!"
        assert len(sol) == sec.layout.min_turns, (
            f"{sec.code} declared min_turns={sec.layout.min_turns}, actual BFS={len(sol)}"
        )
        assert requires_recharge(sec.layout) == sec.requires_recharge

    # Canonical 0..3 star rating checks
    assert compute_star_rating(won=False, turns_used=10, min_turns=10, pulse_hits=0, bumps=0) == 0
    assert compute_star_rating(won=True, turns_used=14, min_turns=14, pulse_hits=1, bumps=0) == 1
    assert compute_star_rating(won=True, turns_used=14, min_turns=14, pulse_hits=0, bumps=1) == 1
    assert compute_star_rating(won=True, turns_used=16, min_turns=14, pulse_hits=0, bumps=0) == 2
    assert compute_star_rating(won=True, turns_used=14, min_turns=14, pulse_hits=0, bumps=0) == 3


def test_readable_naming_and_idempotent_migration(tmp_path: Path) -> None:
    assert is_legacy_model_label("dqn (standard-s202-d80ccd95) @ 150000")
    assert is_legacy_model_label("sarsa | relay-station | s22 (final)")
    assert not is_legacy_model_label("My Custom Champion")

    name44 = friendly_generated_map_name("Standard", 44)
    assert name44.startswith("Standard #44 · ")
    assert friendly_generated_map_name("Expert", 99, is_fallback=True) == "Expert Fallback · Deep Vault"

    lbl = friendly_model_label(
        algorithm="dqn",
        layout_name="S03 · Relay Station",
        step=150000,
        kind="inference",
        seed=11,
    )
    assert lbl == "DQN — Relay Station [Seed 11 · 150k Final]"

    reg = StorageRegistry(tmp_path / "mig_runs")
    relay = Layout.from_json_file(Path("maps/relay_station.json"))
    legacy_lay = Layout(
        rows=relay.rows,
        layout_id="relay-station",
        name="Mission 01 — Relay Station",
        min_turns=14,
    )
    reg.register_mission(legacy_lay)
    ql = QLearningAgent(layout_id="relay-station")
    ql.set_q_row(State(0, 3, 10, 0, 0), [0.0, 1.0, 0.0, 0.0, 0.0])
    aid, _ = save_snapshot(
        agent=ql,
        layout=legacy_lay,
        run_id="benchmark-station-v1__q_learning__relay-station__s11",
        step=150000,
        kind="inference",
        dest_root=reg.base_dir / "r1" / "artifacts",
        registry=reg,
        display_label="q_learning | relay-station | s11 (final)",
    )
    res1 = migrate_existing_names(reg)
    assert res1["missions_updated"] == 1
    assert res1["models_updated"] == 1
    assert reg.get_mission("relay-station").name == "S03 · Relay Station"  # type: ignore[union-attr]
    art = reg.get_artifact(aid)
    assert art is not None
    assert art["display_label"] == "Q-Learning — Relay Station [Seed 11 · 150k Final]"
    assert art["layout_hash"] == relay.content_hash

    # Idempotent second run changes nothing
    res2 = migrate_existing_names(reg)
    assert res2 == {"missions_updated": 0, "models_updated": 0}
    reg.close()


def test_play_overhaul_api_campaign_fog_ghost_undo_gauntlet_architect_and_duel_switch(
    tmp_path: Path,
) -> None:
    app = create_app(project_root=Path.cwd(), runs_dir=tmp_path / "overhaul_runs")
    with TestClient(app) as client:
        # 1. Sound setting persists
        s_res = client.patch("/api/settings", json={"sound_enabled": False})
        assert s_res.status_code == 200
        assert s_res.json()["settings"]["sound_enabled"] is False

        # 2. Campaign endpoint exposes all 8 BFS-verified sectors
        camp = client.get("/api/play/campaign")
        assert camp.status_code == 200
        c_body = camp.json()
        assert len(c_body["sectors"]) == 8
        assert c_body["max_stars"] == 24
        assert c_body["sectors"][0]["code"] == "S01"

        # 3. Practice mode + Fog of War + BFS Ghost + Undo + Range Finder
        p_start = client.post(
            "/api/play/start",
            json={
                "practice_mode": True,
                "layout_id": "relay-station",
                "fog_of_war": True,
                "ghost_mode": "bfs",
            },
        )
        assert p_start.status_code == 200
        ps = p_start.json()
        assert ps["fog_of_war"] is True
        assert ps["ghost_mode"] == "bfs"
        assert ps["ghost"] is not None
        assert ps["ghost"]["total_turns"] == 14
        assert ps["can_reach_charger"] is True
        assert len(ps["reachable_cells"]) > 5
        assert ps["can_undo"] is False
        init_revealed = len(ps["revealed_cells"])

        step1 = client.post("/api/play/step", json={"action": 1}).json()
        assert step1["accepted"] is True
        assert step1["session"]["turns_used"] == 1
        assert step1["session"]["can_undo"] is True
        assert len(step1["session"]["revealed_cells"]) >= init_revealed

        undone = client.post("/api/play/undo")
        assert undone.status_code == 200
        assert undone.json()["session"]["turns_used"] == 0
        assert undone.json()["session"]["state"]["x"] == 0

        # Standard mode rejects Undo
        std_start = client.post(
            "/api/play/start",
            json={"practice_mode": False, "layout_id": "training-s101-555e6edf"},
        ).json()
        assert std_start["practice_mode"] is False
        client.post("/api/play/step", json={"action": 1})
        assert client.post("/api/play/undo").status_code == 400

        # Win S01 cleanly via BFS solution and confirm 3-Star persistence!
        s01_layout = CAMPAIGN_SECTORS[0].layout
        s01_sol = solve(s01_layout, verify=False)
        assert s01_sol is not None
        client.post(
            "/api/play/start",
            json={"practice_mode": False, "layout_id": s01_layout.layout_id},
        )
        last_step = None
        for act in s01_sol:
            last_step = client.post("/api/play/step", json={"action": int(act)}).json()
        assert last_step is not None
        assert last_step["session"]["outcome"] == "win"
        assert last_step["session"]["star_rating"] == 3
        assert last_step["session"]["next_sector"]["code"] == "S02"

        camp_after = client.get("/api/play/campaign").json()
        assert camp_after["total_stars"] == 3
        assert camp_after["sectors"][0]["best_stars"] == 3
        assert camp_after["sectors"][0]["best_turns"] == 10

        # 4. Endless Gauntlet start -> win stage 1 -> advance to stage 2
        g_start = client.post("/api/play/gauntlet/start", json={"seed": 500})
        assert g_start.status_code == 200
        gs = g_start.json()
        assert gs["gauntlet"]["active"] is True
        assert gs["gauntlet"]["stage_number"] == 1
        g_lay = Layout.from_dict(gs["layout"])
        g_sol = solve(g_lay, verify=False)
        assert g_sol is not None
        for act in g_sol:
            gs = client.post("/api/play/step", json={"action": int(act)}).json()["session"]
        assert gs["outcome"] == "win"
        assert gs["gauntlet"]["streak"] == 1
        assert gs["gauntlet"]["stage_won"] is True

        g_next = client.post("/api/play/gauntlet/next")
        assert g_next.status_code == 200
        assert g_next.json()["gauntlet"]["stage_number"] == 2
        assert g_next.json()["gauntlet"]["streak"] == 1

        # 5. Map Architect live validation (unsolvable vs solvable) + save custom map
        bad_val = client.post(
            "/api/maps/validate",
            json={
                "rows": [
                    "###.###",
                    "#A#.#B#",
                    "###.###",
                    "S#.C.#E",
                    "#######",
                    ".......",
                    ".......",
                ]
            },
        ).json()
        assert bad_val["solvable"] is False

        custom_rows = [
            ".......",
            ".A..P..",
            "..###..",
            "S..C..E",
            ".......",
            "....B..",
            ".......",
        ]
        ok_val = client.post("/api/maps/validate", json={"rows": custom_rows}).json()
        assert ok_val["solvable"] is True
        assert ok_val["min_turns"] is not None
        assert len(ok_val["solution_trail"]) == ok_val["min_turns"] + 1

        saved_custom = client.post(
            "/api/maps/custom",
            json={"name": "Custom · Lab Maze", "rows": custom_rows, "select": True},
        )
        assert saved_custom.status_code == 200
        custom_lay_dict = saved_custom.json()["layout"]
        assert custom_lay_dict["name"] == "Custom · Lab Maze"
        assert custom_lay_dict["generator_version"] == "architect-v1"

        # 6. Duel inline opponent switching & newly trained model visibility (including checkpoints!)
        client.post("/api/maps/select", json={"layout_id": "relay-station"})
        backend = app.state.backend
        relay = Layout.from_json_file(Path("maps/relay_station.json"))

        ql = QLearningAgent(layout_id="relay-station")
        ql.set_q_row(State(0, 3, 10, 0, 0), [0.0, 2.0, 0.0, 0.0, 0.0])
        aid_a, _ = save_snapshot(
            agent=ql,
            layout=relay,
            run_id="run_ql_a",
            step=50000,
            kind="inference",
            dest_root=backend.registry.base_dir / "run_ql_a" / "artifacts",
            registry=backend.registry,
        )

        sarsa = SARSAAgent(layout_id="relay-station")
        sarsa.set_q_row(State(0, 3, 10, 0, 0), [0.0, 3.0, 0.0, 0.0, 0.0])
        aid_b, _ = save_snapshot(
            agent=sarsa,
            layout=relay,
            run_id="run_sarsa_b",
            step=25000,
            kind="checkpoint",
            dest_root=backend.registry.base_dir / "run_sarsa_b" / "artifacts",
            registry=backend.registry,
            training_state={"step_count": 25000, "config": {}, "run_id": "run_sarsa_b"},
        )

        # Both the final inference model AND the newly saved checkpoint appear in current_map_only list!
        m_list = client.get("/api/models?current_map_only=true").json()["models"]
        ids = [m["artifact_id"] for m in m_list]
        assert aid_a in ids
        assert aid_b in ids
        # Inference final is sorted ahead of checkpoint
        assert ids.index(aid_a) < ids.index(aid_b)

        # Start duel with A, then switch opponent to B — both challenge session AND loaded_model update!
        d1 = client.post("/api/challenge/start", json={"artifact_id": aid_a}).json()
        assert d1["session"]["model_artifact_id"] == aid_a
        assert client.get("/api/bootstrap").json()["loaded_model"]["artifact_id"] == aid_a

        d2 = client.post("/api/challenge/start", json={"artifact_id": aid_b}).json()
        assert d2["session"]["model_artifact_id"] == aid_b
        assert client.get("/api/challenge").json()["session"]["model_artifact_id"] == aid_b
        assert client.get("/api/bootstrap").json()["loaded_model"]["artifact_id"] == aid_b


def test_ai_vs_ai_duel_rl_baselines_divergence_and_purity(tmp_path: Path) -> None:
    app = create_app(project_root=Path.cwd(), runs_dir=tmp_path / "aiduel_runs")
    with TestClient(app) as client:
        client.post("/api/maps/select", json={"layout_id": "relay-station"})
        backend = app.state.backend
        relay = Layout.from_json_file(Path("maps/relay_station.json"))

        # 1. Exact BFS vs Nearest-Goal Greedy -> BFS wins cleanly, divergence detected, both verified.
        r1 = client.post(
            "/api/challenge/ai-duel",
            json={"left_id": "builtin:bfs", "right_id": "builtin:greedy"},
        )
        assert r1.status_code == 200
        d1 = r1.json()["duel"]
        assert d1["winner"] == "left"
        assert d1["left"]["summary"]["won"] is True
        assert d1["right"]["summary"]["won"] is False
        assert d1["left"]["verified"] is True
        assert d1["right"]["verified"] is True
        assert d1["first_divergence_turn"] is not None
        assert "Extracted" in d1["win_reason"]

        # GET /api/challenge/ai-duel returns the latest duel
        assert client.get("/api/challenge/ai-duel").json()["duel"]["duel_id"] == d1["duel_id"]

        # 2. RL Model A (goes East on turn 1) vs RL Model B (goes North/bumps on turn 1)
        ql = QLearningAgent(layout_id="relay-station")
        ql.set_q_row(State(0, 3, 10, 0, 0), [0.0, 5.0, 0.0, 0.0, 0.0])
        ql_keys_before = set(ql.q_table.keys())
        aid_ql, _ = save_snapshot(
            agent=ql,
            layout=relay,
            run_id="run_ql_duel",
            step=1000,
            kind="inference",
            dest_root=backend.registry.base_dir / "run_ql_duel" / "artifacts",
            registry=backend.registry,
        )

        sarsa = SARSAAgent(layout_id="relay-station")
        sarsa.set_q_row(State(0, 3, 10, 0, 0), [5.0, 0.0, 0.0, 0.0, 0.0])
        aid_sarsa, _ = save_snapshot(
            agent=sarsa,
            layout=relay,
            run_id="run_sarsa_duel",
            step=1000,
            kind="inference",
            dest_root=backend.registry.base_dir / "run_sarsa_duel" / "artifacts",
            registry=backend.registry,
        )

        r2 = client.post(
            "/api/challenge/ai-duel",
            json={"left_id": aid_ql, "right_id": aid_sarsa},
        )
        assert r2.status_code == 200
        d2 = r2.json()["duel"]
        assert d2["first_divergence_turn"] == 1
        assert d2["left"]["is_tabular"] is True
        assert d2["right"]["is_tabular"] is True
        assert d2["left"]["trace"]["steps"][0]["action"] == 1
        assert d2["right"]["trace"]["steps"][0]["action"] == 0
        # Zero mutation purity check
        assert set(ql.q_table.keys()) == ql_keys_before

        # 3. Uniform Random baseline works and wrong-map artifact returns clean 400
        r3 = client.post(
            "/api/challenge/ai-duel",
            json={"left_id": "builtin:bfs", "right_id": "builtin:random"},
        )
        assert r3.status_code == 200
        assert r3.json()["duel"]["winner"] == "left"

        client.post("/api/maps/select", json={"layout_id": "training-s101-555e6edf"})
        bad = client.post(
            "/api/challenge/ai-duel",
            json={"left_id": aid_ql, "right_id": "builtin:bfs"},
        )
        assert bad.status_code == 400


def test_delete_indexed_and_builtin_missions_persists_and_restores(tmp_path: Path) -> None:
    runs_dir = tmp_path / "del_maps_runs"
    app1 = create_app(project_root=Path.cwd(), runs_dir=runs_dir)
    with TestClient(app1) as client:
        # 1. Generate an indexed map and delete it
        gen = client.post("/api/maps/generate", json={"difficulty": "Training", "seed": 88}).json()
        gen_id = gen["layout"]["layout_id"]
        assert any(m["layout_id"] == gen_id for m in client.get("/api/maps").json()["maps"])

        del_gen = client.delete(f"/api/maps/{gen_id}")
        assert del_gen.status_code == 200
        assert del_gen.json()["removed"] is True
        assert not any(m["layout_id"] == gen_id for m in client.get("/api/maps").json()["maps"])

        # 2. Delete an active built-in map -> auto-switches active map & increments deleted_builtin_count
        client.post("/api/maps/select", json={"layout_id": "relay-station"})
        del_bi = client.delete("/api/maps/relay-station")
        assert del_bi.status_code == 200
        assert del_bi.json()["deleted_builtin_count"] == 1
        assert del_bi.json()["current_layout"]["layout_id"] != "relay-station"
        assert not any(m["layout_id"] == "relay-station" for m in client.get("/api/maps").json()["maps"])

    # 3. Restart backend on same runs_dir -> deleted built-in stays deleted!
    app2 = create_app(project_root=Path.cwd(), runs_dir=runs_dir)
    with TestClient(app2) as client:
        maps_after_restart = client.get("/api/maps").json()
        assert maps_after_restart["deleted_builtin_count"] == 1
        assert not any(m["layout_id"] == "relay-station" for m in maps_after_restart["maps"])

        # 4. Delete all remaining maps until only 1 left -> last map deletion blocked cleanly (400)
        for m in maps_after_restart["maps"][1:]:
            r = client.delete(f"/api/maps/{m['layout_id']}")
            assert r.status_code == 200
        last_id = client.get("/api/maps").json()["maps"][0]["layout_id"]
        assert client.delete(f"/api/maps/{last_id}").status_code == 400

        # 5. Restore built-ins brings everything back cleanly!
        rest = client.post("/api/maps/restore-builtins")
        assert rest.status_code == 200
        assert rest.json()["deleted_builtin_count"] == 0
        restored_ids = {m["layout_id"] for m in client.get("/api/maps").json()["maps"]}
        assert "relay-station" in restored_ids
        assert len(restored_ids) >= 8


