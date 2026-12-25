"""Local SQLite run/model/mission registry and user settings with safe fallback."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sqlite3
import threading
from typing import Any

from gamemind.domain.state import Layout


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass
class UserSettings:
    """Persisted accessibility and interface preferences."""

    reduced_motion: bool = False
    high_contrast: bool = False
    show_control_hints: bool = True
    sound_enabled: bool = True
    color_mode: str = "day"  # "day" (Field Manual Paper) | "night" (Carbon Blueprint)
    last_mission_id: str | None = "relay-station"
    default_device: str = "cpu"

    @classmethod
    def from_dict(cls, data: Any) -> "UserSettings":
        if not isinstance(data, dict):
            return cls()
        try:
            raw_mode = str(data.get("color_mode", "day"))
            return cls(
                reduced_motion=bool(data.get("reduced_motion", False)),
                high_contrast=bool(data.get("high_contrast", False)),
                show_control_hints=bool(data.get("show_control_hints", True)),
                sound_enabled=bool(data.get("sound_enabled", True)),
                color_mode=raw_mode if raw_mode in ("day", "night") else "day",
                last_mission_id=(
                    str(data["last_mission_id"])
                    if data.get("last_mission_id") is not None
                    else "relay-station"
                ),
                default_device=(
                    str(data.get("default_device", "cpu"))
                    if str(data.get("default_device", "cpu")) in ("cpu", "cuda")
                    else "cpu"
                ),
            )
        except Exception:
            return cls()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS missions (
    layout_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    ruleset TEXT NOT NULL,
    difficulty TEXT NOT NULL,
    seed INTEGER,
    generator_version TEXT NOT NULL,
    attempt_number INTEGER NOT NULL,
    is_fallback INTEGER NOT NULL,
    min_turns INTEGER,
    content_hash TEXT NOT NULL,
    rows_json TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    algorithm TEXT NOT NULL,
    layout_id TEXT NOT NULL,
    pool_id TEXT,
    protocol_id TEXT,
    config_json TEXT NOT NULL,
    seed INTEGER NOT NULL,
    code_revision TEXT NOT NULL,
    device TEXT NOT NULL,
    start_time TEXT NOT NULL,
    end_time TEXT,
    step_count INTEGER NOT NULL DEFAULT 0,
    budget INTEGER NOT NULL,
    status TEXT NOT NULL,
    run_dir TEXT NOT NULL,
    last_checkpoint_id TEXT,
    summary_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    episode_number INTEGER NOT NULL,
    is_eval INTEGER NOT NULL,
    training_step INTEGER NOT NULL,
    completed_steps INTEGER NOT NULL,
    raw_score_tenths INTEGER NOT NULL,
    discounted_return REAL NOT NULL,
    pickups INTEGER NOT NULL,
    pulse_hits INTEGER NOT NULL,
    bumps INTEGER NOT NULL,
    recharges INTEGER NOT NULL,
    final_battery INTEGER NOT NULL,
    outcome TEXT NOT NULL,
    unknown_lookups INTEGER NOT NULL DEFAULT 0,
    trace_path TEXT
);
CREATE INDEX IF NOT EXISTS idx_episodes_run ON episodes(run_id, is_eval, training_step);

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    parent_run_id TEXT NOT NULL,
    display_label TEXT NOT NULL,
    kind TEXT NOT NULL,
    algorithm TEXT NOT NULL,
    step INTEGER NOT NULL,
    format_version TEXT NOT NULL,
    ruleset TEXT NOT NULL,
    encoder_version TEXT NOT NULL,
    action_order_json TEXT NOT NULL,
    map_scope TEXT NOT NULL,
    layout_id TEXT NOT NULL,
    layout_hash TEXT NOT NULL,
    relative_path TEXT NOT NULL,
    validation_status TEXT NOT NULL,
    pinned INTEGER NOT NULL DEFAULT 0,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS matches (
    match_id TEXT PRIMARY KEY,
    layout_id TEXT NOT NULL,
    model_artifact_id TEXT NOT NULL,
    human_trace_path TEXT NOT NULL,
    ai_trace_path TEXT NOT NULL,
    winner TEXT NOT NULL,
    is_practice INTEGER NOT NULL,
    human_summary_json TEXT NOT NULL,
    ai_summary_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS batch_jobs (
    protocol_id TEXT NOT NULL,
    job_key TEXT NOT NULL,
    algorithm TEXT NOT NULL,
    layout_id TEXT NOT NULL,
    seed INTEGER NOT NULL,
    status TEXT NOT NULL,
    run_id TEXT,
    error_message TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (protocol_id, job_key)
);

CREATE TABLE IF NOT EXISTS play_records (
    layout_id TEXT PRIMARY KEY,
    best_stars INTEGER NOT NULL DEFAULT 0,
    best_turns INTEGER,
    best_score REAL,
    wins INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS gauntlet_stats (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    best_streak INTEGER NOT NULL DEFAULT 0,
    best_total_score REAL NOT NULL DEFAULT 0.0,
    runs_played INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS deleted_missions (
    layout_id TEXT PRIMARY KEY,
    deleted_at TEXT NOT NULL
);
"""


class _LockedConnection:
    """Thread-safe wrapper around a shared SQLite connection (safe for FastAPI threadpool)."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._raw = conn
        self._lock = threading.RLock()

    def execute(self, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
        with self._lock:
            return self._raw.execute(*args, **kwargs)

    def executemany(self, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
        with self._lock:
            return self._raw.executemany(*args, **kwargs)

    def executescript(self, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
        with self._lock:
            return self._raw.executescript(*args, **kwargs)

    def commit(self) -> None:
        with self._lock:
            self._raw.commit()

    def close(self) -> None:
        with self._lock:
            self._raw.close()


class StorageRegistry:
    """SQLite-backed local storage index with automatic temporary fallback (UC-01)."""

    def __init__(
        self,
        base_dir: str | Path = "runs",
        *,
        force_temporary: bool = False,
    ) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.storage_available = not force_temporary
        self.storage_notice: str | None = None
        self._conn: _LockedConnection
        self._lock = threading.RLock()
        self.in_use_artifacts: set[str] = set()

        if force_temporary:
            self._init_memory_db("Temporary play mode enabled — saving is disabled.")
        else:
            try:
                self.base_dir.mkdir(parents=True, exist_ok=True)
                self.db_path = self.base_dir / "gamemind.db"
                raw_conn = sqlite3.connect(
                    str(self.db_path),
                    timeout=60.0,
                    check_same_thread=False,
                )
                raw_conn.row_factory = sqlite3.Row
                self._conn = _LockedConnection(raw_conn)
                self._conn.execute("PRAGMA journal_mode=WAL;")
                self._conn.execute("PRAGMA busy_timeout=60000;")
                self._conn.executescript(_SCHEMA_SQL)
                self._conn.commit()
            except Exception as exc:
                self._init_memory_db(
                    f"Local storage unavailable ({exc}); running in temporary mode (saving disabled)."
                )

        self.settings = self.load_settings()

    def _init_memory_db(self, notice: str) -> None:
        self.storage_available = False
        self.storage_notice = notice
        self.db_path = Path(":memory:")
        raw_conn = sqlite3.connect(":memory:", check_same_thread=False)
        raw_conn.row_factory = sqlite3.Row
        self._conn = _LockedConnection(raw_conn)
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------
    @property
    def settings_path(self) -> Path:
        return self.base_dir / "settings.json"

    def load_settings(self) -> UserSettings:
        if not self.storage_available or not self.settings_path.exists():
            return UserSettings()
        try:
            raw = json.loads(self.settings_path.read_text(encoding="utf-8"))
            return UserSettings.from_dict(raw)
        except Exception:
            # Invalid saved settings cleanly fall back to defaults (UC-13).
            return UserSettings()

    def save_settings(self, settings: UserSettings) -> bool:
        self.settings = settings
        if not self.storage_available:
            return False
        try:
            tmp = self.settings_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(settings.to_dict(), indent=2), encoding="utf-8")
            tmp.replace(self.settings_path)
            return True
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Missions
    # ------------------------------------------------------------------
    def register_mission(self, layout: Layout) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO missions (
                layout_id, name, ruleset, difficulty, seed, generator_version,
                attempt_number, is_fallback, min_turns, content_hash,
                rows_json, description, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                layout.layout_id,
                layout.name,
                layout.ruleset,
                layout.difficulty,
                layout.seed,
                layout.generator_version,
                layout.attempt_number,
                1 if layout.is_fallback else 0,
                layout.min_turns,
                layout.content_hash,
                json.dumps(list(layout.rows)),
                layout.description,
                utc_now_iso(),
            ),
        )
        self._conn.execute(
            "DELETE FROM deleted_missions WHERE layout_id = ?",
            (layout.layout_id,),
        )
        self._conn.commit()

    def get_mission(self, layout_id: str) -> Layout | None:
        row = self._conn.execute(
            "SELECT * FROM missions WHERE layout_id = ?", (layout_id,)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_layout(row)

    def list_missions(self) -> list[Layout]:
        rows = self._conn.execute(
            "SELECT * FROM missions ORDER BY created_at DESC"
        ).fetchall()
        return [self._row_to_layout(r) for r in rows]

    def update_mission_name(self, layout_id: str, new_name: str) -> bool:
        clean = new_name.strip()
        if not clean:
            return False
        cur = self._conn.execute(
            "UPDATE missions SET name = ? WHERE layout_id = ?",
            (clean, layout_id),
        )
        self._conn.commit()
        return cur.rowcount > 0

    def list_deleted_mission_ids(self) -> set[str]:
        rows = self._conn.execute("SELECT layout_id FROM deleted_missions").fetchall()
        return {str(r["layout_id"]) for r in rows}

    def remove_mission(self, layout_id: str, *, record_tombstone: bool = False) -> bool:
        cur = self._conn.execute(
            "DELETE FROM missions WHERE layout_id = ?",
            (layout_id,),
        )
        if record_tombstone:
            self._conn.execute(
                "INSERT OR REPLACE INTO deleted_missions (layout_id, deleted_at) VALUES (?, ?)",
                (layout_id, utc_now_iso()),
            )
        self._conn.commit()
        return cur.rowcount > 0

    def clear_deleted_missions(self) -> None:
        self._conn.execute("DELETE FROM deleted_missions")
        self._conn.commit()

    @staticmethod
    def _row_to_layout(row: sqlite3.Row) -> Layout:
        return Layout(
            rows=tuple(json.loads(row["rows_json"])),
            layout_id=row["layout_id"],
            name=row["name"],
            ruleset=row["ruleset"],
            difficulty=row["difficulty"],
            seed=row["seed"],
            generator_version=row["generator_version"],
            attempt_number=row["attempt_number"],
            is_fallback=bool(row["is_fallback"]),
            min_turns=row["min_turns"],
            description=row["description"],
        )

    # ------------------------------------------------------------------
    # Runs
    # ------------------------------------------------------------------
    def create_run(
        self,
        *,
        run_id: str,
        algorithm: str,
        layout_id: str,
        config: dict[str, Any],
        seed: int,
        budget: int,
        device: str,
        run_dir: str | Path,
        code_revision: str = "local",
        pool_id: str | None = None,
        protocol_id: str | None = None,
        status: str = "running",
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO runs (
                run_id, algorithm, layout_id, pool_id, protocol_id,
                config_json, seed, code_revision, device, start_time,
                end_time, step_count, budget, status, run_dir,
                last_checkpoint_id, summary_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 0, ?, ?, ?, NULL, '{}')
            """,
            (
                run_id,
                algorithm,
                layout_id,
                pool_id,
                protocol_id,
                json.dumps(config, sort_keys=True),
                int(seed),
                code_revision,
                device,
                utc_now_iso(),
                int(budget),
                status,
                str(run_dir),
            ),
        )
        self._conn.commit()

    def update_run_status(
        self,
        run_id: str,
        *,
        status: str | None = None,
        step_count: int | None = None,
        budget: int | None = None,
        config: dict[str, Any] | None = None,
        last_checkpoint_id: str | None = None,
        summary: dict[str, Any] | None = None,
        finished: bool = False,
    ) -> None:
        fields: list[str] = []
        values: list[Any] = []
        if status is not None:
            fields.append("status = ?")
            values.append(status)
            if status == "running" and not finished:
                fields.append("end_time = NULL")
        if step_count is not None:
            fields.append("step_count = ?")
            values.append(int(step_count))
        if budget is not None:
            fields.append("budget = ?")
            values.append(int(budget))
        if config is not None:
            fields.append("config_json = ?")
            values.append(json.dumps(config, sort_keys=True))
        if last_checkpoint_id is not None:
            fields.append("last_checkpoint_id = ?")
            values.append(last_checkpoint_id)
        if summary is not None:
            fields.append("summary_json = ?")
            values.append(json.dumps(summary, sort_keys=True))
        if finished:
            fields.append("end_time = ?")
            values.append(utc_now_iso())
        if not fields:
            return
        values.append(run_id)
        self._conn.execute(
            f"UPDATE runs SET {', '.join(fields)} WHERE run_id = ?",
            values,
        )
        self._conn.commit()

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        return self._row_to_run(row) if row is not None else None

    def list_runs(
        self,
        *,
        protocol_id: str | None = None,
        algorithm: str | None = None,
        layout_id: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if protocol_id is not None:
            clauses.append("protocol_id = ?")
            params.append(protocol_id)
        if algorithm is not None:
            clauses.append("algorithm = ?")
            params.append(algorithm)
        if layout_id is not None:
            clauses.append("layout_id = ?")
            params.append(layout_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM runs {where} ORDER BY start_time DESC",
            params,
        ).fetchall()
        return [self._row_to_run(r) for r in rows]

    def list_unfinished_runs(self) -> list[dict[str, Any]]:
        """Detect runs interrupted mid-flight for UC-27 startup recovery."""
        rows = self._conn.execute(
            "SELECT * FROM runs WHERE status IN ('running', 'interrupted', 'paused') ORDER BY start_time DESC"
        ).fetchall()
        return [self._row_to_run(r) for r in rows]

    @staticmethod
    def _row_to_run(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "run_id": row["run_id"],
            "algorithm": row["algorithm"],
            "layout_id": row["layout_id"],
            "pool_id": row["pool_id"],
            "protocol_id": row["protocol_id"],
            "config": json.loads(row["config_json"]),
            "seed": row["seed"],
            "code_revision": row["code_revision"],
            "device": row["device"],
            "start_time": row["start_time"],
            "end_time": row["end_time"],
            "step_count": row["step_count"],
            "budget": row["budget"],
            "status": row["status"],
            "run_dir": row["run_dir"],
            "last_checkpoint_id": row["last_checkpoint_id"],
            "summary": json.loads(row["summary_json"] or "{}"),
        }

    # ------------------------------------------------------------------
    # Episodes
    # ------------------------------------------------------------------
    def record_episode(
        self,
        *,
        run_id: str,
        episode_number: int,
        is_eval: bool,
        training_step: int,
        completed_steps: int,
        raw_score_tenths: int,
        discounted_return: float,
        pickups: int,
        pulse_hits: int,
        bumps: int,
        recharges: int,
        final_battery: int,
        outcome: str,
        unknown_lookups: int = 0,
        trace_path: str | None = None,
        commit: bool = True,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO episodes (
                run_id, episode_number, is_eval, training_step, completed_steps,
                raw_score_tenths, discounted_return, pickups, pulse_hits, bumps,
                recharges, final_battery, outcome, unknown_lookups, trace_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                int(episode_number),
                1 if is_eval else 0,
                int(training_step),
                int(completed_steps),
                int(raw_score_tenths),
                float(discounted_return),
                int(pickups),
                int(pulse_hits),
                int(bumps),
                int(recharges),
                int(final_battery),
                outcome,
                int(unknown_lookups),
                trace_path,
            ),
        )
        if commit:
            self._conn.commit()

    def record_episodes_bulk(self, rows: list[tuple[Any, ...]]) -> None:
        if not rows:
            return
        self._conn.executemany(
            """
            INSERT INTO episodes (
                run_id, episode_number, is_eval, training_step, completed_steps,
                raw_score_tenths, discounted_return, pickups, pulse_hits, bumps,
                recharges, final_battery, outcome, unknown_lookups, trace_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self._conn.commit()

    def list_episodes(
        self,
        run_id: str,
        *,
        is_eval: bool | None = None,
    ) -> list[dict[str, Any]]:
        if is_eval is None:
            rows = self._conn.execute(
                "SELECT * FROM episodes WHERE run_id = ? ORDER BY training_step ASC, id ASC",
                (run_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM episodes WHERE run_id = ? AND is_eval = ? ORDER BY training_step ASC, id ASC",
                (run_id, 1 if is_eval else 0),
            ).fetchall()
        return [dict(r) for r in rows]

    def truncate_episodes_after_step(self, run_id: str, committed_step: int) -> None:
        """Prevent double-counting partial logs when resuming from a committed checkpoint."""
        self._conn.execute(
            "DELETE FROM episodes WHERE run_id = ? AND training_step > ?",
            (run_id, int(committed_step)),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Artifacts (Models & Checkpoints)
    # ------------------------------------------------------------------
    def register_artifact(
        self,
        *,
        artifact_id: str,
        parent_run_id: str,
        display_label: str,
        kind: str,
        algorithm: str,
        step: int,
        format_version: str,
        ruleset: str,
        encoder_version: str,
        action_order: list[int],
        map_scope: str,
        layout_id: str,
        layout_hash: str,
        relative_path: str,
        validation_status: str = "valid",
        pinned: bool = False,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO artifacts (
                artifact_id, parent_run_id, display_label, kind, algorithm, step,
                format_version, ruleset, encoder_version, action_order_json,
                map_scope, layout_id, layout_hash, relative_path,
                validation_status, pinned, metrics_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                artifact_id,
                parent_run_id,
                display_label,
                kind,
                algorithm,
                int(step),
                format_version,
                ruleset,
                encoder_version,
                json.dumps(action_order),
                map_scope,
                layout_id,
                layout_hash,
                relative_path,
                validation_status,
                1 if pinned else 0,
                json.dumps(metrics or {}, sort_keys=True),
                utc_now_iso(),
            ),
        )
        self._conn.commit()

    def get_artifact(self, artifact_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM artifacts WHERE artifact_id = ?", (artifact_id,)
        ).fetchone()
        return self._row_to_artifact(row) if row is not None else None

    def list_artifacts(
        self,
        *,
        algorithm: str | None = None,
        layout_id: str | None = None,
        kind: str | None = None,
        parent_run_id: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if algorithm is not None:
            clauses.append("algorithm = ?")
            params.append(algorithm)
        if layout_id is not None:
            clauses.append("layout_id = ?")
            params.append(layout_id)
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        if parent_run_id is not None:
            clauses.append("parent_run_id = ?")
            params.append(parent_run_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM artifacts {where} ORDER BY created_at DESC, step DESC",
            params,
        ).fetchall()
        return [self._row_to_artifact(r) for r in rows]

    def rename_artifact(self, artifact_id: str, new_label: str) -> bool:
        cleaned = new_label.strip()
        if not cleaned:
            return False
        cur = self._conn.execute(
            "UPDATE artifacts SET display_label = ? WHERE artifact_id = ?",
            (cleaned, artifact_id),
        )
        self._conn.commit()
        return cur.rowcount > 0

    def pin_artifact(self, artifact_id: str, pinned: bool = True) -> None:
        self._conn.execute(
            "UPDATE artifacts SET pinned = ? WHERE artifact_id = ?",
            (1 if pinned else 0, artifact_id),
        )
        self._conn.commit()

    def remove_artifact(self, artifact_id: str, *, delete_files: bool = True) -> tuple[bool, str]:
        """Safely remove a local artifact while preserving historical run metrics (UC-26)."""
        if artifact_id in self.in_use_artifacts:
            return False, f"Artifact {artifact_id} is currently in use and cannot be removed."
        art = self.get_artifact(artifact_id)
        if art is None:
            return False, f"Artifact {artifact_id} not found."
        if delete_files and self.storage_available:
            art_path = self.resolve_artifact_path(art["relative_path"])
            if art_path.exists():
                shutil.rmtree(art_path, ignore_errors=True)
        self._conn.execute("DELETE FROM artifacts WHERE artifact_id = ?", (artifact_id,))
        self._conn.commit()
        return True, f"Removed artifact {artifact_id} (historical run metrics preserved)."

    def resolve_artifact_path(self, relative_path: str) -> Path:
        p = Path(relative_path)
        return p if p.is_absolute() else (self.base_dir / p).resolve()

    @staticmethod
    def _row_to_artifact(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "artifact_id": row["artifact_id"],
            "parent_run_id": row["parent_run_id"],
            "display_label": row["display_label"],
            "kind": row["kind"],
            "algorithm": row["algorithm"],
            "step": row["step"],
            "format_version": row["format_version"],
            "ruleset": row["ruleset"],
            "encoder_version": row["encoder_version"],
            "action_order": json.loads(row["action_order_json"]),
            "map_scope": row["map_scope"],
            "layout_id": row["layout_id"],
            "layout_hash": row["layout_hash"],
            "relative_path": row["relative_path"],
            "validation_status": row["validation_status"],
            "pinned": bool(row["pinned"]),
            "metrics": json.loads(row["metrics_json"] or "{}"),
            "created_at": row["created_at"],
        }

    # ------------------------------------------------------------------
    # Matches (Human vs AI)
    # ------------------------------------------------------------------
    def register_match(
        self,
        *,
        match_id: str,
        layout_id: str,
        model_artifact_id: str,
        human_trace_path: str,
        ai_trace_path: str,
        winner: str,
        is_practice: bool,
        human_summary: dict[str, Any],
        ai_summary: dict[str, Any],
    ) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO matches (
                match_id, layout_id, model_artifact_id, human_trace_path,
                ai_trace_path, winner, is_practice, human_summary_json,
                ai_summary_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                match_id,
                layout_id,
                model_artifact_id,
                human_trace_path,
                ai_trace_path,
                winner,
                1 if is_practice else 0,
                json.dumps(human_summary, sort_keys=True),
                json.dumps(ai_summary, sort_keys=True),
                utc_now_iso(),
            ),
        )
        self._conn.commit()

    def list_matches(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM matches ORDER BY created_at DESC"
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "match_id": r["match_id"],
                    "layout_id": r["layout_id"],
                    "model_artifact_id": r["model_artifact_id"],
                    "human_trace_path": r["human_trace_path"],
                    "ai_trace_path": r["ai_trace_path"],
                    "winner": r["winner"],
                    "is_practice": bool(r["is_practice"]),
                    "human_summary": json.loads(r["human_summary_json"]),
                    "ai_summary": json.loads(r["ai_summary_json"]),
                    "created_at": r["created_at"],
                }
            )
        return out

    # ------------------------------------------------------------------
    # Batch benchmark job recovery (UC-37 / T16)
    # ------------------------------------------------------------------
    def upsert_batch_job(
        self,
        *,
        protocol_id: str,
        job_key: str,
        algorithm: str,
        layout_id: str,
        seed: int,
        status: str,
        run_id: str | None = None,
        error_message: str | None = None,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO batch_jobs (
                protocol_id, job_key, algorithm, layout_id, seed,
                status, run_id, error_message, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(protocol_id, job_key) DO UPDATE SET
                status = excluded.status,
                run_id = COALESCE(excluded.run_id, batch_jobs.run_id),
                error_message = excluded.error_message,
                updated_at = excluded.updated_at
            """,
            (
                protocol_id,
                job_key,
                algorithm,
                layout_id,
                int(seed),
                status,
                run_id,
                error_message,
                utc_now_iso(),
            ),
        )
        self._conn.commit()

    def list_batch_jobs(self, protocol_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM batch_jobs WHERE protocol_id = ? ORDER BY job_key ASC",
            (protocol_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Campaign Play Records & Endless Gauntlet Stats
    # ------------------------------------------------------------------
    def record_play_outcome(
        self,
        *,
        layout_id: str,
        won: bool,
        stars: int,
        turns_used: int,
        score: float,
    ) -> dict[str, Any]:
        existing = self.get_play_record(layout_id)
        now = utc_now_iso()
        if existing is None:
            best_stars = int(stars) if won else 0
            best_turns = int(turns_used) if won else None
            best_score = float(score) if won else None
            wins = 1 if won else 0
            attempts = 1
        else:
            best_stars = max(int(existing["best_stars"]), int(stars) if won else 0)
            prev_turns = existing["best_turns"]
            best_turns = (
                min(int(prev_turns), int(turns_used))
                if (won and prev_turns is not None)
                else (int(turns_used) if won else prev_turns)
            )
            prev_score = existing["best_score"]
            best_score = (
                max(float(prev_score), float(score))
                if (won and prev_score is not None)
                else (float(score) if won else prev_score)
            )
            wins = int(existing["wins"]) + (1 if won else 0)
            attempts = int(existing["attempts"]) + 1

        self._conn.execute(
            """
            INSERT INTO play_records (
                layout_id, best_stars, best_turns, best_score, wins, attempts, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(layout_id) DO UPDATE SET
                best_stars = excluded.best_stars,
                best_turns = excluded.best_turns,
                best_score = excluded.best_score,
                wins = excluded.wins,
                attempts = excluded.attempts,
                updated_at = excluded.updated_at
            """,
            (layout_id, best_stars, best_turns, best_score, wins, attempts, now),
        )
        self._conn.commit()
        return {
            "layout_id": layout_id,
            "best_stars": best_stars,
            "best_turns": best_turns,
            "best_score": best_score,
            "wins": wins,
            "attempts": attempts,
            "updated_at": now,
        }

    def get_play_record(self, layout_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM play_records WHERE layout_id = ?", (layout_id,)
        ).fetchone()
        return dict(row) if row is not None else None

    def list_play_records(self) -> dict[str, dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM play_records").fetchall()
        return {str(r["layout_id"]): dict(r) for r in rows}

    def get_gauntlet_stats(self) -> dict[str, Any]:
        row = self._conn.execute("SELECT * FROM gauntlet_stats WHERE id = 1").fetchone()
        if row is None:
            return {
                "best_streak": 0,
                "best_total_score": 0.0,
                "runs_played": 0,
                "updated_at": None,
            }
        return {
            "best_streak": int(row["best_streak"]),
            "best_total_score": float(row["best_total_score"]),
            "runs_played": int(row["runs_played"]),
            "updated_at": row["updated_at"],
        }

    def record_gauntlet_progress(
        self,
        *,
        streak: int,
        total_score: float,
        run_finished: bool = False,
    ) -> dict[str, Any]:
        cur = self.get_gauntlet_stats()
        best_streak = max(int(cur["best_streak"]), int(streak))
        best_score = max(float(cur["best_total_score"]), float(total_score))
        runs_played = int(cur["runs_played"]) + (1 if run_finished else 0)
        now = utc_now_iso()
        self._conn.execute(
            """
            INSERT INTO gauntlet_stats (id, best_streak, best_total_score, runs_played, updated_at)
            VALUES (1, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                best_streak = excluded.best_streak,
                best_total_score = excluded.best_total_score,
                runs_played = excluded.runs_played,
                updated_at = excluded.updated_at
            """,
            (best_streak, best_score, runs_played, now),
        )
        self._conn.commit()
        return {
            "best_streak": best_streak,
            "best_total_score": best_score,
            "runs_played": runs_played,
            "updated_at": now,
        }

    def list_protocols(self) -> list[str]:
        rows = self._conn.execute(
            "SELECT DISTINCT protocol_id FROM runs WHERE protocol_id IS NOT NULL ORDER BY protocol_id DESC"
        ).fetchall()
        return [str(r["protocol_id"]) for r in rows]
