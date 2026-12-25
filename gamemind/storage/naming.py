"""Human-readable mission names, model labels, and idempotent legacy migration."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

# Curated, immediately understandable names for built-in, benchmark, campaign & dev maps.
# Underlying layout_id and content_hash stay unchanged to preserve 100% artifact compatibility.
CURATED_MAP_NAMES: dict[str, str] = {
    "training-s101-555e6edf": "S01 · Starter Deck",
    "standard-s202-d80ccd95": "S02 · Split Corridor",
    "relay-station": "S03 · Relay Station",
    "sector-04-pulse-chokepoint": "S04 · Pulse Chokepoint",
    "sector-05-twin-wing": "S05 · Twin Wing Detour",
    "expert-s303-69a7680e": "S06 · Vault Gauntlet",
    "sector-07-capacitor-spine": "S07 · Capacitor Spine",
    "sector-08-core-reactor": "S08 · Core Reactor",
    "training-s901-5723a147": "Dev 01 · Open Bay",
    "standard-s902-e95265e1": "Dev 02 · Crossfire Wing",
    "tutorial-sandbox": "Operator Sandbox",
}

_FALLBACK_CALLSIGNS: dict[str, str] = {
    "Training": "Training Fallback · Safe Bay",
    "Standard": "Standard Fallback · Core Loop",
    "Expert": "Expert Fallback · Deep Vault",
}

_CALLSIGN_ADJECTIVES: tuple[str, ...] = (
    "Amber",
    "Atlas",
    "Brass",
    "Carbon",
    "Cobalt",
    "Copper",
    "Delta",
    "Ferro",
    "Flux",
    "Graphite",
    "Helios",
    "Iron",
    "Kestrel",
    "Meridian",
    "Nickel",
    "Ochre",
    "Orion",
    "Quartz",
    "Signal",
    "Slate",
    "Static",
    "Titan",
    "Vector",
    "Volta",
)

_CALLSIGN_MODULES: tuple[str, ...] = (
    "Airlock",
    "Annex",
    "Array",
    "Baffle",
    "Bulkhead",
    "Bunker",
    "Bypass",
    "Channel",
    "Conduit",
    "Deck",
    "Depot",
    "Gallery",
    "Grid",
    "Hub",
    "Junction",
    "Lock",
    "Nexus",
    "Relay",
    "Ring",
    "Shaft",
    "Spine",
    "Sublevel",
    "Terminal",
    "Vault",
)

ALGO_DISPLAY_NAMES: dict[str, str] = {
    "q_learning": "Q-Learning",
    "sarsa": "SARSA",
    "dqn": "DQN",
    "random": "Uniform Random",
    "greedy_nearest": "Nearest-Goal Greedy",
    "bfs": "Exact BFS",
}

_LEGACY_LABEL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(q_learning|sarsa|dqn)\s*\([^)]+\)\s*@\s*\d+$", re.IGNORECASE),
    re.compile(r"^(q_learning|sarsa|dqn)\s*\|\s*[^|]+\|\s*s\d+\s*\(final\)$", re.IGNORECASE),
)

_SEED_FROM_RUN_RE = re.compile(r"(?:__|_)(?:s)(\d+)(?:__|_|_|$)")


def friendly_generated_map_name(
    difficulty: str,
    seed: int | None,
    *,
    is_fallback: bool = False,
) -> str:
    """Return a memorable, deterministic station callsign for a seeded generated layout."""
    if is_fallback:
        return _FALLBACK_CALLSIGNS.get(difficulty, f"{difficulty} Fallback · Reserve Deck")
    if seed is None:
        return f"{difficulty} Custom Sector"
    diff_offset = {"Training": 0, "Standard": 7, "Expert": 13}.get(difficulty, 3)
    s = abs(int(seed))
    adj = _CALLSIGN_ADJECTIVES[(s * 5 + diff_offset) % len(_CALLSIGN_ADJECTIVES)]
    mod = _CALLSIGN_MODULES[(s * 11 + diff_offset * 3 + (s // 24)) % len(_CALLSIGN_MODULES)]
    return f"{difficulty} #{seed} · {adj} {mod}"


def friendly_map_name(
    *,
    layout_id: str,
    current_name: str | None = None,
    difficulty: str = "Standard",
    seed: int | None = None,
    is_fallback: bool = False,
    generator_version: str = "manual",
) -> str:
    """Resolve the clean display name for any built-in, seeded, or custom layout."""
    if layout_id in CURATED_MAP_NAMES:
        return CURATED_MAP_NAMES[layout_id]
    # Keep user-authored custom architect names untouched.
    if generator_version == "architect-v1" and current_name and current_name.strip():
        return current_name.strip()
    if current_name and current_name.strip():
        raw = current_name.strip()
        is_legacy_gen = bool(
            re.match(r"^(Training|Standard|Expert)\s+(Seed\s+-?\d+|Fallback\s+\([0-9a-f]+\))$", raw)
        )
        if not is_legacy_gen and raw != layout_id:
            return raw
    return friendly_generated_map_name(difficulty, seed, is_fallback=is_fallback)


def short_map_title(full_name: str) -> str:
    """Strip leading sector codes like 'S03 · ' or 'Standard #44 · ' when embedding inside compact labels."""
    if " · " in full_name:
        prefix, rest = full_name.split(" · ", 1)
        if re.match(r"^(S\d{2}|Dev\s+\d{2})$", prefix.strip()):
            return rest.strip()
    return full_name.strip()


def format_step_short(step: int) -> str:
    if step >= 1000 and step % 1000 == 0:
        return f"{step // 1000}k"
    if step >= 1000:
        return f"{step / 1000:.1f}k"
    return str(step)


def friendly_model_label(
    *,
    algorithm: str,
    layout_name: str,
    step: int,
    kind: str,
    seed: int | None = None,
    is_final: bool = False,
) -> str:
    """Produce a clear, human-readable model label for both final models and checkpoints."""
    algo = ALGO_DISPLAY_NAMES.get(algorithm, algorithm.upper())
    place = short_map_title(layout_name)
    parts: list[str] = []
    if seed is not None:
        parts.append(f"Seed {seed}")
    if kind == "inference" or is_final:
        parts.append(f"{format_step_short(step)} Final")
    else:
        parts.append(f"{format_step_short(step)} Ckpt")
    tag = " · ".join(parts)
    return f"{algo} — {place} [{tag}]"


def is_legacy_model_label(label: str) -> bool:
    """Detect auto-generated hash-based legacy labels so migration never overwrites custom user renames."""
    s = (label or "").strip()
    if not s:
        return True
    return any(pat.match(s) for pat in _LEGACY_LABEL_PATTERNS)


def _extract_seed(parent_run_id: str | None, run_record: dict[str, Any] | None) -> int | None:
    if run_record is not None and run_record.get("seed") is not None:
        try:
            return int(run_record["seed"])
        except (TypeError, ValueError):
            pass
    if parent_run_id:
        m = _SEED_FROM_RUN_RE.search(parent_run_id)
        if m:
            try:
                return int(m.group(1))
            except ValueError:
                pass
    return None


def migrate_existing_names(registry: Any) -> dict[str, int]:
    """Idempotently upgrade legacy mission names and auto-generated model labels in SQLite & manifests."""
    if not getattr(registry, "storage_available", False):
        return {"missions_updated": 0, "models_updated": 0}

    missions_updated = 0
    models_updated = 0
    mission_names: dict[str, str] = {}

    for mission in registry.list_missions():
        clean_name = friendly_map_name(
            layout_id=mission.layout_id,
            current_name=mission.name,
            difficulty=mission.difficulty,
            seed=mission.seed,
            is_fallback=mission.is_fallback,
            generator_version=mission.generator_version,
        )
        mission_names[mission.layout_id] = clean_name
        if clean_name != mission.name:
            registry.update_mission_name(mission.layout_id, clean_name)
            missions_updated += 1

    runs_by_id = {r["run_id"]: r for r in registry.list_runs()}

    for art in registry.list_artifacts():
        if not is_legacy_model_label(art.get("display_label", "")):
            continue
        lid = str(art.get("layout_id") or "")
        map_name = mission_names.get(lid) or friendly_map_name(layout_id=lid)
        run_rec = runs_by_id.get(art.get("parent_run_id"))
        seed = _extract_seed(art.get("parent_run_id"), run_rec)
        new_label = friendly_model_label(
            algorithm=str(art.get("algorithm", "model")),
            layout_name=map_name,
            step=int(art.get("step", 0)),
            kind=str(art.get("kind", "inference")),
            seed=seed,
            is_final=(art.get("kind") == "inference"),
        )
        if new_label != art.get("display_label"):
            registry.rename_artifact(art["artifact_id"], new_label)
            # Keep on-disk manifest.json display_label synchronized when writable.
            try:
                art_dir = registry.resolve_artifact_path(art["relative_path"])
                mpath = Path(art_dir) / "manifest.json"
                if mpath.exists():
                    data = json.loads(mpath.read_text(encoding="utf-8"))
                    data["display_label"] = new_label
                    if isinstance(data.get("layout"), dict):
                        data["layout"]["name"] = map_name
                    mpath.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
            except Exception:
                pass
            models_updated += 1

    return {"missions_updated": missions_updated, "models_updated": models_updated}
