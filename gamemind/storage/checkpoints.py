"""Atomic, zero-pickle model export, resumable checkpointing, and compatibility checks."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
import shutil
from typing import Any, Literal
import uuid

import numpy as np
import torch

from gamemind.agents.base import Agent
from gamemind.agents.dqn import DQNAgent
from gamemind.agents.encoders import DQN_OBS_DIM, ENCODER_VERSION_DQN, ENCODER_VERSION_TABULAR
from gamemind.agents.tabular import QLearningAgent, SARSAAgent, TabularAgent
from gamemind.domain.state import ACTION_ORDER, RULESET_VERSION, Layout, State
from gamemind.storage.naming import friendly_model_label
from gamemind.storage.registry import StorageRegistry, utc_now_iso

CHECKPOINT_FORMAT_VERSION = "ckpt-v1"
ArtifactKind = Literal["inference", "checkpoint"]
LoadPurpose = Literal["play", "resume"]


class ArtifactError(ValueError):
    """Base error for corrupt, incomplete, or incompatible artifacts."""


class ArtifactCompatibilityError(ArtifactError):
    """Raised when an artifact violates rules, map scope, encoder, or purpose checks."""


@dataclass
class LoadedArtifact:
    """Validated loaded model and optional resumable training state."""

    artifact_id: str
    manifest: dict[str, Any]
    agent: Agent
    training_state: dict[str, Any] | None = None
    transfer_warning: str | None = None


def serialize_py_rng_state(rng: random.Random) -> list[Any]:
    """Convert Python Random.getstate() tuple into JSON-serializable structure."""
    version, internal, gauss_next = rng.getstate()
    return [int(version), [int(x) for x in internal], gauss_next]


def deserialize_py_rng_state(data: list[Any]) -> tuple[Any, ...]:
    """Reconstruct exact Python Random.setstate() tuple."""
    version = int(data[0])
    internal = tuple(int(x) for x in data[1])
    gauss_next = data[2]
    return (version, internal, gauss_next)


def _agent_metadata(agent: Agent, layout: Layout) -> dict[str, Any]:
    if isinstance(agent, TabularAgent):
        return {
            "algorithm": agent.algorithm_name,
            "encoder_version": ENCODER_VERSION_TABULAR,
            "map_scope": "single",
            "layout_id": agent.layout_id or layout.layout_id,
            "layout_hash": layout.content_hash,
            "hyperparameters": {
                "alpha": agent.alpha,
                "gamma": agent.gamma,
                "initial_q": agent.initial_q,
            },
            "architecture": {
                "type": "sparse_table",
                "key_dims": 5,
                "num_actions": 5,
                "table_size": agent.table_size,
            },
        }
    if isinstance(agent, DQNAgent):
        return {
            "algorithm": agent.algorithm_name,
            "encoder_version": ENCODER_VERSION_DQN,
            "map_scope": agent.layout_scope,
            "layout_id": agent.layout_id or layout.layout_id,
            "layout_hash": layout.content_hash,
            "hyperparameters": {
                "gamma": agent.gamma,
                "learning_rate": agent.learning_rate,
                "replay_capacity": agent.replay_capacity,
                "warmup_steps": agent.warmup_steps,
                "batch_size": agent.batch_size,
                "update_every_steps": agent.update_every_steps,
                "target_copy_every_steps": agent.target_copy_every_steps,
                "gradient_norm_limit": agent.gradient_norm_limit,
                "network_seed": agent.network_seed,
                "replay_seed": agent.replay_seed,
            },
            "architecture": agent.architecture_manifest(),
        }
    raise ArtifactError(f"Unsupported agent type for checkpointing: {type(agent).__name__}")


def save_snapshot(
    *,
    agent: Agent,
    layout: Layout,
    run_id: str,
    step: int,
    kind: ArtifactKind,
    dest_root: str | Path,
    registry: StorageRegistry | None = None,
    display_label: str | None = None,
    artifact_id: str | None = None,
    metrics: dict[str, Any] | None = None,
    training_state: dict[str, Any] | None = None,
    pinned: bool = False,
    retain_latest_checkpoints: int = 2,
) -> tuple[str, Path]:
    """Atomically write, validate, commit, and register an inference or checkpoint snapshot."""
    if kind not in ("inference", "checkpoint"):
        raise ArtifactError(f"Unsupported snapshot kind: {kind!r}")
    if kind == "checkpoint" and training_state is None:
        raise ArtifactError("Resumable checkpoint requires training_state payload")

    dest_root_path = Path(dest_root).resolve()
    dest_root_path.mkdir(parents=True, exist_ok=True)

    aid = artifact_id or f"{run_id}_{kind}_s{step}_{uuid.uuid4().hex[:6]}"
    label = display_label or friendly_model_label(
        algorithm=agent.algorithm_name,
        layout_name=layout.name or layout.layout_id,
        step=step,
        kind=kind,
        is_final=(kind == "inference"),
    )
    final_dir = dest_root_path / aid
    if final_dir.exists():
        aid = f"{aid}_{uuid.uuid4().hex[:4]}"
        final_dir = dest_root_path / aid

    staging_dir = dest_root_path / f".tmp_{aid}_{uuid.uuid4().hex[:6]}"
    staging_dir.mkdir(parents=True, exist_ok=False)

    try:
        meta = _agent_metadata(agent, layout)
        files_manifest: list[str] = ["manifest.json", "weights.npz"]

        # 1. Write model weights with zero pickle.
        if isinstance(agent, TabularAgent):
            weight_arrays = agent.export_arrays()
            np.savez_compressed(staging_dir / "weights.npz", **weight_arrays)
        elif isinstance(agent, DQNAgent):
            weight_arrays = agent.export_online_arrays()
            if kind == "checkpoint":
                weight_arrays.update(agent.export_target_arrays())
                opt_arrays, opt_meta = agent.export_optimizer_state()
                weight_arrays.update(opt_arrays)
                weight_arrays["torch_cpu_rng_state"] = (
                    torch.get_rng_state().detach().cpu().numpy().copy()
                )
            else:
                opt_meta = None
            np.savez_compressed(staging_dir / "weights.npz", **weight_arrays)
        else:
            raise ArtifactError(f"Unsupported agent type: {type(agent).__name__}")

        # 2. Write resumable training state (if full checkpoint).
        if kind == "checkpoint":
            assert training_state is not None
            ts_payload = dict(training_state)
            if isinstance(agent, DQNAgent):
                ts_payload["dqn_optimizer_meta"] = opt_meta
                ts_payload["dqn_env_steps_seen"] = agent.env_steps_seen
                ts_payload["dqn_opt_steps"] = agent.opt_steps
                ts_payload["dqn_last_loss"] = agent.last_loss
                ts_payload["replay_meta"] = agent.replay_buffer.export_meta()
                replay_arrays = agent.replay_buffer.export_arrays()
                np.savez_compressed(staging_dir / "replay.npz", **replay_arrays)
                files_manifest.append("replay.npz")
            (staging_dir / "training_state.json").write_text(
                json.dumps(ts_payload, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            files_manifest.append("training_state.json")

        # 3. Write manifest JSON.
        manifest: dict[str, Any] = {
            "artifact_id": aid,
            "parent_run_id": run_id,
            "display_label": label,
            "kind": kind,
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "ruleset": RULESET_VERSION,
            "action_order": list(ACTION_ORDER),
            "step": int(step),
            "created_at": utc_now_iso(),
            "files": files_manifest,
            "layout": layout.to_dict(),
            "metrics": metrics or {},
            **meta,
        }
        (staging_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True),
            encoding="utf-8",
        )

        # 4. Validate the staging directory before committing into final location.
        _validate_and_load_from_dir(
            staging_dir,
            purpose="resume" if kind == "checkpoint" else "play",
            expected_layout=layout,
            device="cpu",
        )

        # 5. Atomic commit on the same filesystem.
        staging_dir.rename(final_dir)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    # 6. Register in SQLite index and enforce checkpoint retention policy.
    if registry is not None and registry.storage_available:
        try:
            rel_path = str(final_dir.relative_to(registry.base_dir))
        except ValueError:
            rel_path = str(final_dir)

        registry.register_artifact(
            artifact_id=aid,
            parent_run_id=run_id,
            display_label=label,
            kind=kind,
            algorithm=meta["algorithm"],
            step=step,
            format_version=CHECKPOINT_FORMAT_VERSION,
            ruleset=RULESET_VERSION,
            encoder_version=meta["encoder_version"],
            action_order=list(ACTION_ORDER),
            map_scope=meta["map_scope"],
            layout_id=meta["layout_id"],
            layout_hash=meta["layout_hash"],
            relative_path=rel_path,
            validation_status="valid",
            pinned=pinned,
            metrics=metrics,
        )
        if kind == "checkpoint":
            registry.update_run_status(run_id, last_checkpoint_id=aid, step_count=step)
            _prune_old_checkpoints(
                registry,
                parent_run_id=run_id,
                keep_count=retain_latest_checkpoints,
            )

    return aid, final_dir


def _prune_old_checkpoints(
    registry: StorageRegistry,
    *,
    parent_run_id: str,
    keep_count: int = 2,
) -> None:
    """Keep the latest `keep_count` unpinned checkpoints per run (Section 11)."""
    if keep_count < 1:
        return
    ckpts = registry.list_artifacts(parent_run_id=parent_run_id, kind="checkpoint")
    # list_artifacts returns newest/highest step first.
    unpinned = [c for c in ckpts if not c["pinned"]]
    for stale in unpinned[keep_count:]:
        if stale["artifact_id"] not in registry.in_use_artifacts:
            registry.remove_artifact(stale["artifact_id"], delete_files=True)


def validate_artifact_manifest(
    manifest: dict[str, Any],
    *,
    purpose: LoadPurpose,
    expected_layout: Layout | None = None,
) -> str | None:
    """Validate artifact metadata and return an optional transfer warning string."""
    if not isinstance(manifest, dict):
        raise ArtifactCompatibilityError("Artifact manifest is not a valid JSON object.")

    fmt = manifest.get("format_version")
    if fmt != CHECKPOINT_FORMAT_VERSION:
        raise ArtifactCompatibilityError(
            f"Unsupported artifact format version {fmt!r}; expected {CHECKPOINT_FORMAT_VERSION!r}."
        )

    ruleset = manifest.get("ruleset")
    if ruleset != RULESET_VERSION:
        raise ArtifactCompatibilityError(
            f"Ruleset mismatch: artifact uses {ruleset!r}, engine requires {RULESET_VERSION!r}."
        )

    action_order = manifest.get("action_order")
    if list(action_order or []) != list(ACTION_ORDER):
        raise ArtifactCompatibilityError(
            f"Incompatible action order {action_order!r}; expected {list(ACTION_ORDER)!r}."
        )

    kind = manifest.get("kind")
    if kind not in ("inference", "checkpoint"):
        raise ArtifactCompatibilityError(f"Unknown artifact kind {kind!r}.")

    if purpose == "resume" and kind != "checkpoint":
        raise ArtifactCompatibilityError(
            "Inference-only model exports cannot perform an exact training resume. "
            "Use a full training checkpoint (or start a new run)."
        )

    algo = manifest.get("algorithm")
    if algo not in ("q_learning", "sarsa", "dqn"):
        raise ArtifactCompatibilityError(f"Unsupported algorithm {algo!r}.")

    expected_enc = ENCODER_VERSION_DQN if algo == "dqn" else ENCODER_VERSION_TABULAR
    if manifest.get("encoder_version") != expected_enc:
        raise ArtifactCompatibilityError(
            f"Encoder mismatch: artifact has {manifest.get('encoder_version')!r}, "
            f"expected {expected_enc!r} for {algo}."
        )

    transfer_warning: str | None = None
    if expected_layout is not None:
        map_scope = manifest.get("map_scope", "single")
        art_hash = manifest.get("layout_hash")
        art_layout_id = manifest.get("layout_id")
        same_map = (art_hash == expected_layout.content_hash) or (
            art_hash is None and art_layout_id == expected_layout.layout_id
        )
        if not same_map:
            if algo == "dqn" and map_scope == "multi" and purpose == "play":
                transfer_warning = (
                    f"Transfer mode: multi-map DQN evaluating unseen layout "
                    f"{expected_layout.layout_id!r}."
                )
            else:
                raise ArtifactCompatibilityError(
                    f"Map compatibility conflict: {algo} model was trained on "
                    f"{art_layout_id!r} (hash {art_hash}), which does not match "
                    f"current mission {expected_layout.layout_id!r} "
                    f"(hash {expected_layout.content_hash})."
                )
    return transfer_warning


def _validate_and_load_from_dir(
    artifact_dir: Path,
    *,
    purpose: LoadPurpose,
    expected_layout: Layout | None = None,
    device: str = "cpu",
) -> LoadedArtifact:
    if not artifact_dir.exists() or not artifact_dir.is_dir():
        raise ArtifactCompatibilityError(f"Artifact directory not found: {artifact_dir}")

    manifest_path = artifact_dir / "manifest.json"
    if not manifest_path.exists():
        raise ArtifactCompatibilityError(f"Incomplete artifact: missing manifest.json in {artifact_dir}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ArtifactCompatibilityError(f"Malformed manifest.json: {exc}") from exc

    transfer_warning = validate_artifact_manifest(
        manifest,
        purpose=purpose,
        expected_layout=expected_layout,
    )

    required_files = list(manifest.get("files", ["manifest.json", "weights.npz"]))
    if purpose == "resume" and "training_state.json" not in required_files:
        required_files.append("training_state.json")
    for fname in required_files:
        if not (artifact_dir / fname).exists():
            raise ArtifactCompatibilityError(
                f"Incomplete snapshot: required file {fname!r} is missing."
            )

    weights_path = artifact_dir / "weights.npz"
    try:
        with np.load(weights_path, allow_pickle=False) as npz:
            arrays = {k: npz[k].copy() for k in npz.files}
    except Exception as exc:
        raise ArtifactCompatibilityError(f"Failed to safely read weights.npz: {exc}") from exc

    algo = manifest["algorithm"]
    hp = manifest.get("hyperparameters", {})
    arch = manifest.get("architecture", {})

    training_state: dict[str, Any] | None = None
    if purpose == "resume":
        ts_path = artifact_dir / "training_state.json"
        try:
            training_state = json.loads(ts_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ArtifactCompatibilityError(f"Malformed training_state.json: {exc}") from exc

    if algo in ("q_learning", "sarsa"):
        cls = QLearningAgent if algo == "q_learning" else SARSAAgent
        agent: Agent = cls(
            alpha=float(hp.get("alpha", 0.2)),
            gamma=float(hp.get("gamma", 0.97)),
            initial_q=float(hp.get("initial_q", 0.0)),
            layout_id=manifest.get("layout_id"),
        )
        if "keys" not in arrays or "values" not in arrays:
            raise ArtifactCompatibilityError("Tabular weights missing 'keys' or 'values' arrays.")
        try:
            agent.load_arrays(arrays)
        except Exception as exc:
            raise ArtifactCompatibilityError(f"Invalid tabular arrays: {exc}") from exc

    elif algo == "dqn":
        obs_dim = int(arch.get("obs_dim", DQN_OBS_DIM))
        num_actions = int(arch.get("num_actions", 5))
        hidden_units = tuple(int(h) for h in arch.get("hidden_units", [128, 128]))
        if obs_dim != DQN_OBS_DIM or num_actions != 5:
            raise ArtifactCompatibilityError(
                f"Incompatible DQN dimensions: obs_dim={obs_dim}, num_actions={num_actions} "
                f"(expected {DQN_OBS_DIM}, 5)."
            )
        dqn = DQNAgent(
            obs_dim=obs_dim,
            hidden_units=hidden_units,
            gamma=float(hp.get("gamma", 0.97)),
            learning_rate=float(hp.get("learning_rate", 0.0005)),
            replay_capacity=int(hp.get("replay_capacity", 30000)),
            warmup_steps=int(hp.get("warmup_steps", 1000)),
            batch_size=int(hp.get("batch_size", 64)),
            update_every_steps=int(hp.get("update_every_steps", 4)),
            target_copy_every_steps=int(hp.get("target_copy_every_steps", 1000)),
            gradient_norm_limit=float(hp.get("gradient_norm_limit", 10.0)),
            device=device,
            network_seed=int(hp.get("network_seed", 11)),
            replay_seed=int(hp.get("replay_seed", 11)),
            layout_id=manifest.get("layout_id"),
            layout_scope=str(manifest.get("map_scope", "single")),
        )
        # Validate declared parameter shapes and dtypes
        declared_params = arch.get("parameters", {})
        for param_name, spec in declared_params.items():
            if param_name not in arrays:
                raise ArtifactCompatibilityError(f"Missing declared DQN weight {param_name!r}.")
            arr = arrays[param_name]
            if list(arr.shape) != list(spec["shape"]):
                raise ArtifactCompatibilityError(
                    f"Shape mismatch for {param_name}: got {list(arr.shape)}, expected {spec['shape']}"
                )
        try:
            dqn.load_online_arrays(arrays)
        except Exception as exc:
            raise ArtifactCompatibilityError(f"Invalid DQN online weights: {exc}") from exc

        if purpose == "resume":
            assert training_state is not None
            try:
                dqn.load_target_arrays(arrays)
                if training_state.get("dqn_optimizer_meta") is not None:
                    dqn.load_optimizer_state(arrays, training_state["dqn_optimizer_meta"])
                dqn.env_steps_seen = int(training_state.get("dqn_env_steps_seen", 0))
                dqn.opt_steps = int(training_state.get("dqn_opt_steps", 0))
                dqn.last_loss = training_state.get("dqn_last_loss")

                replay_path = artifact_dir / "replay.npz"
                if not replay_path.exists():
                    raise ArtifactCompatibilityError("Missing replay.npz for DQN checkpoint resume.")
                with np.load(replay_path, allow_pickle=False) as rnpz:
                    r_arrays = {k: rnpz[k].copy() for k in rnpz.files}
                dqn.replay_buffer.load_state(r_arrays, training_state["replay_meta"])

                if "torch_cpu_rng_state" in arrays:
                    training_state["_torch_cpu_rng_state"] = arrays["torch_cpu_rng_state"]
            except ArtifactCompatibilityError:
                raise
            except Exception as exc:
                raise ArtifactCompatibilityError(
                    f"Failed to restore DQN training state: {exc}"
                ) from exc
        else:
            dqn.sync_target()
            dqn.online_net.eval()
            dqn.target_net.eval()
        agent = dqn
    else:
        raise ArtifactCompatibilityError(f"Unsupported algorithm {algo!r}")

    return LoadedArtifact(
        artifact_id=str(manifest.get("artifact_id", artifact_dir.name)),
        manifest=manifest,
        agent=agent,
        training_state=training_state,
        transfer_warning=transfer_warning,
    )


def load_snapshot(
    artifact_ref: str | Path,
    *,
    purpose: LoadPurpose = "play",
    expected_layout: Layout | None = None,
    registry: StorageRegistry | None = None,
    device: str = "cpu",
) -> LoadedArtifact:
    """Load and validate an artifact by ID (via registry) or filesystem path."""
    path = Path(artifact_ref)
    if not path.exists() and registry is not None:
        rec = registry.get_artifact(str(artifact_ref))
        if rec is None:
            raise ArtifactCompatibilityError(f"Artifact {artifact_ref!r} not found in registry.")
        path = registry.resolve_artifact_path(rec["relative_path"])
    return _validate_and_load_from_dir(
        path,
        purpose=purpose,
        expected_layout=expected_layout,
        device=device,
    )


def check_layout_compatibility(
    artifact_record: dict[str, Any],
    layout: Layout,
) -> tuple[bool, str]:
    """Quick UI pre-launch compatibility check (Mission Setup / Challenge / Watch)."""
    if artifact_record.get("ruleset") != RULESET_VERSION:
        return False, f"Ruleset mismatch ({artifact_record.get('ruleset')})"
    if artifact_record.get("validation_status") != "valid":
        return False, "Artifact failed validation"
    same_map = (artifact_record.get("layout_hash") == layout.content_hash) or (
        artifact_record.get("layout_id") == layout.layout_id
    )
    if same_map:
        return True, "Compatible (exact map match)"
    if artifact_record.get("algorithm") == "dqn" and artifact_record.get("map_scope") == "multi":
        return True, "Transfer mode (multi-map DQN on unseen layout)"
    return (
        False,
        f"Trained on {artifact_record.get('layout_id')}, incompatible with {layout.layout_id}",
    )
