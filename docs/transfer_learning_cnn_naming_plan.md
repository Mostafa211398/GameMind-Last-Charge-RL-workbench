# Implementation Plan: Multi-Map Training, Spatial CNN DQN, Transfer Fine-Tuning & Human-Readable Naming

## Goal Description

Upgrade *GameMind: Last Charge* from single-map, MLP-only training into a complete **Multi-Map Generalization & Transfer Learning Workbench** with clean, human-readable names for every map and model across the database, files, CLI, and Next.js UI:

1. **Spatial CNN DQN Architecture (`dqn_architecture: "mlp" | "cnn"`)**: Add a translation-equivariant 2-layer `3×3` Convolutional Neural Network over the `7 × 7 × 7` spatial state planes concatenated with the `5` scalar state features (`battery`, `turns_remaining`, `next_pulse_phase`), while preserving 100% backward compatibility with all existing MLP models.
2. **Multi-Map Generalist Training Loop (`map_scope: "multi"`)**: Sample a fresh validated layout from a deterministic pool of `N` seeded layouts on every `env.reset()`, cache per-layout encoders, evaluate on held-out anchor maps, and save models tagged `map_scope = "multi"` so they run zero-shot on **any unseen map** in Watch, Duel, and Heatmaps.
3. **True Transfer Learning / Fine-Tuning (`finetune_from_artifact`)**: Initialize a fresh DQN run (new replay buffer, fresh Adam optimizer, smaller learning rate `lr = 1e-4`, lower initial exploration `ε = 0.3 → 0.05`) from any pretrained multi-map (or single-map) DQN weights, record transfer lineage, and compare **Fine-Tuned Transfer** vs. **From-Scratch** on hard unseen `Expert` maps.
4. **Human-Readable Names for All Maps & Models**: Replace opaque hash labels (`standard-s202-d80ccd95`, `dqn | standard-s202-d80ccd95 | s33 (final)`) with clear, memorable names across all 88 existing artifacts, all missions in `runs/gamemind.db` and `maps/`, all newly generated maps/models, and every screen in the Next.js UI—while preserving stable underlying `layout_id`/`content_hash` keys so zero saved models or tests break.

---

## User Review Required

> [!IMPORTANT]
> **1. Safe Naming Strategy (Zero Compatibility Breakage):**
> Underlying machine IDs (`layout_id`, `content_hash`, `artifact_id`) will remain unchanged in SQLite and `.npz` manifests so none of your 88 existing models or 27 benchmark runs lose map compatibility. Instead, we will:
> - Upgrade all mission `name` fields (`M01 · Relay Station`, `M02 · Starter Deck`, `M03 · Split Corridor`, `M04 · Vault Gauntlet`, plus readable station callsigns like `Standard #44 · Cobalt Sublevel` for generated maps).
> - Upgrade all 88 existing artifact `display_label`s in `runs/gamemind.db` and `manifest.json` (e.g., `DQN (MLP) — Split Corridor [Seed 33 · Final]`, `SARSA — Starter Deck [Seed 11 · 125k Ckpt]`).
> - Update every UI screen (`AppShell`, `Setup`, `Play`, `Train`, `Watch`, `Duel`, `Compare`, `Models`, `Results`) to display readable mission names and model labels prominently instead of raw hashes.

> [!NOTE]
> **2. Measured CPU Speed of Spatial CNN:**
> On this machine's CPU, `SpatialDQNNetwork` (`Conv2d(7→32, k=3, p=1) → ReLU → Conv2d(32→64, k=3, p=1) → ReLU → Flatten(3136) + 5 scalars → Linear(3141→128) → ReLU → Linear(128→5)`, **`423,365` params**) runs at **`~260 steps/s`** (~6 min for `100,000` steps; ~2 min for `30,000` fine-tune steps).
> - Should we **keep the full implementation + automated tests fast**, and let you launch a long multi-map pretrain (`100k–150k` steps) from `03 TRAIN` or CLI afterward—or would you also like me to pretrain one ready-to-use **Spatial CNN Generalist** model during execution (~5 min)?

---

## Proposed Changes

### 1. Human-Readable Naming System & One-Time Migration

#### [NEW] [naming.py](file:///c:/Users/mosta/Desktop/AML%20Project/gamemind/storage/naming.py)
Single authoritative naming formatter and idempotent migration helper:
- **Curated Built-In & Benchmark Map Names**:
  - `relay-station` → **`M01 · Relay Station`**
  - `training-s101-555e6edf` → **`M02 · Starter Deck`**
  - `standard-s202-d80ccd95` → **`M03 · Split Corridor`**
  - `expert-s303-69a7680e` → **`M04 · Vault Gauntlet`**
  - `training-s901-5723a147` → **`Dev 01 · Open Bay`**
  - `standard-s902-e95265e1` → **`Dev 02 · Crossfire Wing`**
- **Deterministic Callsigns for Seeded Maps**: Combines difficulty + seed with a deterministic industrial station wordbank (`24` prefixes × `24` modules = `576` callsigns), e.g.:
  - `Standard #42 · Copper Conduit`
  - `Standard #44 · Cobalt Sublevel`
  - `Expert #77 · Reactor Spine`
  - Fallbacks: `Training Fallback · Safe Bay`, `Standard Fallback · Core Loop`, `Expert Fallback · Deep Vault`.
- **Readable Model Labels (`friendly_model_label`)**:
  - `Q-Learning — M01 · Relay Station [Seed 11 · Final]`
  - `SARSA — M03 · Split Corridor [Seed 22 · 125k Ckpt]`
  - `DQN (MLP) — M02 · Starter Deck [Seed 33 · Final]`
  - `DQN (Spatial CNN) — Generalist 20-Map Pool [150k · Final]`
  - `DQN (Spatial CNN) — M04 · Vault Gauntlet [Fine-Tuned · 50k]`
- **`migrate_existing_names(registry)`**: Idempotently updates mission `name` rows in `runs/gamemind.db`, and updates default raw `display_label` rows in `runs/gamemind.db` + each artifact's `manifest.json` (automatically run on backend startup or via CLI helper).

#### [MODIFY] [relay_station.json](file:///c:/Users/mosta/Desktop/AML%20Project/maps/relay_station.json) & [benchmark_manifest.json](file:///c:/Users/mosta/Desktop/AML%20Project/maps/benchmark_manifest.json)
Update each map's `name` field to the curated titles above while keeping `layout_id`, `content_hash`, and `rows` untouched.

#### [MODIFY] [generator.py](file:///c:/Users/mosta/Desktop/AML%20Project/gamemind/domain/generator.py)
Use `friendly_generated_map_name(difficulty, seed, is_fallback=...)` for all newly generated layouts and fallbacks.

---

### 2. Spatial CNN Architecture for DQN

#### [MODIFY] [dqn.py](file:///c:/Users/mosta/Desktop/AML%20Project/gamemind/agents/dqn.py)
Add `SpatialDQNNetwork(nn.Module)` accepting the **exact same `(B, 348)` observation vector** produced by `LayoutDQNEncoder` (ensuring full compatibility with `ReplayBuffer`, `evaluate_policy`, and `compute_heatmap`):

```mermaid
flowchart LR
    Obs["Input Vector (B, 348)"]
    SliceS["Slice [:343] → Reshape (B, 7, 7, 7)<br/>7 Spatial Planes"]
    SliceF["Slice [343:] → (B, 5)<br/>Battery, Turns, Pulse Phase"]
    C1["Conv2d(7, 32, k=3, pad=1) + ReLU<br/>(B, 32, 7, 7)"]
    C2["Conv2d(32, 64, k=3, pad=1) + ReLU<br/>(B, 64, 7, 7)"]
    Flat["Flatten → (B, 3136)"]
    Cat["Concat → (B, 3141)"]
    FC1["Linear(3141, 128) + ReLU"]
    Out["Linear(128, 5)<br/>Q(s, N/E/S/W/Wait)"]

    Obs --> SliceS --> C1 --> C2 --> Flat --> Cat
    Obs --> SliceF --> Cat
    Cat --> FC1 --> Out
```

- Extend `DQNAgent.__init__`:
  - `network_type: Literal["mlp", "cnn"] = "mlp"` (defaults to `"mlp"` for backward compatibility).
  - `pretrained_from: str | None = None` (records transfer lineage).
  - Build either `DQNNetwork` (`mlp`) or `SpatialDQNNetwork` (`cnn`) via a `_build_network()` helper.
  - Export `"network_type": self.network_type` in `architecture_manifest()`.
  - Preserve `network_type` and `pretrained_from` in `frozen_copy()`.

#### [MODIFY] [checkpoints.py](file:///c:/Users/mosta/Desktop/AML%20Project/gamemind/storage/checkpoints.py)
- Store `network_type` (`"mlp"` | `"cnn"` | `"tabular"`), `training_mode` (`"scratch"` | `"multi_map"` | `"finetune"`), `pool_size`, and `pretrained_from` in `manifest.json`.
- In `_validate_and_load_from_dir()`: read `network_type = str(arch.get("network_type", "mlp"))` and instantiate `DQNAgent(..., network_type=network_type)`. Existing MLP manifests omit `network_type` and cleanly default to `"mlp"`.
- Add `purpose="finetune"` support in `validate_artifact_manifest()` and `_validate_and_load_from_dir()`:
  - Allows loading **either** `inference` or `checkpoint` DQN artifacts (online weights only, skipping `replay.npz` and optimizer state).
  - Rejects tabular artifacts with a clear message (`"Transfer fine-tuning is supported for DQN models (MLP or Spatial CNN), not single-map tabular Q-tables."`).
  - Does **not** require `layout_hash` to match the target map (the entire point of transfer learning onto an unseen map!).
- Use `friendly_model_label(...)` as the default `display_label` when saving snapshots.

---

### 3. Multi-Map Pool Generator, Multi-Map Loop & Fine-Tuning Transfer Learning

#### [NEW] [pools.py](file:///c:/Users/mosta/Desktop/AML%20Project/gamemind/domain/pools.py)
Deterministic multi-map pool builder:
- `build_map_pool(pool_size: int = 20, difficulty_mode: Literal["Training", "Standard", "Expert", "Mixed"] = "Mixed", pool_seed: int = 1000, exclude_hashes: set[str] | None = None) -> tuple[str, list[Layout]]`
- Generates `pool_size` unique, BFS-verified layouts (for `"Mixed"`, balanced 40% `Training` / 60% `Standard` — or including `Expert` when selected), deduplicated by `content_hash` and strictly excluding any held-out evaluation layout hashes (e.g., `M04 · Vault Gauntlet`) so unseen transfer tests remain uncontaminated.

#### [MODIFY] [runner.py](file:///c:/Users/mosta/Desktop/AML%20Project/gamemind/training/runner.py)
Extend `TrainingConfig` and `TrainingRunner`:
- **New `TrainingConfig` fields** (all defaulting cleanly so existing YAML configs & `T01`–`T18` stay untouched):
  - `dqn_architecture: Literal["mlp", "cnn"] = "mlp"`
  - `map_scope: Literal["single", "multi"] = "single"`
  - `pool_size: int = 16` (used only when `map_scope == "multi"`)
  - `pool_difficulty: Literal["Training", "Standard", "Expert", "Mixed"] = "Mixed"`
  - `pool_seed: int = 1000`
  - `finetune_from_artifact: str | None = None`
- **Validation**:
  - `map_scope == "multi"` requires `algorithm == "dqn"`.
  - `finetune_from_artifact` requires `algorithm == "dqn"` and cannot be combined with `resume_from_artifact`.
- **Multi-Map Loop**:
  - Maintain `self.pool_layouts: list[Layout]`, `self.pool_encoders: dict[str, LayoutDQNEncoder]`, and deterministic `self.pool_rng = random.Random(pool_seed)` (serialized in `training_state.json` for exact resume).
  - On every `_reset_episode()`: sample `self.active_layout = self.pool_rng.choice(self.pool_layouts)`, switch `self.active_encoder`, and start at `initial_state(self.active_layout)`.
  - Every `evaluation_every_steps`: run frozen evaluation on the anchor/held-out target `self.layout` (so you see real-time **unseen transfer score & win rate** on e.g. `M01 · Relay Station` or `M04 · Vault Gauntlet`!) plus a quick multi-map pool win rate across 4 fixed pool maps.
  - Include `"active_layout": self.active_layout.to_dict()` in `last_step_snapshot` so the `/train` live sample board shows the exact pool map currently being played.
- **Fine-Tuning Initialization (`finetune_from_artifact`)**:
  - Load pretrained DQN with `load_snapshot(finetune_from_artifact, purpose="finetune", expected_layout=None, registry=self.registry)`.
  - Instantiate a **fresh** `DQNAgent` matching the pretrained `network_type` (`cnn` or `mlp`) and `hidden_units`, using the new fine-tune `learning_rate` (recommended `1e-4`), fresh `ReplayBuffer`, fresh Adam optimizer, and new `epsilon_start` (recommended `0.3 → 0.05`).
  - Copy pretrained online weights into `online_net` and `sync_target()`!
  - Save final `checkpoint` & `inference` artifacts tagged with `training_mode="finetune"`, `pretrained_from=loaded.artifact_id`, and readable label e.g. `DQN (Spatial CNN) — M04 · Vault Gauntlet [Fine-Tuned · 50k]`.

#### [MODIFY] [worker.py](file:///c:/Users/mosta/Desktop/AML%20Project/gamemind/training/worker.py) & [__main__.py](file:///c:/Users/mosta/Desktop/AML%20Project/gamemind/__main__.py)
- Forward `dqn_architecture`, `map_scope`, `pool_size`, `pool_difficulty`, `pool_seed`, and `finetune_from_artifact` cleanly through `TrainingConfig` and `_worker_main`.
- Add CLI flags to `python -m gamemind train`:
  - `--arch mlp|cnn`
  - `--multi-map` + `--pool-size N` + `--pool-difficulty Training|Standard|Expert|Mixed`
  - `--finetune <artifact_id_or_path>` + `--lr <float>` + `--eps-start <float>`
- Add two ready-to-use YAML recipes:
  - **[NEW] [configs/transfer_pretrain_cnn.yaml](file:///c:/Users/mosta/Desktop/AML%20Project/configs/transfer_pretrain_cnn.yaml)** — Multi-Map Spatial CNN Generalist (`20`-map Mixed pool, `150,000` steps).
  - **[NEW] [configs/transfer_finetune_expert.yaml](file:///c:/Users/mosta/Desktop/AML%20Project/configs/transfer_finetune_expert.yaml)** — Transfer Fine-Tuning on `M04 · Vault Gauntlet` (`lr = 0.0001`, `ε = 0.3 → 0.05`, `50,000` steps).

---

### 4. Backend API & Registry Enrichment

#### [MODIFY] [schemas.py](file:///c:/Users/mosta/Desktop/AML%20Project/gamemind/api/schemas.py), [state.py](file:///c:/Users/mosta/Desktop/AML%20Project/gamemind/api/state.py), [server.py](file:///c:/Users/mosta/Desktop/AML%20Project/gamemind/api/server.py)
- Run `migrate_existing_names(self.registry)` once during `AppBackendState.__init__` so existing missions & models are immediately clean on launch.
- Extend `TrainStartRequest`:
  - `dqn_architecture: Literal["mlp", "cnn"] = "mlp"`
  - `map_scope: Literal["single", "multi"] = "single"`
  - `pool_size: int = 16`
  - `pool_difficulty: Literal["Training", "Standard", "Expert", "Mixed"] = "Mixed"`
  - `pool_seed: int = 1000`
  - `epsilon_start: float = 1.0`
  - `finetune_from_artifact: str | None = None`
- Enrich `/api/models` and `/api/compare` payloads with:
  - `layout_name` (human-readable mission title resolved from registry)
  - `network_type` (`"mlp"` | `"cnn"` | `"tabular"` read from artifact manifest/metrics)
  - `training_mode` (`"scratch"` | `"multi_map"` | `"finetune"`)
  - Ensure `current_map_only=true` filter in `GET /api/models` ALSO includes `map_scope == "multi"` generalist models (since they are compatible with every map!).

---

### 5. Next.js UI Upgrades (`web/`)

#### [MODIFY] [types.ts](file:///c:/Users/mosta/Desktop/AML%20Project/web/src/lib/types.ts) & [api.ts](file:///c:/Users/mosta/Desktop/AML%20Project/web/src/lib/api.ts)
Add the new `startTraining` fields (`dqn_architecture`, `map_scope`, `pool_size`, `pool_difficulty`, `pool_seed`, `epsilon_start`, `finetune_from_artifact`) and enriched `ModelArtifactRecord` / `TrainingProgressPayload` fields (`layout_name`, `network_type`, `training_mode`, `active_layout`, `pool_eval_win_rate`).

#### [MODIFY] [train/page.tsx](file:///c:/Users/mosta/Desktop/AML%20Project/web/src/app/train/page.tsx)
Upgrade the **03 TRAIN** control rack with clean Field Manual controls:
- **Training Mode** selector (shown for DQN; Single Map only for Q-Learning/SARSA):
  - `SINGLE MAP` — Train from scratch on the active mission (`ε=1.0`, `lr=0.0005`).
  - `MULTI-MAP` — Generalist pretraining across a seeded pool (`Pool Size` e.g. `16`/`20`, `Difficulty`: `Mixed` / `Training` / `Standard` / `Expert`, `Pool Seed`).
  - `FINE-TUNE` — True transfer learning: pick any saved DQN model from dropdown, auto-fills recommended transfer preset (`lr = 0.0001`, `ε_start = 0.3`, `steps = 50,000`), and trains on the active target mission!
- **DQN Backbone** selector (`MLP (62K)` vs `SPATIAL CNN (423K)` — auto-locks to match source architecture in Fine-Tune mode).
- **Initial ε (`ε₀`)** input field so users can tune fine-tuning exploration directly.
- **Live Sample Mini-Board**: renders `p.last_step.active_layout ?? currentLayout` with the sampled map's readable name during multi-map training, plus displays `POOL EVAL` win rate alongside the held-out anchor mission eval!
- Supports `/train?finetune=<artifact_id>` query parameter for one-click launch from `07 MODELS`.

#### [MODIFY] [models/page.tsx](file:///c:/Users/mosta/Desktop/AML%20Project/web/src/app/models/page.tsx)
- Show readable `art.display_label` and `art.layout_name`, plus crisp architecture & scope badges (`CNN`, `MLP`, `TABULAR`, `MULTI-MAP`, `FINE-TUNED`).
- Add a **`FINE-TUNE ON CURRENT MAP`** button on any DQN artifact (`INF` or `CKPT`) linking to `/train?finetune=<artifact_id>`.

#### [MODIFY] [AppShell.tsx](file:///c:/Users/mosta/Desktop/AML%20Project/web/src/components/AppShell.tsx), [setup/page.tsx](file:///c:/Users/mosta/Desktop/AML%20Project/web/src/app/setup/page.tsx), [watch/page.tsx](file:///c:/Users/mosta/Desktop/AML%20Project/web/src/app/watch/page.tsx), [compare/page.tsx](file:///c:/Users/mosta/Desktop/AML%20Project/web/src/app/compare/page.tsx), [challenge/page.tsx](file:///c:/Users/mosta/Desktop/AML%20Project/web/src/app/challenge/page.tsx), [results/page.tsx](file:///c:/Users/mosta/Desktop/AML%20Project/web/src/app/results/page.tsx)
Display `currentLayout.name` (e.g., `M01 · Relay Station`, `Standard #44 · Cobalt Sublevel`) and readable model `display_label` everywhere instead of raw `layout_id` hashes, with raw IDs kept only in secondary specification details.

---

## Verification Plan

### Automated Tests
1. **New Unit & Integration Tests (`tests/test_transfer.py`)**:
   - `test_spatial_cnn_forward_backward_and_heatmap`: Verifies `SpatialDQNNetwork` shape `(B, 348) → (B, 5)`, exact `423,365` parameter count, Huber optimization, zero-pickle save/reload, and `compute_heatmap()` compatibility.
   - `test_multi_map_training_and_unseen_transfer_eval`: Trains a short multi-map `Spatial CNN` across a deterministic pool (excluding `M04 · Vault Gauntlet`), verifies `map_scope == "multi"`, verifies `load_snapshot(purpose="play", expected_layout=unseen_map)` succeeds with a `transfer_warning`, and verifies mid-run save/resume preserves `pool_rng` determinism.
   - `test_finetune_transfer_from_pretrained_cnn_and_guards`: Verifies fine-tuning from both `inference` and `checkpoint` multi-map CNN artifacts onto an unseen `Expert` map initializes weights identically to pretrained online weights, starts at step `0` with `lr = 1e-4` and `ε_start = 0.3`, records transfer lineage, and cleanly rejects tabular fine-tuning.
   - `test_readable_naming_and_idempotent_migration`: Verifies curated map names, generated callsigns, model labels, and idempotent migration on a temporary copy of existing raw-named artifacts without altering `layout_hash` compatibility.
2. **Full Regression Suite**:
   - `.\.venv\Scripts\python.exe -m pytest -q` (all existing `25` tests + new `test_transfer.py` suite must pass 100%).
3. **Next.js Offline Lint, Typecheck & Build**:
   - `npm --prefix web run lint && npm --prefix web run build` (0 warnings, 0 errors).
4. **Live Full-Stack Production Probe**:
   - Start `gamemind --no-browser --api-port 8010 --ui-port 3010`, verify readable map & model names in `/api/bootstrap`, `/api/maps`, `/api/models`, `/api/compare`, test starting a short multi-map Spatial CNN job and a fine-tune job through `/api/train/start`, and verify all 9 pages return HTTP 200.

### Manual Verification
1. Open **`01 SETUP`** — confirm every mission displays readable names (`M01 · Relay Station`, `M02 · Starter Deck`, `M03 · Split Corridor`, `M04 · Vault Gauntlet`, `Standard #44 · Cobalt Sublevel`) and newly generated maps receive clear station callsigns.
2. Open **`07 MODELS`** — confirm all existing 88 models now display clean human-readable labels and architecture/scope badges (`MLP`, `CNN`, `MULTI-MAP`, `FINE-TUNED`).
3. Open **`03 TRAIN`** — switch to `DQN` → `SPATIAL CNN` → `MULTI-MAP`, run a generalist pretrain across a seeded pool, observe the live mini-board switching across pool maps, then switch to **`M04 · Vault Gauntlet`** and click **`FINE-TUNE ON CURRENT MAP`** from `07 MODELS` to verify `lr = 0.0001` & `ε₀ = 0.3` fine-tuning transfer learning.
