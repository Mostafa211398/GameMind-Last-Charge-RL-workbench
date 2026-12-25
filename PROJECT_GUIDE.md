# GameMind: Last Charge — Complete Project, Training & Pipeline Guide (`PROJECT_GUIDE.md`)

> Everything you need to understand how **GameMind: Last Charge** works—from system architecture and the **full end-to-end pipeline of every UI section (`00`–`07`, Results & Modals)**, to exact `station-v1` game rules and the 8-Sector Campaign, RL models & encoders (including **Transfer Learning vs. Frozen Encoder FAQ**), a complete deep-dive into **how training works under the hood and why it runs so fast**, pre-trained benchmark results, and what to train next.

---

## Table of Contents

1. [What Is GameMind: Last Charge?](#1-what-is-gamemind-last-charge)
2. [System Architecture, SQLite Schema & Codebase Map](#2-system-architecture-sqlite-schema--codebase-map)
3. [Full End-to-End Pipeline of Every Section (`00`–`07`, Results & Modals)](#3-full-end-to-end-pipeline-of-every-section-0007-results--modals)
4. [How the Game Works (`station-v1` Exact Rules, Campaign & Generator)](#4-how-the-game-works-station-v1-exact-rules-campaign--generator)
5. [Models, Encoders & RL Theory (Transfer Learning vs. Frozen Encoder FAQ)](#5-models-encoders--rl-theory-transfer-learning-vs-frozen-encoder-faq)
6. [Everything About Training: Full Pipeline, Internals & Speed Explained](#6-everything-about-training-full-pipeline-internals--speed-explained)
7. [Pre-Trained Benchmark Results (`benchmark-station-v1`)](#7-pre-trained-benchmark-results-benchmark-station-v1)
8. [Practical Guide: What Should You Train Next?](#8-practical-guide-what-should-you-train-next)
9. [Commands Cheat Sheet & Automated Tests](#9-commands-cheat-sheet--automated-tests)

---

## 1. What Is GameMind: Last Charge?

*GameMind: Last Charge* is a 100% offline, local **Reinforcement Learning (RL) game, interactive training lab, Bellman Q-value inspector, Human-vs-AI & AI-vs-AI duel arena, custom map architect, and reproducible experiment workbench** built around a custom finite-horizon Markov Decision Process (`station-v1`).

### The Core Puzzle
> A maintenance drone starts with **10 units of battery**. Two memory cores (**A** and **B**) are stranded inside a 7×7 station guarded by **pulsing electrical floors (`P`)** that discharge every 3rd turn. Taking the obvious direct route reaches the second core just as the battery hits zero. Can you—and can an RL agent—learn **when to detour to the charger (`C`), when to Wait for a pulse to pass, and how to extract at the exit (`E`) before turn 32?**

### Why It Matters as an ML Benchmark
- **Myopic heuristics fail completely (0% win rate)**: A Nearest-Goal Greedy policy ignores battery depletion and periodic pulse timing, dying on every benchmark map.
- **Delayed consequences require credit assignment**: Detouring to `C` yields `0.0` immediate reward and incurs extra `-0.1` step penalties, yet it is the only way to unlock the `+12.0` extraction reward.
- **Apples-to-apples RL comparison**: The exact same authoritative environment compares **Q-Learning (off-policy tabular)**, **SARSA (on-policy tabular)**, and **DQN (deep neural function approximation)** under identical budgets, seeds, and frozen evaluation traces.

---

## 2. System Architecture, SQLite Schema & Codebase Map

### Single Source of Truth Principle
The Next.js browser UI **never duplicates game physics, reward math, BFS pathfinding, or RL math**. Every manual move, undo, ghost-shadow step, BFS map validation, heatmap query, duel rollout, training transition, and replay verification executes inside the Python backend through one pure deterministic function: `gamemind.domain.rules.transition()`.

```mermaid
flowchart LR
    Browser["Browser UI<br/>Next.js 15 + React 19 + Motion<br/>Web Audio Synth SFX<br/>http://127.0.0.1:3000"]
    Proxy["Next.js Runtime Proxy<br/>/api/[...path] -> GAMEMIND_API_URL"]
    API["FastAPI + WebSocket Server<br/>gamemind/api/server.py (48 endpoints)<br/>http://127.0.0.1:8000"]
    State["In-Memory Session Manager<br/>gamemind/api/state.py<br/>Play, Gauntlet, Duel, Heatmap LRU"]
    Engine["Authoritative Engine<br/>domain/rules.py, solver.py, campaign.py<br/>agents/ + app/sessions.py"]
    Worker["Spawn Multiprocessing Worker<br/>training/worker.py + runner.py"]
    Storage["SQLite WAL Registry + Atomic NPZ<br/>runs/gamemind.db (9 tables)<br/>runs/<run_id>/artifacts & traces"]

    Browser <-->|"REST JSON & PNGs"| Proxy
    Proxy <-->|"HTTP"| API
    Browser <-->|"Live WS /ws/train"| API
    API <--> State
    State --> Engine
    State <-->|"cmd_queue & event_queue"| Worker
    Worker --> Engine
    State <--> Storage
    Worker --> Storage
```

### SQLite Database Schema (`runs/gamemind.db`)
Managed by [gamemind/storage/registry.py](gamemind/storage/registry.py) in `WAL` mode with a thread-safe `_LockedConnection` and automatic in-memory fallback if disk storage is unavailable:

| Table | Purpose |
|---|---|
| **`missions`** | All registered 7×7 layouts (8 Campaign Sectors, Dev fixtures, seeded generated maps, and custom Map Architect designs) with `content_hash`, BFS `min_turns`, difficulty tier, and human-readable `name`. |
| **`deleted_missions`** | Persistent tombstones for deleted built-in / campaign missions so they stay removed across restarts until explicitly restored via `RESTORE BUILT-INS`. |
| **`runs`** | Every training run (`run_id`, `algorithm`, `layout_id`, `protocol_id`, `config_json`, `seed`, `step_count`, `budget`, `status`, `last_checkpoint_id`, `summary_json`). |
| **`episodes`** | Every training episode (`is_eval = 0`) and frozen evaluation episode (`is_eval = 1`) indexed by `(run_id, is_eval, training_step)`. |
| **`artifacts`** | All saved `inference` models and resumable `checkpoint` snapshots (`display_label`, `kind`, `step`, `encoder_version`, `map_scope`, `layout_id`, `layout_hash`, `pinned`, `metrics_json`). |
| **`matches`** | Completed Human-vs-AI duels (`layout_id`, `model_artifact_id`, human & AI trace paths, `winner`, `is_practice`). |
| **`batch_jobs`** | Resumable job ledger for multi-worker benchmark protocols (`benchmark-station-v1`). |
| **`play_records`** | Per-mission player progression (`best_stars` `0..3`, `best_turns`, `best_score`, `wins`, `attempts`). |
| **`gauntlet_stats`** | Single-row Endless Gauntlet career record (`best_streak`, `best_total_score`, `runs_played`). |

### What Every Folder & Module Does

| Path | Role & Key Files |
|---|---|
| **`gamemind/domain/`** | **Authoritative Game Rules (`station-v1`)** — [state.py](gamemind/domain/state.py) (immutable `Layout`, `State`, `Action`, `Outcome`, constants), [rules.py](gamemind/domain/rules.py) (pure `transition()` & `simulate_actions()`), [solver.py](gamemind/domain/solver.py) (exact BFS shortest-path solver & `requires_recharge()`), [campaign.py](gamemind/domain/campaign.py) (8 BFS-verified Campaign Sectors `S01`–`S08` & `compute_star_rating()`), [generator.py](gamemind/domain/generator.py) (seeded deterministic map generator `gen-v1`), [environment.py](gamemind/domain/environment.py) (`StationEnv`). |
| **`gamemind/agents/`** | **RL Learners, Encoders & Baselines** — [base.py](gamemind/agents/base.py) (`Agent`, `Decision`, ε-greedy tie-breaking), [encoders.py](gamemind/agents/encoders.py) (`tabular-v1` 5-tuple & `dqn-planes-v1` 348-float vector), [tabular.py](gamemind/agents/tabular.py) (`QLearningAgent`, `SARSAAgent`), [replay_buffer.py](gamemind/agents/replay_buffer.py) (circular NumPy replay buffer), [dqn.py](gamemind/agents/dqn.py) (`DQNNetwork` MLP & `DQNAgent`), [baselines.py](gamemind/agents/baselines.py) (`RandomAgent`, `GreedyNearestAgent`). |
| **`gamemind/training/`** | **Training, Evaluation & Benchmarks** — [evaluation.py](gamemind/training/evaluation.py) (frozen `ε=0` rollouts, baseline evaluation, route gap), [runner.py](gamemind/training/runner.py) (`TrainingConfig`, `TrainingRunner`, linear ε decay, mid-episode resumable state, budget extension), [worker.py](gamemind/training/worker.py) (`TrainingWorkerClient`, `spawn` child process, speed decoupling, command/event queues), [benchmark.py](gamemind/training/benchmark.py) (27-run suite runner). |
| **`gamemind/storage/`** | **Safe Offline Persistence & Naming** — [registry.py](gamemind/storage/registry.py) (SQLite WAL DB & `UserSettings`), [checkpoints.py](gamemind/storage/checkpoints.py) (atomic temp→validate→rename saves, `allow_pickle=False` `.npz` weights, compatibility guards), [naming.py](gamemind/storage/naming.py) (human-readable map titles, deterministic callsigns, model labels & DB name migration), [traces.py](gamemind/storage/traces.py) (episode trace JSON & deterministic replay verifier), [export.py](gamemind/storage/export.py) (CSV, manifest, replay & Matplotlib PNG exporters). |
| **`gamemind/app/`** | **Headless Session Services** — [sessions.py](gamemind/app/sessions.py) (`PlaySession` with Fog-of-War, Ghost Shadow, Battery Range Finder & Undo; `TutorialSession`; `ChallengeSession` lockstep Human-vs-AI; `run_ai_vs_ai_duel()`), [heatmap.py](gamemind/app/heatmap.py) (LRU-cached hypothetical 7×7 Q-value heatmap generator). |
| **`gamemind/api/`** | **Local Web Backend** — [server.py](gamemind/api/server.py) (47 FastAPI REST + 1 WebSocket `/ws/train` = **48 endpoints**), [state.py](gamemind/api/state.py) (`GameMindBackend` active session/model/gauntlet/worker orchestrator), [schemas.py](gamemind/api/schemas.py) (Pydantic request validators). |
| **`gamemind/__main__.py`** | **Unified CLI & Launcher** — `python -m gamemind` (lazy imports for fast startup, auto-picks free ports, starts FastAPI + Next.js, waits up to 45s for `/api/health`, opens browser, shuts down cleanly), plus `serve`, `train`, `benchmark`, `eval`, and `export`. |
| **`web/`** | **Next.js 15 Field Manual Frontend** — App Router pages (`web/src/app/`), runtime proxy ([route.ts](web/src/app/api/%5B...path%5D/route.ts)), [GameMindContext.tsx](web/src/lib/GameMindContext.tsx), [sound.ts](web/src/lib/sound.ts) (offline Web Audio SFX), [StationBoard.tsx](web/src/components/StationBoard.tsx), [QValueInspector.tsx](web/src/components/QValueInspector.tsx), [MapArchitect.tsx](web/src/components/MapArchitect.tsx), [AiDuelArena.tsx](web/src/components/AiDuelArena.tsx), and [Modals.tsx](web/src/components/Modals.tsx) (see [DESIGN.md](DESIGN.md)). |
| **`configs/` & `maps/`** | Frozen YAML configs ([default.yaml](configs/default.yaml), [benchmark.yaml](configs/benchmark.yaml)), built-in Relay Station ([relay_station.json](maps/relay_station.json)), and the 3-map benchmark manifest ([benchmark_manifest.json](maps/benchmark_manifest.json)). |
| **`tests/`** | **30 automated pytest tests** (`T01`–`T18` core spec, `test_api.py` REST/WS/resume/recovery tests, and `test_play_overhaul.py` covering Campaign, Gauntlet, Map Architect, Fog/Ghost/Undo, AI vs AI Duels, and Mission Deletion). |
| **`runs/`** | Local SQLite DB (`gamemind.db`), all 27 completed `benchmark-station-v1` runs plus any user runs, saved inference & checkpoint artifacts, traces, and exported CSVs + Matplotlib PNGs. |

---

## 3. Full End-to-End Pipeline of Every Section (`00`–`07`, Results & Modals)

Every screen follows the same **request → authoritative Python backend → SQLite/disk → reactive UI** contract. On app boot, [GameMindContext.tsx](web/src/lib/GameMindContext.tsx) calls `GET /api/bootstrap` once to hydrate the active map, loaded model, user settings (Day/Night shift, high-contrast, reduced-motion, control hints, sound toggle), training status, and any unfinished interrupted runs.

### Global Startup & Proxy Pipeline
```text
Browser (127.0.0.1:3000)
  ├─ REST call: fetch("/api/...")
  │    → Next.js Runtime Proxy (web/src/app/api/[...path]/route.ts)
  │    → FastAPI (http://127.0.0.1:<api_port>/api/...)
  │    → GameMindBackend (gamemind/api/state.py) + StorageRegistry (runs/gamemind.db)
  │    → JSON / PNG response back to React component
  └─ Live Training Stream: new WebSocket(bootstrap.ws_train_url)
       → Direct WS connection to FastAPI /ws/train (10 Hz worker event pump)
```

---

### `00 HOME` — Route `/` ([web/src/app/page.tsx](web/src/app/page.tsx))
**Purpose:** Live attract-mode mission preview and Swiss-style quick-launch directory.

1. **Hydrate**: Reads `bootstrap` (`current_layout`, `loaded_model`, run & artifact counts) from `GameMindContext`.
2. **Auto-Rollout Demo**: Automatically calls `POST /api/watch/evaluate-model` using the currently loaded compatible model (or falls back to displaying the active map board if no compatible model exists).
3. **Backend Execution**: `evaluate_policy()` runs a single frozen (`ε=0`, no mutation) rollout through `transition()` and returns the full `EpisodeTrace` + verification status.
4. **Live Playback Loop**: A `setInterval` advances `frame` across the trace steps (`T00 → T14`), animating the drone path, battery, and live score tape inside `StationBoard` with Play/Pause and Scrub buttons.
5. **Directory Navigation**: Clicking any numbered module card (`01`–`07`) routes directly to that section while keeping backend state intact.

---

### `01 SETUP` — Route `/setup` ([web/src/app/setup/page.tsx](web/src/app/setup/page.tsx))
**Purpose:** Mission drafting bench for selecting, generating, deleting, or restoring stations, and matching compatible models.

| User Action | Frontend → Backend Pipeline | Persistence & Side Effects |
|---|---|---|
| **Load Library** | `GET /api/maps` → `registry.list_missions()` + `list_deleted_builtin_ids()` | Returns all active missions sorted cleanly with readable names, BFS par turns, and hidden built-in count. |
| **Select Mission** | `POST /api/maps/select` → `backend.select_layout(layout)` | Updates `current_layout`, saves `last_mission_id` to `user_settings.json`, resets `PlaySession`, checks `loaded_model` hash compatibility (unloads incompatible single-map models with a clear banner, or auto-loads the best compatible model if one exists). |
| **Generate Seeded Map** | `POST /api/maps/generate` (`difficulty`, `seed`) → `generate_layout()` in background thread (`asyncio.to_thread`) | Runs deterministic `gen-v1` (up to 100 BFS-validated attempts), assigns deterministic callsign via `naming.py` (e.g. `Standard #44 · Iron Array`), persists to `missions` table, selects it, and refreshes compatible models. |
| **Delete Mission** | Trash icon → `ConfirmModal` → `DELETE /api/maps/{layout_id}` | Removes row from `missions`; if it was a built-in/campaign map, records its ID in `deleted_missions` so it does **not** reappear on restart. If the deleted map was active, automatically switches to the next surviving mission (refuses only if it is the very last mission). |
| **Restore Built-Ins** | `RESTORE BUILT-INS` button → `POST /api/maps/restore-builtins` | Clears `deleted_missions` tombstones and re-registers all built-in + 8 Campaign Sectors into `missions`. |
| **Load Compatible Model** | `POST /api/models/{artifact_id}/load` → `load_snapshot(purpose="play")` | Validates `ruleset`, `encoder_version`, and `layout_hash`, caches a `frozen_copy()` in `backend.loaded_agent`, and updates global `loaded_model` for `02 PLAY` hints, `04 WATCH`, and `05 DUEL`. |

---

### `02 PLAY` — Route `/play` ([web/src/app/play/page.tsx](web/src/app/play/page.tsx))
**Purpose:** Deep 3-tab tactical gameplay hub combining manual piloting, an 8-Sector Campaign ladder, Endless Gauntlet streaks, and a custom Map Architect.

#### Tab 1: `SORTIE COCKPIT` (Manual Piloting + Tactical Modifiers)
1. **Start / Restart**: `POST /api/play/start` builds a fresh `PlaySession` with chosen flags:
   - `practice_mode`: enables Practice Undo (`Z`) and AI Hints (`H`).
   - `fog_of_war`: reveals only cells within Manhattan distance `≤ 2` of any visited tile (persisted across the sortie as `explored_cells`).
   - `ghost_mode`: `"off"` | `"bfs"` (exact shortest-path pace drone) | `"ai"` (loaded compatible model's frozen trajectory).
2. **Input Pipeline**: Pressing Arrows/`WASD`/`Space`, clicking tactile keycaps, or **clicking any adjacent tile on `StationBoard`** fires `POST /api/play/step` (`action: 0..4`).
3. **Backend Step**: `PlaySession.apply_action()` pushes a pre-step snapshot onto the undo stack, calls authoritative `transition()`, updates `explored_cells`, computes the **Battery Range Finder** (exact BFS reachable cells from current `(x, y)` within `battery` steps + `can_reach_charger` warning flag), and updates the Ghost Shadow's matching turn `T`.
4. **Audio Feedback**: React inspects step events (`bumped`, `pulse_hit`, `recharged`, core pickup, `won`, `lost`) and plays synthesized mechanical ticks/chimes via [web/src/lib/sound.ts](web/src/lib/sound.ts) (Web Audio API, zero audio files, respects `sound_enabled` in `PREFS`).
5. **Practice Undo (`Z`)**: `POST /api/play/undo` pops the previous `PlaySession` snapshot and decrements the turn/trace cleanly.
6. **AI Hint (`H`)**: `GET /api/play/hint` queries `loaded_agent.choose(..., epsilon=0.0)` and returns all 5 Q-values without mutating the model.
7. **Mission Completion**: When `res.terminated` is true, `backend.finalize_play_if_terminal()` saves the episode trace JSON to `runs/play_traces/`, computes the `0..3` **Star Engineering Medal** (`compute_star_rating()`), updates `play_records` (and `gauntlet_stats` if in Gauntlet mode), stores `backend.last_result`, and displays the in-cockpit victory/defeat overlay (with `NEXT SECTOR`, `NEXT GAUNTLET STAGE`, `RETRY`, and `FULL REPORT → /results`).

#### Tab 2: `SECTOR CAMPAIGN` (`S01`–`S08`) & `ENDLESS GAUNTLET`
- **Campaign Ladder**: `GET /api/play/campaign` joins the 8 handcrafted sectors in [gamemind/domain/campaign.py](gamemind/domain/campaign.py) with `play_records` from SQLite, showing earned stars (`X / 24`), par turns, recharge flags, and personal bests. Clicking `LAUNCH SECTOR` calls `POST /api/play/start` with that `layout_id` and switches to the Cockpit.
- **Endless Gauntlet**: `POST /api/play/gauntlet/start` creates an escalating streak session starting at Stage 1 (`Training` → `Standard` → `Expert` as streak climbs) using deterministic stage seeds. Clearing a stage unlocks `POST /api/play/gauntlet/next` which generates the next sector and increments the streak; failing ends the streak and records `best_streak` and `best_total_score` in `gauntlet_stats`.

#### Tab 3: `MAP ARCHITECT` ([web/src/components/MapArchitect.tsx](web/src/components/MapArchitect.tsx))
1. **Paint Blueprint**: Interactive 7×7 grid with tile brush palette (`.`, `#`, `P`, `S`, `E`, `A`, `B`, `C`). Unique tiles (`S`, `E`, `A`, `B`, `C`) automatically relocate their previous position so the grid stays structurally valid.
2. **Live BFS Validator**: Clicking `VALIDATE` (or toggling preview) calls `POST /api/maps/validate` → runs `solve(preview)` + `requires_recharge(preview)` in a background thread, returning solvability, exact BFS `min_turns`, inferred tier (`Training`/`Standard`/`Expert`), and the green dashed BFS solution path overlay directly on the editor grid.
3. **Save & Deploy**: `POST /api/maps/custom` re-validates on the server, assigns `layout_id = custom-<hash8>`, registers the station in `missions`, selects it, and either jumps directly into `SORTIE COCKPIT` (`SAVE & PLAY`) or routes to `03 TRAIN` (`SAVE & TRAIN AI`).

---

### `03 TRAIN` — Route `/train` ([web/src/app/train/page.tsx](web/src/app/train/page.tsx))
**Purpose:** Launch, monitor, pace, pause, save, and stop live RL training jobs without freezing the UI.
*(See [Section 6](#6-everything-about-training-full-pipeline-internals--speed-explained) for the full technical deep-dive.)*

1. **Configure & Launch**: User picks Learner (`Q-LRN`, `SARSA`, `DQN`), Budget Steps, Seed, `α`/Adam `LR`, `γ`, Device (`cpu`/`cuda`), and Display Speed (`Slow`/`1×`/`5×`/`Max`), then clicks `START TRAINING`.
2. **Worker Spawn**: `POST /api/train/start` validates `TrainingConfig` and calls `TrainingWorkerClient.start()`, launching a dedicated OS child process (`multiprocessing.get_context("spawn")`) running `TrainingRunner.run()`.
3. **Live WebSocket Telemetry**: `/train` maintains a WebSocket to `/ws/train`. Every `0.1s`, FastAPI drains `worker.poll_events()` (coalescing older `progress` frames so the browser stays smooth, while never dropping `started`, `saved`, `paused`, `completed`, or `error` events) and pushes JSON updates to React.
4. **Live Controls**: `PAUSE` / `RESUME`, speed pills (`SLOW`, `1×`, `5×`, `MAX`), `SAVE INF`, `SAVE CKPT`, and `STOP` all fire `POST /api/train/command` → put a message on `cmd_queue` → picked up within `50ms` by the worker's command listener thread at a coherent step boundary.
5. **Completion**: Saves final `checkpoint` + final `inference` artifacts, marks the run `completed` in SQLite, pushes a `completed` event over `/ws/train`, refreshes `bootstrap`, and enables one-click `OPEN IN 04 WATCH`.

---

### `04 WATCH` — Route `/watch` ([web/src/app/watch/page.tsx](web/src/app/watch/page.tsx))
**Purpose:** Forensic frame-by-frame inspection of any policy or saved replay, paired with a Bellman Decision Dossier and 7×7 Q-Value Heatmap.

1. **Select Source**: Either click `EVALUATE MODEL` (`POST /api/watch/evaluate-model` with any compatible artifact—can also arrive via `/watch?artifact=<id>` from `07 MODELS` or `03 TRAIN`) or open any saved replay from `GET /api/replays` → `GET /api/replays/load?path=...`.
2. **Replay Integrity Verification**: Every loaded replay passes through `verify_trace_replay()` in [gamemind/storage/traces.py](gamemind/storage/traces.py), which re-executes every recorded action through `rules.transition()` to prove the trace matches the authoritative `station-v1` ruleset with zero divergence.
3. **Film-Strip Scrubbing**: Play/Pause, Step Back/Forward, or click any turn pill (`T00`–`T14+`) on the bottom film-strip to inspect the state at that exact turn.
4. **Bellman Decision Dossier ([QValueInspector.tsx](web/src/components/QValueInspector.tsx))**: Displays all 5 action Q-values (`N, E, S, W, Wait`), greedy vs. explored badges, immediate reward, and (for tabular training traces) the exact TD update (`Q_before → Q_after`, target, TD error `δ`, `α`).
5. **Hypothetical 7×7 Q-Value Heatmap (`H`)**: When enabled, fires `POST /api/heatmap` with the current frame's `(battery, core_mask, turns_used)` and mode (`best` = $\max_a Q(s, a)$ or single-action `N/E/S/W/Wait`). [gamemind/app/heatmap.py](gamemind/app/heatmap.py) evaluates all 49 cells in a single `values_batch()` call (cached in an LRU cache keyed by `(model_revision, layout_hash, battery, core_mask, turns_used, mode, action)`), overlaying value tints, greedy direction arrows, `?` unseen markers, and optional tabular visit counts (`n=...`) on `StationBoard`.

---

### `05 DUEL` — Route `/challenge` ([web/src/app/challenge/page.tsx](web/src/app/challenge/page.tsx))
**Purpose:** Dual-mode competitive arena supporting **Human vs AI** lockstep races and **AI vs AI** head-to-head broadcasts.

#### Mode A: `HUMAN VS AI`
1. **Inline Opponent Picker**: Fetches compatible models for the active map (`GET /api/models?current_map_only=true`—showing both `INF` finals and `CKPT` snapshots). Choosing a model in the dropdown or arriving from `07 MODELS` via `/challenge?artifact=<id>` calls `POST /api/challenge/start` with that `artifact_id`, which also syncs `backend.loaded_model` so the selection persists globally.
2. **Lockstep Turns**: Each human move (`POST /api/challenge/step`) advances the human's board by 1 turn and simultaneously lets the frozen AI pick and execute 1 greedy action (`ε=0`) on its independent copy of the same map. Hints are locked during competitive matches.
3. **Finish & Tie-Break Ranking**: If the human finishes first, click `STEP AI` (`POST /api/challenge/ai-step`) or `SKIP AI` (`POST /api/challenge/ai-skip`). Once both finish, `ChallengeSession` computes the winner using strict precedence (`Win > Cores > Fewer Turns > Higher Score > Higher Battery`), writes both traces + a row in `matches`, and unlocks side-by-side post-match trajectory scrubbing and `PRACTICE REMATCH` (`POST /api/challenge/rematch`).

#### Mode B: `AI VS AI BATTLE` ([web/src/components/AiDuelArena.tsx](web/src/components/AiDuelArena.tsx))
1. **Pick Any Two Contenders**: Left (`CORNER A`) and Right (`CORNER B`) dropdowns list every compatible trained artifact (`INF` & `CKPT`) **plus** 3 built-in reference controllers (`Exact BFS Shortest Path`, `Nearest-Goal Greedy`, `Uniform Random (Seed 11)`).
2. **Authoritative Dual Rollout**: Clicking `RUN AI BATTLE` sends `POST /api/challenge/ai-duel` → `run_ai_vs_ai_duel()` executes both contenders deterministically on fresh copies of the active map, computes the exact winner & tie-break reason, and scans turn-by-turn for `first_divergence_turn` (the first turn where the two models pick different actions).
3. **Broadcast Playback & Deep Inspection**:
   - Play/Pause at `1× / 2× / 4× / 8×`, scrub the unified film-strip (`T00`–`Tmax`), or click **`SPLIT T##`** to jump straight to the exact turn where the two policies diverged!
   - Toggle **`SHOW Q-DOSSIERS`** to mount synchronized side-by-side `QValueInspector` panels underneath both boards—letting you compare, for example, why DQN's Q-values chose the pulse-free Charger detour at `T04` while BFS or Q-Learning branched north.

---

### `06 COMPARE` — Route `/compare` ([web/src/app/compare/page.tsx](web/src/app/compare/page.tsx))
**Purpose:** Multi-run scientific evaluation and publication-ready figure exporter.

1. **Aggregate Study**: `GET /api/compare?protocol_id=benchmark-station-v1` queries `runs` and `episodes` (`is_eval = 1`) in SQLite, groups all runs by algorithm (`dqn`, `sarsa`, `q_learning`), computes per-step mean & std learning curves (`Frozen Success`, `Eval Score`, `Route Gap`), attaches reference baselines (`Greedy`, `Random`, `BFS`), and lists every individual run with its final eval trace path.
2. **Interactive Visualization**: Renders executive KPI plates, interactive Recharts line charts (synchronized with Day/Night CSS variables), a 27-run ledger with one-click `REPLAY` links straight into `04 WATCH`, and any already-exported Matplotlib PNGs served via `GET /api/exports/{protocol_id}/{filename}`.
3. **Bundle Export**: Clicking `EXPORT PROTOCOL` calls `POST /api/compare/export` → [gamemind/storage/export.py](gamemind/storage/export.py) writes `manifest.json`, `runs_summary.csv`, `eval_curves.csv`, high-DPI Matplotlib PNG figures, and replay JSONs into `runs/exports/<protocol_id>/`.

---

### `07 MODELS` — Route `/models` ([web/src/app/models/page.tsx](web/src/app/models/page.tsx))
**Purpose:** Complete artifact lifecycle manager (inference finals + resumable checkpoints).

1. **Catalog & Filtering**: `GET /api/models` enriches every `artifacts` row with human-readable map names, `compatible` status against `current_layout`, `is_loaded`, and `in_use` flags; sorts `INF` finals ahead of `CKPT` snapshots. Filter by algorithm (`All`, `DQN`, `SARSA`, `Q-LRN`) or toggle `Current Map Only`.
2. **Lifecycle Actions**:
   - **Load**: `POST /api/models/{id}/load` loads the frozen snapshot globally.
   - **Auto-Map-Switch Watch / Duel**: Clicking `WATCH` or `DUEL AI` on *any* model automatically calls `POST /api/maps/select` to switch to that model's trained map first, loads the model, and navigates directly to `/watch?artifact=<id>` or `/challenge?artifact=<id>`.
   - **Rename & Pin**: `PATCH /api/models/{id}` updates `display_label` or toggles `pinned` (protecting checkpoints from the automatic 2-unpinned-checkpoint retention pruner).
   - **Delete**: `ConfirmModal` → `DELETE /api/models/{id}` refuses if the model is `in_use`, otherwise deletes the SQLite row and artifact directory from disk.
   - **Continue Training (Checkpoints)**: Clicking `CONTINUE` on any `CKPT` opens an inline budget picker (`+50K`, `+100K`, `+150K`, or custom target total steps), switches to the checkpoint's map if needed, calls `POST /api/train/start` with `resume_artifact: id` and the extended `environment_steps`, and routes to `03 TRAIN` to watch training continue seamlessly from that exact step!

---

### `Results` (`/results`) & Global Modals
- **`/results` ([web/src/app/results/page.tsx](web/src/app/results/page.tsx))**: Calls `GET /api/results/latest` to render the Flight-Recorder Sheet—full board trajectory overlay, spring-stamped verdict (`EXTRACTION COMPLETE`, `BATTERY EMPTY`, or `DEADLINE EXPIRED`), undiscounted score, discounted return ($\gamma = 0.97$), route gap vs. BFS optimum, pulse/bump/recharge counts, and direct links to Retry or Open Replay in `04 WATCH`.
- **Operator Briefing (`HELP` Modal)**: Embedded interactive tutorial sandbox backed by `POST /api/tutorial/start`, `GET /api/tutorial`, and `POST /api/tutorial/step` (`TutorialSession`) with live completion checkmarks for moving, recharging, picking up cores, and extracting.
- **Console Preferences (`PREFS` Modal)**: Persists `color_mode` (`day` / `night`), `high_contrast`, `reduced_motion`, `show_control_hints`, and `sound_enabled` via `PATCH /api/settings` (and factory reset via `POST /api/settings/reset`) to `runs/user_settings.json`, applying theme data-attributes immediately to `<html>`.
- **Crash Recovery Modal**: On startup (`GET /api/bootstrap`), `backend` checks for runs stuck in `status = "running"` that have a valid `last_checkpoint_id` (explicitly suppressed while `backend.worker.is_running` so live auto-checkpoints never trigger false alarms). Offers one-click `RESUME CHECKPOINT` or `DISMISS`.
- **Confirm Modal**: Guards destructive actions (restarting active missions, deleting models, deleting maps).

---

## 4. How the Game Works (`station-v1` Exact Rules, Campaign & Generator)

### 4.1 Board & Built-In `S03 · Relay Station` (`relay-station`)
Every station is a fixed **7×7 grid** with origin `(0, 0)` at top-left, `x` increasing East (`0..6`), and `y` increasing South (`0..6`).

```text
     0  1  2  3  4  5  6
  0  .  .  .  #  .  .  .
  1  .  A  .  P  .  B  .     S = Start (0,3)         C = Charger (3,3)
  2  #  .  #  .  #  .  #     E = Exit (6,3)          P = Pulse Floor (3,1) & (3,5)
  3  S  .  .  C  .  .  E     A = Memory Core A (1,1) # = Bulkhead Wall
  4  .  #  .  .  .  #  .     B = Memory Core B (5,1) . = Open Floor
  5  .  .  .  P  .  .  .
  6  .  .  #  .  #  .  .     BFS Optimal Length: 14 turns | Max Horizon: 32 turns
```

### 4.2 Fixed Five-Action Space
| Action ID | Name | Letter | Delta `(dx, dy)` | Controls |
|---:|---|---|---|---|
| `0` | North | `N` | `(0, -1)` | `↑` / `W` / Click north cell |
| `1` | East | `E` | `(+1, 0)` | `→` / `D` / Click east cell |
| `2` | South | `S` | `(0, +1)` | `↓` / `S` / Click south cell |
| `3` | West | `W` | `(-1, 0)` | `←` / `A` / Click west cell |
| `4` | Wait | `.` | `(0, 0)` | `Space` / Click current drone tile |

### 4.3 Exact Turn Resolution & Reward Table
All rewards in [gamemind/domain/rules.py](gamemind/domain/rules.py) are accumulated in **integer tenths** (`reward_tenths`) to eliminate floating-point drift, then divided by `10.0`. On every non-terminal step:

1. **Base Step Cost**: `turns_used += 1`, `battery -= 1`, reward `= -0.1` (`-1` tenth).
2. **Resolve Movement**:
   - `Wait` stays at `(x, y)` with no bump penalty.
   - Moving into a walkable cell updates `(x, y)`.
   - Moving into a wall `#` or outside `0..6` is a **Bump**: position stays unchanged and adds **`-0.4`** (`-4` tenths).
3. **Resolve Final Tile Effects** (mutually exclusive tile types):
   - **Pulse Floor (`P`)**: Fires on completed turns **`2, 5, 8, 11, ..., 32`** (`next_turn % 3 == 2`). Standing on `P` on a firing turn deals **`-3` extra battery** (clamped at `0`) and **`-1.0`** score (`-10` tenths). Crossing `P` on safe turns (`1, 3, 4, 6, 7, ...`) deals zero damage.
   - **Charger (`C`)**: Entering `C` **from a different cell** refills battery to **`10/10`** (reward `0.0`). Arriving on your very last charge (`battery` drops `1 → 0` then refills to `10`) succeeds! Waiting or bumping while already standing on `C` does **not** refill.
   - **Cores (`A`, `B`)**: Automatically collected the first time you enter them (`core_mask` sets bit `1` for A, bit `2` for B) for **`+3.0` each** (`+30` tenths). Subsequent visits act as normal floor.
   - **Locked Exit (`E` without both cores)**: Walkable, no bonus, logs `"Exit locked"`.
4. **Terminal Precedence** (checked in strict order):
   1. **Win**: On `E` with `core_mask == 3` (both A & B) → **`+12.0`** (`+120` tenths). Wins even if `battery == 0` or `next_turn == 32` on that exact arrival turn.
   2. **Battery Depleted**: `battery == 0` → **`-6.0`** (`-60` tenths).
   3. **Deadline Expired**: `next_turn == 32` without winning → **`-6.0`** (`-60` tenths).
   4. Otherwise **Ongoing**.

### 4.4 Worked Example on `S03 · Relay Station`
- **Direct Greedy Shortcut (`ENNEEEE` — 7 turns, FAIL)**:
  - Turn 1 (`E`) → `(1,3)`, bat `9`. Turns 2–3 (`N, N`) → picks up **Core A** at `(1,1)` (`+3.0`), bat `7`.
  - Turn 4 (`E`) → `(2,1)`, bat `6`. Turn 5 (`E`) → lands on **`P` at `(3,1)` on Turn 5 (fires!)** → `-1` step `-3` pulse = bat `2`, `-1.0` penalty.
  - Turn 6 (`E`) → `(4,1)`, bat `1`. Turn 7 (`E`) → picks up **Core B** at `(5,1)` (`+3.0`), bat hits **`0`** → **Battery Depleted (`-6.0`)**. Total score: **`-1.7`**.
- **Optimal Charger Detour (`ENNSSEEEENNSSE` — 14 turns, WIN)**:
  - Collects **Core A** at Turn 3 (`bat=7`), drops south to `(1,3)`, heads east into **Charger `C`** at `(3,3)` on Turn 7 (refills to **`10/10`**), goes east to `(5,3)`, north to **Core B** at `(5,1)` on Turn 11 (`+3.0`, avoiding `P` completely), drops south to `(5,3)` and east into **Exit `E`** at `(6,3)` on Turn 14 (`+12.0`).
  - Final state: **14 turns, 3/10 battery left, 0 pulse hits, score `+16.6`**.

### 4.5 Why the Markov State Must Have 5 Variables
The exact Markov state in [gamemind/domain/state.py](gamemind/domain/state.py) is:
```text
State = (x, y, battery, core_mask, turns_used)
```
Position `(x, y)` alone is **non-Markovian**:
- Without `core_mask` (`0, 1, 2, 3`), the agent cannot tell which cores remain or whether Exit `E` is unlocked.
- Without `battery` (`0..10`), the agent cannot tell whether it must detour to `C` or sprint to `E`.
- Without `turns_used` (`0..32`), the agent cannot tell the pulse firing phase `(turns_used + 1) % 3 == 2` or the Turn-32 deadline.

### 4.6 The 8-Sector Campaign Ladder & 3-Star Medal Formula
Defined in [gamemind/domain/campaign.py](gamemind/domain/campaign.py), every sector is verified by exact BFS:

| Sector | Mission Name | Layout ID | Tier | BFS Par | Recharge Required? |
|---|---|---|---:|---:|---|
| **`S01`** | `S01 · Starter Deck` | `training-s101-555e6edf` | Training | `10 T` | No |
| **`S02`** | `S02 · Split Corridor` | `standard-s202-d80ccd95` | Standard | `12 T` | Yes |
| **`S03`** | `S03 · Relay Station` | `relay-station` | Standard | `14 T` | Yes |
| **`S04`** | `S04 · Pulse Chokepoint` | `sector-04-pulse-chokepoint` | Standard | `14 T` | Yes |
| **`S05`** | `S05 · Twin Wing Detour` | `sector-05-twin-wing` | Standard | `18 T` | Yes |
| **`S06`** | `S06 · Vault Gauntlet` | `expert-s303-69a7680e` | Expert | `20 T` | Yes |
| **`S07`** | `S07 · Capacitor Spine` | `sector-07-capacitor-spine` | Expert | `20 T` | Yes |
| **`S08`** | `S08 · Core Reactor` | `sector-08-core-reactor` | Expert | `26 T` | Yes |

**3-Star Engineering Medal Formula (`compute_star_rating()`):**
- **1 Star**: Mission extracted (Win).
- **2 Stars**: Clean extraction (`0` pulse hits AND `0` wall bumps).
- **3 Stars**: Clean extraction AND matched or beat exact BFS par (`turns_used <= min_turns`).

### 4.7 Exact BFS Solver & Seeded Map Generator
- **Exact Solver ([gamemind/domain/solver.py](gamemind/domain/solver.py))**: Runs breadth-first search over exact `transition()` states with an admissible Manhattan + battery-reachability pruning lower bound to guarantee the true shortest winning turn count (`min_turns`). Note that BFS minimizes **turn count** (not reward), so on `S03 · Relay Station` BFS takes a 14-turn route with 1 pulse hit (`+15.6`), whereas DQN discovers the 14-turn **pulse-free** route (`+16.6`)!
- **Seeded Map Generator ([gamemind/domain/generator.py](gamemind/domain/generator.py))**: Deterministically generates and validates layouts (`gen-v1`, up to 100 attempts per seed; switches to a guided wing-corridor generator on attempts 51–100 for `Expert`, and falls back to a clearly labeled `is_fallback=True` verified map if 100 candidates reject):

| Tier | Walls `#` | Pulses `P` | Validated BFS `min_turns` | Recharge Mandatory? |
|---|---|---|---|---|
| **Training** | `2–5` | `0–1` | `1–10` | No |
| **Standard** | `6–10` | `1–3` | `11–18` | No |
| **Expert** | `8–13` | `2–4` | `19–28` | **Yes** (`solve(allow_recharge=False)` must be `None`) |

---

## 5. Models, Encoders & RL Theory (Transfer Learning vs. Frozen Encoder FAQ)

### 5.1 Direct Answer: Is This Transfer Learning or a Frozen Encoder Model?

> **Short Answer: NO — neither.**
> 1. **Not Transfer Learning:** Every RL model in GameMind (Q-Learning, SARSA, and DQN) is **trained from scratch** directly on `station-v1` environment interactions. No pretrained external foundation model (no ResNet, ViT, LLM, or external checkpoint) is downloaded, loaded, or fine-tuned.
> 2. **Not a Frozen Neural Encoder:** There is **no learned/frozen neural encoder backbone**. State representation is computed by **hand-crafted, deterministic, zero-parameter feature encoders** in [gamemind/agents/encoders.py](gamemind/agents/encoders.py). For DQN, **all 61,829 parameters** of the 3-layer MLP are trained end-to-end from random initialization.

| Concept | Does GameMind Use It? | Exact Reality in This Codebase |
|---|---|---|
| **Pretrained Weights / Transfer Learning** | **No** (by default) | All runs start fresh (`q_table = {}` at `0.0` or fresh random `DQNNetwork` weights seeded by `network_seed`) and train on one layout (`map_scope: "single"`). |
| **Frozen Pretrained Neural Encoder** | **No** | Encoders (`tabular-v1` and `dqn-planes-v1`) are pure deterministic Python/NumPy math with **0 learned weights**. |
| **"Frozen Policy" / "Frozen Evaluation"** | **Yes** (term used throughout UI & code) | **Important distinction:** Here *"frozen"* means **evaluation with learning turned off (`ε = 0`, `torch.no_grad()`, `eval()`, no Q-table inserts, no gradient updates, deterministic argmax)**. `agent.frozen_copy()` creates a read-only snapshot used in Home, Watch, Duel, Heatmaps, and Benchmark Scoring so evaluating a model never mutates it. |
| **Cross-Map Transfer Guard / Hook** | **Guard active; multi-map hook ready** | [checkpoints.py](gamemind/storage/checkpoints.py) enforces strict `layout_hash` matching for `map_scope == "single"` (refusing to run a Relay Station policy on a different map where its weights/keys would be invalid). It already contains a `map_scope == "multi"` branch for DQN that allows zero-shot transfer evaluation on unseen maps (with a `transfer_warning` banner) if you train a multi-map DQN in the future. |

### 5.2 State Encoders (`gamemind/agents/encoders.py`)

1. **Tabular Encoder (`tabular-v1`)** — Used by Q-Learning and SARSA:
   - Maps `State` directly to its exact 5-integer tuple `(x, y, battery, core_mask, turns_used)` used as a dictionary key in a sparse hash table (`q_table`).
   - Theoretical ceiling: `49 cells × 11 battery × 4 masks × 33 turns = 71,148` keys; in practice only a few thousand reachable keys are ever visited on a walled 7×7 grid.
   - **Strictly single-map**: the tuple contains no wall coordinates, so Q-values only make sense on the exact layout they were learned on.

2. **DQN Spatial-Plane Encoder (`dqn-planes-v1`)** — Used by DQN:
   - Deterministic `348`-element `float32` vector composed of **7 binary 7×7 grid planes (`7 × 49 = 343` floats) + 5 scalar features**:

| Feature Slice | Size | Encoding |
|---|---:|---|
| Plane `0`: Robot Position | `49` | `1.0` at `(state.x, state.y)`, else `0.0` |
| Plane `1`: Walls `#` | `49` | `1.0` at wall tiles (cached per layout) |
| Plane `2`: Remaining Core A | `49` | `1.0` at `A` if not yet collected, `0.0` once collected |
| Plane `3`: Remaining Core B | `49` | `1.0` at `B` if not yet collected, `0.0` once collected |
| Plane `4`: Charger `C` | `49` | `1.0` at charger tile |
| Plane `5`: Exit `E` | `49` | `1.0` at exit tile |
| Plane `6`: Pulse Floors `P` | `49` | `1.0` at all pulse tiles |
| Index `343`: Battery | `1` | `state.battery / 10.0` (`[0.0, 1.0]`) |
| Index `344`: Turns Remaining | `1` | `max(0, 32 - state.turns_used) / 32.0` (`[0.0, 1.0]`) |
| Indices `345..347`: Next Pulse Phase | `3` | 3-way one-hot for `(turns_used + 1) % 3` (`index 347 == 1.0` means pulse fires next turn) |
| **Total `DQN_OBS_DIM`** | **`348`** | Zero learned parameters; pure deterministic feature representation |

#### Visibility Comparison: Does Fog-of-War Match How the AI Sees the Map?
No—turning on **Fog-of-War** in `02 PLAY` does **not** match DQN, and is only a partial analogy for Q-Learning/SARSA:

| Player / Agent | What They See on Turn 0 | How They Learn the Station |
|---|---|---|
| **Human (Fog-of-War OFF)** | Full 7×7 map + full rules | Can plan the optimal route immediately. |
| **Human (Fog-of-War ON)** | Only cells within **Manhattan distance `≤ 2`** of visited tiles (radius-2 scanner) | Explores to uncover walls, cores, pulses, and Charger `C`. |
| **DQN (`dqn-planes-v1`)** | **Full 7×7 map (NO fog)** — all 7 spatial planes + battery, turns left, and pulse phase | Sees the whole layout from step 0, but starts knowing **none of the rules** (must discover through trial and error that `C` refills, `P` zaps on turns 2/5/8, and `E` requires both cores). |
| **Q-Learning & SARSA (`tabular-v1`)** | **Blinder than Fog-of-War (radius 0)** — only sees 5 integers: `(x, y, battery, core_mask, turns_used)` | Sees *zero* neighboring tiles; learns what occupies each cell only by stepping on or bumping into it across thousands of episodes. |

> **Takeaway:** Compared to DQN, Fog-of-War is actually *harder visually* for a human. Compared to Tabular RL, Fog-of-War is the closest human feel to early-stage exploration—except your drone still gets a radius-2 sensor halo instead of being completely blind. *(To make an AI truly play under Fog-of-War as a Partially Observable MDP / POMDP, `encode_dqn_observation()` in [encoders.py](gamemind/agents/encoders.py) would need to mask unvisited cells in the 7×7 planes.)*

### 5.3 The Three RL Learners + Three Reference Baselines

#### 1. Q-Learning ([gamemind/agents/tabular.py](gamemind/agents/tabular.py) — Off-Policy Tabular)
- **Model**: Sparse Python `dict[(x, y, bat, mask, turn) → float64[5]]` initialized to `initial_q = 0.0`.
- **Update Rule** (Bellman optimality backup):
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma (1 - d) \max_{b} Q(s', b) - Q(s, a) \right]$$
- **Defaults**: `α = 0.2`, `γ = 0.97`, terminal flag `d = 1` on Win, Battery Depleted, or Turn-32 Deadline (zero bootstrap on terminal states).
- **Character**: Learns fastest in raw interactions because it bootstraps off the optimistic `max_b` even while exploring randomly.

#### 2. SARSA ([gamemind/agents/tabular.py](gamemind/agents/tabular.py) — On-Policy Tabular)
- **Model**: Same sparse `dict` table (`α = 0.2`, `γ = 0.97`).
- **Update Rule** (On-policy TD backup):
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma (1 - d) Q(s', a') - Q(s, a) \right]$$
  where `a'` is sampled from the active ε-greedy policy at `s'` and **literally executed on the next step** (`requires_next_action = True`, preserved across mid-episode checkpoints).
- **Character**: Accounts for exploratory mistakes near pulse hazards during training; runs slightly faster than Q-Learning on CPU (`~7s/run`) and produced tighter routes in the benchmark (`0.44` vs. `1.11` turns route gap).

#### 3. Deep Q-Network — DQN ([gamemind/agents/dqn.py](gamemind/agents/dqn.py) — Deep RL MLP)
- **Neural Architecture (`DQNNetwork`)**: Fully-connected PyTorch MLP with **61,829 trainable parameters**:

```mermaid
flowchart LR
    In["Input Vector<br/>348 floats<br/>(7x7x7 planes + 5 scalars)"]
    L1["Linear(348 -> 128) + ReLU<br/>44,672 params"]
    L2["Linear(128 -> 128) + ReLU<br/>16,512 params"]
    Out["Linear(128 -> 5)<br/>645 params<br/>Linear Q-values [N, E, S, W, Wait]"]

    In --> L1 --> L2 --> Out
```

- **Stabilization & Optimization Defaults** ([configs/default.yaml](configs/default.yaml)):
  - **Loss**: Smooth Huber loss (`F.huber_loss`) against detached target network $y = r + \gamma (1 - d) \max_b Q_{\text{target}}(s', b)$.
  - **Optimizer**: Adam (`learning_rate = 0.0005`), gradient L2 norm clipping (`gradient_norm_limit = 10.0`), strict non-finite loss/weight guard (`NonFiniteLossError`).
  - **Experience Replay**: Uniform circular NumPy buffer (`replay_capacity = 30,000`, `warmup_steps = 1,000`, `batch_size = 64`, `update_every_steps = 4`).
  - **Target Network Sync**: Hard copy `online_net → target_net` every `1,000` environment steps.
  - **CPU Tuning**: Automatically calls `torch.set_num_threads(1)` on CPU because tiny 128-unit MLPs run ~2× faster without OpenMP thread-sync overhead.
- **Character**: Shares weights across adjacent positions, battery levels, and turn phases—generalizing value gradients so it converges to **exact 0.00 route-gap, zero-pulse optimal paths** on all 9/9 benchmark runs, at ~24× higher CPU time (`~183s/run`).

#### 4. Three Reference Baselines ([gamemind/agents/baselines.py](gamemind/agents/baselines.py) & [solver.py](gamemind/domain/solver.py))
- **Uniform Random**: Samples `0..4` uniformly (0% wins across 90 benchmark rollouts).
- **Nearest-Goal Greedy**: Moves toward the nearest remaining core (then Exit `E`) by Manhattan distance, ignoring battery & pulse floors (0% wins—proves the task requires foresight).
- **Exact BFS Shortest Path**: Ground-truth minimum-turn ceiling used to compute **Route Gap** (`agent_turns - bfs_min_turns`) and **Relative Efficiency** (`bfs_min_turns / agent_turns`), and selectable as a contender in `05 DUEL → AI vs AI`.

---

## 6. Everything About Training: Full Pipeline, Internals & Speed Explained

### 6.1 End-to-End Training Architecture
Training **never** runs inside the browser or on FastAPI's HTTP event loop. When you click `START TRAINING` in `03 TRAIN` (or `CONTINUE` in `07 MODELS`), FastAPI spawns a dedicated OS child process so the UI stays 100% responsive even at 20,000+ steps/sec:

```mermaid
sequenceDiagram
    participant UI as 03 TRAIN (Browser)
    participant API as FastAPI Server + /ws/train
    participant Client as TrainingWorkerClient
    participant Child as Spawn Child Process (_worker_main)
    participant Runner as TrainingRunner.run()
    participant Disk as SQLite WAL + runs/<run_id>/

    UI->>API: POST /api/train/start (algo, steps, seed, lr/alpha, gamma, speed, resume_artifact?)
    API->>Client: Validate TrainingConfig & start()
    Client->>Child: multiprocessing("spawn").Process(_worker_main)
    Child->>Runner: _init_or_restore() (fresh agent OR load checkpoint)
    Runner->>Disk: Register run ("running") + write run_manifest.json
    Runner->>Runner: Step-0 frozen eval (ε=0)
    Child-->>Client: event_queue: started + progress(step=0)
    loop Every 0.1s while connected
        API->>Client: poll_events() (coalesce stale progress, keep all acks)
        API-->>UI: WS JSON frame {type: "event", event, snapshot}
    end
    loop While step_count < environment_steps
        Runner->>Runner: ε-greedy choose -> transition() -> learn()
        opt Every 100 completed episodes (or on eval/checkpoint/pause/stop)
            Runner->>Disk: Bulk insert episodes into SQLite + append episodes.jsonl
        end
        opt Every evaluation_every_steps (e.g. 5,000)
            Runner->>Runner: evaluate_policy(ε=0, no mutation)
            Runner->>Disk: Save traces/eval_step_XXXXXXX.json + SQLite is_eval=1
        end
        opt Every checkpoint_every_steps (e.g. 25,000)
            Runner->>Disk: Atomic save_snapshot("checkpoint") + prune >2 unpinned
        end
        opt User clicks Pause / Speed / Save / Stop
            UI->>API: POST /api/train/command
            API->>Client: cmd_queue.put({cmd, job_id, ...})
            Child->>Runner: Listener thread mutates TrainingControl within 50ms
        end
    end
    Runner->>Disk: Final frozen eval + save_snapshot("checkpoint") + save_snapshot("inference")
    Runner->>Disk: Update SQLite run status = "completed"
    Child-->>Client: event_queue: completed
    API-->>UI: WS event completed -> toast + refreshBootstrap()
```

### 6.2 What `Seed` Actually Controls (`01 SETUP` vs `03 TRAIN`)
The two seed boxes in GameMind do **completely different jobs**:

| Where You Set Seed | What It Controls | Deterministic Result |
|---|---|---|
| **`01 SETUP` → Map Generator `SEED`** | Feeds `random.Random(seed)` inside `generate_layout()` (`gen-v1`) to place walls `#`, pulses `P`, cores `A/B`, charger `C`, start `S`, and exit `E`. | Same Tier + Same Seed **always** produces the exact same 7×7 layout and `content_hash`. |
| **`03 TRAIN` → Run Parameter `SEED`** | Feeds `TrainingConfig.effective_seeds()` to isolate every source of randomness during learning without changing the map: | Same Map + Same Algorithm + Same Hyperparameters + Same Seed **always** reproduces the exact same training trajectory and final model. |

Specifically, `03 TRAIN`'s single integer `seed` derives **three isolated random streams** ([runner.py](gamemind/training/runner.py)):
1. **`action_seed = seed`**: Controls every `ε`-greedy exploration coin flip (`rng.random() < ε`), every random exploratory action (`rng.randrange(5)`), and random tie-breaking between equal Q-values during training.
2. **`network_seed = seed + 1009`**: Seeds PyTorch's weight initializer for `DQNNetwork` (`Linear(348→128) → Linear(128→128) → Linear(128→5)`). Ignored by tabular agents (which start at `initial_q = 0.0`).
3. **`replay_seed = seed + 2027`**: Seeds NumPy's `ReplayBuffer` random mini-batch sampler (`batch_size = 64`) for DQN.

> **Why change the Training Seed?** Changing the training seed (like `11`, `22`, `33` in `benchmark-station-v1`) tests whether your algorithm reliably solves the map regardless of lucky or unlucky early exploration.

### 6.3 Step-by-Step Walkthrough of One Training Loop (`TrainingRunner.run()`)
A single training budget (default **`150,000` environment steps**) executes roughly **7,000–12,000 full episodes** back-to-back in a tight Python loop:

1. **Initialization & Step-0 Baseline**:
   - Fresh run: creates the agent (`QLearningAgent`, `SARSAAgent`, or `DQNAgent`), sets `step_count = 0`, registers the run in SQLite, writes `run_manifest.json`, and immediately runs a **Step-0 Frozen Evaluation** (`ε = 0`, recording how the untrained agent behaves before seeing a single transition).
2. **Dynamic Evaluation & Checkpoint Intervals (from UI)**:
   - When launched from `03 TRAIN`, FastAPI scales intervals cleanly for short or long runs:
     - `evaluation_every_steps = max(500, min(5000, steps // 10))` (so `5,000` on a `150k` run; `1,000` on a `10k` run).
     - `checkpoint_every_steps = max(1000, min(25000, steps // 3))` (so `25,000` on a `150k` run).
3. **Compute Exploration Rate `ε(step)`**:
   - Linear decay from `1.0` → `0.05` across the first **75%** of the step budget (`112,500` of `150,000` steps), holding at `0.05` for the remaining 25%:
     $$\varepsilon(t) = \max\!\left(0.05,\; 1.0 - 0.95 \cdot \frac{t}{0.75 \cdot T_{\text{budget}}}\right)$$
4. **Select Action (`choose` / `choose_training_fast`)**:
   - **Q-Learning**: Looks up `q_table[s]` (defaults to `[0, 0, 0, 0, 0]`) and picks a random action with probability `ε` or the max-Q action with probability `1 - ε`.
   - **SARSA**: Reuses `self.pending_decision` (the exact `a'` sampled on the previous step!) so its update is strictly on-policy.
   - **DQN**: Uses `choose_training_fast()`—when `speed_mode == "max"` and a random exploration coin flip wins (`rng.random() < ε`), it picks a random action immediately and **skips the wasted PyTorch forward pass**!
5. **Apply Authoritative Physics**:
   - Calls `res = transition(layout, state, action)` exactly once. Produces `next_state`, `reward`, `terminated`, and `outcome`.
6. **Agent Learning Step (`agent.learn()`)**:
   - **Q-Learning**: Computes `target = r + γ(1-d) * max_b Q(s', b)` and updates `q_table[s][a]` in-place in ~2 microseconds.
   - **SARSA**: First samples `next_decision` (`a'`) at `s'` using `ε`-greedy, stores it as `pending_decision` for the next loop iteration, computes `target = r + γ(1-d) * Q(s', a')`, and updates `q_table[s][a]`.
   - **DQN**:
     1. Appends `(obs, a, r, next_obs, done)` to the circular `ReplayBuffer` (`capacity = 30,000`).
     2. Waits until `len(replay_buffer) >= max(warmup_steps=1000, batch_size=64)`.
     3. Every **`update_every_steps = 4`** environment steps (so **`37,250` gradient updates** across a `150,000`-step run):
        - Samples 64 random past transitions from the replay buffer (breaking temporal correlation).
        - Runs `online_net(obs_batch)` → gathers `Q_online(s, a)`.
        - Runs `target_net(next_obs_batch)` under `torch.no_grad()` → computes detached targets `y = r + γ(1-d) * max_b Q_target(s', b)`.
        - Computes Smooth Huber loss `F.huber_loss(q_selected, targets)`, verifies `torch.isfinite(loss)`, backpropagates, clips L2 gradient norm at `10.0`, steps Adam (`lr = 0.0005`), and verifies all weights remain finite.
     4. Every **`target_copy_every_steps = 1,000`** steps, hard-copies `online_net` weights into `target_net` (`sync_target()`).
7. **Episode Reset & Batched Logging**:
   - When `res.terminated` is true (Win, Battery Empty, or Turn 32): updates the 100-episode rolling deques (`recent_scores`, `recent_wins`, `recent_battery_fails`), saves `traces/first_success.json` on the **very first win**, buffers episode rows and flushes to SQLite + `episodes.jsonl` in batches of `100` (avoiding per-episode disk stalls), clears `pending_decision`, and resets the drone to `Start (S)`.
8. **Periodic Frozen Evaluation (Outside Training RNG & Budget)**:
   - Every `evaluation_every_steps`, runs `evaluate_policy()` with `ε = 0` and deterministic tie-breaking (`N < E < S < W < Wait`) without touching `action_rng`, `q_table`, or network weights. Saves `traces/eval_step_XXXXXXX.json` and logs an `is_eval = 1` row in SQLite. This powers the learning curves in `03 TRAIN` and `06 COMPARE`.
9. **Periodic Resumable Checkpoint**:
   - Every `checkpoint_every_steps` (before the final step), atomically saves a full resumable `checkpoint` and prunes older unpinned checkpoints beyond the 2 most recent (`retain_latest_checkpoints = 2`).
10. **Budget Completion**:
    - Runs a final frozen eval if not just executed, saves **both** a final resumable `checkpoint` AND a lightweight `inference` model artifact, marks the run `completed` in SQLite, and emits the `completed` WebSocket event.

### 6.4 How Backward Value Propagation Solves the Charger Puzzle
A common question is: *how does the agent learn to detour to Charger `C` when stepping on `C` gives `0.0` immediate reward?*

Because Bellman updates propagate value **backward from the terminal `+12.0` Win state** across thousands of episodes:
1. **Early phase (`ε ≈ 1.0 → 0.7`, first ~30k steps)**: Random walks discover Core A (`+3.0`) and Core B (`+3.0`), and occasionally stumble onto Charger `C` and survive all the way to Exit `E` (`+12.0`).
2. **Backward chain**: Once the state *"one step from `E` with `core_mask = 3`"* acquires `Q ≈ +11.9`, the step before it acquires `Q ≈ γ × 11.9 - 0.1 ≈ +11.4`, propagating backward across Core B (`+3.0`) all the way back to the state *"standing on `C` with `battery = 10`, `core_mask = 1`"*!
3. **Contrast against the greedy shortcut**: Meanwhile, the state *"approaching Core B with `battery = 2`"* repeatedly ends in `-6.0` Battery Depleted, so its Q-value turns sharply negative.
4. **Emergent planning**: When `ε` decays below `0.3`, the agent now sees high positive Q-value pointing south toward `C` and negative Q-value pointing east into the pulse trap—so it **detours cleanly to `C` and avoids `P`** purely from maximizing discounted future reward (`γ = 0.97`). *(Try setting `γ = 0.70` in `03 TRAIN` to watch this long-horizon planning collapse!)*

### 6.5 Why Training Is So Fast (`~7–8s` Tabular, `~3 min` DQN CPU)
Compared to Atari or robotics RL (which can take hours or days on GPUs), GameMind finishes a full 150,000-step run in **seconds to minutes on a laptop CPU** for five concrete architectural reasons:

| Reason | Exact Numbers in GameMind | Impact |
|---|---|---|
| **1. Microsecond Pure-Python Physics** | `transition()` operates on 5 integers (`x, y, battery, core_mask, turns_used`) and a tiny 7×7 grid—no 3D physics engine, no pixel rendering, no image decoding. | ~`200,000+` raw env steps/sec capable. |
| **2. Tiny State & Model Size** | Tabular `q_table` visits only a few thousand reachable keys (`O(1)` dict lookup + 1 float add). DQN is a compact 2-hidden-layer MLP with **`61,829` parameters** (vs. millions/billions in vision/LLM models). | Tabular: **`~20,000 steps/s`** (`7–8s` total). DQN: **`~826 steps/s`** (`~3 min` total). |
| **3. DQN Smart Compute Budget** | DQN updates only **1 in every 4** steps (`37,250` mini-batches of 64, not `150,000`), and `choose_training_fast()` skips unnecessary neural forward passes on random exploration steps. | Cuts DQN forward/backward flops by >60%. |
| **4. Single-Thread CPU PyTorch** | `DQNAgent.__init__` automatically runs `torch.set_num_threads(1)` on CPU. | Eliminates OpenMP thread-synchronization overhead on tiny 128-wide layers (**~2× faster** on CPU). |
| **5. Batched I/O & Throttled Telemetry** | Episodes flush to SQLite in batches of `100`, WebSocket progress emits every `0.2s` at `max` speed, and event-recording strings are skipped at `max` speed after the first win. | Zero UI or database bottleneck during training. |

### 6.6 Pause, Speed Decoupling, Save, Stop, Crash Recovery & Continue Training
- **Speed Decoupling (`Slow` = `1 st/s`, `1×` = `5 st/s`, `5×` = `25 st/s`, `Max` = `0.0s` delay)**: Changing display speed mid-run only inserts `time.sleep()` pauses between steps in `runner.py`. It **never** touches RNG draws, `ε(step)`, or weight updates—so a run slowed to `1×` produces the exact same weights as a run at `Max`!
- **Pause / Save / Stop**: Handled safely at coherent step boundaries:
  - `Pause`: flushes pending episodes to SQLite and loops in `50ms` sleeps (you can still click `SAVE INF` or `SAVE CKPT` while paused!).
  - `Save` (manual): commits a **pinned** snapshot (`pinned = True`) so automatic pruning will never delete it.
  - `Stop`: flushes episodes, commits a resumable `checkpoint`, marks the run `stopped`, and exits the child process cleanly.
- **Crash Recovery**: If the machine loses power mid-run, SQLite still holds `status = "running"` alongside the most recent 25k `last_checkpoint_id`. On next launch, `RecoveryModal` detects the interrupted run and lets you resume; on resume, `truncate_episodes_after_step()` strips any uncheckpointed trailing episodes so there is zero double-counting.
- **Continue Training Beyond a Completed Run (`150k → 200k+`)**:
  - From `07 MODELS → CONTINUE` on any `CKPT` (including a completed `150k` checkpoint), pick `+50K`, `+100K`, `+150K`, or a custom target budget.
  - `TrainingRunner._init_or_restore()` restores the exact weights, `target_net`, Adam momentum/variance tensors, `ReplayBuffer` contents, Python/NumPy/Torch RNG states, pending SARSA `a'`, and `step_count`.
  - If `requested_steps > checkpoint_original_budget`, it extends `config.environment_steps`, updates `run_manifest.json` and SQLite `runs.budget` (clearing `end_time`), and continues learning smoothly from `step_count` to the new budget!

### 6.7 On-Disk Anatomy of a Training Run & Zero-Pickle Artifacts
Every save uses **atomic staging** (`write .tmp_* → reload & verify → os.rename → register in SQLite`). All weights are stored in compressed NumPy `.npz` archives read strictly with **`allow_pickle=False`** (zero arbitrary code execution risk):

```text
runs/<run_id>/
├─ run_manifest.json              # Full config + exact layout snapshot
├─ episodes.jsonl                 # Append-only training episode metrics log
├─ traces/
│  ├─ first_success.json          # Very first winning training episode
│  ├─ recent_episode.json         # Latest sampled training episode
│  └─ eval_step_0000000.json ...  # Frozen ε=0 evaluation rollouts (every 5k steps)
└─ artifacts/
   ├─ <run_id>_inference_s150000_xxxxxx/      # Lightweight deployable model (Watch / Duel)
   │  ├─ manifest.json                        # Ruleset, encoder, layout_hash, metrics, architecture
   │  └─ weights.npz                          # Tabular (keys, values, visits) OR DQN (online.*)
   └─ <run_id>_checkpoint_s150000_xxxxxx/     # Full bit-for-bit resumable snapshot (Continue / Recovery)
      ├─ manifest.json
      ├─ weights.npz                          # Adds DQN target.*, Adam opt.* tensors, torch_cpu_rng_state
      ├─ replay.npz                           # DQN circular ReplayBuffer arrays (obs, a, r, next_obs, done)
      └─ training_state.json                  # step_count, env_state, action_rng, pending SARSA a', eval_history
```

### 6.8 How to Read Every Instrument & Chart on `03 TRAIN`

| Panel / Readout | What It Measures | What "Healthy Learning" Looks Like |
|---|---|---|
| **Progress Bar & Step Counter** | `step_count / budget` (exact environment transitions). | Advances smoothly; frozen evals trigger at regular ticks. |
| **THROUGHPUT / SPEED** | Current `steps/s` and active pacing mode (`SLOW`/`1×`/`5×`/`MAX`). | `~15k–25k st/s` for Tabular, `~600–1,200 st/s` for DQN at `MAX`. |
| **EPISODES / EPSILON** | Completed training episodes and live `ε` exploration probability. | `ε` drops linearly from `1.000` → `0.050` over the first 75% of steps. |
| **ROLLING SCORE (`N=100`)** | Mean score across the last 100 **training** episodes (includes `ε` random noise!). | Starts near `-8.0` and climbs toward `+12` to `+16` as `ε` decays. |
| **WIN / BAT-FAIL** | Rolling win % vs. battery-depletion death % over the last 100 training episodes. | `BAT-FAIL` starts high (`70%–95%`), then collapses as `WIN` rises above `80%–95%`. |
| **DQN LOSS / REPLAY** *(or **TABLE KEYS / ELAPSED**)* | DQN Huber loss + replay fill (`0..30000`); Tabular unique visited states + wall clock. | DQN shows `warmup` for first 1k steps, then loss rises briefly as rewards appear and settles down; Tabular grows rapidly to ~3k–12k keys then plateaus. |
| **Eval Score & Route Gap Chart** | **Frozen (`ε=0`)** evaluation score and turns above BFS optimum every `eval_every` steps. | The cleanest indicator of true policy quality (zero `ε` noise): watch Eval Score jump to `+16+` and Route Gap drop to `0–1 T`. |
| **Live Sample Board** | Real-time snapshot of the drone's latest state, action, reward, and Q-values. | Switch to `1×` or `5×` mid-run to watch the drone actively explore and learn in real time! |

---

## 7. Pre-Trained Benchmark Results (`benchmark-station-v1`)

All **27 benchmark runs** (`3 algorithms × 3 maps × 3 seeds [11, 22, 33]`, `150,000` transitions each = **`4,050,000` total transitions**) have already been trained, verified, and registered in `runs/gamemind.db` (immediately inspectable in `06 COMPARE`, `07 MODELS`, `04 WATCH`, and `05 DUEL`):

| Algorithm | Wins | Success | Mean Score | Discounted Return ($\gamma=0.97$) | Mean Route Gap | Relative Efficiency | Pulse Hits | Mean CPU Time | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **DQN** | 9/9 | **100%** | **+16.80** | **12.781** | **0.00 turns** | **100.0%** | 0 | 183.0 s | 826 steps/s |
| **SARSA** | 9/9 | **100%** | +16.76 | 12.598 | 0.44 turns | 97.1% | 0 | **7.0 s** | **21,937 steps/s** |
| **Q-Learning** | 9/9 | **100%** | +16.69 | 12.356 | 1.11 turns | 92.7% | 0 | 8.0 s | 19,223 steps/s |
| **Nearest-Goal Greedy** | 0/3 maps | 0% | -3.23 | — | — | — | — | instant | — |
| **Uniform Random** | 0/90 | 0% | -8.01 | — | — | — | — | instant | — |

**Benchmark Maps Included:**
1. **`S01 · Starter Deck`** (`training-s101-555e6edf`, Training tier, BFS optimum = `10` turns)
2. **`S02 · Split Corridor`** (`standard-s202-d80ccd95`, Standard tier, BFS optimum = `12` turns)
3. **`S03 · Relay Station`** (`relay-station`, Standard fixture, BFS optimum = `14` turns)

**Key Takeaways:**
- **Fastest to first reliable winning policy**: **Q-Learning** (all 9 runs winning by `90,000` steps vs. `125,000` for SARSA and DQN).
- **Best speed-to-quality ratio on CPU**: **SARSA** (`7.0s/run`, `97.1%` efficiency, `0` pulse hits).
- **Exact shortest pulse-free optimality**: **DQN** (`0.00` route gap across all 9/9 runs—and in `05 DUEL → AI vs AI` on `S03 · Relay Station`, DQN (`+16.6`, 14T, 0 pulses) even outscores **Exact BFS** (`+15.6`, 14T, 1 pulse) by branching cleanly at Turn 4!).

---

## 8. Practical Guide: What Should You Train Next?

### 8.1 Do You Need to Train Anything Just to Use the App?
**No!** All 27 winning benchmark models are already stored in `runs/` and ready on Sectors `S01`, `S02`, and `S03`:
- Open **`00 HOME`** to watch a pre-trained model solve `S03 · Relay Station` live.
- Open **`02 PLAY`** to play the full 8-Sector Campaign (`S01`–`S08`), Endless Gauntlet, or design your own station in Map Architect.
- Open **`04 WATCH`** to inspect Bellman Q-values and 7×7 heatmaps (`H`).
- Open **`05 DUEL`** to race a pre-trained model yourself **or** pit `DQN` vs `SARSA` vs `Q-Learning` vs `Exact BFS` in **AI vs AI Battle**.
- Open **`06 COMPARE`** to inspect all 27 learning curves and exported PNG figures.

### 8.2 High-Value Training Experiments to Run Next

| Goal / Scenario | Recommended Algorithm | Suggested Budget & Settings | Est. CPU Time | Where to Run |
|---|---|---|---|---|
| **1. Train Models for Campaign Sectors `S04`–`S08` (Harder Puzzles!)** | `SARSA` first for quick check, then `DQN` for 0-gap optimal | `150k` (`S04`–`S05`) · `250k–350k` (`S06`–`S08` Expert 20–26T mazes!) | ~10–18 s (Tabular) / ~3–7 min (DQN) | `01 SETUP` (`S04`–`S08`) → `03 TRAIN` |
| **2. Train an AI on Your Own Custom Station** | `Q-Learning` or `SARSA` first, then `DQN` | `100k–200k` steps (scale with BFS par turns) | ~6–12 s (Tabular) / ~2–4 min (DQN) | `02 PLAY → MAP ARCHITECT → SAVE & TRAIN AI` |
| **3. Continue Training an Under-Converged Model** | Any `CKPT` from `07 MODELS` | Click `CONTINUE` → `+50K` / `+100K` / `+150K` | Seconds to ~2 min | `07 MODELS → CONTINUE` |
| **4. Pit Fresh Policies in AI vs AI Battle** | Train `Q-Learning`, `SARSA`, and `DQN` on the same new map | Same budget (`150k`) & seed (`11`), then compare `SPLIT T##` divergence! | ~3.5 min total | `03 TRAIN` → `05 DUEL → AI vs AI` |
| **5. RL Theory Ablations** | `Q-Learning` on `S03 · Relay Station` | Try: **(a) Myopic `γ = 0.70`** (fails to detour to Charger C because `+12.0` is over-discounted), **(b) Short `25k` budget** (inspect `?` unseen states in `04 WATCH` heatmap), **(c) `α = 0.05` vs `0.6`** | ~2–8 s each | `03 TRAIN` or `gamemind train` |
| **6. Live Classroom / Demo Visualization** | `Q-Learning` on `S03 · Relay Station` | Start at `1×` or `5×` to watch `ε` and the live mini-board, then switch to `MAX` | ~10–20 s | `03 TRAIN` |

> **Why single-map training is required on new layouts:** Because existing models have `map_scope: "single"`, `01 SETUP` flags them as incompatible if you switch to a new sector (`S04`–`S08`), a new generated seed, or a custom Architect map. Training a fresh tabular policy takes ~7–15 seconds and immediately unlocks `02 PLAY` Hints/Ghost AI, `04 WATCH` Heatmaps, and `05 DUEL` on that station.

### 8.3 Future Research Extension: Multi-Map Generalization & True Transfer Learning
Right now every model specializes in one station layout. If you want to extend this project into a **multi-map generalizer / transfer learning study**, the codebase is already half-prepared (`dqn-planes-v1` already encodes all 7 spatial planes including walls `#`, and `checkpoints.py` already supports `map_scope == "multi"`):
1. **Multi-Map Training Loop**: Sample a fresh layout from a pool of `N` seeded stations on every `env.reset()` inside `TrainingRunner`, and tag the saved DQN with `layout_scope = "multi"`.
2. **Spatial CNN Architecture**: Pass the `7 × 7 × 7` spatial planes through 2 small `3×3` convolutional layers (`Conv2d(7, 32, 3, padding=1) → Conv2d(32, 64, 3, padding=1)`), concatenate the 5 scalar features (`battery`, `turns_remaining`, `pulse_phase`), and output 5 Q-values. Convolutions are translation-equivariant and generalize much better to unseen wall layouts than a flattened MLP.
3. **Fine-Tuning (True Transfer Learning)**: Load a multi-map pretrained DQN checkpoint and fine-tune it with a smaller learning rate (`lr = 1e-4`, lower initial `ε = 0.3`) on an unseen `Expert` sector (`S08 · Core Reactor`)—measuring sample-efficiency gains against training from scratch.

---

## 9. Commands Cheat Sheet & Automated Tests

```powershell
# Launch the full Next.js Field Manual UI + local FastAPI backend (opens browser automatically)
.\.venv\Scripts\python.exe -m gamemind
# Or via PowerShell launcher:
.\launch_gamemind.ps1

# Launch with Next.js hot reload (development mode)
.\.venv\Scripts\python.exe -m gamemind --dev

# Run only the FastAPI backend (http://127.0.0.1:8000)
.\.venv\Scripts\python.exe -m gamemind serve

# Run all 30 automated Python, FastAPI & WebSocket tests
.\.venv\Scripts\python.exe -m pytest -q

# Train a single agent headlessly from a YAML config
.\.venv\Scripts\python.exe -m gamemind train --config configs/default.yaml

# Run (or resume) the full reproducible 27-run benchmark suite
.\.venv\Scripts\python.exe -m gamemind benchmark --config configs/benchmark.yaml --workers 4

# Evaluate a saved model artifact on any map JSON
.\.venv\Scripts\python.exe -m gamemind eval --artifact <artifact_id_or_path> --map maps/relay_station.json

# Export manifests, CSVs, Matplotlib figures, and replays for a benchmark protocol
.\.venv\Scripts\python.exe -m gamemind export --protocol benchmark-station-v1 --out runs/exports/benchmark-station-v1

# Lint & rebuild the Next.js frontend (100% offline after npm install)
npm --prefix web run lint
npm --prefix web run build
```

### Related Documentation
- **[DESIGN.md](DESIGN.md)** — Complete Field Manual UI color tokens, offline typography, component grammar, layout wireframes, and Framer Motion spring specifications.
- **[README.md](README.md)** — Quick-start installation, launch instructions, and documentation index.
- **[docs/experiment_report.md](docs/experiment_report.md)** — Formal academic report on the 27-run `benchmark-station-v1` study.
- **[docs/use_case_acceptance.md](docs/use_case_acceptance.md)** — Complete acceptance matrix (`UC-01`–`UC-27`, `T01`–`T18`).
