# GameMind: Last Charge

**An offline-first Reinforcement Learning game, live training workbench, Bellman Q-value inspector, Human-vs-AI & AI-vs-AI duel arena, custom map architect, and reproducible experiment suite** built with **Next.js 15 + Python FastAPI + PyTorch**.

> **The Puzzle (`station-v1`):** A maintenance drone starts with **10 units of battery**. Two memory cores (**A** and **B**) are stranded inside a 7×7 station guarded by **pulsing electrical floors (`P`)** that discharge every 3rd turn. The obvious direct shortcut reaches the second core just as the battery dies. Can you—and can Q-Learning, SARSA, and DQN—learn **when to detour to the charger (`C`), when to wait for a pulse to pass, and how to extract at the exit (`E`) before turn 32?**

---

## Key Features

- **Field Manual / Industrial Blueprint UI (`web/`)**: Next.js 15 + React 19 + Framer Motion (`motion`) interface with warm archival paper *Day Shift* and carbon blueprint *Night Shift* themes, High-Contrast and Reduced-Motion modes, 100% offline `@fontsource` typography (`Barlow Condensed`, `IBM Plex Sans`, `IBM Plex Mono`), and zero-asset Web Audio API mechanical sound effects.
- **Authoritative Single-Source Python Engine (`gamemind/`)**: Every move, undo, BFS validation, heatmap query, duel rollout, replay verification, and RL training step runs through one pure function (`gamemind.domain.rules.transition()`) served over 48 local FastAPI REST + WebSocket endpoints.
- **Play Hub (`02 PLAY`) — 3 Tactical Modes**:
  - **Sortie Cockpit**: Keyboard (`WASD`/Arrows/`Space`), tactile keycaps, and click-to-move adjacent tiles, plus **Fog-of-War** (radius-2 scanner), **BFS / AI Ghost Shadow** pace drone, **Battery Range Finder (`R`)**, **Practice Undo (`Z`)**, AI Hints (`H`), and **3-Star Engineering Medals**.
  - **8-Sector Campaign (`S01`–`S08`) & Endless Gauntlet**: 8 handcrafted BFS-verified sectors (`10T`–`26T` par) plus an escalating endless streak mode persisted in SQLite.
  - **Map Architect**: Interactive 7×7 blueprint editor with live exact-BFS solvability checking, solution path preview, and one-click *Save & Play* or *Save & Train AI*.
- **Mission Drafting Bench (`01 SETUP`)**: Seeded deterministic BFS-validated map generator (`Training`, `Standard`, `Expert`), readable callsign naming, persistent mission deletion with *Restore Built-Ins*, and strict model-to-map compatibility checks.
- **Live RL Training Lab (`03 TRAIN`)**:
  - Compares **Q-Learning** (off-policy tabular), **SARSA** (strict on-policy tabular), and **DQN** (`348 → 128 → 128 → 5` ReLU MLP, `61,829` params, uniform replay, target network, Huber loss, gradient clipping) plus **Uniform Random**, **Nearest-Goal Greedy**, and **Exact BFS** baselines.
  - Runs in an isolated `spawn` multiprocessing child process streaming real-time telemetry over `/ws/train` WebSockets with RNG-safe display speed pacing (`Slow` / `1×` / `5×` / `Max`), Pause/Resume, manual Save, atomic zero-pickle (`allow_pickle=False`) checkpoints, crash recovery, and **Continue Training** (`+50K` / `+100K` / `+150K` budget extensions).
- **Watch, Inspect & Heatmaps (`04 WATCH`)**: Film-strip trajectory scrubber (`T00`–`Tmax`), Bellman Decision Dossier (all 5 Q-values + tabular TD updates), authoritative replay integrity verifier, and LRU-cached hypothetical 7×7 Q-value heatmaps (`H`).
- **Dual-Mode Duel Arena (`05 DUEL`)**:
  - **Human vs AI**: Lockstep side-by-side race against any compatible trained model (inline dropdown selector, hints locked, canonical tie-break ranking, skip-AI, and practice rematches).
  - **AI vs AI Battle**: Pit any two trained models—or built-in **Exact BFS**, **Nearest-Goal Greedy**, and **Uniform Random**—head-to-head with synchronized `1×/2×/4×/8×` playback, **`SPLIT T##`** first-divergence jump, and toggleable side-by-side Q-value dossiers.
- **Compare & Model Catalog (`06 COMPARE` & `07 MODELS`)**: Multi-run protocol aggregation, Recharts learning curves, Matplotlib PNG/CSV/replay export bundles, and full artifact lifecycle management (rename, pin, delete, auto-map-switching Watch/Duel launch, and checkpoint continuation).

---

## Benchmark Results (`benchmark-station-v1`)

Across **27 reproducible runs** (`3 algorithms × 3 maps × 3 seeds [11, 22, 33]`, `150,000` transitions each = `4,050,000` total environment steps on CPU):

| Algorithm | Wins | Success | Mean Score | Discounted Return (`γ=0.97`) | Mean Route Gap | Relative Efficiency | Pulse Hits | Mean CPU Time | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **DQN** | 9/9 | **100%** | **+16.80** | **12.781** | **0.00 turns** | **100.0%** | 0 | 183.0 s | 826 steps/s |
| **SARSA** | 9/9 | **100%** | +16.76 | 12.598 | 0.44 turns | 97.1% | 0 | **7.0 s** | **21,937 steps/s** |
| **Q-Learning** | 9/9 | **100%** | +16.69 | 12.356 | 1.11 turns | 92.7% | 0 | 8.0 s | 19,223 steps/s |
| **Nearest-Goal Greedy** | 0/3 maps | 0% | -3.23 | — | — | — | — | instant | — |
| **Uniform Random** | 0/90 | 0% | -8.01 | — | — | — | — | instant | — |

> On `S03 · Relay Station` (BFS optimum = 14 turns), **DQN** discovers a 14-turn **pulse-free** route (`+16.6`), outscoring even Exact BFS's shortest-turn path (`+15.6`, 14 turns with 1 pulse hit).

---

## Quick Start

### Prerequisites
- **Python 3.11+** (tested on Python 3.12)
- **Node.js 20+** and `npm`

### 1. Clone & Set Up Python Environment

**Windows (PowerShell):**
```powershell
git clone <your-repo-url>
cd "AML Project"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
```

**macOS / Linux:**
```bash
git clone <your-repo-url>
cd "AML Project"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.in
```

### 2. Install & Build the Next.js Frontend (`web/`)

```bash
cd web
npm install
npm run build
cd ..
```

After `npm run build`, the entire application runs **100% offline** with zero external network calls.

### 3. Launch GameMind

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\python.exe -m gamemind
# Or via helper script:
.\launch_gamemind.ps1
```

**macOS / Linux:**
```bash
python -m gamemind
```

The unified launcher automatically selects free local ports, starts FastAPI + Next.js, opens `http://127.0.0.1:3000` in your browser, and shuts down both processes cleanly on `Ctrl+C`.

---

## CLI & Testing Commands

```powershell
# Launch with Next.js hot-reload dev server
.\.venv\Scripts\python.exe -m gamemind --dev

# Run only the FastAPI backend (http://127.0.0.1:8000)
.\.venv\Scripts\python.exe -m gamemind serve

# Run all 30 automated Python, FastAPI & WebSocket tests
.\.venv\Scripts\python.exe -m pytest -q

# Train a single agent headlessly from a YAML config
.\.venv\Scripts\python.exe -m gamemind train --config configs/default.yaml

# Reproduce (or resume) the full 27-run benchmark suite locally
.\.venv\Scripts\python.exe -m gamemind benchmark --config configs/benchmark.yaml --workers 4

# Evaluate any saved model artifact on a map JSON
.\.venv\Scripts\python.exe -m gamemind eval --artifact <artifact_id_or_path> --map maps/relay_station.json

# Export manifests, CSVs, Matplotlib figures, and replays for a protocol
.\.venv\Scripts\python.exe -m gamemind export --protocol benchmark-station-v1 --out runs/exports/benchmark-station-v1

# Lint & build the Next.js frontend
npm --prefix web run lint
npm --prefix web run build
```

> **Note on `runs/`:** Local training runs, checkpoints, and the SQLite database (`runs/gamemind.db`) are intentionally excluded via `.gitignore` to keep the Git repository lightweight. Train models directly from `03 TRAIN` (~7s for Tabular, ~3 min for DQN on CPU) or run the `benchmark` command above to recreate all 27 pre-trained benchmark models.

---

## Controls

| Context | Keyboard / Mouse | On-Screen |
|---|---|---|
| **Play / Duel / Tutorial** | Arrows or `WASD` to move · `Space` to Wait · Click any adjacent tile to move · `Z` Undo (Practice) · `R` Battery Range Finder · `H` AI Hint (Practice) · `Esc` Pause | Tactile keycaps, Tactical toggles, Pause, Restart |
| **Watch & AI vs AI Duel** | `Space` Play/Pause · `←` / `→` Step frames · `H` Toggle 7×7 Q-Value Heatmap (`04 WATCH`) | Film-strip scrubber, Speed selector, `SPLIT T##` jump, Q-Dossier toggle |
| **Accessibility & Audio** | Typing in any input automatically suppresses gameplay hotkeys | Left rail **Day/Night Shift**, **HELP** sandbox, and **PREFS** (High-Contrast, Reduced Motion, Control Hints, Sound SFX) |

---

## Repository Layout

```text
├── gamemind/
│   ├── domain/          # state.py, rules.py, solver.py, campaign.py, generator.py, environment.py
│   ├── agents/          # base.py, baselines.py, encoders.py, tabular.py, replay_buffer.py, dqn.py
│   ├── training/        # evaluation.py, runner.py, worker.py, benchmark.py
│   ├── app/             # sessions.py (Play, Gauntlet, Tutorial, Human & AI Duels), heatmap.py
│   ├── storage/         # registry.py (SQLite WAL), checkpoints.py, naming.py, traces.py, export.py
│   ├── api/             # server.py (48 FastAPI + WS endpoints), state.py, schemas.py
│   └── __main__.py      # Unified launcher & CLI
├── web/                 # Next.js 15 App Router UI (src/app/, src/components/, src/lib/sound.ts)
├── configs/             # Frozen YAML configs (default.yaml, benchmark.yaml)
├── maps/                # Built-in Relay Station fixture & benchmark manifest
├── tests/               # 30 pytest tests (T01–T18 core spec, API/WS suite, Play & Duel overhaul)
├── docs/                # Academic experiment report & acceptance matrix
├── PROJECT_GUIDE.md     # Complete architecture, section pipelines, rules & training deep-dive
├── DESIGN.md            # Field Manual UI design system & motion tokens
├── requirements.in      # Top-level Python dependencies
└── requirements.lock    # Pinned Windows/Python dependency lockfile
```

---

## Documentation

- **[PROJECT_GUIDE.md](PROJECT_GUIDE.md)** — Full technical guide covering system architecture, the **end-to-end pipeline of every UI section (`00`–`07`, Results & Modals)**, `station-v1` rules & 8-Sector Campaign, RL theory (including Transfer Learning vs. Frozen Encoder & Fog-of-War visibility FAQs), and a complete deep-dive into **how training works under the hood**.
- **[DESIGN.md](DESIGN.md)** — Complete *Field Manual / Industrial Blueprint* UI design system (Day/Night/High-Contrast CSS tokens, offline typography, component grammar, page wireframes, and Framer Motion springs).
- **[docs/experiment_report.md](docs/experiment_report.md)** — Formal 27-run `benchmark-station-v1` research report.
- **[docs/use_case_acceptance.md](docs/use_case_acceptance.md)** — Full `UC-01`–`UC-27` / `T01`–`T18` acceptance & verification matrix.
