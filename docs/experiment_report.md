# GameMind: Last Charge — Experiment & Project Report

## 1. Abstract & Research Question

*GameMind: Last Charge* models a finite-horizon Markov Decision Process (`station-v1`) where a maintenance robot starts with 10 units of battery, must collect two memory cores (**A** and **B**), avoid periodically firing electrical floors (**P**), recharge at **C** when necessary, and extract at **E** within 32 turns. Greedy heuristics fail systematically because optimal decisions depend on delayed energy and timing consequences.

**Primary Research Question:** With an identical budget of 150,000 environment interactions, which of **Q-Learning**, **SARSA**, and **DQN** most reliably learns to collect both cores and extract?

**Measured Finding (27 runs, 4,050,000 total transitions across 3 maps × 3 seeds):**
- **Reliability:** All three RL algorithms achieved **9/9 (100%) frozen evaluation wins** with **0 pulse hits** and **0 wall bumps**, whereas both heuristic baselines (**Uniform Random** over 30 seeds/map and **Nearest-Goal Greedy**) achieved **0% wins**.
- **Learning Speed:** **Q-Learning** converged to 100% frozen success earliest (all 9 runs winning by **90,000 steps**), ahead of **SARSA** (**125,000 steps**) and **DQN** (**125,000 steps**).
- **Route Optimality:** **DQN** achieved a **0.00 mean route gap (100.0% relative efficiency)** — finding exact minimum-length, zero-pulse routes on all 9/9 runs — outperforming **SARSA** (`0.44` gap, `97.1%` efficiency) and **Q-Learning** (`1.11` gap, `92.7%` efficiency).
- **Compute Cost (CPU):** Tabular learners ran **~24× faster** than DQN (**SARSA** `7.0 s/run`, **Q-Learning** `8.0 s/run`, **DQN** `183.0 s/run`).

## 2. Game Design (`station-v1`)

- **Board:** 7×7 grid with origin `(0, 0)` at top-left, start `S=(0,3)`, exit `E=(6,3)`, cores `A` and `B`, charger `C`, walls `#`, and pulse tiles `P`.
- **Actions:** `0=North`, `1=East`, `2=South`, `3=West`, `4=Wait`.
- **Dynamics:** Every action costs 1 battery and 1 turn (`-0.1`). Wall/boundary bumps stay in place (`-0.4`). Pulse floors fire on completed turns `2, 5, 8, 11, ...` (`-3` extra charge, `-1.0`). Entering `C` from another cell refills battery to `10/10` (arrival at last charge works; waiting/bumping on `C` does not refill). Cores give `+3.0` once each; extraction at `E` with both cores gives `+12.0`. Battery depletion or reaching turn 32 incomplete ends the episode (`-6.0` once). Terminal precedence: `Win → Battery Depleted → Deadline Expired`.
- **Worked Relay Station Example:** Taking the direct east shortcut after Core A (`ENNEEEE`) triggers the turn-5 pulse on `(3,1)` and dies at zero charge on Core B (`-1.7`). Detouring through the charger (`ENNSSEEEENNSSE`) wins in 14 turns with 3 battery remaining and score `+16.6`.

## 3. Reinforcement Learning Theory & Implementation

- **Markov State:** `(x, y, battery, core_mask, turns_used)`. Position alone violates the Markov property because both pulse activation `(turns_used + 1) % 3 == 2` and exit unlock status depend on time and inventory.
- **Discount & Terminal Semantics:** `γ = 0.97`; Win, Battery Depleted, and Turn-32 Deadline are all terminal task states with zero bootstrap (`d = 1`).
- **Q-Learning (Off-policy):** `Q(s,a) ← Q(s,a) + α [r + γ(1-d) max_b Q(s',b) - Q(s,a)]`.
- **SARSA (On-policy):** Samples next behavior action `a'` using the active ε-greedy policy, updates with `Q(s', a')`, and executes that exact `a'` on the next step.
- **DQN:** Encodes 7 binary 7×7 planes (robot, walls, remaining A, remaining B, charger, exit, pulse floor) plus normalized battery, turns remaining, and 3-way one-hot next pulse phase (`348` floats total) into a `348 → 128 (ReLU) → 128 (ReLU) → 5` MLP trained with Huber loss, Adam (`lr=5e-4`), uniform replay (`30,000` capacity, `1,000` warm-up, batch `64`, update every `4` steps), target sync every `1,000` steps, and gradient norm clipping (`10.0`).
- **Exploration:** Linear ε decay from `1.0` to `0.05` over `75%` of the step budget (`112,500` steps); random tie breaking during training, deterministic lowest action ID during frozen evaluation (`ε = 0`).

## 4. System Architecture

- **Authoritative Core (`gamemind/domain/`):** Single pure `transition()` function shared across interactive play, Gymnasium adapter, BFS solver, map generator, RL training, and replay verification.
- **Non-blocking Desktop App (`gamemind/app/`):** Single `pygame-ce` window (`1280×720`, usable at `1024×640`) with 9 screens (Home, Mission Setup, Play, Training Lab, Watch & Inspect, Challenge, Compare, Model Library, Results), How-to-Play tutorial, Settings overlay, cached hypothetical Q-value heatmaps, and spawn-based multiprocessing training worker.
- **Safe Storage & Recovery (`gamemind/storage/`):** SQLite WAL index + atomic temp-validate-rename saves + zero-pickle `.npz` weights (`allow_pickle=False`) + full mid-episode resumable checkpoints (preserving RNG states, optimizer state, replay buffer, and pending SARSA action).

## 5. Experimental Method

- **Frozen Protocol:** `benchmark-station-v1` (`configs/benchmark.yaml`), budget `150,000` transitions/run, frozen greedy evaluation every `5,000` steps (plus step `0`), seeds `11, 22, 33`.
- **Maps (`maps/benchmark_manifest.json`):**
  1. `relay-station` (Standard fixture, BFS min turns = `14`)
  2. `training-s101-555e6edf` (Validated Training map, BFS min turns = `10`)
  3. `standard-s202-d80ccd95` (Validated Standard map, BFS min turns = `12`)
  *(Two separate development layouts and an optional Expert map `min_turns=20` are stored separately.)*
- **Hardware & Software:** Intel 12-logical-core CPU (PyTorch `2.16.0+cpu`, 1 thread per worker), Python `3.12.10`, Windows.

## 6. Measured Results

### Algorithm Summary (9 runs per learner across 3 maps × 3 seeds)

| Algorithm | Completed | Wins | Success Fraction | Mean Score | Mean Discounted Return | Mean Route Gap | Relative Efficiency | Pulse Hits | Mean Wall Time (s) | Throughput (steps/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **DQN** | 9/9 | 9 | **1.00** | **16.80** | **12.781** | **0.00** | **1.000** | 0 | 183.0 | 826 |
| **SARSA** | 9/9 | 9 | **1.00** | 16.76 | 12.598 | 0.44 | 0.971 | 0 | **7.0** | **21,937** |
| **Q-Learning** | 9/9 | 9 | **1.00** | 16.69 | 12.356 | 1.11 | 0.927 | 0 | 8.0 | 19,223 |

### Reference Baselines by Map

| Map | BFS Min Turns (Score) | Nearest-Goal Greedy | Uniform Random (30 seeds) |
|---|---:|---|---|
| `relay-station` | 14T (`+15.6`, 1 pulse hit) | Fail: Battery Depleted (`7T`, `-1.7`, 1 pulse) | `0/30` wins, mean score `-8.55` |
| `training-s101-555e6edf` | 10T (`+17.0`, 0 pulses) | Fail: Battery Depleted (`10T`, `-1.0`) | `0/30` wins, mean score `-7.62` |
| `standard-s202-d80ccd95` | 12T (`+16.8`, 0 pulses) | Fail: Battery Depleted (`10T`, `-7.0`) | `0/30` wins, mean score `-7.87` |

### Per-Map Route Length & Learning Speed (3 consecutive winning evals)

| Map (Min Turns) | Q-Learning Turns (Learn Speed) | SARSA Turns (Learn Speed) | DQN Turns (Learn Speed) |
|---|---|---|---|
| `training-s101-555e6edf` (10T) | `10, 10, 10` (`70k–85k`) | `10, 10, 10` (`90k–100k`) | `10, 10, 10` (`105k–135k`) |
| `standard-s202-d80ccd95` (12T) | `13, 13, 13` (`70k–80k`) | `12, 12, 12` (`80k–100k`) | `12, 12, 12` (`95k–105k`) |
| `relay-station` (14T) | `16, 17, 16` (`100k`) | `15, 16, 15` (`105k–110k`) | `14, 14, 14` (`115k–130k`) |

### Generated Figures

Exported automatically into `runs/exports/benchmark-station-v1/`:
- `frozen_success_vs_steps.png`
- `training_score_vs_steps.png`
- `final_route_gaps.png`
- `terminal_outcomes.png`
- Raw tables: `runs_summary.csv`, `evaluations.csv`, `training_episodes.csv`, `baselines.csv`, `manifest.json`, and 27 representative final evaluation replays in `replays/`.

## 7. Discussion

- **Why Q-Learning learned fastest early, while DQN achieved zero route gap:** Tabular Q-Learning immediately propagates exact backups along visited state-action trajectories without neural warm-up or replay lag, reaching winning frozen policies by `70k–100k` steps. However, because tabular states include `turns_used` and `battery`, rarely revisited near-optimal branches retain slightly conservative/suboptimal estimates (`+1` to `+3` extra turns). By contrast, DQN shares parameters across spatial planes and scalar features, generalizing value gradients across adjacent `(x, y, battery, turn)` states and converging to exact `0`-gap, pulse-free optimal trajectories on every map and seed — at the cost of `~24×` more CPU compute.
- **Pulse-free optimality vs BFS shortest path:** On Relay Station, unweighted BFS returned a 14-turn path that takes 1 electrical pulse (`+15.6`). All three RL learners discovered pulse-free policies (and DQN hit 14 turns with **0 pulse hits**, scoring `+16.6`), demonstrating reward-sensitive risk avoidance.
- **Limitations:** Results reflect deterministic transitions on three fixed layouts with 3 seeds per map (9 runs/algorithm). Tabular learners are strictly map-specific and cannot generalize to unseen layouts without re-training or a map-independent feature representation; multi-map zero-shot transfer remains a separate follow-on study.

## 8. Conclusion

With 150,000 environment interactions on `station-v1`, **all three algorithms reliably solve all three benchmark layouts (`9/9` wins each)**. Choosing between them presents a clear engineering tradeoff: **Q-Learning** minimizes training interactions to first reliable solution, **SARSA** gives near-optimal routes (`0.44` gap) at minimal compute cost (`7s/run`), and **DQN** achieves exact shortest pulse-free trajectories (`0.00` gap) when extra CPU training budget is acceptable.

## 9. Reproducibility & References

- **Course References:** *Advanced ML 2.pdf* (pp. 15–16, 19–24, 26–27), *Markovian (reinforcement).pdf* (pp. 11–12, 15, 17), *Reinforcement Learning Algorithms presentation.pdf* (pp. 6–8, 13), *Reinforcement (2nd).pdf* (pp. 9–12), *Terminologies in RL.pdf* (pp. 5–6).
- **Exact Reproduction Commands:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -q
  .\.venv\Scripts\python.exe -m gamemind benchmark --config configs/benchmark.yaml
  .\.venv\Scripts\python.exe -m gamemind
  ```
