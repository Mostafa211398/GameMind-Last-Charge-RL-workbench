# GameMind — Self-Learning Game AI

**Advanced Machine Learning · Project specification and implementation plan**

**Working game title** — *GameMind: Last Charge*  
**Target release** — A playable, offline desktop game with a training lab, a human challenge, an agent inspector and reproducible experiments.  
**Planning assumptions** — Three contributors, six weeks, a laptop with CPU support and an optional GPU. These are estimates. The course requirements supplied are a working system and at least one topic from the course.

> A maintenance robot has ten units of charge. Two memory cores are stranded in a station with pulsing electrical floors. A direct route reaches the second core just as the battery dies. Can the robot learn when to detour, when to wait and when to recharge?

## Contents

1. [Project goals and course alignment](#1-project-goals-and-course-alignment)
2. [The game and its rules](#2-the-game-and-its-rules)
3. [First level and verified examples](#3-first-level-and-verified-examples)
4. [Random maps and difficulty](#4-random-maps-and-difficulty)
5. [Screens and controls](#5-screens-and-controls)
6. [Use case catalog](#6-use-case-catalog)
7. [Reinforcement learning design](#7-reinforcement-learning-design)
8. [Training and decision visualization](#8-training-and-decision-visualization)
9. [Experiments and evaluation](#9-experiments-and-evaluation)
10. [Software architecture](#10-software-architecture)
11. [Storage and recovery](#11-storage-and-recovery)
12. [Testing and acceptance](#12-testing-and-acceptance)
13. [Team plan and milestones](#13-team-plan-and-milestones)
14. [Demo, report and submission](#14-demo-report-and-submission)

[Appendix A · Reproduce the first-level pilot](#appendix-a-reproduce-the-first-level-pilot)

## 1. Project goals and course alignment

### The problem

A robot that always moves toward the nearest resource can get trapped without enough energy to escape. A route that looks dangerous now may be safe one turn later. The game makes these delayed consequences visible, then lets a player try the same decisions as a trained agent.

**Primary research question** — With the same number of environment interactions, which of Q-Learning, SARSA and DQN most reliably learns to collect both cores and reach the exit?

**Secondary questions**

- How do the algorithms differ in the number of steps they need to learn a winning policy?
- Does an agent take a longer path to avoid a pulse when it still explores during training?
- How far is each successful route from the shortest feasible solution?
- Can a DQN trained on multiple layouts solve new ones? Treat this as a separate experiment.

### What the professor can inspect

| Course material, using PDF page numbers | Concept | Evidence in the application |
|---|---|---|
| *Advanced ML 2.pdf*, pp. 15–16, 19–24 | Agent, policy, state, transition, reward and discount | Step through a turn and inspect its before/after state and reward components. |
| *Advanced ML 2.pdf*, pp. 26–27 | Bellman equations | Show the immediate reward, next-state estimate and update target. |
| *Markovian (reinforcement).pdf*, pp. 11–12, 15, 17 | Policy evaluation, discounted return and values | Replay one policy, then compare its return and route with another. |
| *Reinforcement Learning Algorithms presentation.pdf*, pp. 6–8, 13 | Q-Learning, SARSA, DQN and epsilon-greedy exploration | Select all three algorithms, inspect exploration and compare frozen policies. |
| *Reinforcement (2nd).pdf*, pp. 9–12 | Simulation and RL tooling | Run a standalone simulation with a headless training worker. |
| *Terminologies in RL.pdf*, pp. 5–6 | RL vocabulary and the Markov property | Explain why position alone cannot describe this game. |

### Release scope

**First playable milestone** — A fixed mission, human controls, automatic pickups, a charger, timed hazards, a result screen and a repeatable replay.

**Complete course release** — Add validated random maps, all three learners, training controls, watch mode, human versus AI, decision inspection, heatmaps, model saving and loading, comparison charts and export. These features belong in the planned submission.

**Optional after the release works** — A map editor, multi-map transfer study, moving enemies or larger boards. Preserve the original benchmark rules in their own version. Avoid spending the core schedule on multiplayer servers, accounts, 3D assets or a second frontend.

## 2. The game and its rules

### Core loop

1. Choose a mission and mode. Preview walls, cores, exit, charger and the next pulse.
2. Choose one action. In a head-to-head race the computer commits its action from its own pre-turn state.
3. Apply one transition per active robot. Animate the result and explain any energy loss.
4. Continue until extraction, battery failure or the deadline.
5. Show the route, score and cause of termination. Offer retry, replay and comparison.

The game is turn-based. A player can think indefinitely between moves. Only accepted actions advance the simulation. A quiet board should still communicate the next hazard through a countdown and a warning symbol.

### Standard ruleset `station-v1`

| Element | Rule |
|---|---|
| Board | 7 × 7. Origin is the top-left cell. Coordinates are zero-based `(x, y)`, with x increasing right and y increasing down. |
| Start | One robot at S with 10/10 battery, zero completed turns and an empty inventory. |
| Actions | IDs 0–4 mean North, East, South, West and Wait. No diagonal moves. |
| Movement | Each action costs one charge and one turn. Walking into a wall or beyond the board leaves the robot in place. |
| Cores | A and B are collected automatically, in either order, once per episode. Inventory bits are A = 1 and B = 2. Both collected means mask 3. |
| Charger | Entering C from another cell refills to 10 after the basic cost. Arrival on the last unit works. Waiting or bumping a wall on C gives no refill. Re-entry is allowed. |
| Pulse floor | All P tiles fire on turns 2, 5, 8, 11 and so on. A robot ending that turn on P loses three extra charge. Waiting on P can trigger it. Leaving P before the pulse avoids it. |
| Exit | E remains traversable. With missing cores, show which ones are needed. With both cores, win immediately on arrival. |
| Deadline | The robot has 32 actions. Success on turn 32 counts. A live mission left incomplete after that action fails. |
| Reset | Reset counters, energy, cores, phase, reward and trace. Preserve the chosen map unless the user explicitly selects a new one. |

### One authoritative transition

All modes, the map validator and the replay checker must call the same transition function. The renderer never edits the game state.

1. Reject an invalid action ID or a request after termination without advancing time. For a valid action, increment `t` and subtract one battery unit.
2. Resolve the destination. Record a bump for a blocked movement. Wait is a valid stay and never a bump.
3. Check the final tile. Apply any active pulse, clamp energy to zero, refill on charger entry and collect a previously uncollected core. Tiles are mutually exclusive.
4. Resolve the outcome in order — successful extraction, depleted battery, expired deadline, continuing. A win with zero remaining energy is valid. If battery and deadline fail together, record battery failure.
5. Sum the reward components, append a trace event and return an immutable snapshot. Stop accepting actions for that robot after a terminal outcome.

### Reward and score

| Event | Reward | Purpose |
|---|---:|---|
| Every accepted action, including Wait | −0.1 | Prefer efficient solutions. |
| Blocked movement | −0.4 extra | Discourage repeated collisions. |
| Active pulse on the final tile | −1.0 extra | Signal the cost of entering at a dangerous time. |
| Each new core | +3.0 | Provide intermediate progress. |
| Charger, repeated core, locked exit | 0 extra | Prevent score farming. |
| Extract with both cores | +12.0 | Prioritize completing the mission. |
| Battery failure or deadline | −6.0 once | Penalize failed missions. |

Accumulate score in integer tenths to avoid rounding differences, then divide by ten for display and training. The displayed score is the undiscounted sum. Learning uses discounted future rewards. A successful 14-turn run with no bumps or pulse hits scores `6 + 12 − 1.4 = 16.6`. Raw points never let a failed mission beat a successful one.

### Human versus AI

Use two independent copies of the same map, phase, inventory and energy. Robots cannot block each other or steal cores. A human input advances both active boards by one turn. Compute the AI action without reading the human move. After one robot finishes, freeze it. Let the human continue normally or auto-play the remaining AI turns with a skip option.

Rank by successful extraction, then cores collected, then score, then fewer actions, then remaining battery. If every field matches, declare a draw. Saving a replay preserves both traces. The timer measures game turns only. Disable hints, future paths and value overlays until the competitive run ends. Label retries as practice.

## 3. First level and verified examples

### Mission 01 — Relay Station

The following is the literal input for a map fixture. Each row has seven cells. `#` denotes a wall, `.` a walkable floor and `P` a pulse tile. The other symbols follow the rules above.

```text
...#...
.A.P.B.
#.#.#.#
S..C..E
.#...#.
...P...
..#.#..
```

**Decision point** — Once the robot picks up A, travelling east looks attractive. It would arrive on the upper pulse floor on turn 5. The robot must decide whether the apparent shortcut is worth the energy cost.

| Turn | Move sequence since previous row | Position | Battery | Inventory | Running score |
|---:|---|---|---:|---|---:|
| 0 | Start | (0,3) | 10 | Empty | 0.0 |
| 3 | East, North, North | (1,1) | 7 | A | 2.7 |
| 7 | South, South, East, East | (3,3) | 10 | A | 2.3 |
| 11 | East, East, North, North | (5,1) | 6 | A and B | 4.9 |
| 14 | South, South, East | (6,3) | 3 | A and B | 16.6 |

**Checked examples** — A small reference simulation and breadth-first search verified a minimum of 14 turns. The project implementation should reproduce these cases. Letters are compass directions, not keyboard bindings.

| Input from reset | Expected result |
|---|---|
| `ENNSSEEEENNSSE` | Win in 14 actions, 3 charge left, score 16.6. |
| `ENNEEEE` | Pulse on turn 5. Collect B on turn 7 and fail at zero charge, score −1.7. |
| `ENNEESSEENNSSE` | Hit the pulse, enter C on the last charge, then win with 15.6 points. |
| `EEEEEE` | Reach the locked exit on turn 6. Continue with 7 charge and zero cores. |
| `WWWWWWWWWW` | Ten bumps at the west boundary, battery failure and score −11.0. |

Keep the solution in tests and instructor notes. Hide it during ordinary play and exclude it from agent observations and training targets.

## 4. Random maps and difficulty

### Generation procedure

1. Give the generator its own seeded random number stream. Keep S at (0,3) and E at (6,3) for this release.
2. Sample unique cells for A, B and C. Place walls and pulse tiles on remaining free cells. Keep at least one free neighbor at S and E.
3. Run a quick flood fill. Reject any layout with an unreachable required tile.
4. Use breadth-first search over `(x, y, battery, core_mask, turns_used)` with the actual five actions, pulse timing, charger rules and deadline. Skip failed successors and never revisit an identical state. The first win gives the minimum turn count.
5. Filter by difficulty. To require charging, repeat the solvability check with refills disabled and reject maps still solvable under that variation.
6. Save the accepted layout, seed, generator version, attempt number, minimum turns and map ID. Use the literal layout for replay if generator code later changes.
7. After 100 rejected candidates, offer a tested fallback at the requested difficulty or a new seed. Label fallback maps explicitly. Generate outside the rendering loop.

| Preset | Candidate obstacles | Acceptance criteria |
|---|---|---|
| Training | 2–5 walls, 0–1 pulse tiles | A win exists in at most 10 turns. |
| Standard | 6–10 walls, 1–3 pulse tiles | Shortest win takes 11–18 turns. |
| Expert | 8–13 walls, 2–4 pulse tiles | Shortest win takes 19–28 turns and recharging is necessary. |

These ranges are starting targets. Measure rejection rates over 100 seeds per preset. If Expert frequently falls back, generate feasible routes first and add obstacles around them. Never silently relax the solvability check. Deduplicate accepted layouts before assigning experiment groups.

**Compatibility rule** — A new random map is immediately playable by a human. A map-specific table cannot supply learned values for a new layout. Offer Train on this map or Load a matching model. A multi-map DQN can attempt an unseen layout with a visible transfer label.

## 5. Screens and controls

Use a single desktop window with a consistent navigation bar and a visible mission ID. Aim for a 1280 × 720 layout that remains usable at 1024 × 640. Use original pixel art or simple drawn shapes. Keep the contrast high and ensure every important color has a symbol or text label.

| Screen | Main area | Controls and feedback |
|---|---|---|
| Home | Play, Train, Watch, Challenge, Compare, Models | Show last mission, resume training if a valid checkpoint exists, instructions and settings. |
| Mission setup | Board preview, seed, difficulty and objectives | Generate, load, retry seed, choose controller. Show model compatibility before launch. |
| Play | Board on left, status and event log on right | Battery bar with number, two inventory slots, turn count, upcoming pulse, score, pause and restart. |
| Training lab | Configuration pane, live curves and recent sample | Algorithm, steps, seed, parameters, speed, pause, checkpoint and stop. Show simulated steps per second separately from playback speed. |
| Watch and inspect | Board, five action values and reward breakdown | Play, pause, next step, toggle heatmap, change speed, choose a saved replay. |
| Challenge | Equal-size boards with individual results | Human and frozen AI, shared turn display, rematch and post-game analysis. |
| Compare | Metric selector, curves, per-run table and paired replays | Filter compatible experiments, choose checkpoint, display spread across seeds and export. |
| Model library | Model metadata, compatibility, source run and metrics | Save a copy, load for play, resume supported runs, rename display label and confirm removal. |
| Results | Mission outcome, path, stats and failure reason | Replay, inspect a decision, retry, start new mission or return home. |

**Controls** — Arrow keys or WASD move, Space waits, Escape pauses or returns, Enter confirms. In Watch, Right Arrow steps once while paused. In Replay, the timeline and arrow keys navigate recorded events. Support on-screen equivalents and ignore auto-repeated movement keys. Suppress gameplay shortcuts while typing into a seed or numeric field.

**Visual cues** — Give A and B distinct lettered tokens, mark C with a battery, and draw E with a lock until both cores are collected. A pulse tile shows its countdown and a warning outline before firing. Reduced-motion mode replaces movement animation with instant updates. Keep all results understandable without sound.

## 6. Use case catalog

Actors are the **player**, **trainer** (a student running experiments), **reviewer** (a teammate or professor) and **system** (automatic jobs). These are roles in the same local app. No account system is required. Each row defines a testable flow. The final column specifies the failure or alternate behavior.

### A. Mission setup and play

| ID | Actor and goal | Starting condition → normal flow and result | Alternate or error path |
|---|---|---|---|
| UC-01 | Player opens the game | Launch → initialize local storage → show Home and available modes. | If storage is unavailable, allow temporary play and display that saving is disabled. |
| UC-02 | Player learns the rules | Open How to Play → try movement, Wait and an example pickup → reset into the first mission. | Skip the tutorial at any time without recording a scored result. |
| UC-03 | Player chooses a built-in map | Open setup → select Relay Station → preview the objective and initial state → start. | Invalid map data disables launch and offers the known-good fixture. |
| UC-04 | Player requests a random mission | Choose difficulty → generate → validate → show seed, layout and ready state. | Exhausted attempts offer a labeled fallback or regenerate. |
| UC-05 | Player recreates a map | Enter a valid seed and preset or choose a saved layout → preview the same mission. | Reject malformed seeds. If the generator changed, prefer the saved layout. |
| UC-06 | Player moves | Live turn → press a direction → resolve one step and update the board. | A blocked move consumes one turn and charge, with a visible bump penalty. |
| UC-07 | Player waits for a pulse | Read the forecast → Wait → advance one turn in place. | Waiting on an active tile takes damage. No free charge on C. |
| UC-08 | Player picks up a core | Enter A or B → update inventory, score and exit indicator. | Re-entry gives no additional points. |
| UC-09 | Player uses the charger | Enter C from an adjacent tile → refill and show a recharge event. | Entry on the last charge succeeds. A blocked move on C does not refill. |
| UC-10 | Player finishes a mission | Arrive at E carrying both cores → freeze state and show success. | With a missing core, remain in play unless battery or time expires. |
| UC-11 | Player runs out of energy or turns | Resolve the final step → show a single failure reason and the last actions. | Apply success first, then battery, then deadline. Never penalize twice. |
| UC-12 | Player pauses or restarts | Open pause → resume unchanged, restart the same map or return Home. | Confirm abandoning a live run. A canceled dialog preserves the exact turn. |
| UC-13 | Player adjusts accessibility | Change motion, contrast or control hints → preview and save settings. | Restore defaults if a saved setting is invalid. |

### B. Training and model management

| ID | Actor and goal | Starting condition → normal flow and result | Alternate or error path |
|---|---|---|---|
| UC-14 | Trainer creates a run | Choose map, algorithm, seed and budget → review effective settings → create a unique run. | Reject missing maps, invalid ranges and duplicate output destinations. |
| UC-15 | Trainer trains Q-Learning | Select Q-Learning → start with an empty table → update using the highest next value. | Terminal transitions use only the immediate reward. |
| UC-16 | Trainer trains SARSA | Select SARSA → sample the next behavior action → update with and execute that same action. | Clear the pending action at episode end. |
| UC-17 | Trainer trains DQN | Choose DQN → initialize networks, collect replay and run mini-batch updates → record loss. | Offer CPU if GPU setup fails. Stop cleanly on non-finite values. |
| UC-18 | Trainer changes training display speed | During training → choose slow, 1×, 5× or Max → change pacing and sampling frequency. | Drop stale visual frames when busy. Do not drop learning transitions. |
| UC-19 | Trainer pauses and resumes | Running job → request pause → acknowledge after an update → resume from that boundary. | Repeated pause commands are harmless. Menus remain responsive. |
| UC-20 | Trainer monitors progress | Open live charts → inspect steps, episodes, success, epsilon and reward → select a recent episode. | Show pending metrics until enough observations exist. |
| UC-21 | Trainer stops a run | Request stop → finish the current update → write a resumable snapshot → mark stopped. | A failed save keeps the last valid snapshot and offers retry. |
| UC-22 | System reaches budget | Finish the last permitted transition → evaluate frozen model → record final artifact and metrics. | An interrupted episode is marked incomplete and excluded from episode averages. |
| UC-23 | Trainer saves a model | Select Save → choose inference copy or training checkpoint → validate and commit files. | If the label exists, offer another name or a new revision. |
| UC-24 | Player loads a policy | Select artifact → verify compatibility → open Watch or Challenge with training disabled. | Unsupported, incomplete or mismatched files explain the conflict and leave the current model intact. |
| UC-25 | Trainer resumes a job | Select a full checkpoint → restore learner, environment, counters and random states → continue. | An inference-only export can start a new fine-tuning run with a new ID, never an exact resume. |
| UC-26 | Trainer organizes models | Filter by algorithm and map → rename a display label or confirm removal of a local copy. | Cancel leaves files untouched. Prevent removal of a model in use and preserve historical metrics. |
| UC-27 | System recovers after interruption | Relaunch → detect an unfinished run → offer the last complete checkpoint and announce possible lost steps. | Without a checkpoint, preserve existing logs and offer a fresh run. |

### C. Watch, explain and compete

| ID | Actor and goal | Starting condition → normal flow and result | Alternate or error path |
|---|---|---|---|
| UC-28 | Reviewer watches an agent | Choose compatible model → reset mission → run frozen greedy policy and display decisions. | With no compatible model, link to Train or choose a bundled policy if available. |
| UC-29 | Reviewer steps through decisions | Pause Watch → press Next → inspect one action, energy change, reward and next state. | Disable Next at the terminal state. |
| UC-30 | Reviewer inspects exploration | Open a recorded training step → compare the greedy choice with the sampled action and epsilon. | A random draw can choose a greedy action. Show the sampling branch separately. |
| UC-31 | Reviewer reads the heatmap | Freeze a snapshot → choose best value or one action → scan possible positions and draw the legend. | Show unvisited table states as unknown and walls as unavailable. |
| UC-32 | Player challenges an agent | Select model and map → initialize matched boards → play lockstep → rank results. | Refuse mismatched policies before turn one. Resolve exact ties as draws. |
| UC-33 | Player finishes before the agent | Human reaches a terminal state → freeze human panel → run or skip the AI animation to completion. | If the AI finishes first, allow the human to continue alone. |
| UC-34 | Player reviews a match | From Results → scrub both traces to a turn → compare routes and final scores. | If traces differ in length, hold the shorter one at its final frame. |
| UC-35 | Player asks for a rematch | Choose retry → reset both boards with the same seed, rules and model revision. | Mark as practice. Changing the seed creates a new challenge. |
| UC-36 | Reviewer replays a run | Choose saved episode → load layout and events → step, rewind and play. | On a rules mismatch, display saved snapshots with a warning instead of silently re-simulating. |

### D. Experiments and reporting

| ID | Actor and goal | Starting condition → normal flow and result | Alternate or error path |
|---|---|---|---|
| UC-37 | Trainer launches the comparison | Freeze maps, seeds and budgets → queue all three algorithms → run sequentially. | On partial failure, keep completed jobs and retry only missing combinations. |
| UC-38 | Reviewer evaluates a checkpoint | Select a saved policy → disable exploration and updates → record a separate evaluation trace. | If a key is unseen, log the fallback and flag coverage. Evaluation must not grow a table. |
| UC-39 | Reviewer compares learners | Choose a protocol → align curves by interaction count → inspect per-seed outcomes and averages. | Separate incompatible budgets, rules or map sets. Show incomplete pairs. |
| UC-40 | Reviewer compares against baselines | Run random and greedy controllers plus a shortest-path reference → show route gaps and failures. | If the solver finds no solution, reject the map and record a generation error. |
| UC-41 | Trainer exports evidence | Select runs → export manifests, CSV, plots and representative replays → show the destination. | On write failure, keep the original data and allow another destination. |
| UC-42 | Reviewer reproduces a result | Select a manifest → load saved board and checkpoint → replay the evaluation and compare traces. | Report the first differing turn and version information. Never rewrite the original record. |

### Feature-to-use-case index

| Requested feature | Use cases |
|---|---|
| Interactive environment and human play | UC-01–13 |
| Random maps | UC-04–05, UC-40 |
| AI training and training speed | UC-14–22 |
| Model saving, loading and recovery | UC-23–27 |
| Agent decision visualization and Q-value heatmaps | UC-28–31, UC-36 |
| Human versus AI | UC-32–35 |
| Q-Learning, SARSA and DQN comparison | UC-15–17, UC-37–42 |

## 7. Reinforcement learning design

### State, observation and policy

The environment is a finite-horizon Markov decision process. A position alone misses essential information. At (3,1), the same action can be safe or costly depending on time. Reaching E can mean success or a locked exit depending on inventory.

- **World state** — Immutable layout plus `(x, y, battery, core_mask, turns_used)`. The next pulse is determined by `(turns_used + 1) % 3 == 2`. Given this state and an action, the next state is determined. Random map creation happens at reset.
- **Action space** — Five fixed IDs. All remain selectable even near walls. Every controller sees the same movement rules.
- **Policy** — Choose an action from the current observation. No agent receives the solver's route, minimum turns or future rewards.
- **Objective** — Maximize expected discounted reward over the remaining turns. Start with discount `γ = 0.97`.
- **Terminal semantics** — Winning, battery failure and the 32-turn mission deadline are part of the task. All have zero future value. Pausing or reaching an external training budget does not create a mission failure.

**Tables.** For fixed-map training, store a sparse dictionary keyed by the five state variables, with five values per entry. Associate the whole table with its layout ID. A loose upper bound is `49 × 11 × 4 × 33 = 71,148` keys per layout, many unreachable. A new layout needs a new table or an explicitly separate namespace.

**DQN.** Encode seven 7 × 7 binary planes in order — robot, walls, remaining A, remaining B, charger, exit and pulse floor. Flatten these 343 values and append normalized battery, turns remaining and a three-element one-hot encoding of the next pulse phase. Total input is 348 floats. Use two 128-unit ReLU layers and five linear Q outputs. Original locations of collected cores behave like normal floor. Keep the same input convention for every checkpoint.

### Learning rules

Let `s` be the state before the move, `a` its action, `r` its immediate reward, `s′` its successor and `d` equal 1 at a mission terminal state or 0 otherwise. Each table update uses `Q(s,a) ← Q(s,a) + α × [target − Q(s,a)]`.

| Learner | Target | Implementation detail |
|---|---|---|
| Q-Learning | `r + γ(1−d) max_b Q(s′,b)` | Off-policy. The update assumes the best estimated next action even when the behavior policy explores. |
| SARSA | `r + γ(1−d) Q(s′,a′)` | On-policy. Sample the next action using the current behavior policy and actually execute it. Do not sample a second time. |
| DQN | `r + γ(1−d) max_b Q_target(s′,b)` | Train the online network's chosen output against a detached target. Use replay, a target network and Huber loss. |

**Worked update** — Suppose `Q(s,a) = 1.0`, `r = −0.1`, `α = 0.2` and `γ = 0.97`. The highest next value is 2.0 but the sampled next action has value 0.5. Q-Learning uses target 1.84 and updates to 1.168. SARSA uses target 0.385 and updates to 0.877. This is a useful live explanation of how identical experience can produce different updates.

### Starting configuration

These are defaults to pilot. Freeze settings before producing the final comparison.

```yaml
ruleset: station-v1
mission: relay-station
algorithm: q_learning
seed: 11
environment_steps: 150000
gamma: 0.97
epsilon:
  start: 1.0
  end: 0.05
  linear_decay_fraction: 0.75
tabular:
  alpha: 0.2
  initial_q: 0.0
dqn:
  hidden_units: [128, 128]
  optimizer: adam
  learning_rate: 0.0005
  replay_capacity: 30000
  warmup_steps: 1000
  batch_size: 64
  update_every_steps: 4
  target_copy_every_steps: 1000
  gradient_norm_limit: 10
evaluation_every_steps: 5000
checkpoint_every_steps: 25000
```

Validate positive budgets and frequencies, `0 ≤ epsilon_end ≤ epsilon_start ≤ 1`, a positive decay fraction at most 1, `0 < alpha ≤ 1` and `0 ≤ gamma ≤ 1`. The batch must fit the replay buffer. Reject invalid settings before creating a worker.

### Training loop

```text
Initialize or restore the agent, environment and independent random streams.
If starting a new episode, reset and choose the first behavior action.
While the interaction counter is below the budget:
    Apply the selected action exactly once.
    Calculate and log reward components, next state and terminal flag.
    If SARSA and still live, select the next behavior action now.
    Update the table or append to replay and perform a scheduled DQN update.
    Advance counters. Record the completed episode if terminal.
    Prepare the next state and next action, preserving SARSA's sampled action.
    At scheduled steps, evaluate a frozen copy in a separate environment.
    Publish summarized progress and honor pending pause, save or stop commands.
Save final model, metrics and run status.
```

For DQN, copy online weights into the target network at initialization. Sample uniform batches after warm-up. Compute next values without gradients, mask terminals, gather the output for each executed action and apply one optimizer step at each update interval. Record the optimization counter separately from environment steps.

**Exploration** — With probability epsilon, sample uniformly from all five actions. Otherwise choose a maximum-value action, breaking training ties randomly. During evaluation set epsilon to zero and break ties by the lowest action ID. For unseen table states, use an all-zero vector without inserting a row, count the lookup and mark the decision unknown. A missing map-specific artifact should already have been blocked by setup.

## 8. Training and decision visualization

### Training lab behavior

| Mode | User experience | Constraint |
|---|---|---|
| Slow | One transition per second with the full reward breakdown | Useful for explaining an update. |
| 1× | Five transitions per second | Render every displayed action. |
| 5× | Up to 25 transitions per second | Keep input responsive. |
| Max | Headless worker runs as fast as available hardware allows | Publish UI summaries at most five times per second. Preserve all training events needed for learning. |
| Pause | Freeze at the next coherent step boundary | Allow save, inspect, resume or stop. |

Keep speed separate from learning rate, discount and epsilon decay. Changing speed must not change the number of decisions, update schedule or random draws. Use training steps on the x-axis for all comparable learning curves.

Display the last 100 completed episodes' mean score and success fraction, episode count, step count, epsilon, charge failures, throughput, elapsed time and most recent frozen evaluation. DQN also shows loss and replay fill. For fewer than 100 episodes, show the actual denominator.

### Decision inspector

At each selected turn show the board **before** the action, five labeled action values, the greedy choice, behavior action, exploration branch, immediate reward breakdown, energy change and resulting inventory. Link to the next snapshot. Label Q-values as estimates of future discounted reward. They may be negative and are not probabilities.

- For a tabular update, show the selected value before and after, target, learning rate and temporal-difference error.
- For DQN, separate the current policy prediction from any sampled replay update. A mini-batch can contain earlier decisions. Never attach a batch loss to a specific live action as its reward.
- For a human move, show the actual outcome. Allow a frozen agent's suggestions only in practice or after a challenge.
- For old traces, store the five original values when recording. A later model can produce different predictions for the same state.

### Q-value heatmap

1. Pause at a state and freeze layout, battery, inventory, model revision and turn. Show those fixed variables above the board.
2. Substitute each traversable candidate position. Exclude impossible cells such as an uncollected core underneath the robot, or an already successful exit state. Label the overlay as hypothetical.
3. In Best mode, color by `max_a Q(s,a)` and draw an arrow for an argmax. Use a dot for Wait. In Action mode, color by one selected action's value.
4. Hatch unseen table keys. Mark DQN outputs as predictions and optionally overlay visit counts. Use a separate pattern for walls.
5. Show numerical legend, minimum and maximum, a neutral treatment for equal values and a distinct zero when the scale crosses zero. Lock the scale for side-by-side views.
6. Cache by model revision and frozen variables. Batch DQN inference over eligible cells and disable gradient tracking. A heatmap must never mutate a learner.

The heatmap answers “What would this model estimate from here under the selected conditions?” It does not show the probability of winning or guarantee reachability from the start.

## 9. Experiments and evaluation

### Feasibility check already performed

A small standalone simulation used the Relay Station rules, zero-initialized tables, the listed learning rate and discount, linear epsilon decay, random training ties and deterministic evaluation ties. The pilot used Python's seeded pseudorandom generator for action sampling. It checked the greedy route after 30,000, 75,000 and 150,000 training transitions.

| Algorithm | Seed 11 at 150k | Seed 22 at 150k | Seed 33 at 150k |
|---|---:|---:|---:|
| Q-Learning | Win, 18 turns | Win, 19 turns | Win, 18 turns |
| SARSA | Win, 19 turns | Win, 17 turns | Win, 15 turns |

All six greedy evaluations failed at 75,000 transitions. By 150,000 all six won on this one known map. The shortest route is 14 turns. This provides a concrete reason to keep a sufficiently long training budget and use saved checkpoints in class. It does not rank the algorithms. The pilot excluded DQN, alternate maps, the UI and the final training code. Repeat everything using the finished system before reporting project results.

### Main experiment — learning known maps

1. Use Relay Station and two distinct validated layouts, one Training and one Standard or Expert. Save the literal maps. Use separate development layouts for tuning. Treat Relay Station as a known demonstration map.
2. Start every algorithm from scratch on each map for seeds 11, 22 and 33. Train a separate policy per map and seed. Three algorithms × three maps × three seeds give **27 runs and 4,050,000 training transitions** at 150,000 each.
3. Use the same reward, actions, horizon, step budget, evaluation interval and exploration schedule. Record algorithm-specific settings. Keep evaluation outside the budget.
4. At step zero and every 5,000 steps, evaluate greedily from the standard start without updating. Use the final checkpoint for the main comparison. Plot earlier snapshots to show learning progress.
5. With deterministic dynamics and fixed tie breaking, one evaluation per checkpoint and trained policy suffices. Repeating the same trajectory 100 times would create a misleading sample size.
6. Compare paired outcomes by map and seed. Publish the nine final outcomes for each algorithm, the number of successes and the distribution of successful route lengths. Show failures in the denominator. If possible, expand to five training seeds.
7. Record hardware, elapsed training time, peak memory if measured and software versions. Equal interactions do not imply equal runtime. Time a 10,000-step trial of each agent before scheduling the complete batch.

### Reference controllers

- **Random** — Uniform actions. Run 30 independent recorded action seeds per layout. Report its average by layout before aggregating across maps.
- **Nearest-goal greedy** — Choose the nearest remaining core by Manhattan distance, then the exit. Pick a free neighbor minimizing distance, resolving ties by action ID. Wait if surrounded. It ignores future pulses and charging. State these limitations.
- **Breadth-first solver** — Compute minimum feasible turns using full transition rules. Use only as a path-length reference and map validator. A shortest solution may still take a pulse and receive a lower score.

### Metrics and interpretation

| Metric | Definition | Reporting rule |
|---|---|---|
| Success fraction | Successful final greedy evaluations divided by all scheduled completed evaluations at that checkpoint | Primary measure. Give counts and flag missing jobs separately. |
| Episode score | Sum of immediate rewards | Show all outcomes, including failures. |
| Discounted return | Sum of each reward multiplied by γ raised to its zero-based step index | Distinguish from displayed score. |
| Route gap | Actions taken minus shortest feasible actions | Successful runs only. Mark failure as unavailable. |
| Relative efficiency | Minimum feasible turns divided by actual turns | Successful runs only. 1 means shortest. |
| Reliability | Variation in results across training seeds | Show individual points and range for small samples. |
| Learning speed | First checkpoint with three consecutive successful evaluations, identified by the third checkpoint | Mark never reached if absent. |
| Risk | Pulse hits, bumps, energy failures and timeouts | Report separate counts and denominators. |
| Compute cost | Wall time and transitions per second | Record machine, device and whether rendering was enabled. |

**Required charts** — Frozen success versus training steps, training score versus steps, final route gaps by map and algorithm, and terminal outcome counts. Show which data come from exploratory training and which come from frozen evaluation. Keep a results table with columns for run ID, agent, map ID, seed, steps, outcome, score, turns, route gap, pulse hits and runtime.

**Optional transfer experiment** — Train a separate DQN on a pool of 30 distinct layouts, use 5 separate validation layouts for selection and reserve 20 unseen layouts for one final test. Deduplicate by board content. Compare with greedy and random controllers on identical test layouts. Report a known-map table as unsupported on unseen layouts. If comparing transfer across all three learners, first design a shared map-independent feature representation and label it as a new experiment.

**Interpretation discipline** — Do not promise that DQN wins. If no agent solves an expert board, report that outcome. Inspect its shortest solution, first-core frequency, charger visits and first success during training. Tune only on development boards, record the change and rerun the affected comparison fairly.

## 10. Software architecture

### Recommended stack

| Component | Choice | Reason |
|---|---|---|
| Runtime | Python 3.11 in a virtual environment | One language across game logic, training and evaluation. |
| Desktop UI | pygame-ce | Draw a board, handle keyboard input and animate two synchronized games in one local window. |
| Environment | Pure Python transition function with a Gymnasium adapter | Run the same rules in interactive, training and test contexts. |
| Tables and arrays | NumPy | Efficient value vectors and numerical batch handling. |
| Deep RL | PyTorch | Implement the online network, target network, replay updates and CPU inference. |
| Background work | Python multiprocessing with spawn | Keep the UI responsive while training or validating a map. |
| Data | SQLite, JSON, JSON Lines and NPZ | Local run index, readable manifests, trace records and numeric arrays. |
| Charts and evidence | In-game line charts plus Matplotlib for exported figures | Keep live displays responsive and generate readable report plots. |
| Quality | pytest, optional Ruff and a locked dependency list | Automate rule and learning checks and reproduce the demo environment. |

The desktop design runs locally without a web server, paid hosting or a network connection after setup. Use CPU as the default demonstration device. Benchmark DQN training before deciding whether to use a GPU.

### Dependencies and ownership

```mermaid
flowchart TD
    UI["Game window"] --> Session["Session controller"]
    Session --> Rules["Game rules"]
    Session --> Policy["Frozen policy"]
    Session --> Jobs["Job queue"]
    Jobs --> Worker["Training worker"]
    Worker --> Rules
    Worker --> Learners["RL agents"]
    Worker --> Store["Run files"]
    Store --> Review["Replay and comparison"]
    Review --> UI
```

The main process owns input, rendering, displayed sessions and the SQLite index. The worker owns one live training environment, learner, replay buffer and job directory at a time. It publishes progress and committed artifact paths. The UI loads frozen copies. It never reads a network halfway through an update.

### Proposed repository

```text
GameMind/
  README.md
  requirements.in
  requirements.lock
  configs/
    default.yaml
    benchmark.yaml
  maps/
    relay_station.json
    benchmark_manifest.json
  gamemind/
    __main__.py
    domain/
      state.py            # Layout, state, actions and outcomes
      rules.py            # Pure transition and reward accounting
      generator.py        # Seeded candidates
      solver.py           # Reachability and shortest paths
      environment.py      # reset, step and observation adapter
    agents/
      base.py
      baselines.py
      tabular.py          # Q-Learning and SARSA
      dqn.py
      replay_buffer.py
      encoders.py
    training/
      runner.py
      worker.py
      evaluation.py
      benchmark.py
    app/
      sessions.py
      screens.py
      board.py
      controls.py
      heatmap.py
      charts.py
    storage/
      registry.py
      checkpoints.py
      traces.py
      export.py
  tests/
    test_rules.py
    test_maps.py
    test_agents.py
    test_challenge.py
    test_storage.py
    test_benchmark.py
  assets/
  docs/
  runs/                    # Generated locally
```

### Interfaces to agree on before splitting work

| Contract | Responsibility |
|---|---|
| `initial_state(layout) → State` | Produce a clean reset without shared mutable data. |
| `transition(layout, state, action) → StepResult` | Return next state, score in tenths, outcome and ordered event list. Pure and repeatable. |
| `env.reset(seed, options) → observation, info` | Load or generate a map and expose the starting observation and map ID. |
| `env.step(action) → observation, reward, terminated, truncated, info` | Convert score tenths to reward, expose outcome and events. In-game deadline is terminal. |
| `solve(layout) → actions or None` | Validate with the same transition logic and reconstruct a shortest route. |
| `agent.values(observation) → five floats` | Read values without changing tables, replay memory or model parameters. |
| `agent.choose(observation, epsilon, rng) → Decision` | Return action ID, predicted values, greedy alternatives and whether exploration was sampled. |
| `agent.learn(transition, next_action=None) → diagnostics` | Update one learner. SARSA requires a next action for nonterminal transitions. |
| `evaluate(policy, layout) → EpisodeResult` | Run frozen inference in a separate environment. |
| `save_snapshot(run, kind) → artifact_id` | Commit a validated inference export or full training checkpoint. |
| `load_snapshot(artifact_id, purpose) → validated artifact` | Verify format, dimensions, actions and rules before replacing live state. |

**Worker messages** — UI sends `start`, `pause`, `resume`, `set_speed`, `save` and `stop` with a job ID. The worker sends `started`, `progress`, `paused`, `saved`, `completed` or `error`. Include a monotonically increasing step count. Drop obsolete progress messages, preserve acknowledgments and ignore events from a previous job. Use an entry-point guard for spawned workers and shut them down cooperatively.

### Setup and launch contract

These are commands the team should make functional in the repository. This document is a plan. It does not install or ship the application.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m gamemind
.\.venv\Scripts\python.exe -m gamemind train --config configs/default.yaml
.\.venv\Scripts\python.exe -m gamemind benchmark --config configs/benchmark.yaml
```

For macOS or Linux create the environment with `python3.11 -m venv .venv` and use `.venv/bin/python`. Start the dependency input list with `pygame-ce`, `gymnasium`, `numpy`, `torch`, `PyYAML`, `matplotlib` and `pytest`. Resolve and freeze versions after a clean installation on the target laptop. Use a separate lock file if the GPU environment differs. Keep a launcher script for the classroom machine and rehearse offline.

## 11. Storage and recovery

### Records

| Record | Fields to preserve |
|---|---|
| Mission | Layout ID, seven rows, seed, difficulty, generator version, ruleset and shortest feasible turns. |
| Run | ID, algorithm, layout ID or pool ID, full configuration, seed, code revision, device, start and end time, step count and status. |
| Episode | Run ID, episode number, training or evaluation flag, completed steps, raw score, discounted return, pickups, hits, bumps, recharges, final battery and outcome. |
| Artifact | ID, parent run ID, kind, step, format version, encoder version, action order, map scope, relative path and validation status. |
| Trace | Initial state, immutable map reference, model revision, ordered actions, before and after states, event rewards, sampled branch and available Q-values. |
| Match | Human and agent trace IDs, ranking fields, winner, practice flag and model revision. |

Use a directory per run. Write a manifest at creation, append compact episode records during training and retain complete traces for evaluations, selected episodes, first success and saved matches. Avoid storing a full neural checkpoint or full observation vector at every turn.

### Inference export versus resumable checkpoint

| Data | Play or watch | Resume training |
|---|---|---|
| Rules, layout scope, encoder, action order and model metadata | Required | Required |
| Table keys and values or online network parameters | Required | Required |
| Counters, schedules, random generator states and current environment | No | Required |
| Current episode totals and already selected next action | No | Required at mid-episode saves |
| DQN target network, optimizer, replay contents and write cursor | No | Required for DQN |
| Last committed metric position and training configuration | Summary | Required |

Use numeric arrays for tables and named network parameters with a declared architecture. Keep parameter shapes and data types in the manifest. Avoid loading arbitrary executable objects from external files. For resumption, use locally generated checkpoints. Validate dimensions, map identity, allowed format, supported action order, finite values and file presence.

**Save sequence** — Write a temporary revision, validate it, close files, rename into its final location on the same filesystem, then update the index. Keep the last good checkpoint until the new one is readable. Offer a manual snapshot before closing a live run. On recovery, branch from the committed step so later partial logs cannot be double-counted.

**Space management** — Keep the latest two full checkpoints and the final inference artifact for each run by default. Store lightweight evaluation traces for earlier checkpoints. Preserve manually pinned snapshots. Estimate available disk space before starting a batch, especially with DQN replay buffers.

**Reproducibility** — Record separate seeds for map generation, action sampling, network initialization and replay sampling. Save RNG states, including the active device when applicable. Aim for identical CPU traces under the same software and hardware setup. Record any observed numerical differences across devices.

## 12. Testing and acceptance

### Automated checks

| Test | Procedure | Expected result |
|---|---|---|
| T01 · Reset and replay | Run all five Relay Station fixtures from Section 3 twice. | Positions, scores, outcomes and inventories match exactly. |
| T02 · Terminal order | Construct final steps into E with both cores, one charge and turn 31. Repeat without both cores. | First wins at zero battery on turn 32. Second receives exactly one energy failure. |
| T03 · Hazard timing | Enter, wait on and leave a pulse tile around turns 2 and 5. | Extra cost only on active turns ending on P. |
| T04 · Charging | Enter C with one charge, wait there, then leave and re-enter. | Charge sequence is 10, 9, 8, 10. |
| T05 · No score farming | Revisit a core, traverse C repeatedly and reach E early. | No duplicate pickup, recharge reward or premature win. |
| T06 · Deadline | Start at turn 31 with enough charge away from E and Wait. | Terminal timeout, score change −6.1 and no next-state bootstrap. |
| T07 · Map validation | Test 100 seeds per preset plus an enclosed exit. Replay every solver solution. | Accepted boards win within limits, rejection and fallback counts are logged, sealed board rejected. |
| T08 · Table update | Feed the worked example from Section 7 to each learner. | Q-Learning returns 1.168 and SARSA returns 0.877 within tolerance. |
| T09 · SARSA behavior | Force a non-greedy next action and capture the next executed action. | Update and execution use the same sampled action. |
| T10 · DQN | Pass a batch of 64 observations, including terminal transitions. | Output shape (64, 5), finite loss, terminal target equals immediate reward and target parameters remain unchanged until sync. |
| T11 · Frozen evaluation | Compare model, training RNG and table size before and after evaluation and heatmap generation. | Training data and model remain unchanged. |
| T12 · Resume | Compare uninterrupted and save/resume CPU runs with matched seeds, including a pending SARSA action. | Next actions and counters agree under the same deterministic setup. Record any numerical deviation. |
| T13 · Incompatible artifact | Try a wrong map, reversed action order, incomplete snapshot and malformed data. | Clear error, existing model preserved and training still usable. |
| T14 · Race fairness | Run two identical scripted policies on the same board, then finish one early. | First match draws. Completed boards freeze while others continue. |
| T15 · Speed control | Compare fixed-seed tabular training in slow and Max modes over a small equal budget. | Same learned values and transitions. Only wall time differs. |
| T16 · Job recovery | Cancel a batch after one job, restart and retry missing jobs. | Completed work remains intact. No duplicate completed result. |
| T17 · Export | Recompute chart metrics from exported raw records. | Counts, denominators, route gaps and success fractions match the UI. |
| T18 · Input handling | Send key repeat, a paused click and an out-of-range action ID. | No accidental extra turns or silent mutation. |

### Manual release checks

- [ ] Launch on the demonstration computer with networking disabled after installation.
- [ ] Complete the tutorial, a random mission and a replay using only visible controls.
- [ ] Confirm text is readable at the minimum window size. A grayscale screenshot still distinguishes hazards, cores, charger and exit.
- [ ] Train each algorithm, pause, change speed and save. Restart the application and load all three policies.
- [ ] Finish a challenge with each possible winner and a draw. Verify that model hints are hidden until the result.
- [ ] Open a frozen snapshot, inspect all five Q-values and confirm the map legend distinguishes unseen cells.
- [ ] Close and reopen a saved comparison. Export the report data and check it in a separate viewer.
- [ ] Ask a teammate unfamiliar with the implementation to reproduce the demo using only the README.

**Definition of done** — All ten requested features have a working user path. Each of the 42 use cases has an owner and a recorded pass, failure or documented limitation. Required test failures are fixed before declaring the corresponding feature complete. Report actual algorithm outcomes even when one learner performs poorly. A convincing system can explain failures as well as wins.

## 13. Team plan and milestones

### Suggested three-person split

| Contributor | Primary ownership | Integration deliverable |
|---|---|---|
| A · Game and simulation | Rules, map fixtures, generator, solver, environment adapter and gameplay tests | A deterministic environment, validated map set and test cases. |
| B · Reinforcement learning | Q-Learning, SARSA, DQN, encoders, exploration, training loop and experiments | Frozen policies, run manifests, training curves and reproducible comparisons. |
| C · Application and evidence | UI, controller, queues, model library, challenge, inspector, replays and exports | A runnable desktop build and a repeatable presentation flow. |

A and C pair on the playable board. B and C pair on checkpoint compatibility, the worker and heatmaps. A and B verify that the solver and learner receive the intended information. Everyone contributes tests, report sections and a demo explanation. For one developer, follow the milestone order and omit optional extensions.

### Six-week schedule

| Week | Work | Exit condition |
|---|---|---|
| 1 · Rules | Freeze action IDs and data contracts. Implement the fixture, transition, breadth-first solver and basic renderer. | A human completes Relay Station in 14 moves with score 16.6. |
| 2 · Play and learn | Add controls, restarts, random maps, baseline controllers, Q-Learning and first worker messages. | A saved table can be watched from a fresh application launch. |
| 3 · Compete | Add SARSA, paired boards, scoring, pause/resume, replay traces and the model library. | Human versus AI and side-by-side replays work on the same mission. |
| 4 · Deep RL | Implement the DQN encoder, replay, target sync, checkpointing and heatmap. Time a short pilot. | All three agents produce five interpretable outputs and reload successfully. |
| 5 · Evaluate | Freeze protocol, run the benchmark, export charts, inspect failures and complete recovery tests. | Every planned job has a result or an explicit failure reason. Metrics match raw data. |
| 6 · Deliver | Fix integration defects, prepare README and report, verify offline launch and rehearse. | A teammate can run, explain and reproduce the prepared demonstration. |

### First working session

1. Create the repository and define `Action`, `Layout`, `State`, `StepResult` and `Outcome` together.
2. Enter the seven fixture rows exactly. Implement `transition` and the five example tests before adding the GUI.
3. Create a minimal window that draws one snapshot and accepts one action per key press.
4. Implement a random policy against the same environment. Log one episode and replay it.
5. Commit the working slice. Split into game generation, learning and interface tasks only after the shared example passes.

### Risks and fallback decisions

| Risk | Early warning | Response |
|---|---|---|
| Rare successes | Training reaches the first core but almost never returns to C. | Run longer on the known fixture, inspect energy failures and practice on simple boards. Keep any curriculum separate from the main comparison. |
| Table sparsity | Many unseen keys on new layouts. | Keep map-specific tables, show coverage and make transfer a separate study. |
| Unstable DQN | Non-finite loss or growing value magnitude. | Check terminal masks, normalization, detached targets, optimizer rate and gradient clipping. |
| Slow batch | Measured pilot projects longer runtime than available. | Use headless execution and schedule earlier. If needed, reduce map count or budget equally and disclose the revised design. Retain all three algorithms. |
| UI freezes | Inputs stall during training or generation. | Move work out of the UI process and coalesce visual updates. |
| Demo dependency fails | A new install cannot load models or connect to a service. | Keep a tested local environment, saved policies, the fixture and recorded replays. Label prerecorded material clearly. |
| Scope expands | New game mechanics change observation dimensions late. | Freeze station-v1. Put changes in a future ruleset. |

## 14. Demo, report and submission

### Five-minute live demonstration

| Time | Action | Point to explain |
|---|---|---|
| 0:00–0:40 | Show the mission, collect A and follow the tempting shortcut. | A short route can fail because of a delayed battery cost. |
| 0:40–1:20 | Reset. Open a saved successful policy and pause after collecting A. | The state includes battery, inventory and time. |
| 1:20–2:05 | Inspect the five values and toggle the heatmap. | A Q-value estimates discounted future reward for an action. |
| 2:05–2:45 | Run a short live training segment, change speed and display epsilon. | Exploration and playback speed are independent. Show the longer saved training history separately. |
| 2:45–3:45 | Let the professor challenge the frozen AI. | Both boards use the same rules and independent resources. |
| 3:45–4:35 | Compare the three algorithms and the shortest-path reference. | Explain the different update targets and show measured results across seeds. |
| 4:35–5:00 | Generate a random map and show compatibility handling. | Explain the difference between solving a familiar map and generalizing to a new one. |

If time is cut to two minutes, show the failed shortcut, replay a learned solution, inspect the decision after A and finish with the comparison chart.

### Report outline

1. **Abstract and question** — Explain the delayed reward problem and the main comparison.
2. **Game design** — Document the board, energy, pulse timing, rewards and terminal conditions with one worked episode.
3. **Theory** — Define the MDP, exploration, Bellman targets, on-policy and off-policy learning, replay and target networks.
4. **System design** — Include the architecture, screens, data contracts, training process and recovery strategy.
5. **Method** — State map selection, seeds, hyperparameters, interaction budgets, hardware, baselines and metrics.
6. **Results** — Present measured charts, per-seed outcomes, short successful and failed traces, runtime and failure cases.
7. **Discussion** — Separate observed behavior from hypotheses. Address deterministic maps, sample size, representation differences and the limits of transfer.
8. **Conclusion and contributions** — Answer the research question, attribute team work and identify realistic extensions.
9. **References and appendix** — Cite the lecture pages in Section 1, any external sources actually used, the frozen configuration and reproducibility instructions.

### Questions to prepare for

- **Why reinforcement learning?** There is no labeled best move at each step. The robot learns from consequences that may occur several turns later.
- **Why include time?** The next pulse and remaining opportunity to finish depend on the turn. Two visually identical positions can require different actions.
- **Why can SARSA and Q-Learning behave differently?** SARSA's target includes the action selected by its behavior policy. Q-Learning uses the largest estimated next value.
- **Why include DQN on a small board?** It lets the team compare a neural approximation against explicit tables and study the computational cost. Its advantage must be measured.
- **Why use a solver at all?** It filters impossible maps and provides a minimum path length. Learned controllers never receive the answer.
- **How do you know the AI learned?** Show the saved training configuration, initial and later frozen evaluations, the same starting map, baseline behavior and full decision traces.

### Submission checklist

- [ ] Complete source repository with installation steps, locked dependencies, controls and launch commands.
- [ ] Working offline game with Play, Train, Watch, Challenge, Compare and Models.
- [ ] Map fixtures, validated random generation, benchmark layouts and ruleset version.
- [ ] Three reloadable policies for the demonstration map and at least one verified full resume checkpoint.
- [ ] Experiment manifest, training logs, evaluation records, plots, exported results and representative replays.
- [ ] Automated test results, manual acceptance record and known limitations.
- [ ] Written report, presentation, contribution summary and a short backup recording if desired.

**Build the first mission before anything else.** When a human, the solver and a replay all agree on the same 14-turn route, the team has a trustworthy environment for training and comparison.

## Appendix A. Reproduce the first-level pilot

Copy the following block into `pilot.py` and run `python pilot.py`. It uses only the Python standard library. It checks the route length, simulates the five examples and runs the two tabular learners. A dot inside an action string means Wait. A dot on the board means ordinary floor.

For reproducibility, this compact pilot uses a single seeded stream per training run, including a random draw at each greedy evaluation action. The evaluation action itself is always deterministic. Evaluation lookups can create zero-valued rows in the pilot. In the course implementation, use isolated evaluation as specified in Section 7. This separation can change exact learning trajectories. Do not mix these pilot numbers into the final benchmark.

```python
from collections import defaultdict, deque
from random import Random

BOARD = (
    "...#...",
    ".A.P.B.",
    "#.#.#.#",
    "S..C..E",
    ".#...#.",
    "...P...",
    "..#.#..",
)
ACTIONS = "NESW."
DELTAS = ((0, -1), (1, 0), (0, 1), (-1, 0), (0, 0))
START = (0, 3, 10, 0, 0)


def step(state, action):
    x, y, energy, mask, turn = state
    turn += 1
    energy -= 1
    points = -1  # Integer tenths
    dx, dy = DELTAS[action]
    nx, ny = x + dx, y + dy
    if 0 <= nx < 7 and 0 <= ny < 7 and BOARD[ny][nx] != "#":
        x, y = nx, ny
    else:
        points -= 4

    tile = BOARD[y][x]
    if tile == "P" and turn % 3 == 2:
        energy = max(0, energy - 3)
        points -= 10
    if tile == "C" and (x, y) != state[:2]:
        energy = 10
    bit = {"A": 1, "B": 2}.get(tile, 0)
    if bit and not (mask & bit):
        mask |= bit
        points += 30

    outcome = ""
    if tile == "E" and mask == 3:
        outcome = "win"
    elif energy == 0:
        outcome = "empty"
    elif turn == 32:
        outcome = "timeout"
    points += 120 if outcome == "win" else -60 if outcome else 0
    return (x, y, energy, mask, turn), points, outcome


def shortest():
    queue = deque([(START, "")])
    seen = {START}
    while queue:
        state, path = queue.popleft()
        for action, letter in enumerate(ACTIONS):
            other, _, outcome = step(state, action)
            if outcome == "win":
                return path + letter
            if not outcome and other not in seen:
                seen.add(other)
                queue.append((other, path + letter))
    raise ValueError("Unsolvable map")


def check_examples():
    assert len(shortest()) == 14
    examples = [
        ("ENNSSEEEENNSSE", "win", 166),
        ("ENNEEEE", "empty", -17),
        ("ENNEESSEENNSSE", "win", 156),
        ("EEEEEE", "", -6),
        ("WWWWWWWWWW", "empty", -110),
    ]
    for path, expected, expected_points in examples:
        state, total, result = START, 0, ""
        for letter in path:
            assert not result
            state, points, result = step(state, ACTIONS.index(letter))
            total += points
        assert (result, total) == (expected, expected_points)
    print("Five examples passed. Minimum winning length is 14.")


def train(algorithm, seed):
    rng = Random(seed)
    q = defaultdict(lambda: [0.0] * 5)

    def choose(state, epsilon):
        if rng.random() < epsilon:
            return rng.randrange(5)
        values = q[state]
        best = max(values)
        if epsilon == 0:
            return values.index(best)
        return rng.choice([i for i, value in enumerate(values) if value == best])

    def evaluate():
        state, path = START, ""
        for _ in range(32):
            action = choose(state, 0)
            path += ACTIONS[action]
            state, _, result = step(state, action)
            if result:
                return result, path

    budget = 150_000
    state, action = START, choose(START, 1)
    for i in range(budget):
        epsilon = max(0.05, 1 - 0.95 * i / (0.75 * budget))
        other, points, result = step(state, action)
        next_action = None if result else choose(other, epsilon)
        target = points / 10
        if not result:
            future = q[other][next_action] if algorithm == "sarsa" else max(q[other])
            target += 0.97 * future
        q[state][action] += 0.2 * (target - q[state][action])
        if result:
            state, action = START, choose(START, epsilon)
        else:
            state, action = other, next_action
        if i + 1 in (30_000, 75_000, 150_000):
            status, path = evaluate()
            print(algorithm, seed, i + 1, status, len(path), path)


if __name__ == "__main__":
    check_examples()
    for algorithm in ("q_learning", "sarsa"):
        for seed in (11, 22, 33):
            train(algorithm, seed)
```

