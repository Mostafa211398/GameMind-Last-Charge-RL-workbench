# GameMind: Last Charge — Use Case & Acceptance Verification Record

This document records ownership, implementation coverage, and automated/manual verification status for all **42 use cases (`UC-01`–`UC-42`)** and **18 automated tests (`T01`–`T18`)** specified in `GameMind_Complete_Project_Plan.md`.

## Automated Test Suite Verification (`T01`–`T18`)

| Test ID | Test File & Function | Status | Notes |
|---|---|---|---|
| T01 | `tests/test_rules.py::test_t01_reset_and_replay_all_five_relay_station_fixtures` | PASS | Verifies all 5 Relay Station fixtures twice + intermediate Table 3 checkpoints + 14-turn BFS optimum. |
| T02 | `tests/test_rules.py::test_t02_terminal_order_win_over_battery_and_battery_over_deadline` | PASS | Verifies Win → Battery → Deadline precedence and single failure penalty. |
| T03 | `tests/test_rules.py::test_t03_hazard_pulse_timing` | PASS | Verifies active pulses only on turns 2, 5, 8... when ending on `P`. |
| T04 | `tests/test_rules.py::test_t04_charging_rules_and_no_wait_or_bump_refill` | PASS | Verifies battery sequence `10, 9, 8, 10` and no refill on wait/bump. |
| T05 | `tests/test_rules.py::test_t05_no_score_farming` | PASS | Verifies no duplicate core pickup, no charger reward, no premature exit win. |
| T06 | `tests/test_rules.py::test_t06_deadline_terminal_and_gym_adapter` | PASS | Verifies turn 32 timeout (`-6.1`), `terminated=True, truncated=False` in `GameMindEnv`. |
| T07 | `tests/test_maps.py::test_t07_map_validation_100_seeds_per_preset_and_sealed_exit` | PASS | Validates 100 seeds × 3 presets (`Training`, `Standard`, `Expert`), mandatory recharge on Expert, and enclosed-exit rejection. |
| T08 | `tests/test_agents.py::test_t08_worked_bellman_updates_for_q_learning_and_sarsa` | PASS | Matches Section 7 worked example exactly (`1.168` Q-Learning, `0.877` SARSA). |
| T09 | `tests/test_agents.py::test_t09_sarsa_executes_exact_sampled_non_greedy_next_action` | PASS | Forces exploratory non-greedy next action and verifies SARSA update + execution agreement. |
| T10 | `tests/test_agents.py::test_t10_dqn_batch_shapes_terminal_masking_and_target_sync` | PASS | Verifies `(64, 5)` output, finite Huber loss, terminal masking, and target isolation until sync. |
| T11 | `tests/test_agents.py::test_t11_frozen_evaluation_and_heatmap_never_mutate_learners` | PASS | Confirms zero mutation of Q-table, DQN weights, and RNG during evaluation and heatmap generation. |
| T12 | `tests/test_storage.py::test_t12_exact_cpu_save_and_resume_determinism` | PASS | Bit-for-bit identical CPU resume for Q-Learning, SARSA (mid-episode pending action), and DQN. |
| T13 | `tests/test_storage.py::test_t13_incompatible_corrupt_and_mismatched_artifacts` | PASS | Rejects wrong map, reversed action order, missing files, malformed JSON, and inference resume. |
| T14 | `tests/test_challenge.py::test_t14_challenge_race_fairness_draw_and_early_finish_freeze` | PASS | Verifies exact draw, independent boards, early-finish freeze, hints locked until finish, practice rematch. |
| T15 | `tests/test_benchmark.py::test_t15_speed_control_preserves_exact_learning_trajectory` | PASS | Verifies `5x` vs `Max` speed produces identical learned Q-table and transitions. |
| T16 | `tests/test_benchmark.py::test_t16_and_t17_benchmark_recovery_and_export_consistency` | PASS | Cancels batch after 1 job and resumes without duplicating completed jobs. |
| T17 | `tests/test_benchmark.py::test_t16_and_t17_benchmark_recovery_and_export_consistency` | PASS | Recomputes success fractions, denominators, and scores from raw CSVs matching UI summary. |
| T18 | `tests/test_challenge.py::test_t18_input_handling_paused_and_invalid_action_ids` + `tests/test_api.py` | PASS | Verifies paused input guard, out-of-range/boolean action rejection, browser `e.repeat` & text-focus suppression. |
| API | `tests/test_api.py::test_api_bootstrap_play_tutorial_maps_models_heatmap_challenge_and_ws` | PASS | End-to-end FastAPI REST + WebSocket training stream verification across all Next.js UI endpoints. |

## Use Case Coverage Matrix (`UC-01`–`UC-42`)

All 42 use cases operate end-to-end across the Next.js 15 Mission Control UI (`web/src/app/`) backed by the local FastAPI + WebSocket engine (`gamemind/api/server.py`, `gamemind/api/state.py`).

| ID | Feature Flow | Implementing Modules | Status |
|---|---|---|---|
| UC-01 | Open app, init storage or degrade to temporary mode | `gamemind/storage/registry.py`, `gamemind/app/screens.py` | Pass |
| UC-02 | How to Play interactive tutorial with skip | `gamemind/app/sessions.py::TutorialSession`, `screens.py` | Pass |
| UC-03 | Select built-in Relay Station map & preview | `maps/relay_station.json`, `screens.py::_draw_setup` | Pass |
| UC-04 | Generate validated random map or labeled fallback | `gamemind/domain/generator.py`, `screens.py::_generate_from_setup` | Pass |
| UC-05 | Recreate map by seed or saved layout; reject malformed seed | `gamemind/domain/generator.py`, `registry.py`, `screens.py` | Pass |
| UC-06 | Move with bump handling and reward accounting | `gamemind/domain/rules.py`, `sessions.py::PlaySession` | Pass |
| UC-07 | Wait for electrical pulse with countdown forecast | `gamemind/domain/rules.py`, `board.py` | Pass |
| UC-08 | Auto-pickup Cores A & B with no duplicate points | `gamemind/domain/rules.py`, `board.py` | Pass |
| UC-09 | Charger refill on entry (including last charge), no wait/bump refill | `gamemind/domain/rules.py` | Pass |
| UC-10 | Extract at unlocked Exit E; locked Exit shows missing cores | `gamemind/domain/rules.py`, `board.py` | Pass |
| UC-11 | Single terminal failure reason (Win → Battery → Deadline) | `gamemind/domain/rules.py`, `screens.py::_draw_results` | Pass |
| UC-12 | Pause, resume unchanged, restart or confirm abandon | `sessions.py::PlaySession`, `screens.py`, `controls.py::ModalDialog` | Pass |
| UC-13 | Accessibility settings (reduced motion, high contrast, hints) + safe fallback | `registry.py::UserSettings`, `screens.py::_draw_settings_overlay` | Pass |
| UC-14 | Validate training config before creating worker | `runner.py::TrainingConfig.validate`, `screens.py::_start_training` | Pass |
| UC-15 | Train Q-Learning with off-policy max target | `agents/tabular.py::QLearningAgent`, `runner.py` | Pass |
| UC-16 | Train SARSA with on-policy sampled next action | `agents/tabular.py::SARSAAgent`, `runner.py` | Pass |
| UC-17 | Train DQN with replay, target sync, Huber loss, CPU fallback, NaN guard | `agents/dqn.py::DQNAgent`, `replay_buffer.py`, `runner.py` | Pass |
| UC-18 | Live training speed control (`Slow`, `1x`, `5x`, `Max`) decoupled from learning | `runner.py`, `worker.py` | Pass |
| UC-19 | Pause & resume training at coherent step boundaries | `runner.py`, `worker.py` | Pass |
| UC-20 | Live Training Lab charts, epsilon, denominators, throughput | `screens.py::_draw_train`, `charts.py` | Pass |
| UC-21 | Stop run cleanly and commit resumable checkpoint | `runner.py`, `worker.py` | Pass |
| UC-22 | Complete budget, frozen eval, final export, exclude incomplete episode | `runner.py` | Pass |
| UC-23 | Atomic validated save of inference export or full checkpoint | `storage/checkpoints.py::save_snapshot` | Pass |
| UC-24 | Load compatible frozen policy with conflict explanations | `storage/checkpoints.py::load_snapshot`, `screens.py` | Pass |
| UC-25 | Exact training resume from full checkpoint (blocks inference-only resume) | `storage/checkpoints.py`, `runner.py` | Pass |
| UC-26 | Filter, rename, pin, and safely remove models preserving metrics | `registry.py`, `screens.py::_draw_models` | Pass |
| UC-27 | Startup detection of unfinished runs and checkpoint recovery modal | `registry.py::list_unfinished_runs`, `screens.py` | Pass |
| UC-28 | Watch frozen greedy policy on compatible map | `sessions.py::WatchSession`, `screens.py::_draw_watch` | Pass |
| UC-29 | Step through decisions one turn at a time while paused | `sessions.py::WatchSession`, `screens.py::_draw_watch` | Pass |
| UC-30 | Inspect greedy choice vs exploration branch & epsilon | `charts.py::draw_q_value_bars`, `screens.py::_draw_watch` | Pass |
| UC-31 | Frozen hypothetical Q-value heatmap with unseen hatching & legend | `app/heatmap.py`, `app/board.py` | Pass |
| UC-32 | Human vs AI lockstep challenge with compatibility check & ranking | `sessions.py::ChallengeSession`, `traces.py::determine_challenge_winner` | Pass |
| UC-33 | Freeze completed board while other player continues / skip AI turns | `sessions.py::ChallengeSession`, `screens.py::_draw_challenge` | Pass |
| UC-34 | Post-match paired replay review holding shorter trace at final frame | `screens.py::_draw_challenge` | Pass |
| UC-35 | Rematch on same map/model labeled as practice | `sessions.py::ChallengeSession.rematch` | Pass |
| UC-36 | Replay saved trace with ruleset verification warning | `traces.py::verify_trace_replay`, `sessions.py::WatchSession` | Pass |
| UC-37 | Launch multi-algorithm comparison batch with partial-failure recovery | `training/benchmark.py`, `registry.py::batch_jobs` | Pass |
| UC-38 | Evaluate frozen checkpoint without mutating table; log unseen lookups | `training/evaluation.py::evaluate_policy` | Pass |
| UC-39 | Compare learners aligned by interaction count with seed spread | `storage/export.py`, `screens.py::_draw_compare` | Pass |
| UC-40 | Compare against Random (30 seeds), GreedyNearest, and BFS solver | `training/evaluation.py::evaluate_baselines`, `agents/baselines.py` | Pass |
| UC-41 | Export manifests, CSVs, Matplotlib PNG plots, and representative replays | `storage/export.py::export_evidence` | Pass |
| UC-42 | Reproduce saved evaluation trace and report first differing turn on mismatch | `storage/traces.py::verify_trace_replay`, `gamemind eval` CLI | Pass |
