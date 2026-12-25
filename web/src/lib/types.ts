export type ActionId = 0 | 1 | 2 | 3 | 4;
export const ACTION_LABELS = ["North", "East", "South", "West", "Wait"] as const;
export const ACTION_SHORT = ["N", "E", "S", "W", "·"] as const;

export interface LayoutData {
  layout_id: string;
  name: string;
  ruleset: string;
  difficulty: string;
  seed: number | null;
  generator_version: string;
  attempt_number: number;
  is_fallback: boolean;
  min_turns: number | null;
  description: string;
  content_hash: string;
  rows: string[];
  is_builtin?: boolean;
}

export interface StateData {
  x: number;
  y: number;
  battery: number;
  core_mask: number;
  turns_used: number;
}

export interface StepEventData {
  kind: string;
  reward_tenths: number;
  reward: number;
  message: string;
}

export interface StepResultData {
  prev_state: StateData;
  action: ActionId;
  action_label: string;
  next_state: StateData;
  reward_tenths: number;
  reward: number;
  outcome: string;
  events: StepEventData[];
  bumped: boolean;
  pulse_hit: boolean;
  recharged: boolean;
  picked_core: string | null;
}

export interface TraceStepData {
  turn: number;
  prev_state: StateData;
  action: ActionId;
  action_label: string;
  next_state: StateData;
  reward_tenths: number;
  reward: number;
  outcome: string;
  events: StepEventData[];
  q_values: number[] | null;
  greedy_actions: number[] | null;
  explored: boolean | null;
  epsilon: number | null;
  is_unknown_state: boolean;
  td_update: {
    q_before: number;
    q_after: number;
    target: number;
    td_error: number;
    alpha: number;
  } | null;
}

export interface EpisodeTraceData {
  trace_id: string;
  ruleset: string;
  layout: LayoutData;
  initial_state: StateData;
  controller_name: string;
  model_revision: string;
  gamma: number;
  total_score_tenths: number;
  total_score: number;
  discounted_return: number;
  outcome: string;
  metadata: Record<string, unknown>;
  steps: TraceStepData[];
}

export interface ReplayVerificationData {
  matches: boolean;
  ruleset_mismatch: boolean;
  first_diff_turn: number | null;
  message: string;
}

export interface HeatmapData {
  layout_id: string;
  model_revision: string;
  battery: number;
  core_mask: number;
  turns_used: number;
  mode: "best" | "action";
  selected_action: number | null;
  values: (number | null)[][];
  best_actions: number[][];
  cell_status: ("valid" | "wall" | "impossible" | "unseen")[][];
  visit_counts: number[][] | null;
  vmin: number;
  vmax: number;
  is_dqn: boolean;
  has_valid_cells: boolean;
  all_values_equal: boolean;
  header_summary: string;
}

export interface UserSettingsData {
  reduced_motion: boolean;
  high_contrast: boolean;
  show_control_hints: boolean;
  sound_enabled: boolean;
  color_mode: "day" | "night";
  last_mission_id: string | null;
  default_device: "cpu" | "cuda";
}

export interface LoadedModelSummary {
  artifact_id: string | null;
  display_label: string | null;
  algorithm: string | null;
  compatible: boolean;
  compatibility_message: string;
  transfer_warning: string | null;
}

export interface ModelArtifactRecord {
  artifact_id: string;
  parent_run_id: string;
  display_label: string;
  kind: "inference" | "checkpoint";
  algorithm: "q_learning" | "sarsa" | "dqn";
  step: number;
  format_version: string;
  ruleset: string;
  encoder_version: string;
  action_order: number[];
  map_scope: string;
  layout_id: string;
  layout_name?: string;
  layout_hash: string;
  relative_path: string;
  validation_status: string;
  pinned: boolean;
  metrics: {
    step?: number;
    episodes_completed?: number;
    recent_mean_score?: number;
    recent_success_rate?: number;
    last_eval?: {
      outcome: string;
      won: boolean;
      turns_used: number;
      score: number;
      route_gap: number | null;
      unknown_lookups: number;
    };
  };
  created_at: string;
  compatible: boolean;
  compatibility_message: string;
  is_loaded: boolean;
  in_use: boolean;
}

export interface PlayRecordData {
  layout_id: string;
  best_stars: number;
  best_turns: number | null;
  best_score: number | null;
  wins: number;
  attempts: number;
  updated_at?: string;
}

export interface GhostSnapshotData {
  mode: "bfs" | "ai";
  label: string;
  state: StateData;
  trail: [number, number][];
  total_turns: number;
  outcome: string;
}

export interface GauntletStateData {
  active: boolean;
  seed_base: number;
  stage_number: number;
  streak: number;
  total_score: number;
  tier: "Training" | "Standard" | "Expert";
  fog_of_war: boolean;
  ghost_mode: "none" | "bfs" | "ai";
  finished: boolean;
  stage_won: boolean;
  best_streak: number;
  best_total_score: number;
}

export interface CampaignSectorData {
  sector_number: number;
  code: string;
  layout: LayoutData;
  briefing: string;
  requires_recharge: boolean;
  best_stars: number;
  best_turns: number | null;
  best_score: number | null;
  wins: number;
  attempts: number;
}

export interface CampaignResponse {
  sectors: CampaignSectorData[];
  total_stars: number;
  max_stars: number;
  gauntlet_stats: {
    best_streak: number;
    best_total_score: number;
    runs_played: number;
    updated_at: string | null;
  };
}

export interface MapValidationResponse {
  valid: boolean;
  solvable: boolean;
  min_turns: number | null;
  requires_recharge: boolean;
  solution_trail: [number, number][];
  error: string | null;
}

export interface PlaySessionData {
  trace_id: string;
  layout: LayoutData;
  state: StateData;
  score_tenths: number;
  score: number;
  discounted_return: number;
  outcome: string;
  outcome_label: string;
  paused: boolean;
  is_live: boolean;
  practice_mode: boolean;
  fog_of_war: boolean;
  revealed_cells: [number, number][];
  ghost_mode: "none" | "bfs" | "ai";
  ghost: GhostSnapshotData | null;
  reachable_cells: [number, number][];
  can_reach_charger: boolean;
  can_undo: boolean;
  pulse_hits: number;
  bumps: number;
  star_rating: number;
  record: PlayRecordData | null;
  next_sector: { code: string; layout_id: string; name: string } | null;
  gauntlet: GauntletStateData | null;
  turns_used: number;
  turns_until_pulse: number;
  pulse_fires_next_turn: boolean;
  trail: [number, number][];
  event_log: string[];
  last_result: StepResultData | null;
  can_hint: boolean;
}

export interface TutorialSessionData {
  layout: LayoutData;
  state: StateData;
  score: number;
  outcome: string;
  turns_until_pulse: number;
  pulse_fires_next_turn: boolean;
  event_log: string[];
  last_result: StepResultData | null;
  completed_objectives: boolean;
  checklist: { label: string; done: boolean }[];
}

export interface ChallengeSideData {
  state: StateData;
  score_tenths: number;
  score: number;
  outcome: string;
  outcome_label: string;
  turns_used: number;
  turns_until_pulse: number;
  pulse_fires_next_turn: boolean;
  trail: [number, number][];
  last_result: StepResultData | null;
  steps: TraceStepData[];
}

export interface ChallengeSessionData {
  match_id: string;
  layout: LayoutData;
  ai_label: string;
  model_artifact_id: string;
  is_practice: boolean;
  paused: boolean;
  shared_turn: number;
  both_finished: boolean;
  hints_allowed: boolean;
  human_finished_first: boolean;
  human: ChallengeSideData;
  ai: ChallengeSideData;
  summary: {
    match_id: string;
    winner: "human" | "ai" | "draw" | "ongoing";
    is_practice: boolean;
    human: Record<string, unknown>;
    ai: Record<string, unknown>;
  } | null;
}

export interface AiDuelSideSummary {
  trace_id: string;
  controller: string;
  outcome: string;
  won: boolean;
  turns_used: number;
  score_tenths: number;
  score: number;
  discounted_return: number;
  cores_collected: number;
  pulse_hits: number;
  bumps: number;
  recharges: number;
  final_battery: number;
}

export interface AiDuelSideData {
  contender_id: string;
  label: string;
  is_tabular: boolean | null;
  summary: AiDuelSideSummary;
  trace: EpisodeTraceData;
  verified: boolean;
}

export interface AiDuelData {
  duel_id: string;
  layout: LayoutData;
  winner: "left" | "right" | "draw";
  win_reason: string;
  first_divergence_turn: number | null;
  max_turns: number;
  left: AiDuelSideData;
  right: AiDuelSideData;
}

export interface TrainingProgressPayload {
  run_id: string;
  algorithm: string;
  layout_id: string;
  step: number;
  budget: number;
  episodes_completed: number;
  epsilon: number;
  recent_denominator: number;
  recent_mean_score: number | null;
  recent_success_rate: number | null;
  recent_battery_fail_rate: number | null;
  steps_per_sec: number;
  elapsed_sec: number;
  speed_mode: string;
  paused: boolean;
  last_eval: {
    outcome: string;
    won: boolean;
    turns_used: number;
    score: number;
    route_gap: number | null;
    unknown_lookups: number;
  } | null;
  last_step: {
    prev_state: StateData;
    next_state: StateData;
    action: ActionId;
    action_label: string;
    reward: number;
    outcome: string;
    q_values: number[];
    greedy_actions: number[];
    explored: boolean;
    epsilon: number;
    events: StepEventData[];
  } | null;
  first_success_trace_path: string | null;
  recent_episode_trace_path: string | null;
  device: string;
  device_warning: string | null;
  dqn_loss?: number | null;
  replay_size?: number;
  replay_capacity?: number;
  opt_steps?: number;
  table_size?: number;
}

export interface TrainingStatusSnapshot {
  is_running: boolean;
  status: string;
  paused: boolean;
  run_id: string | null;
  progress: TrainingProgressPayload | null;
  score_curve: { step: number; score: number; win_rate: number }[];
  eval_curve: { step: number; score: number; won: boolean; turns: number }[];
  last_saved: { artifact_id: string; kind: string; step: number } | null;
  error: string | null;
}

export interface BootstrapData {
  current_layout: LayoutData;
  settings: UserSettingsData;
  storage_available: boolean;
  storage_notice: string | null;
  loaded_model: LoadedModelSummary;
  counts: {
    models: number;
    inference_models: number;
    runs: number;
    missions: number;
  };
  unfinished_runs: {
    run_id: string;
    algorithm: string;
    layout_id: string;
    step_count: number;
    budget: number;
    last_checkpoint_id: string | null;
    status: string;
  }[];
  training_active: boolean;
  last_result: Record<string, unknown> | null;
  ws_train_url?: string;
}

export interface ReplayListItem {
  trace_id: string;
  path: string;
  controller_name: string;
  model_revision: string;
  layout_id: string;
  outcome: string;
  total_score: number;
  turns_used: number;
}

export interface CompareResponse {
  protocols: string[];
  selected_protocol: string | null;
  algorithms: string[];
  by_algorithm: Record<
    string,
    {
      total_runs: number;
      completed_runs: number;
      missing_or_incomplete: number;
      wins: number;
      success_fraction: number;
      mean_score: number;
      min_score: number;
      max_score: number;
      mean_discounted_return: number;
      mean_route_gap: number | null;
      route_gaps: number[];
      mean_relative_efficiency: number | null;
      total_pulse_hits: number;
      total_bumps: number;
      outcome_counts: Record<string, number>;
      mean_runtime_sec: number;
      mean_steps_per_sec: number;
    }
  >;
  runs: {
    run_id: string;
    agent: string;
    map_id: string;
    map_name?: string;
    seed: number;
    steps: number;
    budget: number;
    status: string;
    outcome: string;
    won: boolean;
    score: number;
    discounted_return: number;
    turns: number;
    min_turns: number | null;
    route_gap: number | null;
    relative_efficiency: number | null;
    learning_speed_step: number | null;
    pulse_hits: number;
    bumps: number;
    recharges: number;
    final_battery: number;
    unknown_lookups: number;
    runtime_sec: number;
    steps_per_sec: number;
    device: string;
    trace_path: string;
  }[];
  aligned_curves: Record<string, number>[];
  baselines: {
    map_id: string;
    map_name?: string;
    controller: string;
    seeds: number;
    success_fraction: number;
    wins: number;
    mean_score: number;
    mean_discounted_return: number;
    mean_turns: number;
    min_turns: number;
    mean_route_gap: number | null;
    mean_pulse_hits: number;
    outcome: string;
    notes: string;
  }[];
  exported_plots: string[];
}
