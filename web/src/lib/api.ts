import type {
  AiDuelData,
  BootstrapData,
  CampaignResponse,
  ChallengeSessionData,
  CompareResponse,
  EpisodeTraceData,
  HeatmapData,
  LayoutData,
  LoadedModelSummary,
  MapValidationResponse,
  ModelArtifactRecord,
  PlaySessionData,
  ReplayListItem,
  ReplayVerificationData,
  TrainingStatusSnapshot,
  TutorialSessionData,
  UserSettingsData,
} from "./types";

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
    cache: "no-store",
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (typeof body?.detail === "string") detail = body.detail;
    } catch {
      // ignore non-JSON body
    }
    throw new ApiError(detail, res.status);
  }
  return (await res.json()) as T;
}

export function trainWsUrl(): string {
  if (typeof window === "undefined") return "ws://127.0.0.1:8000/ws/train";
  const host = window.location.hostname || "127.0.0.1";
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${host}:8000/ws/train`;
}

export const api = {
  bootstrap: () => request<BootstrapData>("/api/bootstrap"),

  patchSettings: (patch: Partial<UserSettingsData>) =>
    request<{ settings: UserSettingsData; saved: boolean }>("/api/settings", {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),

  resetSettings: () =>
    request<{ settings: UserSettingsData }>("/api/settings/reset", { method: "POST" }),

  listMaps: () =>
    request<{
      current_layout_id: string;
      deleted_builtin_count?: number;
      maps: LayoutData[];
    }>("/api/maps"),

  deleteMap: (layout_id: string) =>
    request<{
      removed: boolean;
      layout_id: string;
      message: string;
      current_layout: LayoutData;
      deleted_builtin_count: number;
    }>(`/api/maps/${encodeURIComponent(layout_id)}`, { method: "DELETE" }),

  restoreBuiltinMaps: () =>
    request<{ restored: number; deleted_builtin_count: number }>("/api/maps/restore-builtins", {
      method: "POST",
    }),

  selectMap: (layout_id: string) =>
    request<{ layout: LayoutData; compatibility_warning: string | null }>("/api/maps/select", {
      method: "POST",
      body: JSON.stringify({ layout_id }),
    }),

  generateMap: (difficulty: "Training" | "Standard" | "Expert", seed: string | number) =>
    request<{
      layout: LayoutData;
      accepted: boolean;
      used_fallback: boolean;
      attempts: number;
      rejected_count: number;
      seed: number;
      difficulty: string;
      solution_length: number;
      compatibility_warning: string | null;
    }>("/api/maps/generate", {
      method: "POST",
      body: JSON.stringify({ difficulty, seed }),
    }),

  validateCustomMap: (rows: string[]) =>
    request<MapValidationResponse>("/api/maps/validate", {
      method: "POST",
      body: JSON.stringify({ rows }),
    }),

  saveCustomMap: (payload: { name: string; rows: string[]; description?: string; select?: boolean }) =>
    request<{ layout: LayoutData; compatibility_warning: string | null }>("/api/maps/custom", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getPlay: () => request<PlaySessionData>("/api/play"),

  getCampaign: () => request<CampaignResponse>("/api/play/campaign"),

  startPlay: (
    practice_mode = false,
    layout_id?: string,
    opts?: { fog_of_war?: boolean; ghost_mode?: "none" | "bfs" | "ai" }
  ) =>
    request<PlaySessionData>("/api/play/start", {
      method: "POST",
      body: JSON.stringify({
        practice_mode,
        layout_id: layout_id ?? null,
        fog_of_war: opts?.fog_of_war ?? false,
        ghost_mode: opts?.ghost_mode ?? "none",
      }),
    }),

  undoPlay: () =>
    request<{ undone: boolean; session: PlaySessionData }>("/api/play/undo", {
      method: "POST",
    }),

  startGauntlet: (opts?: {
    seed?: number | null;
    fog_of_war?: boolean;
    ghost_mode?: "none" | "bfs" | "ai";
  }) =>
    request<PlaySessionData>("/api/play/gauntlet/start", {
      method: "POST",
      body: JSON.stringify({
        seed: opts?.seed ?? null,
        fog_of_war: opts?.fog_of_war ?? false,
        ghost_mode: opts?.ghost_mode ?? "none",
      }),
    }),

  nextGauntlet: () =>
    request<PlaySessionData>("/api/play/gauntlet/next", {
      method: "POST",
    }),

  stepPlay: (action: number) =>
    request<{
      accepted: boolean;
      session: PlaySessionData;
      result: Record<string, unknown> | null;
    }>("/api/play/step", {
      method: "POST",
      body: JSON.stringify({ action }),
    }),

  pausePlay: (paused?: boolean) =>
    request<PlaySessionData>("/api/play/pause", {
      method: "POST",
      body: JSON.stringify({ paused: paused ?? null }),
    }),

  playHint: () =>
    request<{
      hint: {
        action: number;
        action_label: string;
        q_values: number[];
        greedy_actions: number[];
        is_unknown_state: boolean;
      };
      model: string;
    }>("/api/play/hint"),

  startTutorial: () =>
    request<TutorialSessionData>("/api/tutorial/start", { method: "POST" }),

  getTutorial: () => request<TutorialSessionData>("/api/tutorial"),

  stepTutorial: (action: number) =>
    request<{ accepted: boolean; tutorial: TutorialSessionData }>("/api/tutorial/step", {
      method: "POST",
      body: JSON.stringify({ action }),
    }),

  getChallenge: () => request<{ session: ChallengeSessionData | null }>("/api/challenge"),

  startChallenge: (artifact_id?: string, practice = false) =>
    request<{ session: ChallengeSessionData; transfer_warning: string | null }>(
      "/api/challenge/start",
      {
        method: "POST",
        body: JSON.stringify({ artifact_id: artifact_id ?? null, practice }),
      }
    ),

  stepChallenge: (action: number) =>
    request<{
      accepted: boolean;
      human_stepped: boolean;
      ai_stepped: boolean;
      session: ChallengeSessionData;
    }>("/api/challenge/step", {
      method: "POST",
      body: JSON.stringify({ action }),
    }),

  stepChallengeAi: () =>
    request<{ stepped: boolean; session: ChallengeSessionData }>("/api/challenge/ai-step", {
      method: "POST",
    }),

  skipChallengeAi: () =>
    request<{ skipped_turns: number; session: ChallengeSessionData }>("/api/challenge/ai-skip", {
      method: "POST",
    }),

  pauseChallenge: (paused?: boolean) =>
    request<{ session: ChallengeSessionData }>("/api/challenge/pause", {
      method: "POST",
      body: JSON.stringify({ paused: paused ?? null }),
    }),

  rematchChallenge: () =>
    request<{ session: ChallengeSessionData }>("/api/challenge/rematch", { method: "POST" }),

  getAiDuel: () => request<{ duel: AiDuelData | null }>("/api/challenge/ai-duel"),

  startAiDuel: (left_id: string, right_id: string, layout_id?: string | null) =>
    request<{ duel: AiDuelData }>("/api/challenge/ai-duel", {
      method: "POST",
      body: JSON.stringify({ left_id, right_id, layout_id: layout_id ?? null }),
    }),

  watchEvaluateModel: (artifact_id?: string, layout_id?: string) =>
    request<{
      artifact_id: string;
      controller_label: string;
      is_tabular: boolean;
      transfer_warning: string | null;
      summary: Record<string, unknown>;
      trace: EpisodeTraceData;
      verification: ReplayVerificationData;
    }>("/api/watch/evaluate-model", {
      method: "POST",
      body: JSON.stringify({ artifact_id: artifact_id ?? null, layout_id: layout_id ?? null }),
    }),

  listReplays: () => request<{ replays: ReplayListItem[] }>("/api/replays"),

  loadReplay: (path: string) =>
    request<{ trace: EpisodeTraceData; verification: ReplayVerificationData }>(
      `/api/replays/load?path=${encodeURIComponent(path)}`
    ),

  computeHeatmap: (payload: {
    artifact_id?: string | null;
    layout_id?: string | null;
    battery: number;
    core_mask: number;
    turns_used: number;
    mode: "best" | "action";
    selected_action?: number | null;
  }) =>
    request<HeatmapData>("/api/heatmap", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getTrainStatus: () => request<TrainingStatusSnapshot>("/api/train/status"),

  startTraining: (payload: {
    algorithm: "q_learning" | "sarsa" | "dqn";
    environment_steps: number;
    seed: number;
    alpha: number;
    dqn_learning_rate: number;
    gamma: number;
    device: "cpu" | "cuda";
    speed_mode: "slow" | "1x" | "5x" | "max";
    resume_artifact?: string | null;
    layout_id?: string | null;
  }) =>
    request<{ job_id: string; status: string }>("/api/train/start", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  trainCommand: (payload: {
    cmd: "pause" | "resume" | "set_speed" | "save" | "stop";
    speed_mode?: "slow" | "1x" | "5x" | "max";
    kind?: "checkpoint" | "inference";
    label?: string;
  }) =>
    request<{ ok: boolean; status: TrainingStatusSnapshot }>("/api/train/command", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  listModels: (params?: { algorithm?: string; current_map_only?: boolean; kind?: string }) => {
    const sp = new URLSearchParams();
    if (params?.algorithm && params.algorithm !== "all") sp.set("algorithm", params.algorithm);
    if (params?.current_map_only) sp.set("current_map_only", "true");
    if (params?.kind) sp.set("kind", params.kind);
    const qs = sp.toString();
    return request<{
      loaded_model: LoadedModelSummary;
      current_layout_id: string;
      models: ModelArtifactRecord[];
    }>(`/api/models${qs ? `?${qs}` : ""}`);
  },

  loadModel: (artifact_id: string) =>
    request<{ loaded_model: LoadedModelSummary }>(
      `/api/models/${encodeURIComponent(artifact_id)}/load`,
      { method: "POST" }
    ),

  patchModel: (artifact_id: string, patch: { display_label?: string; pinned?: boolean }) =>
    request<{ model: ModelArtifactRecord }>(`/api/models/${encodeURIComponent(artifact_id)}`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),

  deleteModel: (artifact_id: string) =>
    request<{ removed: boolean; message: string }>(
      `/api/models/${encodeURIComponent(artifact_id)}`,
      { method: "DELETE" }
    ),

  getCompare: (protocol_id?: string | null) =>
    request<CompareResponse>(
      `/api/compare${protocol_id ? `?protocol_id=${encodeURIComponent(protocol_id)}` : ""}`
    ),

  exportCompare: (protocol_id?: string | null) =>
    request<{ export_path: string; files: string[]; protocol_id: string | null }>(
      "/api/compare/export",
      {
        method: "POST",
        body: JSON.stringify({ protocol_id: protocol_id ?? null }),
      }
    ),

  getLatestResult: () =>
    request<{ result: Record<string, unknown> | null }>("/api/results/latest"),
};
