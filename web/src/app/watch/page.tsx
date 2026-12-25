"use client";

import React, { Suspense, useCallback, useEffect, useState } from "react";
import { useSearchParams } from "next/navigation";
import { motion } from "motion/react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Flame,
  Pause,
  Play,
  RefreshCw,
  SkipBack,
  SkipForward,
} from "lucide-react";
import { api } from "@/lib/api";
import { useGameMind } from "@/lib/GameMindContext";
import {
  ACTION_SHORT,
  type EpisodeTraceData,
  type HeatmapData,
  type ModelArtifactRecord,
  type ReplayListItem,
  type ReplayVerificationData,
  type TraceStepData,
} from "@/lib/types";
import { StationBoard } from "@/components/StationBoard";
import { QValueInspector } from "@/components/QValueInspector";

function stepBadge(step: TraceStepData): { tag: string; color: string } | null {
  if (step.outcome === "win") return { tag: "WIN", color: "var(--forest)" };
  if (step.outcome === "battery_empty") return { tag: "BAT0", color: "var(--crimson)" };
  if (step.outcome === "deadline_expired") return { tag: "TIME", color: "var(--crimson)" };
  if (step.events.some((e) => e.kind === "pulse_hit")) return { tag: "ARC", color: "var(--safety-orange)" };
  if (step.events.some((e) => e.kind === "pickup_a")) return { tag: "+A", color: "var(--cobalt)" };
  if (step.events.some((e) => e.kind === "pickup_b")) return { tag: "+B", color: "var(--signal-brass)" };
  if (step.events.some((e) => e.kind === "recharge")) return { tag: "CHG", color: "var(--forest)" };
  return null;
}

function WatchContent() {
  const searchParams = useSearchParams();
  const { bootstrap, currentLayout, loadedModel, notify } = useGameMind();

  const [trace, setTrace] = useState<EpisodeTraceData | null>(null);
  const [verification, setVerification] = useState<ReplayVerificationData | null>(null);
  const [activeArtifactId, setActiveArtifactId] = useState<string | null>(null);
  const [isTabular, setIsTabular] = useState<boolean | null>(null);
  const [replays, setReplays] = useState<ReplayListItem[]>([]);
  const [models, setModels] = useState<ModelArtifactRecord[]>([]);

  const [cursor, setCursor] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speedHz, setSpeedHz] = useState(2);

  // Heatmap controls
  const [heatmapOn, setHeatmapOn] = useState(false);
  const [heatmapMode, setHeatmapMode] = useState<"best" | "action">("best");
  const [heatmapAction, setHeatmapAction] = useState<number>(0);
  const [showVisits, setShowVisits] = useState(false);
  const [heatmapData, setHeatmapData] = useState<HeatmapData | null>(null);

  const runFrozenEval = useCallback(
    async (artifactId?: string) => {
      try {
        const res = await api.watchEvaluateModel(artifactId);
        setTrace(res.trace);
        setVerification(res.verification);
        setActiveArtifactId(res.artifact_id);
        setIsTabular(res.is_tabular);
        setCursor(0);
        setPlaying(false);
        if (res.transfer_warning) notify(res.transfer_warning);
      } catch (e) {
        notify(e instanceof Error ? e.message : "Could not evaluate frozen policy", true);
      }
    },
    [notify]
  );

  const loadReplayPath = useCallback(
    async (path: string) => {
      try {
        const res = await api.loadReplay(path);
        setTrace(res.trace);
        setVerification(res.verification);
        setCursor(0);
        setPlaying(false);
      } catch (e) {
        notify(e instanceof Error ? e.message : "Could not load replay", true);
      }
    },
    [notify]
  );

  useEffect(() => {
    void api
      .listReplays()
      .then((r) => setReplays(r.replays))
      .catch(() => {});
    void api
      .listModels({ current_map_only: true })
      .then((m) => setModels(m.models.filter((item) => item.compatible)))
      .catch(() => {});
  }, [currentLayout?.layout_id, bootstrap?.counts.models]);

  useEffect(() => {
    const replayParam = searchParams.get("replay");
    const artifactParam = searchParams.get("artifact");
    if (replayParam) {
      void loadReplayPath(replayParam);
    } else if (artifactParam) {
      void runFrozenEval(artifactParam);
    } else if (loadedModel?.artifact_id && loadedModel.compatible) {
      void runFrozenEval(loadedModel.artifact_id);
    }
  }, [searchParams, loadedModel?.artifact_id, loadedModel?.compatible, loadReplayPath, runFrozenEval]);

  const totalSteps = trace?.steps.length ?? 0;
  const currentState =
    !trace || cursor <= 0
      ? trace?.initial_state ?? null
      : trace.steps[Math.min(cursor, totalSteps) - 1].next_state;

  const inspectedStep =
    !trace || totalSteps === 0
      ? null
      : cursor < totalSteps
        ? trace.steps[cursor]
        : trace.steps[totalSteps - 1];

  const runningScoreTenths = trace
    ? trace.steps.slice(0, cursor).reduce((acc, s) => acc + s.reward_tenths, 0)
    : 0;

  const trail: [number, number][] = trace
    ? [
        [trace.initial_state.x, trace.initial_state.y],
        ...trace.steps
          .slice(0, cursor)
          .map((s): [number, number] => [s.next_state.x, s.next_state.y]),
      ]
    : [];

  useEffect(() => {
    if (!playing || cursor >= totalSteps) return;
    const id = window.setInterval(() => {
      setCursor((c) => {
        if (c + 1 >= totalSteps) {
          setPlaying(false);
          return totalSteps;
        }
        return c + 1;
      });
    }, Math.round(1000 / speedHz));
    return () => window.clearInterval(id);
  }, [playing, cursor, totalSteps, speedHz]);

  useEffect(() => {
    if (!heatmapOn || !trace || !currentState) {
      setHeatmapData(null);
      return;
    }
    const aid = activeArtifactId ?? loadedModel?.artifact_id ?? null;
    if (!aid) {
      setHeatmapData(null);
      return;
    }
    let cancelled = false;
    void api
      .computeHeatmap({
        artifact_id: aid,
        layout_id: trace.layout.layout_id,
        battery: currentState.battery,
        core_mask: currentState.core_mask,
        turns_used: currentState.turns_used,
        mode: heatmapMode,
        selected_action: heatmapMode === "action" ? heatmapAction : null,
      })
      .then((hm) => {
        if (!cancelled) setHeatmapData(hm);
      })
      .catch(() => {
        if (!cancelled) setHeatmapData(null);
      });
    return () => {
      cancelled = true;
    };
  }, [
    heatmapOn,
    trace,
    currentState,
    activeArtifactId,
    loadedModel?.artifact_id,
    heatmapMode,
    heatmapAction,
  ]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === " ") {
        e.preventDefault();
        if (cursor < totalSteps) setPlaying((p) => !p);
      } else if (e.key === "ArrowRight" && !playing) {
        e.preventDefault();
        setCursor((c) => Math.min(totalSteps, c + 1));
      } else if (e.key === "ArrowLeft" && !playing) {
        e.preventDefault();
        setCursor((c) => Math.max(0, c - 1));
      } else if (e.key === "h" || e.key === "H") {
        setHeatmapOn((v) => !v);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [cursor, totalSteps, playing]);

  return (
    <div className="space-y-4">
      {/* Top Source Selector & Verification Seal */}
      <section className="spec-card p-3.5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5 text-xs">
          <span className="font-mono-tech text-[11px] font-bold uppercase text-[var(--ink-muted)]">
            POLICY
          </span>
          <select
            value={activeArtifactId ?? ""}
            onChange={(e) => {
              if (e.target.value) void runFrozenEval(e.target.value);
            }}
            className="spec-input px-2.5 py-1.5 text-xs max-w-[320px]"
          >
            <option value="">Select compatible model...</option>
            {models.some((m) => m.kind === "inference") && (
              <optgroup label="FINAL MODELS (INF)">
                {models
                  .filter((m) => m.kind === "inference")
                  .map((m) => (
                    <option key={m.artifact_id} value={m.artifact_id}>
                      {m.display_label}
                    </option>
                  ))}
              </optgroup>
            )}
            {models.some((m) => m.kind === "checkpoint") && (
              <optgroup label="CHECKPOINTS (CKPT)">
                {models
                  .filter((m) => m.kind === "checkpoint")
                  .map((m) => (
                    <option key={m.artifact_id} value={m.artifact_id}>
                      {m.display_label}
                    </option>
                  ))}
              </optgroup>
            )}
          </select>

          <button
            onClick={() => void runFrozenEval(activeArtifactId ?? undefined)}
            className="mech-btn mech-btn-primary px-3 py-1.5 text-[11px] font-mono-tech uppercase"
          >
            <RefreshCw className="w-3.5 h-3.5" /> EVAL FROZEN
          </button>

          <span className="font-mono-tech text-[11px] font-bold uppercase text-[var(--ink-muted)] ml-1">
            REPLAY
          </span>
          <select
            onChange={(e) => {
              if (e.target.value) void loadReplayPath(e.target.value);
            }}
            defaultValue=""
            className="spec-input px-2.5 py-1.5 text-xs max-w-[240px]"
          >
            <option value="">Load saved trace...</option>
            {replays.map((r) => (
              <option key={r.path} value={r.path}>
                {r.controller_name} · {r.layout_id} · {r.outcome} ({r.turns_used}T)
              </option>
            ))}
          </select>
        </div>

        {verification && (
          <div
            className="inline-flex items-center gap-1.5 px-2.5 py-1 border-2 text-[11px] font-mono-tech font-bold"
            style={{
              borderColor: verification.matches ? "var(--forest)" : "var(--safety-orange)",
              backgroundColor: verification.matches
                ? "var(--forest-tint)"
                : "var(--safety-orange-tint)",
              color: verification.matches ? "var(--forest)" : "var(--safety-orange)",
            }}
          >
            {verification.matches ? (
              <CheckCircle2 className="w-3.5 h-3.5" />
            ) : (
              <AlertTriangle className="w-3.5 h-3.5" />
            )}
            <span>{verification.message}</span>
          </div>
        )}
      </section>

      {!trace || !currentState ? (
        <div className="spec-card p-8 font-mono-tech text-xs text-[var(--ink-muted)]">
          SELECT A COMPATIBLE MODEL ABOVE OR PICK A SAVED TRACE TO BEGIN INSPECTION.
        </div>
      ) : (
        <>
          {/* MIDDLE SPLIT: Schematic + Heatmap Left, Bellman Dossier Right */}
          <div className="grid grid-cols-1 lg:grid-cols-[1.2fr_0.9fr] gap-5 items-start">
            <div className="spec-card p-5 space-y-4">
              <StationBoard
                layout={trace.layout}
                state={currentState}
                trail={trail}
                heatmap={heatmapData}
                showVisits={showVisits}
                title={`WATCH · ${trace.controller_name}`}
                subtitle={`FRAME T${String(cursor).padStart(2, "0")}/${String(totalSteps).padStart(
                  2,
                  "0"
                )} · SCORE ${runningScoreTenths >= 0 ? "+" : ""}${(
                  runningScoreTenths / 10
                ).toFixed(1)}`}
              />

              {/* Inline Heatmap Switchboard */}
              <div className="flex flex-wrap items-center gap-1.5 pt-3 border-t-2 border-[var(--rule-strong)]">
                <button
                  onClick={() => setHeatmapOn((v) => !v)}
                  className={`mech-btn px-3 py-1.5 text-[11px] font-mono-tech uppercase ${
                    heatmapOn ? "mech-btn-primary" : "mech-btn-surface"
                  }`}
                >
                  <Flame className="w-3.5 h-3.5" />
                  <span>HEATMAP: {heatmapOn ? "ON" : "OFF"}</span>
                </button>

                {heatmapOn && (
                  <>
                    <button
                      onClick={() => setHeatmapMode("best")}
                      className={`mech-btn px-2.5 py-1.5 text-[11px] font-mono-tech uppercase ${
                        heatmapMode === "best" ? "mech-btn-ink" : "mech-btn-surface"
                      }`}
                    >
                      BEST
                    </button>
                    {ACTION_SHORT.map((short, idx) => (
                      <button
                        key={idx}
                        onClick={() => {
                          setHeatmapMode("action");
                          setHeatmapAction(idx);
                        }}
                        className={`mech-btn w-8 py-1.5 text-[11px] font-mono-tech ${
                          heatmapMode === "action" && heatmapAction === idx
                            ? "mech-btn-ink"
                            : "mech-btn-surface"
                        }`}
                      >
                        {short}
                      </button>
                    ))}
                    {heatmapData && !heatmapData.is_dqn && (
                      <button
                        onClick={() => setShowVisits((v) => !v)}
                        className={`mech-btn px-2.5 py-1.5 text-[11px] font-mono-tech uppercase ml-auto ${
                          showVisits ? "mech-btn-ink" : "mech-btn-surface"
                        }`}
                      >
                        VISITS
                      </button>
                    )}
                  </>
                )}
              </div>
            </div>

            {/* Right: Frozen State Strip + Bellman Decision Dossier */}
            <div className="space-y-4">
              <div className="spec-card grid grid-cols-4 divide-x-2 divide-[var(--rule-strong)] bg-[var(--surface-recessed)] font-mono-tech text-xs">
                <div className="p-2.5">
                  <div className="text-[10px] text-[var(--ink-muted)]">POS</div>
                  <div className="font-bold text-sm">
                    ({currentState.x},{currentState.y})
                  </div>
                </div>
                <div className="p-2.5">
                  <div className="text-[10px] text-[var(--ink-muted)]">BAT</div>
                  <div className="font-bold text-sm" style={{ color: "var(--forest)" }}>
                    {currentState.battery}/10
                  </div>
                </div>
                <div className="p-2.5">
                  <div className="text-[10px] text-[var(--ink-muted)]">CORES</div>
                  <div className="font-bold text-sm">
                    {(currentState.core_mask & 1 ? "A" : "·") +
                      " " +
                      (currentState.core_mask & 2 ? "B" : "·")}
                  </div>
                </div>
                <div className="p-2.5">
                  <div className="text-[10px] text-[var(--ink-muted)]">TURN</div>
                  <div className="font-bold text-sm">{currentState.turns_used}/32</div>
                </div>
              </div>

              <QValueInspector step={inspectedStep} isTabular={isTabular} />
            </div>
          </div>

          {/* BOTTOM INTERACTIVE FILM-STRIP TIMELINE DOCK */}
          <section className="spec-card p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-1.5">
                <button
                  onClick={() => {
                    setPlaying(false);
                    setCursor(0);
                  }}
                  className="mech-btn mech-btn-surface p-1.5"
                  title="Start"
                >
                  <SkipBack className="w-3.5 h-3.5" />
                </button>
                <button
                  disabled={cursor <= 0}
                  onClick={() => {
                    setPlaying(false);
                    setCursor((c) => Math.max(0, c - 1));
                  }}
                  className="mech-btn mech-btn-surface p-1.5"
                  title="Previous Frame (←)"
                >
                  <ChevronLeft className="w-3.5 h-3.5" />
                </button>
                <button
                  disabled={cursor >= totalSteps}
                  onClick={() => setPlaying((p) => !p)}
                  className="mech-btn mech-btn-primary px-3.5 py-1.5 text-xs font-mono-tech uppercase"
                >
                  {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                  <span>{playing ? "PAUSE" : "PLAY"}</span>
                </button>
                <button
                  disabled={cursor >= totalSteps || playing}
                  onClick={() => setCursor((c) => Math.min(totalSteps, c + 1))}
                  className="mech-btn mech-btn-surface px-3 py-1.5 text-xs font-mono-tech uppercase"
                  title="Next Frame (→)"
                >
                  <span>NEXT</span>
                  <ChevronRight className="w-3.5 h-3.5" />
                </button>
                <button
                  onClick={() => {
                    setPlaying(false);
                    setCursor(totalSteps);
                  }}
                  className="mech-btn mech-btn-surface p-1.5"
                  title="End"
                >
                  <SkipForward className="w-3.5 h-3.5" />
                </button>
              </div>

              <div className="flex items-center gap-1.5 font-mono-tech text-[11px]">
                <span className="text-[var(--ink-muted)] uppercase mr-1">FILM SPEED:</span>
                {[1, 2, 5].map((hz) => (
                  <button
                    key={hz}
                    onClick={() => setSpeedHz(hz)}
                    className={`mech-btn px-2.5 py-1 text-[11px] ${
                      speedHz === hz ? "mech-btn-ink" : "mech-btn-surface"
                    }`}
                  >
                    {hz}×
                  </button>
                ))}
                <span className="text-[var(--ink-muted)] ml-3 hidden sm:inline">
                  KEYS: SPACE · ← / → · H (HEATMAP)
                </span>
              </div>
            </div>

            {/* Horizontal Sprocket Film-Strip of Turn Frames */}
            <div className="flex gap-1.5 overflow-x-auto pb-1.5 pt-1">
              {/* Frame T00 (Initial State) */}
              <button
                onClick={() => {
                  setPlaying(false);
                  setCursor(0);
                }}
                className={`relative shrink-0 w-16 p-2 border-2 text-left font-mono-tech transition-colors ${
                  cursor === 0
                    ? "border-[var(--safety-orange)] bg-[var(--safety-orange-tint)]"
                    : "border-[var(--rule-hairline)] bg-[var(--surface-recessed)] hover:border-[var(--rule-strong)]"
                }`}
              >
                {cursor === 0 && (
                  <motion.div
                    layoutId="film-frame-marker"
                    className="absolute top-0 left-0 right-0 h-1 bg-[var(--safety-orange)]"
                  />
                )}
                <div className="text-[10px] font-bold text-[var(--ink-muted)]">T00</div>
                <div className="text-xs font-bold mt-0.5">START</div>
                <div className="text-[9px] text-[var(--ink-muted)]">BAT 10</div>
              </button>

              {trace.steps.map((st, idx) => {
                const frameNum = idx + 1;
                const active = cursor === frameNum;
                const badge = stepBadge(st);
                return (
                  <button
                    key={frameNum}
                    onClick={() => {
                      setPlaying(false);
                      setCursor(frameNum);
                    }}
                    className={`relative shrink-0 w-16 p-2 border-2 text-left font-mono-tech transition-colors ${
                      active
                        ? "border-[var(--safety-orange)] bg-[var(--safety-orange-tint)]"
                        : "border-[var(--rule-hairline)] bg-[var(--surface-recessed)] hover:border-[var(--rule-strong)]"
                    }`}
                  >
                    {active && (
                      <motion.div
                        layoutId="film-frame-marker"
                        className="absolute top-0 left-0 right-0 h-1 bg-[var(--safety-orange)]"
                      />
                    )}
                    <div className="flex items-center justify-between text-[10px]">
                      <span className="font-bold text-[var(--ink-muted)]">
                        T{String(frameNum).padStart(2, "0")}
                      </span>
                      <span className="font-bold text-[var(--ink)]">{ACTION_SHORT[st.action]}</span>
                    </div>
                    <div className="mt-1 h-4 flex items-center">
                      {badge ? (
                        <span
                          className="px-1 py-0.5 text-[9px] font-bold text-white leading-none"
                          style={{ backgroundColor: badge.color }}
                        >
                          {badge.tag}
                        </span>
                      ) : (
                        <span className="text-[10px] text-[var(--ink-secondary)]">
                          ({st.next_state.x},{st.next_state.y})
                        </span>
                      )}
                    </div>
                    <div className="text-[9px] text-[var(--ink-muted)] mt-0.5">
                      B{st.next_state.battery}
                    </div>
                  </button>
                );
              })}
            </div>
          </section>
        </>
      )}
    </div>
  );
}

export default function WatchPage() {
  return (
    <Suspense
      fallback={
        <div className="spec-card p-6 font-mono-tech text-xs">LOADING FILM INSPECTOR...</div>
      }
    >
      <WatchContent />
    </Suspense>
  );
}
