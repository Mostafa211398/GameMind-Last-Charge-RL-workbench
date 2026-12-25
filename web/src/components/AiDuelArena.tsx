"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import { motion } from "motion/react";
import {
  ArrowLeftRight,
  ChevronLeft,
  ChevronRight,
  Eye,
  FastForward,
  GitBranch,
  Pause,
  Play,
  RotateCcw,
  Swords,
  Trophy,
} from "lucide-react";
import { api } from "@/lib/api";
import { useGameMind } from "@/lib/GameMindContext";
import { soundFx } from "@/lib/sound";
import type {
  AiDuelData,
  EpisodeTraceData,
  ModelArtifactRecord,
  StateData,
  StepResultData,
  TraceStepData,
} from "@/lib/types";
import { StationBoard } from "./StationBoard";
import { QValueInspector } from "./QValueInspector";

const BUILTIN_CONTENDERS = [
  { id: "builtin:bfs", label: "Exact BFS Shortest Path" },
  { id: "builtin:greedy", label: "Nearest-Goal Greedy (Baseline)" },
  { id: "builtin:random", label: "Uniform Random (Seed 11)" },
] as const;

function traceStepToResult(step: TraceStepData | null): StepResultData | null {
  if (!step) return null;
  return {
    prev_state: step.prev_state,
    action: step.action,
    action_label: step.action_label,
    next_state: step.next_state,
    reward_tenths: step.reward_tenths,
    reward: step.reward,
    outcome: step.outcome,
    events: step.events,
    bumped: step.events.some((e) => e.kind === "bump"),
    pulse_hit: step.events.some((e) => e.kind === "pulse_hit"),
    recharged: step.events.some((e) => e.kind === "recharge"),
    picked_core: step.events.some((e) => e.kind === "pickup_a")
      ? "A"
      : step.events.some((e) => e.kind === "pickup_b")
        ? "B"
        : null,
  };
}

function stateAtCursor(trace: EpisodeTraceData, cursor: number): StateData {
  if (cursor <= 0 || trace.steps.length === 0) return trace.initial_state;
  return trace.steps[Math.min(cursor, trace.steps.length) - 1].next_state;
}

function trailAtCursor(trace: EpisodeTraceData, cursor: number): [number, number][] {
  return [
    [trace.initial_state.x, trace.initial_state.y],
    ...trace.steps
      .slice(0, Math.min(cursor, trace.steps.length))
      .map((s): [number, number] => [s.next_state.x, s.next_state.y]),
  ];
}

function scoreAtCursor(trace: EpisodeTraceData, cursor: number): number {
  const tenths = trace.steps
    .slice(0, Math.min(cursor, trace.steps.length))
    .reduce((acc, s) => acc + s.reward_tenths, 0);
  return tenths / 10;
}

interface AiDuelArenaProps {
  compatibleModels: ModelArtifactRecord[];
}

export function AiDuelArena({ compatibleModels }: AiDuelArenaProps) {
  const { currentLayout, settings, notify } = useGameMind();
  const [leftId, setLeftId] = useState<string>("");
  const [rightId, setRightId] = useState<string>("");
  const [duel, setDuel] = useState<AiDuelData | null>(null);
  const [loading, setLoading] = useState(false);

  const [cursor, setCursor] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speedHz, setSpeedHz] = useState(2);
  const [showQValues, setShowQValues] = useState(false);

  const soundOn = settings.sound_enabled ?? true;
  const finalModels = useMemo(
    () => compatibleModels.filter((m) => m.kind === "inference"),
    [compatibleModels]
  );
  const ckptModels = useMemo(
    () => compatibleModels.filter((m) => m.kind === "checkpoint"),
    [compatibleModels]
  );

  // Pick smart distinct defaults whenever the map or available models change.
  useEffect(() => {
    const validIds = new Set<string>([
      ...compatibleModels.map((m) => m.artifact_id),
      ...BUILTIN_CONTENDERS.map((b) => b.id),
    ]);
    const pool = finalModels.length > 0 ? finalModels : compatibleModels;

    if (!leftId || !validIds.has(leftId)) {
      const pickL = pool[0]?.artifact_id ?? "builtin:bfs";
      setLeftId(pickL);
    }
    if (!rightId || !validIds.has(rightId)) {
      const firstAlgo = pool[0]?.algorithm;
      const diffAlgo = pool.find((m) => m.algorithm !== firstAlgo);
      const second = diffAlgo ?? pool[1];
      setRightId(second?.artifact_id ?? (pool.length > 0 ? "builtin:bfs" : "builtin:greedy"));
    }
  }, [compatibleModels, finalModels, leftId, rightId]);

  // Restore any already-running AI duel on this layout when opening tab.
  useEffect(() => {
    let cancelled = false;
    void api
      .getAiDuel()
      .then((res) => {
        if (cancelled) return;
        if (res.duel && res.duel.layout.layout_id === currentLayout?.layout_id) {
          setDuel(res.duel);
          setLeftId(res.duel.left.contender_id);
          setRightId(res.duel.right.contender_id);
          setCursor(res.duel.max_turns);
          setPlaying(false);
        } else {
          setDuel(null);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [currentLayout?.layout_id]);

  const launchBattle = useCallback(
    async (lId = leftId, rId = rightId) => {
      if (!lId || !rId) {
        notify("Select two contenders for Lane 01 and Lane 02.", true);
        return;
      }
      setLoading(true);
      setPlaying(false);
      try {
        const res = await api.startAiDuel(lId, rId, currentLayout?.layout_id);
        setDuel(res.duel);
        setCursor(0);
        setPlaying(true);
      } catch (e) {
        notify(e instanceof Error ? e.message : "Could not launch AI vs AI Duel", true);
      } finally {
        setLoading(false);
      }
    },
    [leftId, rightId, currentLayout?.layout_id, notify]
  );

  // Playback timer advancing both boards in lockstep.
  useEffect(() => {
    if (!playing || !duel) return;
    if (cursor >= duel.max_turns) {
      setPlaying(false);
      return;
    }
    const id = window.setInterval(() => {
      setCursor((c) => {
        const next = c + 1;
        if (next <= duel.max_turns) {
          const ls = duel.left.trace.steps[next - 1] ?? null;
          const rs = duel.right.trace.steps[next - 1] ?? null;
          soundFx.playForStepResult(soundOn, traceStepToResult(ls ?? rs));
        }
        if (next >= duel.max_turns) {
          setPlaying(false);
          return duel.max_turns;
        }
        return next;
      });
    }, Math.round(1000 / speedHz));
    return () => window.clearInterval(id);
  }, [playing, duel, cursor, speedHz, soundOn]);

  // Keyboard shortcuts for AI vs AI playback (Space play/pause, Left/Right step).
  useEffect(() => {
    if (!duel) return;
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === " ") {
        e.preventDefault();
        if (cursor >= duel.max_turns) {
          setCursor(0);
          setPlaying(true);
        } else {
          setPlaying((p) => !p);
        }
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        setPlaying(false);
        setCursor((c) => Math.min(duel.max_turns, c + 1));
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        setPlaying(false);
        setCursor((c) => Math.max(0, c - 1));
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [duel, cursor]);

  const renderSelectOptions = () => (
    <>
      {finalModels.length > 0 && (
        <optgroup label="FINAL MODELS (INF)">
          {finalModels.map((m) => (
            <option key={m.artifact_id} value={m.artifact_id}>
              {m.display_label}
            </option>
          ))}
        </optgroup>
      )}
      {ckptModels.length > 0 && (
        <optgroup label="CHECKPOINTS (CKPT)">
          {ckptModels.map((m) => (
            <option key={m.artifact_id} value={m.artifact_id}>
              {m.display_label}
            </option>
          ))}
        </optgroup>
      )}
      <optgroup label="REFERENCE BASELINES">
        {BUILTIN_CONTENDERS.map((b) => (
          <option key={b.id} value={b.id}>
            {b.label}
          </option>
        ))}
      </optgroup>
    </>
  );

  const handleSwap = () => {
    setLeftId(rightId);
    setRightId(leftId);
  };

  const leftState = duel ? stateAtCursor(duel.left.trace, cursor) : null;
  const rightState = duel ? stateAtCursor(duel.right.trace, cursor) : null;
  const leftStep =
    duel && cursor > 0 && cursor <= duel.left.trace.steps.length
      ? duel.left.trace.steps[cursor - 1]
      : null;
  const rightStep =
    duel && cursor > 0 && cursor <= duel.right.trace.steps.length
      ? duel.right.trace.steps[cursor - 1]
      : null;
  const leftInspect =
    duel && duel.left.trace.steps.length > 0
      ? duel.left.trace.steps[
          Math.min(Math.max(0, cursor - 1), duel.left.trace.steps.length - 1)
        ]
      : null;
  const rightInspect =
    duel && duel.right.trace.steps.length > 0
      ? duel.right.trace.steps[
          Math.min(Math.max(0, cursor - 1), duel.right.trace.steps.length - 1)
        ]
      : null;

  const finishedPlayback = Boolean(duel && cursor >= duel.max_turns);

  return (
    <div className="space-y-4">
      {/* CONTENDER PICKER RACK */}
      <section className="spec-card p-3.5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--rule-hairline)] pb-2">
          <div className="flex items-center gap-2">
            <span className="px-2 py-0.5 bg-[var(--ink)] text-[var(--surface)] font-mono-tech text-[10px] font-bold uppercase">
              AI VS AI ARENA
            </span>
            <span className="font-mono-tech text-xs font-bold">
              {currentLayout?.name ?? "Active Mission"} (PAR {currentLayout?.min_turns ?? "?"}T)
            </span>
          </div>
          <span className="font-mono-tech text-[10px] text-[var(--ink-muted)] uppercase">
            FROZEN ε=0 · INDEPENDENT BOARDS · CANONICAL RANKING
          </span>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-[1fr_auto_1fr_auto] gap-2.5 items-end">
          <label className="space-y-1 min-w-0">
            <span className="block font-mono-tech text-[10px] font-bold uppercase text-[var(--cobalt)]">
              LANE 01 · CONTENDER A
            </span>
            <select
              value={leftId}
              onChange={(e) => setLeftId(e.target.value)}
              className="spec-input w-full px-2.5 py-2 text-xs"
              aria-label="Lane 01 AI Contender"
            >
              {renderSelectOptions()}
            </select>
          </label>

          <button
            type="button"
            onClick={handleSwap}
            className="mech-btn mech-btn-surface px-3 py-2 text-xs font-mono-tech uppercase"
            title="Swap Lane 01 and Lane 02"
          >
            <ArrowLeftRight className="w-3.5 h-3.5" />
          </button>

          <label className="space-y-1 min-w-0">
            <span className="block font-mono-tech text-[10px] font-bold uppercase text-[var(--safety-orange)]">
              LANE 02 · CONTENDER B
            </span>
            <select
              value={rightId}
              onChange={(e) => setRightId(e.target.value)}
              className="spec-input w-full px-2.5 py-2 text-xs"
              aria-label="Lane 02 AI Contender"
            >
              {renderSelectOptions()}
            </select>
          </label>

          <button
            type="button"
            disabled={loading || !leftId || !rightId}
            onClick={() => void launchBattle()}
            className="mech-btn mech-btn-primary px-5 py-2 text-xs font-mono-tech uppercase"
          >
            <Swords className="w-4 h-4" />
            <span>{loading ? "RUNNING..." : "START BATTLE"}</span>
          </button>
        </div>
      </section>

      {!duel || !leftState || !rightState ? (
        <section className="spec-card p-8 text-center space-y-3">
          <div className="font-display text-3xl font-extrabold uppercase tracking-wider">
            Head-to-Head Frozen Policy Arena
          </div>
          <p className="text-sm text-[var(--ink-secondary)] max-w-xl mx-auto">
            Pick any two trained models (DQN, SARSA, Q-Learning, checkpoints) or built-in reference
            controllers (Exact BFS, Greedy, Random) above and click <strong>START BATTLE</strong>{" "}
            to watch them race in lockstep and inspect where their decisions diverge.
          </p>
        </section>
      ) : (
        <>
          {/* BROADCAST SCOREBOARD HEADER */}
          <section className="spec-card grid grid-cols-1 md:grid-cols-[1fr_220px_1fr] divide-y-2 md:divide-y-0 md:divide-x-2 divide-[var(--rule-strong)]">
            {/* Lane 01 Score Plate */}
            <div className="p-3.5 flex items-center justify-between gap-3">
              <div className="min-w-0">
                <div
                  className="font-mono-tech text-[10px] font-bold uppercase text-[var(--cobalt)] truncate max-w-[240px]"
                  title={duel.left.label}
                >
                  LANE 01 · {duel.left.label}
                </div>
                <div className="font-display text-3xl font-extrabold leading-none mt-0.5">
                  {scoreAtCursor(duel.left.trace, cursor) >= 0 ? "+" : ""}
                  {scoreAtCursor(duel.left.trace, cursor).toFixed(1)}
                </div>
              </div>
              <div className="text-right font-mono-tech text-xs space-y-0.5 shrink-0">
                <div className="font-bold">
                  CORES {(leftState.core_mask & 1 ? 1 : 0) + (leftState.core_mask & 2 ? 1 : 0)}/2 ·
                  BAT {leftState.battery}/10
                </div>
                <div className="text-[11px] uppercase text-[var(--ink-muted)]">
                  {cursor >= duel.left.summary.turns_used
                    ? `${duel.left.summary.outcome.replace("_", " ")} (T${duel.left.summary.turns_used})`
                    : "ACTIVE"}
                </div>
              </div>
            </div>

            {/* Center Turn & Split Dial */}
            <div className="p-3 bg-[var(--surface-recessed)] flex flex-col items-center justify-center text-center">
              <div className="font-mono-tech text-[10px] font-bold uppercase text-[var(--safety-orange)]">
                AI VS AI BROADCAST
              </div>
              <div className="font-display text-3xl font-extrabold leading-none mt-0.5">
                T{String(cursor).padStart(2, "0")}
                <span className="text-base text-[var(--ink-muted)]">
                  {" "}
                  / {String(duel.max_turns).padStart(2, "0")}
                </span>
              </div>
              <div className="font-mono-tech text-[10px] text-[var(--ink-muted)] mt-1">
                {duel.first_divergence_turn
                  ? `FIRST SPLIT: T${String(duel.first_divergence_turn).padStart(2, "0")}`
                  : "IDENTICAL ROUTE"}
              </div>
            </div>

            {/* Lane 02 Score Plate */}
            <div className="p-3.5 flex items-center justify-between gap-3">
              <div className="font-mono-tech text-xs space-y-0.5 shrink-0">
                <div className="font-bold">
                  CORES {(rightState.core_mask & 1 ? 1 : 0) + (rightState.core_mask & 2 ? 1 : 0)}/2
                  · BAT {rightState.battery}/10
                </div>
                <div className="text-[11px] uppercase text-[var(--ink-muted)]">
                  {cursor >= duel.right.summary.turns_used
                    ? `${duel.right.summary.outcome.replace("_", " ")} (T${duel.right.summary.turns_used})`
                    : "ACTIVE"}
                </div>
              </div>
              <div className="text-right min-w-0">
                <div
                  className="font-mono-tech text-[10px] font-bold uppercase text-[var(--safety-orange)] truncate max-w-[240px]"
                  title={duel.right.label}
                >
                  LANE 02 · {duel.right.label}
                </div>
                <div className="font-display text-3xl font-extrabold leading-none mt-0.5">
                  {scoreAtCursor(duel.right.trace, cursor) >= 0 ? "+" : ""}
                  {scoreAtCursor(duel.right.trace, cursor).toFixed(1)}
                </div>
              </div>
            </div>
          </section>

          {/* TWIN BOARDS WITH VERTICAL VS SPINE */}
          <section className="grid grid-cols-1 lg:grid-cols-[1fr_44px_1fr] gap-3 items-center">
            <div className="spec-card p-4">
              <StationBoard
                layout={duel.layout}
                state={leftState}
                lastResult={traceStepToResult(leftStep)}
                trail={trailAtCursor(duel.left.trace, cursor)}
                title={`L1 · ${duel.left.label}`}
                subtitle={`T${Math.min(cursor, duel.left.summary.turns_used)} / ${duel.left.summary.turns_used}T`}
                compact
              />
            </div>

            <div className="hidden lg:flex flex-col items-center justify-center gap-2">
              <div className="w-0.5 h-20 bg-[var(--rule-strong)]" />
              <div className="w-10 h-10 bg-[var(--ink)] text-[var(--surface)] font-display text-xl font-extrabold flex items-center justify-center border-2 border-[var(--rule-strong)]">
                VS
              </div>
              <div className="w-0.5 h-20 bg-[var(--rule-strong)]" />
            </div>

            <div className="spec-card p-4">
              <StationBoard
                layout={duel.layout}
                state={rightState}
                lastResult={traceStepToResult(rightStep)}
                trail={trailAtCursor(duel.right.trace, cursor)}
                title={`L2 · ${duel.right.label}`}
                subtitle={`T${Math.min(cursor, duel.right.summary.turns_used)} / ${duel.right.summary.turns_used}T`}
                compact
              />
            </div>
          </section>

          {/* BROADCAST PLAYBACK, SCRUBBER & DIVERGENCE DECK */}
          <section className="spec-card p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  onClick={() => {
                    if (cursor >= duel.max_turns) {
                      setCursor(0);
                      setPlaying(true);
                    } else {
                      setPlaying((p) => !p);
                    }
                  }}
                  className="mech-btn mech-btn-primary px-3.5 py-1.5 text-xs font-mono-tech uppercase"
                >
                  {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                  <span>{playing ? "PAUSE" : "PLAY"}</span>
                </button>
                <button
                  onClick={() => {
                    setPlaying(false);
                    setCursor((c) => Math.max(0, c - 1));
                  }}
                  className="mech-btn mech-btn-surface px-2.5 py-1.5 text-xs font-mono-tech"
                >
                  <ChevronLeft className="w-3.5 h-3.5" />
                </button>
                <button
                  onClick={() => {
                    setPlaying(false);
                    setCursor((c) => Math.min(duel.max_turns, c + 1));
                  }}
                  className="mech-btn mech-btn-surface px-2.5 py-1.5 text-xs font-mono-tech"
                >
                  <ChevronRight className="w-3.5 h-3.5" />
                </button>
                <button
                  onClick={() => {
                    setPlaying(false);
                    setCursor(0);
                  }}
                  className="mech-btn mech-btn-surface px-2.5 py-1.5 text-xs font-mono-tech uppercase"
                >
                  <RotateCcw className="w-3.5 h-3.5" /> T00
                </button>
                <button
                  onClick={() => {
                    setPlaying(false);
                    setCursor(duel.max_turns);
                  }}
                  className="mech-btn mech-btn-ink px-3 py-1.5 text-xs font-mono-tech uppercase"
                >
                  <FastForward className="w-3.5 h-3.5" /> FINISH
                </button>
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                {[1, 2, 4, 8].map((hz) => (
                  <button
                    key={hz}
                    onClick={() => setSpeedHz(hz)}
                    className={`mech-btn px-2 py-1 text-[11px] font-mono-tech ${
                      speedHz === hz ? "mech-btn-ink" : "mech-btn-surface"
                    }`}
                  >
                    {hz}×
                  </button>
                ))}
                {duel.first_divergence_turn !== null && (
                  <button
                    onClick={() => {
                      setPlaying(false);
                      setCursor(duel.first_divergence_turn!);
                    }}
                    className="mech-btn mech-btn-surface px-3 py-1.5 text-[11px] font-mono-tech uppercase"
                    title="Jump to the exact first turn where Lane 01 and Lane 02 choose different actions"
                  >
                    <GitBranch className="w-3.5 h-3.5 text-[var(--safety-orange)]" /> SPLIT T
                    {String(duel.first_divergence_turn).padStart(2, "0")}
                  </button>
                )}
                <button
                  onClick={() => setShowQValues((v) => !v)}
                  className={`mech-btn px-3 py-1.5 text-[11px] font-mono-tech uppercase ${
                    showQValues ? "mech-btn-ink" : "mech-btn-surface"
                  }`}
                >
                  <Eye className="w-3.5 h-3.5" /> {showQValues ? "HIDE Q-VALUES" : "SHOW Q-VALUES"}
                </button>
              </div>
            </div>

            {/* Scrubber Slider */}
            <div className="flex items-center gap-3 font-mono-tech text-xs">
              <span className="text-[var(--ink-muted)] font-bold">T00</span>
              <input
                type="range"
                min={0}
                max={duel.max_turns}
                value={cursor}
                onChange={(e) => {
                  setPlaying(false);
                  setCursor(Number(e.target.value));
                }}
                className="flex-1 accent-[var(--safety-orange)] cursor-pointer"
                aria-label="Duel Turn Scrubber"
              />
              <span className="text-[var(--ink-muted)] font-bold">
                T{String(duel.max_turns).padStart(2, "0")}
              </span>
            </div>
          </section>

          {/* WINNER RUBBER STAMP & HEAD-TO-HEAD COMPARISON TABLE */}
          {finishedPlayback && (
            <section className="spec-card p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-4 border-b-2 border-[var(--rule-strong)] pb-3">
                <motion.div
                  initial={{ scale: 1.25, rotate: -4, opacity: 0 }}
                  animate={{ scale: 1, rotate: -1, opacity: 1 }}
                  transition={{ type: "spring", stiffness: 460, damping: 24 }}
                  className="inline-flex items-center gap-2.5 px-4 py-2 border-3 font-display text-2xl font-extrabold uppercase tracking-wider"
                  style={{
                    borderColor:
                      duel.winner === "left"
                        ? "var(--cobalt)"
                        : duel.winner === "right"
                          ? "var(--safety-orange)"
                          : "var(--forest)",
                    backgroundColor:
                      duel.winner === "left"
                        ? "var(--cobalt-tint)"
                        : duel.winner === "right"
                          ? "var(--safety-orange-tint)"
                          : "var(--forest-tint)",
                    color:
                      duel.winner === "left"
                        ? "var(--cobalt)"
                        : duel.winner === "right"
                          ? "var(--safety-orange)"
                          : "var(--forest)",
                  }}
                >
                  <Trophy className="w-5 h-5" />
                  <span>
                    {duel.winner === "left"
                      ? `LANE 01 WINS · ${duel.left.label}`
                      : duel.winner === "right"
                        ? `LANE 02 WINS · ${duel.right.label}`
                        : "EXACT DRAW"}
                  </span>
                </motion.div>

                <div className="font-mono-tech text-xs font-bold text-[var(--ink-secondary)]">
                  {duel.win_reason}
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full font-mono-tech text-xs text-left">
                  <thead className="border-b-2 border-[var(--rule-strong)] text-[10px] uppercase text-[var(--ink-muted)]">
                    <tr>
                      <th className="py-2 pr-3">METRIC</th>
                      <th className="py-2 pr-3 text-[var(--cobalt)]">L1: {duel.left.label}</th>
                      <th className="py-2 text-[var(--safety-orange)]">L2: {duel.right.label}</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--rule-hairline)]">
                    <tr>
                      <td className="py-1.5 pr-3 text-[var(--ink-muted)]">OUTCOME</td>
                      <td className="py-1.5 pr-3 font-bold uppercase">
                        {duel.left.summary.outcome.replace("_", " ")}
                      </td>
                      <td className="py-1.5 font-bold uppercase">
                        {duel.right.summary.outcome.replace("_", " ")}
                      </td>
                    </tr>
                    <tr>
                      <td className="py-1.5 pr-3 text-[var(--ink-muted)]">TURNS (PAR {duel.layout.min_turns ?? "?"}T)</td>
                      <td className="py-1.5 pr-3 font-bold">{duel.left.summary.turns_used}T</td>
                      <td className="py-1.5 font-bold">{duel.right.summary.turns_used}T</td>
                    </tr>
                    <tr>
                      <td className="py-1.5 pr-3 text-[var(--ink-muted)]">UNDISCOUNTED SCORE</td>
                      <td className="py-1.5 pr-3 font-bold">
                        {duel.left.summary.score >= 0 ? "+" : ""}
                        {duel.left.summary.score.toFixed(1)}
                      </td>
                      <td className="py-1.5 font-bold">
                        {duel.right.summary.score >= 0 ? "+" : ""}
                        {duel.right.summary.score.toFixed(1)}
                      </td>
                    </tr>
                    <tr>
                      <td className="py-1.5 pr-3 text-[var(--ink-muted)]">DISCOUNTED RETURN (γ=0.97)</td>
                      <td className="py-1.5 pr-3">{duel.left.summary.discounted_return.toFixed(3)}</td>
                      <td className="py-1.5">{duel.right.summary.discounted_return.toFixed(3)}</td>
                    </tr>
                    <tr>
                      <td className="py-1.5 pr-3 text-[var(--ink-muted)]">CORES / FINAL BATTERY</td>
                      <td className="py-1.5 pr-3">
                        {duel.left.summary.cores_collected}/2 · {duel.left.summary.final_battery}/10
                      </td>
                      <td className="py-1.5">
                        {duel.right.summary.cores_collected}/2 · {duel.right.summary.final_battery}/10
                      </td>
                    </tr>
                    <tr>
                      <td className="py-1.5 pr-3 text-[var(--ink-muted)]">PULSE HITS / BUMPS / RECHARGES</td>
                      <td className="py-1.5 pr-3">
                        {duel.left.summary.pulse_hits} / {duel.left.summary.bumps} /{" "}
                        {duel.left.summary.recharges}
                      </td>
                      <td className="py-1.5">
                        {duel.right.summary.pulse_hits} / {duel.right.summary.bumps} /{" "}
                        {duel.right.summary.recharges}
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {/* OPTIONAL SIDE-BY-SIDE BELLMAN Q-VALUE INSPECTORS */}
          {showQValues && (
            <section className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className="space-y-1.5">
                <div className="font-mono-tech text-[10px] font-bold uppercase text-[var(--cobalt)] px-1">
                  L1 DECISION AT TURN {Math.min(cursor, duel.left.summary.turns_used)} ·{" "}
                  {duel.left.label}
                </div>
                <QValueInspector step={leftInspect} isTabular={duel.left.is_tabular} />
              </div>
              <div className="space-y-1.5">
                <div className="font-mono-tech text-[10px] font-bold uppercase text-[var(--safety-orange)] px-1">
                  L2 DECISION AT TURN {Math.min(cursor, duel.right.summary.turns_used)} ·{" "}
                  {duel.right.label}
                </div>
                <QValueInspector step={rightInspect} isTabular={duel.right.is_tabular} />
              </div>
            </section>
          )}
        </>
      )}
    </div>
  );
}
