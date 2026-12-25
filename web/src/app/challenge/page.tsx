"use client";

import React, { Suspense, useCallback, useEffect, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { motion } from "motion/react";
import {
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  Bot,
  ChevronLeft,
  ChevronRight,
  Cpu,
  FastForward,
  Lock,
  RotateCcw,
  Square,
  Swords,
  Trophy,
  User,
} from "lucide-react";
import { api } from "@/lib/api";
import { useGameMind } from "@/lib/GameMindContext";
import { soundFx } from "@/lib/sound";
import type { ChallengeSessionData, ModelArtifactRecord, StateData } from "@/lib/types";
import { StationBoard } from "@/components/StationBoard";
import { AiDuelArena } from "@/components/AiDuelArena";

function ChallengeContent() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const { bootstrap, currentLayout, loadedModel, settings, notify, refreshBootstrap } =
    useGameMind();
  const [duelMode, setDuelMode] = useState<"human_vs_ai" | "ai_vs_ai">(() =>
    searchParams.get("mode") === "ai" ? "ai_vs_ai" : "human_vs_ai"
  );
  const [session, setSession] = useState<ChallengeSessionData | null>(null);
  const [compatibleModels, setCompatibleModels] = useState<ModelArtifactRecord[]>([]);
  const [selectedArtifactId, setSelectedArtifactId] = useState<string>("");
  const [busy, setBusy] = useState(false);
  const [switchingOpponent, setSwitchingOpponent] = useState(false);
  const [reviewCursor, setReviewCursor] = useState<number | null>(null);
  const [pressedAction, setPressedAction] = useState<number | null>(null);

  const soundOn = settings.sound_enabled ?? true;
  const artifactParam = searchParams.get("artifact");

  const startFresh = useCallback(
    async (practice = false, explicitArtifactId?: string) => {
      setReviewCursor(null);
      setSwitchingOpponent(true);
      const targetId =
        explicitArtifactId ?? (selectedArtifactId || loadedModel?.artifact_id || undefined);
      try {
        const res = await api.startChallenge(targetId, practice);
        setSession(res.session);
        setSelectedArtifactId(res.session.model_artifact_id);
        await refreshBootstrap();
        if (res.transfer_warning) notify(res.transfer_warning);
      } catch (e) {
        notify(e instanceof Error ? e.message : "Could not start Duel", true);
      } finally {
        setSwitchingOpponent(false);
      }
    },
    [selectedArtifactId, loadedModel?.artifact_id, notify, refreshBootstrap]
  );

  // Always refresh the compatible models list whenever the active map or total model count changes
  // (includes BOTH final inference models and checkpoints so newly trained models show immediately).
  useEffect(() => {
    let cancelled = false;
    void api
      .listModels({ current_map_only: true })
      .then((mRes) => {
        if (cancelled) return;
        const compat = mRes.models.filter((m) => m.compatible);
        setCompatibleModels(compat);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [currentLayout?.layout_id, bootstrap?.counts.models]);

  // Synchronize active Duel session on mount or whenever user selects a new opponent via ?artifact=
  useEffect(() => {
    let cancelled = false;
    async function syncChallenge() {
      try {
        const [chRes, modRes] = await Promise.all([
          api.getChallenge(),
          api.listModels({ current_map_only: true }),
        ]);
        if (cancelled) return;
        const compat = modRes.models.filter((m) => m.compatible);
        setCompatibleModels(compat);

        const existing = chRes.session;
        const activeLayoutId = currentLayout?.layout_id ?? modRes.current_layout_id;

        // 1. Explicit ?artifact=<id> from Models / Setup ALWAYS starts a fresh duel with THAT model.
        if (artifactParam) {
          if (
            existing &&
            existing.model_artifact_id === artifactParam &&
            existing.layout.layout_id === activeLayoutId &&
            !existing.both_finished
          ) {
            setSession(existing);
            setSelectedArtifactId(existing.model_artifact_id);
          } else {
            const started = await api.startChallenge(artifactParam, false);
            if (!cancelled) {
              setSession(started.session);
              setSelectedArtifactId(started.session.model_artifact_id);
              await refreshBootstrap();
            }
          }
          return;
        }

        // 2. If an existing duel matches the current map AND the currently loaded model, keep it.
        const loadedMatchesMap = Boolean(loadedModel?.artifact_id && loadedModel.compatible);
        if (
          existing &&
          existing.layout.layout_id === activeLayoutId &&
          (!loadedMatchesMap || existing.model_artifact_id === loadedModel?.artifact_id)
        ) {
          setSession(existing);
          setSelectedArtifactId(existing.model_artifact_id);
          return;
        }

        // 3. Otherwise auto-start with the loaded compatible model (or newest compatible model).
        const pickId =
          (loadedMatchesMap ? loadedModel?.artifact_id : null) ?? compat[0]?.artifact_id ?? null;
        if (pickId) {
          const started = await api.startChallenge(pickId, false);
          if (!cancelled) {
            setSession(started.session);
            setSelectedArtifactId(started.session.model_artifact_id);
            await refreshBootstrap();
          }
        } else {
          setSession(null);
          setSelectedArtifactId("");
        }
      } catch {
        // ignore transient load error
      }
    }
    void syncChallenge();
    return () => {
      cancelled = true;
    };
  }, [
    artifactParam,
    currentLayout?.layout_id,
    loadedModel?.artifact_id,
    loadedModel?.compatible,
    refreshBootstrap,
  ]);

  const handleSelectOpponent = async (newArtifactId: string) => {
    if (!newArtifactId || switchingOpponent) return;
    setSelectedArtifactId(newArtifactId);
    // Keep URL clean so refreshing doesn't revert to an old ?artifact= query param.
    if (artifactParam && artifactParam !== newArtifactId) {
      router.replace(`/challenge?artifact=${encodeURIComponent(newArtifactId)}`);
    }
    await startFresh(false, newArtifactId);
  };

  const sendAction = useCallback(
    async (action: number) => {
      if (busy || !session || session.paused || session.human.outcome !== "ongoing") return;
      setBusy(true);
      setPressedAction(action);
      window.setTimeout(() => setPressedAction((cur) => (cur === action ? null : cur)), 130);
      try {
        const res = await api.stepChallenge(action);
        setSession(res.session);
        soundFx.playForStepResult(soundOn, res.session.human.last_result);
        if (res.session.both_finished) {
          await refreshBootstrap();
        }
      } catch (e) {
        notify(e instanceof Error ? e.message : "Move failed", true);
      } finally {
        setBusy(false);
      }
    },
    [busy, session, soundOn, notify, refreshBootstrap]
  );

  useEffect(() => {
    if (!session || !session.human_finished_first || session.paused) return;
    const id = window.setInterval(() => {
      void api
        .stepChallengeAi()
        .then((res) => {
          setSession(res.session);
          if (res.session.both_finished) void refreshBootstrap();
        })
        .catch(() => {});
    }, 350);
    return () => window.clearInterval(id);
  }, [session, refreshBootstrap]);

  const skipAi = async () => {
    try {
      const res = await api.skipChallengeAi();
      setSession(res.session);
      if (res.session.both_finished) await refreshBootstrap();
    } catch (e) {
      notify(e instanceof Error ? e.message : "Skip failed", true);
    }
  };

  const rematch = async () => {
    setReviewCursor(null);
    try {
      const res = await api.rematchChallenge();
      setSession(res.session);
    } catch (e) {
      notify(e instanceof Error ? e.message : "Rematch failed", true);
    }
  };

  const handleBoardClick = (tx: number, ty: number) => {
    if (!session || session.paused || session.human.outcome !== "ongoing" || busy) return;
    const dx = tx - session.human.state.x;
    const dy = ty - session.human.state.y;
    if (dx === 0 && dy === 0) void sendAction(4);
    else if (dx === 0 && dy === -1) void sendAction(0);
    else if (dx === 1 && dy === 0) void sendAction(1);
    else if (dx === 0 && dy === 1) void sendAction(2);
    else if (dx === -1 && dy === 0) void sendAction(3);
  };

  useEffect(() => {
    if (duelMode !== "human_vs_ai") return;
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.repeat) return;

      if (reviewCursor !== null && session) {
        const maxLen = Math.max(session.human.steps.length, session.ai.steps.length);
        if (e.key === "ArrowRight") {
          e.preventDefault();
          setReviewCursor((c) => Math.min(maxLen, (c ?? 0) + 1));
        } else if (e.key === "ArrowLeft") {
          e.preventDefault();
          setReviewCursor((c) => Math.max(0, (c ?? 0) - 1));
        }
        return;
      }

      const keyMap: Record<string, number> = {
        ArrowUp: 0,
        w: 0,
        W: 0,
        ArrowRight: 1,
        d: 1,
        D: 1,
        ArrowDown: 2,
        s: 2,
        S: 2,
        ArrowLeft: 3,
        a: 3,
        A: 3,
        " ": 4,
      };
      if (e.key in keyMap) {
        e.preventDefault();
        void sendAction(keyMap[e.key]);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [duelMode, sendAction, reviewCursor, session]);

  const finalModels = compatibleModels.filter((m) => m.kind === "inference");
  const ckptModels = compatibleModels.filter((m) => m.kind === "checkpoint");

  const modeSwitchStrip = (
    <section className="spec-card p-3 flex flex-wrap items-center justify-between gap-3">
      <div className="flex flex-wrap items-center gap-2">
        <button
          onClick={() => setDuelMode("human_vs_ai")}
          className={`mech-btn px-3.5 py-1.5 text-xs font-mono-tech uppercase ${
            duelMode === "human_vs_ai" ? "mech-btn-primary" : "mech-btn-surface"
          }`}
        >
          <User className="w-3.5 h-3.5" /> HUMAN VS AI
        </button>
        <button
          onClick={() => setDuelMode("ai_vs_ai")}
          className={`mech-btn px-3.5 py-1.5 text-xs font-mono-tech uppercase ${
            duelMode === "ai_vs_ai" ? "mech-btn-primary" : "mech-btn-surface"
          }`}
        >
          <Bot className="w-3.5 h-3.5" /> AI VS AI BATTLE
        </button>
      </div>
      <div className="font-mono-tech text-[11px] text-[var(--ink-muted)]">
        {compatibleModels.length} COMPATIBLE MODEL{compatibleModels.length === 1 ? "" : "S"} ON{" "}
        <strong className="text-[var(--ink)]">{currentLayout?.name ?? "ACTIVE MAP"}</strong>
      </div>
    </section>
  );

  if (duelMode === "ai_vs_ai") {
    return (
      <div className="space-y-4">
        {modeSwitchStrip}
        <AiDuelArena compatibleModels={compatibleModels} />
      </div>
    );
  }

  const opponentPickerBar = (
    <section className="spec-card p-3 flex flex-wrap items-center justify-between gap-3">
      <div className="flex flex-wrap items-center gap-2.5 min-w-0">
        <span className="px-2 py-0.5 bg-[var(--ink)] text-[var(--surface)] font-mono-tech text-[10px] font-bold uppercase shrink-0">
          05 · DUEL OPPONENT
        </span>
        <span className="font-mono-tech text-xs font-bold text-[var(--ink)] truncate">
          {currentLayout?.name ?? "Active Mission"}
        </span>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <label className="inline-flex items-center gap-2 font-mono-tech text-xs">
          <span className="text-[10px] font-bold uppercase text-[var(--ink-muted)]">AI MODEL:</span>
          <select
            value={selectedArtifactId || session?.model_artifact_id || ""}
            disabled={switchingOpponent || compatibleModels.length === 0}
            onChange={(e) => {
              if (e.target.value) void handleSelectOpponent(e.target.value);
            }}
            className="spec-input px-2.5 py-1.5 text-xs min-w-[260px] max-w-[380px]"
            aria-label="Choose AI Duel Opponent"
          >
            {compatibleModels.length === 0 && (
              <option value="">No trained model on this map yet</option>
            )}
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
          </select>
        </label>

        {compatibleModels.length > 0 ? (
          <button
            disabled={switchingOpponent}
            onClick={() => void startFresh(false, selectedArtifactId || session?.model_artifact_id)}
            className="mech-btn mech-btn-primary px-3 py-1.5 text-[11px] font-mono-tech uppercase"
          >
            <RotateCcw className="w-3.5 h-3.5" /> NEW DUEL
          </button>
        ) : (
          <button
            onClick={() => router.push("/train")}
            className="mech-btn mech-btn-primary px-3 py-1.5 text-[11px] font-mono-tech uppercase"
          >
            <Cpu className="w-3.5 h-3.5" /> TRAIN MODEL FOR THIS MAP
          </button>
        )}
      </div>
    </section>
  );

  if (!session) {
    return (
      <div className="space-y-4">
        {modeSwitchStrip}
        {opponentPickerBar}
        <div className="spec-card p-8 space-y-4">
          <div className="flex items-center gap-2 text-[var(--safety-orange)]">
            <Swords className="w-5 h-5" />
            <h1 className="font-display text-3xl font-extrabold uppercase tracking-wider">
              Human vs AI Duel Arena
            </h1>
          </div>
          <p className="text-sm text-[var(--ink-secondary)]">
            No compatible trained model exists yet for{" "}
            <strong>{currentLayout?.name ?? "this map"}</strong>. Train an agent in{" "}
            <strong>03 TRAIN</strong> (~7s for Q-Learning/SARSA) or switch to a Campaign map with
            pre-trained models in <strong>01 SETUP</strong>.
          </p>
          <div className="flex flex-wrap gap-3">
            <button
              onClick={() => router.push("/train")}
              className="mech-btn mech-btn-primary px-4 py-2 text-xs font-mono-tech uppercase"
            >
              Train AI on This Map →
            </button>
            <button
              onClick={() => router.push("/setup")}
              className="mech-btn mech-btn-surface px-4 py-2 text-xs font-mono-tech uppercase"
            >
              Pick Another Mission in Setup
            </button>
          </div>
        </div>
      </div>
    );
  }

  const maxTraceLen = Math.max(session.human.steps.length, session.ai.steps.length);
  const startState: StateData = {
    x:
      session.layout.rows.findIndex((r) => r.includes("S")) >= 0
        ? session.layout.rows[session.layout.rows.findIndex((r) => r.includes("S"))].indexOf("S")
        : 0,
    y: Math.max(0, session.layout.rows.findIndex((r) => r.includes("S"))),
    battery: 10,
    core_mask: 0,
    turns_used: 0,
  };

  const humanState =
    reviewCursor === null
      ? session.human.state
      : reviewCursor === 0 || session.human.steps.length === 0
        ? startState
        : session.human.steps[Math.min(reviewCursor, session.human.steps.length) - 1].next_state;

  const aiState =
    reviewCursor === null
      ? session.ai.state
      : reviewCursor === 0 || session.ai.steps.length === 0
        ? startState
        : session.ai.steps[Math.min(reviewCursor, session.ai.steps.length) - 1].next_state;

  const winner = session.summary?.winner;
  const hCores = (humanState.core_mask & 1 ? 1 : 0) + (humanState.core_mask & 2 ? 1 : 0);
  const aCores = (aiState.core_mask & 1 ? 1 : 0) + (aiState.core_mask & 2 ? 1 : 0);

  return (
    <div className="space-y-4">
      {modeSwitchStrip}
      {opponentPickerBar}

      {/* BROADCAST VERSUS SCOREBOARD HEADER */}
      <section className="spec-card grid grid-cols-1 md:grid-cols-[1fr_200px_1fr] divide-y-2 md:divide-y-0 md:divide-x-2 divide-[var(--rule-strong)]">
        {/* Human Score Plate */}
        <div className="p-3.5 flex items-center justify-between gap-3">
          <div>
            <div className="font-mono-tech text-[10px] font-bold uppercase text-[var(--cobalt)]">
              LANE 01 · HUMAN PILOT
            </div>
            <div className="font-display text-3xl font-extrabold leading-none mt-0.5">
              {session.human.score >= 0
                ? `+${session.human.score.toFixed(1)}`
                : session.human.score.toFixed(1)}
            </div>
          </div>
          <div className="text-right font-mono-tech text-xs space-y-0.5">
            <div className="font-bold">
              CORES {hCores}/2 · BAT {humanState.battery}/10
            </div>
            <div className="text-[11px] uppercase text-[var(--ink-muted)]">
              {session.human.outcome_label}
            </div>
          </div>
        </div>

        {/* Center Shared Turn Dial */}
        <div className="p-3 bg-[var(--surface-recessed)] flex flex-col items-center justify-center text-center">
          <div className="font-mono-tech text-[10px] font-bold uppercase text-[var(--safety-orange)]">
            {session.is_practice ? "PRACTICE REMATCH" : "COMPETITIVE DUEL"}
          </div>
          <div className="font-display text-3xl font-extrabold leading-none mt-0.5">
            T{String(session.shared_turn).padStart(2, "0")}
          </div>
          <div className="inline-flex items-center gap-1 font-mono-tech text-[9px] uppercase text-[var(--ink-muted)] mt-1">
            <Lock className="w-2.5 h-2.5" />
            <span>{session.hints_allowed ? "HINTS UNLOCKED" : "HINTS LOCKED"}</span>
          </div>
        </div>

        {/* Frozen AI Score Plate */}
        <div className="p-3.5 flex items-center justify-between gap-3">
          <div className="font-mono-tech text-xs space-y-0.5">
            <div className="font-bold">
              CORES {aCores}/2 · BAT {aiState.battery}/10
            </div>
            <div className="text-[11px] uppercase text-[var(--ink-muted)]">
              {session.ai.outcome_label}
            </div>
          </div>
          <div className="text-right min-w-0">
            <div
              className="font-mono-tech text-[10px] font-bold uppercase text-[var(--safety-orange)] truncate max-w-[230px]"
              title={session.ai_label}
            >
              LANE 02 · {session.ai_label}
            </div>
            <div className="font-display text-3xl font-extrabold leading-none mt-0.5">
              {session.ai.score >= 0 ? `+${session.ai.score.toFixed(1)}` : session.ai.score.toFixed(1)}
            </div>
          </div>
        </div>
      </section>

      {/* TWIN BOARDS WITH VERTICAL VS SPINE */}
      <section className="grid grid-cols-1 lg:grid-cols-[1fr_44px_1fr] gap-3 items-center">
        <div className="spec-card p-4">
          <StationBoard
            layout={session.layout}
            state={humanState}
            lastResult={reviewCursor === null ? session.human.last_result : null}
            trail={reviewCursor === null ? session.human.trail : undefined}
            onCellClick={
              reviewCursor === null && session.human.outcome === "ongoing" && !session.paused
                ? handleBoardClick
                : undefined
            }
            title="HUMAN PILOT"
            subtitle={`T${session.human.turns_used} · ${session.human.outcome_label}`}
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
            layout={session.layout}
            state={aiState}
            lastResult={reviewCursor === null ? session.ai.last_result : null}
            trail={reviewCursor === null ? session.ai.trail : undefined}
            title={session.ai_label}
            subtitle={`T${session.ai.turns_used} · ${session.ai.outcome_label}`}
            compact
          />
        </div>
      </section>

      {/* BOTTOM UNIFIED CONTROL DECK OR WINNER STAMP + PAIRED SCRUBBER */}
      <section className="spec-card p-4 flex flex-wrap items-center justify-between gap-4">
        {session.both_finished ? (
          <>
            <motion.div
              initial={{ scale: 1.3, rotate: -4, opacity: 0 }}
              animate={{ scale: 1, rotate: -1, opacity: 1 }}
              transition={{ type: "spring", stiffness: 460, damping: 24 }}
              className="inline-flex items-center gap-2.5 px-4 py-2 border-3 font-display text-2xl font-extrabold uppercase tracking-wider"
              style={{
                borderColor:
                  winner === "human"
                    ? "var(--forest)"
                    : winner === "ai"
                      ? "var(--safety-orange)"
                      : "var(--cobalt)",
                backgroundColor:
                  winner === "human"
                    ? "var(--forest-tint)"
                    : winner === "ai"
                      ? "var(--safety-orange-tint)"
                      : "var(--cobalt-tint)",
                color:
                  winner === "human"
                    ? "var(--forest)"
                    : winner === "ai"
                      ? "var(--safety-orange)"
                      : "var(--cobalt)",
              }}
            >
              <Trophy className="w-5 h-5" />
              <span>
                {winner === "human"
                  ? "HUMAN WINS DUEL"
                  : winner === "ai"
                    ? "AI WINS DUEL"
                    : "EXACT DRAW"}
              </span>
            </motion.div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                onClick={() => setReviewCursor((c) => Math.max(0, (c ?? maxTraceLen) - 1))}
                className="mech-btn mech-btn-surface px-2.5 py-1.5 text-xs font-mono-tech"
              >
                <ChevronLeft className="w-3.5 h-3.5" /> PREV
              </button>
              <span className="font-mono-tech text-xs font-bold px-2">
                REPLAY T{reviewCursor ?? maxTraceLen}/{maxTraceLen}
              </span>
              <button
                onClick={() =>
                  setReviewCursor((c) => Math.min(maxTraceLen, (c ?? maxTraceLen) + 1))
                }
                className="mech-btn mech-btn-surface px-2.5 py-1.5 text-xs font-mono-tech"
              >
                NEXT <ChevronRight className="w-3.5 h-3.5" />
              </button>
              <button
                onClick={() => void rematch()}
                className="mech-btn mech-btn-primary px-3.5 py-1.5 text-xs font-mono-tech uppercase"
              >
                <RotateCcw className="w-3.5 h-3.5" /> PRACTICE REMATCH
              </button>
              <button
                onClick={() =>
                  void startFresh(false, selectedArtifactId || session.model_artifact_id)
                }
                className="mech-btn mech-btn-ink px-3.5 py-1.5 text-xs font-mono-tech uppercase"
              >
                NEW DUEL
              </button>
            </div>
          </>
        ) : (
          <>
            <div className="flex flex-wrap items-center gap-2">
              {(
                [
                  [0, "N", ArrowUp],
                  [3, "W", ArrowLeft],
                  [4, "WAIT", Square],
                  [1, "E", ArrowRight],
                  [2, "S", ArrowDown],
                ] as const
              ).map(([act, lbl, Icon]) => (
                <button
                  key={act}
                  onClick={() => void sendAction(act)}
                  disabled={busy || session.human.outcome !== "ongoing"}
                  className={`mech-btn px-3.5 py-2 text-xs font-mono-tech ${
                    act === 4 ? "mech-btn-ink" : "mech-btn-surface"
                  } ${pressedAction === act ? "is-pressed" : ""}`}
                >
                  <Icon className="w-3.5 h-3.5" /> {lbl}
                </button>
              ))}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {session.human_finished_first && (
                <button
                  onClick={() => void skipAi()}
                  className="mech-btn mech-btn-primary px-3.5 py-2 text-xs font-mono-tech uppercase"
                >
                  <FastForward className="w-3.5 h-3.5" /> SKIP AI FINISH
                </button>
              )}
              <span className="font-mono-tech text-[11px] text-[var(--ink-muted)]">
                KEYS: WASD / ARROWS · SPACE = WAIT · CLICK HUMAN BOARD
              </span>
            </div>
          </>
        )}
      </section>
    </div>
  );
}

export default function ChallengePage() {
  return (
    <Suspense
      fallback={
        <div className="spec-card p-8 font-mono-tech text-xs text-[var(--ink-muted)]">
          LOADING HUMAN VS AI DUEL ARENA...
        </div>
      }
    >
      <ChallengeContent />
    </Suspense>
  );
}
