"use client";

import React, { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { motion } from "motion/react";
import { Eye, Home, Map as MapIcon, RotateCcw, Trophy, XCircle } from "lucide-react";
import { api } from "@/lib/api";
import { useGameMind } from "@/lib/GameMindContext";
import type { EpisodeTraceData, LayoutData } from "@/lib/types";
import { StationBoard } from "@/components/StationBoard";

interface PlayResultPayload {
  kind: "play";
  summary: {
    outcome: string;
    won: boolean;
    score: number;
    discounted_return: number;
    turns_used: number;
    cores_collected: number;
    final_battery: number;
    pulse_hits: number;
    bumps: number;
    recharges: number;
  };
  layout: LayoutData;
  trace: EpisodeTraceData;
  trace_path?: string | null;
}

interface ChallengeResultPayload {
  kind: "challenge";
  summary: {
    winner: "human" | "ai" | "draw";
    is_practice: boolean;
    human: PlayResultPayload["summary"];
    ai: PlayResultPayload["summary"];
  };
  layout: LayoutData;
  human_trace: EpisodeTraceData;
  ai_trace: EpisodeTraceData;
}

export default function ResultsPage() {
  const router = useRouter();
  const { notify } = useGameMind();
  const [payload, setPayload] = useState<PlayResultPayload | ChallengeResultPayload | null>(null);

  useEffect(() => {
    void api
      .getLatestResult()
      .then((res) => setPayload(res.result as PlayResultPayload | ChallengeResultPayload | null))
      .catch(() => {});
  }, []);

  if (!payload) {
    return (
      <div className="spec-card p-8 space-y-4">
        <h1 className="font-display text-3xl font-extrabold uppercase tracking-wider">
          Flight Recorder Sheet
        </h1>
        <p className="text-sm text-[var(--ink-secondary)]">
          Complete a Play mission or Human vs AI Duel to view the full post-mission flight record.
        </p>
        <button
          onClick={() => router.push("/play")}
          className="mech-btn mech-btn-primary px-4 py-2 text-xs font-mono-tech uppercase"
        >
          OPEN DRONE COCKPIT →
        </button>
      </div>
    );
  }

  const trace = payload.kind === "play" ? payload.trace : payload.human_trace;
  const finalState =
    trace.steps.length > 0 ? trace.steps[trace.steps.length - 1].next_state : trace.initial_state;
  const trail: [number, number][] = [
    [trace.initial_state.x, trace.initial_state.y],
    ...trace.steps.map((s): [number, number] => [s.next_state.x, s.next_state.y]),
  ];

  const handleRetry = async () => {
    try {
      await api.startPlay(false, payload.layout.layout_id);
      router.push("/play");
    } catch (e) {
      notify(e instanceof Error ? e.message : "Could not restart mission", true);
    }
  };

  const won =
    payload.kind === "play" ? payload.summary.won : payload.summary.winner === "human";

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[1.1fr_0.9fr] gap-6 items-start">
      <section className="spec-card p-5">
        <StationBoard
          layout={payload.layout}
          state={finalState}
          trail={trail}
          title={`FLIGHT PATH · ${payload.layout.name}`}
          subtitle={`${trace.steps.length}T · OPT ${payload.layout.min_turns ?? "?"}T`}
        />
      </section>

      <section className="spec-card p-6 space-y-5">
        {/* Animated Industrial Rubber Stamp */}
        <motion.div
          initial={{ scale: 1.35, rotate: -6, opacity: 0 }}
          animate={{ scale: 1, rotate: -1.5, opacity: 1 }}
          transition={{ type: "spring", stiffness: 460, damping: 24 }}
          className="inline-flex items-center gap-3 px-4 py-2.5 border-4"
          style={{
            borderColor: won ? "var(--forest)" : "var(--safety-orange)",
            backgroundColor: won ? "var(--forest-tint)" : "var(--safety-orange-tint)",
            color: won ? "var(--forest)" : "var(--safety-orange)",
          }}
        >
          {won ? <Trophy className="w-7 h-7" /> : <XCircle className="w-7 h-7" />}
          <div>
            <div className="font-display text-3xl font-extrabold uppercase tracking-wider leading-none">
              {payload.kind === "play"
                ? payload.summary.won
                  ? "EXTRACTION COMPLETE"
                  : payload.summary.outcome.replace("_", " ").toUpperCase()
                : `DUEL RESULT: ${payload.summary.winner.toUpperCase()}`}
            </div>
            <div className="font-mono-tech text-[10px] font-bold uppercase mt-0.5 text-[var(--ink)]">
              {payload.layout.name} · STATION-V1 FLIGHT RECORD
            </div>
          </div>
        </motion.div>

        {payload.kind === "play" ? (
          <>
            <div className="grid grid-cols-2 border-2 border-[var(--rule-strong)] divide-x-2 divide-y-2 divide-[var(--rule-strong)] font-mono-tech text-xs">
              <div className="p-3">
                <div className="text-[10px] text-[var(--ink-muted)]">UNDISCOUNTED SCORE</div>
                <div className="font-display text-3xl font-extrabold leading-none mt-1">
                  {payload.summary.score >= 0
                    ? `+${payload.summary.score.toFixed(1)}`
                    : payload.summary.score.toFixed(1)}
                </div>
              </div>
              <div className="p-3">
                <div className="text-[10px] text-[var(--ink-muted)]">DISCOUNTED (γ=0.97)</div>
                <div className="font-display text-3xl font-extrabold leading-none mt-1">
                  {payload.summary.discounted_return.toFixed(3)}
                </div>
              </div>
              <div className="p-3">
                <div className="text-[10px] text-[var(--ink-muted)]">TURNS / GAP</div>
                <div className="font-bold text-sm mt-1">
                  {payload.summary.turns_used}T{" "}
                  <span className="text-[var(--ink-muted)]">
                    (
                    {payload.summary.won && payload.layout.min_turns
                      ? `+${payload.summary.turns_used - payload.layout.min_turns} vs opt`
                      : "N/A"}
                    )
                  </span>
                </div>
              </div>
              <div className="p-3">
                <div className="text-[10px] text-[var(--ink-muted)]">CORES / BATTERY</div>
                <div className="font-bold text-sm mt-1">
                  {payload.summary.cores_collected}/2 · {payload.summary.final_battery}/10
                </div>
              </div>
            </div>

            <div className="spec-recessed p-3 font-mono-tech text-xs">
              PULSE HITS: <strong>{payload.summary.pulse_hits}</strong> · WALL BUMPS:{" "}
              <strong>{payload.summary.bumps}</strong> · RECHARGES:{" "}
              <strong>{payload.summary.recharges}</strong>
            </div>
          </>
        ) : (
          <div className="space-y-2.5">
            {(
              [
                ["HUMAN PILOT", payload.summary.human],
                ["FROZEN AI", payload.summary.ai],
              ] as const
            ).map(([lbl, sub]) => (
              <div key={lbl} className="spec-recessed p-3 font-mono-tech text-xs space-y-1">
                <div className="font-bold text-[var(--safety-orange)]">{lbl}</div>
                <div>
                  {sub.outcome.toUpperCase()} · SCORE {sub.score >= 0 ? "+" : ""}
                  {sub.score.toFixed(1)} · {sub.turns_used}T · CORES {sub.cores_collected}/2 · BAT{" "}
                  {sub.final_battery}/10
                </div>
              </div>
            ))}
          </div>
        )}

        <div className="grid grid-cols-2 gap-2.5 pt-2 border-t-2 border-[var(--rule-strong)]">
          {payload.kind === "play" && payload.trace_path && (
            <button
              onClick={() =>
                router.push(`/watch?replay=${encodeURIComponent(payload.trace_path!)}`)
              }
              className="mech-btn mech-btn-primary py-2 text-xs font-mono-tech uppercase"
            >
              <Eye className="w-3.5 h-3.5" /> REPLAY &amp; INSPECT
            </button>
          )}
          <button
            onClick={() => void handleRetry()}
            className="mech-btn mech-btn-ink py-2 text-xs font-mono-tech uppercase"
          >
            <RotateCcw className="w-3.5 h-3.5" /> RETRY MAP
          </button>
          <button
            onClick={() => router.push("/setup")}
            className="mech-btn mech-btn-surface py-2 text-xs font-mono-tech uppercase"
          >
            <MapIcon className="w-3.5 h-3.5" /> NEW MISSION
          </button>
          <button
            onClick={() => router.push("/")}
            className="mech-btn mech-btn-surface py-2 text-xs font-mono-tech uppercase"
          >
            <Home className="w-3.5 h-3.5" /> HOME INDEX
          </button>
        </div>
      </section>
    </div>
  );
}
