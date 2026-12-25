"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { motion } from "motion/react";
import { ArrowRight, HelpCircle, Pause, Play } from "lucide-react";
import { api } from "@/lib/api";
import { useGameMind } from "@/lib/GameMindContext";
import type { EpisodeTraceData } from "@/lib/types";
import { StationBoard } from "@/components/StationBoard";

const DIRECTORY = [
  { code: "01", href: "/setup", title: "MISSION SETUP", desc: "Built-in fixtures, seeded random map generator, BFS verification" },
  { code: "02", href: "/play", title: "DRONE COCKPIT", desc: "Manual turn-based control with 10-cell battery & pulse forecast" },
  { code: "03", href: "/train", title: "RL WORKBENCH", desc: "Train Q-Learning, SARSA, or DQN with live decoupled telemetry" },
  { code: "04", href: "/watch", title: "FILM INSPECTOR", desc: "Turn-by-turn Q-values, Bellman backups & schematic heatmaps" },
  { code: "05", href: "/challenge", title: "HUMAN VS AI DUEL", desc: "Independent lockstep race against any frozen trained policy" },
  { code: "06", href: "/compare", title: "BENCHMARK DOSSIER", desc: "27-run comparison, seed curves, baselines & Matplotlib exports" },
  { code: "07", href: "/models", title: "ARTIFACT CATALOG", desc: "Inspect compatibility, pin, rename, resume, or remove checkpoints" },
];

export default function HomePage() {
  const { bootstrap, currentLayout, loadedModel, setTutorialOpen } = useGameMind();
  const [attractTrace, setAttractTrace] = useState<EpisodeTraceData | null>(null);
  const [attractCursor, setAttractCursor] = useState(0);
  const [attractPlaying, setAttractPlaying] = useState(true);

  // Load frozen policy trajectory on current layout for live Attract-Mode playback
  useEffect(() => {
    if (!currentLayout) return;
    let cancelled = false;
    void api
      .watchEvaluateModel(
        loadedModel?.compatible ? (loadedModel.artifact_id ?? undefined) : undefined,
        currentLayout.layout_id
      )
      .then((res) => {
        if (!cancelled) {
          setAttractTrace(res.trace);
          setAttractCursor(0);
        }
      })
      .catch(() => {
        if (!cancelled) setAttractTrace(null);
      });
    return () => {
      cancelled = true;
    };
  }, [currentLayout, loadedModel?.artifact_id, loadedModel?.compatible]);

  // Smooth Attract-Mode loop (pauses briefly at final winning frame before resetting)
  useEffect(() => {
    if (!attractPlaying || !attractTrace || attractTrace.steps.length === 0) return;
    const total = attractTrace.steps.length;
    const delay = attractCursor >= total ? 1800 : 560;
    const id = window.setTimeout(() => {
      setAttractCursor((c) => (c >= total ? 0 : c + 1));
    }, delay);
    return () => window.clearTimeout(id);
  }, [attractPlaying, attractTrace, attractCursor]);

  const fallbackStart = currentLayout
    ? {
        x:
          currentLayout.rows.findIndex((r) => r.includes("S")) >= 0
            ? currentLayout.rows[currentLayout.rows.findIndex((r) => r.includes("S"))].indexOf("S")
            : 0,
        y: Math.max(0, currentLayout.rows.findIndex((r) => r.includes("S"))),
        battery: 10,
        core_mask: 0,
        turns_used: 0,
      }
    : null;

  const activeBoardLayout = attractTrace?.layout ?? currentLayout;
  const activeStep =
    attractTrace && attractCursor > 0
      ? attractTrace.steps[Math.min(attractCursor, attractTrace.steps.length) - 1]
      : null;
  const activeState = activeStep ? activeStep.next_state : (attractTrace?.initial_state ?? fallbackStart);
  const attractTrail: [number, number][] | undefined = attractTrace
    ? [
        [attractTrace.initial_state.x, attractTrace.initial_state.y],
        ...attractTrace.steps
          .slice(0, attractCursor)
          .map((s): [number, number] => [s.next_state.x, s.next_state.y]),
      ]
    : undefined;
  const runningScore = attractTrace
    ? attractTrace.steps.slice(0, attractCursor).reduce((a, s) => a + s.reward_tenths, 0) / 10
    : 0;

  return (
    <div className="grid grid-cols-1 xl:grid-cols-[1.12fr_0.88fr] gap-6 items-start">
      {/* LEFT: Live Attract-Mode Schematic Stage */}
      <section className="spec-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b-2 border-[var(--rule-strong)] pb-3">
          <div>
            <div className="font-mono-tech text-[10px] font-bold uppercase tracking-widest text-[var(--safety-orange)]">
              LIVE ATTRACT DEMO · {attractTrace ? attractTrace.controller_name : "STANDBY"}
            </div>
            <h2 className="font-display text-2xl font-extrabold uppercase tracking-wider leading-tight">
              {activeBoardLayout?.name ?? "Mission 01 — Relay Station"}
            </h2>
          </div>
          <div className="flex items-center gap-2">
            {attractTrace && (
              <button
                onClick={() => setAttractPlaying((p) => !p)}
                className="mech-btn mech-btn-surface px-3 py-1.5 text-[11px] font-mono-tech uppercase"
              >
                {attractPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                <span>{attractPlaying ? "PAUSE" : "PLAY"}</span>
              </button>
            )}
            <Link
              href="/watch"
              className="mech-btn mech-btn-ink px-3 py-1.5 text-[11px] font-mono-tech uppercase"
            >
              INSPECT Q-VALUES →
            </Link>
          </div>
        </div>

        {/* Oversized Schematic Board */}
        {activeBoardLayout && activeState && (
          <StationBoard
            layout={activeBoardLayout}
            state={activeState}
            trail={attractTrail}
            lastResult={
              activeStep
                ? {
                    prev_state: activeStep.prev_state,
                    action: activeStep.action,
                    action_label: activeStep.action_label,
                    next_state: activeStep.next_state,
                    reward_tenths: activeStep.reward_tenths,
                    reward: activeStep.reward,
                    outcome: activeStep.outcome,
                    events: activeStep.events,
                    bumped: activeStep.events.some((e) => e.kind === "bump"),
                    pulse_hit: activeStep.events.some((e) => e.kind === "pulse_hit"),
                    recharged: activeStep.events.some((e) => e.kind === "recharge"),
                    picked_core: activeStep.events.some((e) => e.kind === "pickup_a")
                      ? "A"
                      : activeStep.events.some((e) => e.kind === "pickup_b")
                        ? "B"
                        : null,
                  }
                : null
            }
          />
        )}

        {/* Live Telemetry Tape Strip under Board */}
        <div className="spec-recessed p-3 flex flex-wrap items-center justify-between gap-3 font-mono-tech text-xs">
          <div className="flex items-center gap-3">
            <span className="px-2 py-0.5 bg-[var(--ink)] text-[var(--surface)] font-bold text-[11px]">
              T{String(attractCursor).padStart(2, "0")}/
              {String(attractTrace?.steps.length ?? 0).padStart(2, "0")}
            </span>
            <span className="text-[var(--ink-secondary)]">
              {activeStep
                ? activeStep.events[activeStep.events.length - 1]?.message ??
                  `Action: ${activeStep.action_label}`
                : "Robot docked at S with 10/10 battery. Autonomous policy ready."}
            </span>
          </div>
          <span className="font-bold text-[var(--forest)] shrink-0">
            SCORE {runningScore >= 0 ? `+${runningScore.toFixed(1)}` : runningScore.toFixed(1)}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-3 pt-1">
          <Link
            href="/play"
            className="mech-btn mech-btn-primary px-5 py-2.5 font-display text-lg tracking-wider uppercase"
          >
            <span>PILOT THIS MISSION</span>
            <ArrowRight className="w-4 h-4" />
          </Link>
          <Link
            href="/challenge"
            className="mech-btn mech-btn-surface px-4 py-2.5 font-display text-lg tracking-wider uppercase"
          >
            RACE THIS AI →
          </Link>
          <button
            onClick={() => setTutorialOpen(true)}
            className="mech-btn mech-btn-surface px-3.5 py-2.5 text-xs font-mono-tech uppercase ml-auto"
          >
            <HelpCircle className="w-3.5 h-3.5" />
            <span>OPERATOR MANUAL</span>
          </button>
        </div>
      </section>

      {/* RIGHT: Swiss Field Manual Cover & Numbered Directory */}
      <section className="space-y-5">
        {/* Masthead Spec Sheet */}
        <div className="spec-card p-6 space-y-4">
          <div className="flex items-center justify-between border-b border-[var(--rule-hairline)] pb-2 font-mono-tech text-[11px] uppercase text-[var(--ink-muted)]">
            <span>FIELD MANUAL · AML RL BENCHMARK</span>
            <span>OFFLINE EDITION</span>
          </div>

          <div>
            <h1 className="font-display text-6xl sm:text-7xl font-extrabold uppercase tracking-tight leading-[0.88] text-[var(--ink)]">
              LAST <span className="text-[var(--safety-orange)]">CHARGE</span>
            </h1>
            <p className="text-sm text-[var(--ink-secondary)] mt-3 leading-relaxed">
              Ten units of charge. Two stranded memory cores (
              <strong style={{ color: "var(--cobalt)" }}>A</strong> &amp;{" "}
              <strong style={{ color: "var(--signal-brass)" }}>B</strong>). Pulsing electrical
              floors firing on turns 2, 5, 8…. A greedy path reaches the second core just as the
              battery dies. Compare human intuition against{" "}
              <strong className="text-[var(--ink)]">Q-Learning, SARSA, and DQN</strong>.
            </p>
          </div>

          {/* 3-Cell Hardware Spec Readout */}
          <div className="grid grid-cols-3 border-2 border-[var(--rule-strong)] divide-x-2 divide-[var(--rule-strong)] bg-[var(--surface-recessed)]">
            <div className="p-2.5">
              <div className="font-mono-tech text-[10px] uppercase text-[var(--ink-muted)]">
                BENCH RUNS
              </div>
              <div className="font-display text-3xl font-extrabold leading-none mt-0.5">
                {bootstrap?.counts.runs ?? 0}
              </div>
            </div>
            <div className="p-2.5">
              <div className="font-mono-tech text-[10px] uppercase text-[var(--ink-muted)]">
                SAVED ARTIFACTS
              </div>
              <div className="font-display text-3xl font-extrabold leading-none mt-0.5">
                {bootstrap?.counts.models ?? 0}
              </div>
            </div>
            <div className="p-2.5">
              <div className="font-mono-tech text-[10px] uppercase text-[var(--ink-muted)]">
                MAP OPTIMUM
              </div>
              <div className="font-display text-3xl font-extrabold leading-none mt-0.5 text-[var(--safety-orange)]">
                {currentLayout?.min_turns ?? 14}T
              </div>
            </div>
          </div>
        </div>

        {/* Numbered Typographic Section Index (replaces 3x2 AI card grid!) */}
        <div className="spec-card">
          <div className="px-4 py-2 border-b-2 border-[var(--rule-strong)] bg-[var(--surface-recessed)] flex items-center justify-between font-mono-tech text-[10px] font-bold uppercase tracking-widest text-[var(--ink-muted)]">
            <span>SECTION DIRECTORY</span>
            <span>SELECT MODULE</span>
          </div>
          <div className="divide-y divide-[var(--rule-hairline)]">
            {DIRECTORY.map((item, idx) => (
              <motion.div
                key={item.href}
                initial={{ opacity: 0, x: -6 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ delay: idx * 0.03, duration: 0.18 }}
              >
                <Link
                  href={item.href}
                  className="flex items-center justify-between gap-4 px-4 py-3 hover:bg-[var(--surface-hover)] transition-colors group"
                >
                  <div className="flex items-baseline gap-3.5 min-w-0">
                    <span className="font-mono-tech text-xs font-bold text-[var(--safety-orange)] shrink-0">
                      {item.code}
                    </span>
                    <div className="min-w-0">
                      <div className="font-display text-xl font-bold uppercase tracking-wider leading-none text-[var(--ink)] group-hover:text-[var(--safety-orange)] transition-colors">
                        {item.title}
                      </div>
                      <div className="text-xs text-[var(--ink-muted)] truncate mt-0.5">
                        {item.desc}
                      </div>
                    </div>
                  </div>
                  <ArrowRight className="w-4 h-4 text-[var(--ink-muted)] group-hover:text-[var(--safety-orange)] group-hover:translate-x-1 transition-all shrink-0" />
                </Link>
              </motion.div>
            ))}
          </div>
        </div>
      </section>
    </div>
  );
}
