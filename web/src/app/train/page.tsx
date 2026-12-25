"use client";

import React, { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { motion } from "motion/react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Eye, Pause, Play, Save, Square } from "lucide-react";
import { api, trainWsUrl } from "@/lib/api";
import { useGameMind } from "@/lib/GameMindContext";
import type { TrainingStatusSnapshot } from "@/lib/types";
import { StationBoard } from "@/components/StationBoard";

export default function TrainPage() {
  const router = useRouter();
  const { bootstrap, currentLayout, settings, notify, refreshBootstrap } = useGameMind();
  const [algorithm, setAlgorithm] = useState<"q_learning" | "sarsa" | "dqn">("q_learning");
  const [steps, setSteps] = useState("150000");
  const [seed, setSeed] = useState("11");
  const [lrOrAlpha, setLrOrAlpha] = useState("0.2");
  const [gamma, setGamma] = useState("0.97");
  const [device, setDevice] = useState<"cpu" | "cuda">("cpu");
  const [speed, setSpeed] = useState<"slow" | "1x" | "5x" | "max">("max");
  const [status, setStatus] = useState<TrainingStatusSnapshot | null>(null);

  const isNight = settings.color_mode === "night";
  const gridStroke = isNight ? "#38342d" : "#cfc6b2";
  const axisStroke = isNight ? "#a9a08f" : "#524d43";
  const tooltipStyle = {
    backgroundColor: isNight ? "#1d1b18" : "#f7f2e7",
    border: `2px solid ${isNight ? "#ede6d6" : "#161513"}`,
    borderRadius: "2px",
    fontSize: 12,
    fontFamily: "var(--font-mono), monospace",
    color: isNight ? "#ede6d6" : "#161513",
  };

  useEffect(() => {
    let closed = false;
    void api
      .getTrainStatus()
      .then((s) => {
        if (!closed) setStatus(s);
      })
      .catch(() => {});

    const ws = new WebSocket(bootstrap?.ws_train_url || trainWsUrl());
    ws.onmessage = (msg) => {
      try {
        const parsed = JSON.parse(msg.data);
        if (parsed.type === "snapshot") {
          setStatus(parsed.data);
        } else if (parsed.type === "event") {
          setStatus(parsed.snapshot);
          const ev = parsed.event;
          if (ev?.type === "completed") {
            notify(
              `Training ${ev.status} at ${Number(ev.step).toLocaleString()} steps (${Math.round(
                ev.steps_per_sec ?? 0
              ).toLocaleString()} steps/s).`
            );
            void refreshBootstrap();
          } else if (ev?.type === "saved") {
            notify(`Saved ${ev.kind} artifact: ${ev.artifact_id}`);
            void refreshBootstrap();
          } else if (ev?.type === "error") {
            notify(`Training error: ${ev.message}`, true);
          }
        }
      } catch {
        // ignore malformed frame
      }
    };
    return () => {
      closed = true;
      ws.close();
    };
  }, [bootstrap?.ws_train_url, notify, refreshBootstrap]);

  const selectAlgo = (a: "q_learning" | "sarsa" | "dqn") => {
    setAlgorithm(a);
    setLrOrAlpha(a === "dqn" ? "0.0005" : "0.2");
  };

  const handleStart = async () => {
    try {
      const stepsNum = Number.parseInt(steps, 10);
      const seedNum = Number.parseInt(seed, 10);
      const lrNum = Number.parseFloat(lrOrAlpha);
      const gammaNum = Number.parseFloat(gamma);
      await api.startTraining({
        algorithm,
        environment_steps: stepsNum,
        seed: seedNum,
        alpha: algorithm === "dqn" ? 0.2 : lrNum,
        dqn_learning_rate: algorithm === "dqn" ? lrNum : 0.0005,
        gamma: gammaNum,
        device,
        speed_mode: speed,
        layout_id: currentLayout?.layout_id,
      });
      notify(`Started ${algorithm.toUpperCase()} training on ${currentLayout?.name ?? currentLayout?.layout_id}.`);
      setStatus(await api.getTrainStatus());
    } catch (e) {
      notify(e instanceof Error ? e.message : "Failed to start training", true);
    }
  };

  const sendCmd = async (
    cmd: "pause" | "resume" | "set_speed" | "save" | "stop",
    extra?: { speed_mode?: "slow" | "1x" | "5x" | "max"; kind?: "checkpoint" | "inference" }
  ) => {
    try {
      const res = await api.trainCommand({ cmd, ...extra });
      setStatus(res.status);
    } catch (e) {
      notify(e instanceof Error ? e.message : "Training command failed", true);
    }
  };

  const handleSpeedClick = (sp: "slow" | "1x" | "5x" | "max") => {
    setSpeed(sp);
    if (status?.is_running) {
      void sendCmd("set_speed", { speed_mode: sp });
    }
  };

  const p = status?.progress;
  const running = Boolean(status?.is_running);
  const paused = Boolean(status?.paused);
  const budget = p?.budget ?? (Number.parseInt(steps, 10) || 150000);
  const pct = p ? Math.min(100, (p.step / Math.max(1, budget)) * 100) : 0;

  return (
    <div className="space-y-5">
      {/* TOP FULL-WIDTH TELEMETRY STRIP */}
      <section className="spec-card">
        <div className="p-3.5 border-b-2 border-[var(--rule-strong)] flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <span className="font-mono-tech text-[10px] font-bold uppercase px-2 py-0.5 bg-[var(--ink)] text-[var(--surface)]">
              03 · WORKBENCH
            </span>
            <h1 className="font-display text-2xl font-extrabold uppercase tracking-wider leading-none">
              RL Training Lab — {currentLayout?.name ?? currentLayout?.layout_id}
            </h1>
            <span
              className="px-2 py-0.5 border border-[var(--rule-strong)] font-mono-tech text-[10px] font-bold uppercase"
              style={{
                backgroundColor: running
                  ? paused
                    ? "var(--signal-brass-tint)"
                    : "var(--forest-tint)"
                  : "var(--surface-recessed)",
                color: running ? (paused ? "var(--ink)" : "var(--forest)") : "var(--ink-muted)",
              }}
            >
              {status?.status ?? "IDLE"}
            </span>
          </div>
          <div className="font-mono-tech text-xs font-bold">
            {(p?.step ?? 0).toLocaleString()} / {budget.toLocaleString()} STEPS ({pct.toFixed(1)}%)
          </div>
        </div>

        {/* Mechanical Progress Bar */}
        <div className="h-2.5 bg-[var(--surface-recessed)] border-b border-[var(--rule-hairline)] overflow-hidden">
          <motion.div
            initial={false}
            animate={{ width: `${pct}%` }}
            transition={{ duration: 0.2 }}
            className="h-full bg-[var(--safety-orange)]"
          />
        </div>

        {/* 5 Live Instrument Readouts */}
        <div className="grid grid-cols-2 md:grid-cols-5 divide-y md:divide-y-0 md:divide-x divide-[var(--rule-hairline)] font-mono-tech text-xs">
          <div className="p-3">
            <div className="text-[10px] text-[var(--ink-muted)] uppercase">THROUGHPUT / SPEED</div>
            <div className="font-bold text-sm mt-0.5">
              {Math.round(p?.steps_per_sec ?? 0).toLocaleString()} st/s{" "}
              <span className="text-[11px] text-[var(--safety-orange)] uppercase">
                [{p?.speed_mode ?? speed}]
              </span>
            </div>
          </div>
          <div className="p-3">
            <div className="text-[10px] text-[var(--ink-muted)] uppercase">EPISODES / EPSILON</div>
            <div className="font-bold text-sm mt-0.5">
              {(p?.episodes_completed ?? 0).toLocaleString()} · ε=
              {p ? p.epsilon.toFixed(3) : "1.000"}
            </div>
          </div>
          <div className="p-3">
            <div className="text-[10px] text-[var(--ink-muted)] uppercase">
              ROLLING SCORE (N={p?.recent_denominator ?? 0})
            </div>
            <div className="font-bold text-sm mt-0.5" style={{ color: "var(--cobalt)" }}>
              {p?.recent_mean_score !== null && p?.recent_mean_score !== undefined
                ? `${p.recent_mean_score >= 0 ? "+" : ""}${p.recent_mean_score.toFixed(2)}`
                : "PENDING"}
            </div>
          </div>
          <div className="p-3">
            <div className="text-[10px] text-[var(--ink-muted)] uppercase">WIN / BAT-FAIL</div>
            <div className="font-bold text-sm mt-0.5">
              {p?.recent_success_rate !== null && p?.recent_success_rate !== undefined
                ? `${(p.recent_success_rate * 100).toFixed(0)}% / ${(
                    (p.recent_battery_fail_rate ?? 0) * 100
                  ).toFixed(0)}%`
                : "PENDING"}
            </div>
          </div>
          <div className="p-3">
            <div className="text-[10px] text-[var(--ink-muted)] uppercase">
              {p?.replay_capacity ? "DQN LOSS / REPLAY" : "TABLE KEYS / ELAPSED"}
            </div>
            <div className="font-bold text-sm mt-0.5 truncate" style={{ color: "var(--forest)" }}>
              {p?.replay_capacity
                ? `${p.dqn_loss != null ? p.dqn_loss.toFixed(4) : "warmup"} · ${p.replay_size}/${p.replay_capacity}`
                : `${(p?.table_size ?? 0).toLocaleString()} keys · ${(p?.elapsed_sec ?? 0).toFixed(1)}s`}
            </div>
          </div>
        </div>
      </section>

      {/* MAIN SPLIT: Compact Control Rack Left + Charts & Sample Right */}
      <div className="grid grid-cols-1 xl:grid-cols-[310px_1fr] gap-5 items-start">
        {/* Control Rack */}
        <section className="spec-card p-4 space-y-4">
          <div className="font-mono-tech text-[11px] font-bold uppercase text-[var(--ink-muted)] border-b border-[var(--rule-hairline)] pb-1.5">
            RUN PARAMETERS
          </div>

          {/* Algorithm */}
          <div className="space-y-1.5">
            <label className="text-[10px] font-mono-tech font-bold uppercase text-[var(--ink-muted)]">
              LEARNER
            </label>
            <div className="grid grid-cols-3 gap-1.5">
              {(
                [
                  ["q_learning", "Q-LRN"],
                  ["sarsa", "SARSA"],
                  ["dqn", "DQN"],
                ] as const
              ).map(([k, lbl]) => (
                <button
                  key={k}
                  disabled={running}
                  onClick={() => selectAlgo(k)}
                  className={`mech-btn py-1.5 text-xs font-mono-tech ${
                    algorithm === k ? "mech-btn-ink" : "mech-btn-surface"
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2.5 text-xs">
            <label className="space-y-1">
              <span className="text-[10px] font-mono-tech uppercase text-[var(--ink-muted)]">
                BUDGET STEPS
              </span>
              <input
                disabled={running}
                value={steps}
                onChange={(e) => setSteps(e.target.value)}
                className="spec-input w-full px-2.5 py-1.5 text-xs disabled:opacity-50"
              />
            </label>
            <label className="space-y-1">
              <span className="text-[10px] font-mono-tech uppercase text-[var(--ink-muted)]">
                SEED
              </span>
              <input
                disabled={running}
                value={seed}
                onChange={(e) => setSeed(e.target.value)}
                className="spec-input w-full px-2.5 py-1.5 text-xs disabled:opacity-50"
              />
            </label>
            <label className="space-y-1">
              <span className="text-[10px] font-mono-tech uppercase text-[var(--ink-muted)]">
                {algorithm === "dqn" ? "LR (ADAM)" : "ALPHA (α)"}
              </span>
              <input
                disabled={running}
                value={lrOrAlpha}
                onChange={(e) => setLrOrAlpha(e.target.value)}
                className="spec-input w-full px-2.5 py-1.5 text-xs disabled:opacity-50"
              />
            </label>
            <label className="space-y-1">
              <span className="text-[10px] font-mono-tech uppercase text-[var(--ink-muted)]">
                GAMMA (γ)
              </span>
              <input
                disabled={running}
                value={gamma}
                onChange={(e) => setGamma(e.target.value)}
                className="spec-input w-full px-2.5 py-1.5 text-xs disabled:opacity-50"
              />
            </label>
          </div>

          {/* Device */}
          <div className="space-y-1.5">
            <label className="text-[10px] font-mono-tech font-bold uppercase text-[var(--ink-muted)]">
              DEVICE
            </label>
            <div className="grid grid-cols-2 gap-1.5">
              {(["cpu", "cuda"] as const).map((d) => (
                <button
                  key={d}
                  disabled={running}
                  onClick={() => setDevice(d)}
                  className={`mech-btn py-1.5 text-xs font-mono-tech uppercase ${
                    device === d ? "mech-btn-ink" : "mech-btn-surface"
                  }`}
                >
                  {d}
                </button>
              ))}
            </div>
          </div>

          {/* Display Speed */}
          <div className="space-y-1.5">
            <div className="flex justify-between font-mono-tech text-[10px] uppercase">
              <span className="font-bold text-[var(--ink-muted)]">DISPLAY SPEED</span>
              <span className="text-[var(--ink-muted)]">RNG-SAFE</span>
            </div>
            <div className="grid grid-cols-4 gap-1">
              {(
                [
                  ["slow", "SLOW"],
                  ["1x", "1×"],
                  ["5x", "5×"],
                  ["max", "MAX"],
                ] as const
              ).map(([k, lbl]) => (
                <button
                  key={k}
                  onClick={() => handleSpeedClick(k)}
                  className={`mech-btn py-1.5 text-[11px] font-mono-tech ${
                    speed === k ? "mech-btn-primary" : "mech-btn-surface"
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>
          </div>

          {/* Worker Controls */}
          <div className="grid grid-cols-2 gap-2 pt-2 border-t-2 border-[var(--rule-strong)]">
            <button
              disabled={running}
              onClick={() => void handleStart()}
              className="mech-btn mech-btn-primary py-2 text-xs font-mono-tech uppercase"
            >
              <Play className="w-3.5 h-3.5" /> START
            </button>
            <button
              disabled={!running}
              onClick={() => void sendCmd(paused ? "resume" : "pause")}
              className="mech-btn mech-btn-surface py-2 text-xs font-mono-tech uppercase"
            >
              <Pause className="w-3.5 h-3.5" /> {paused ? "RESUME" : "PAUSE"}
            </button>
            <button
              disabled={!running}
              onClick={() => void sendCmd("save", { kind: "checkpoint" })}
              className="mech-btn mech-btn-surface py-2 text-xs font-mono-tech uppercase"
            >
              <Save className="w-3.5 h-3.5" /> CKPT
            </button>
            <button
              disabled={!running}
              onClick={() => void sendCmd("stop")}
              className="mech-btn mech-btn-ink py-2 text-xs font-mono-tech uppercase"
            >
              <Square className="w-3.5 h-3.5" /> STOP
            </button>
          </div>

          {(p?.first_success_trace_path || p?.recent_episode_trace_path) && (
            <div className="space-y-1.5 pt-2 border-t border-[var(--rule-hairline)]">
              {p.first_success_trace_path && (
                <button
                  onClick={() =>
                    router.push(`/watch?replay=${encodeURIComponent(p.first_success_trace_path!)}`)
                  }
                  className="mech-btn mech-btn-surface w-full py-1.5 text-[11px] font-mono-tech uppercase"
                >
                  <Eye className="w-3.5 h-3.5" /> INSPECT FIRST WIN
                </button>
              )}
              {p.recent_episode_trace_path && (
                <button
                  onClick={() =>
                    router.push(`/watch?replay=${encodeURIComponent(p.recent_episode_trace_path!)}`)
                  }
                  className="mech-btn mech-btn-surface w-full py-1.5 text-[11px] font-mono-tech uppercase"
                >
                  <Eye className="w-3.5 h-3.5" /> INSPECT RECENT EPISODE
                </button>
              )}
            </div>
          )}
        </section>

        {/* Right Engineering Charts & Sample */}
        <section className="space-y-4">
          {p?.last_eval && (
            <div
              className="spec-card px-4 py-2.5 font-mono-tech text-xs font-bold flex flex-wrap items-center justify-between gap-2"
              style={{
                backgroundColor: p.last_eval.won ? "var(--forest-tint)" : "var(--surface-recessed)",
                color: p.last_eval.won ? "var(--forest)" : "var(--ink)",
              }}
            >
              <span>
                LATEST FROZEN EVAL: {p.last_eval.outcome.toUpperCase()} · {p.last_eval.turns_used}T
                · SCORE {p.last_eval.score >= 0 ? "+" : ""}
                {p.last_eval.score.toFixed(1)}
              </span>
              <span>UNSEEN KEYS: {p.last_eval.unknown_lookups}</span>
            </div>
          )}

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="spec-card p-4">
              <div className="font-mono-tech text-[11px] font-bold uppercase text-[var(--ink-muted)] mb-3">
                EXPLORATORY TRAINING · ROLLING SCORE VS STEPS
              </div>
              <div className="h-60">
                {(status?.score_curve?.length ?? 0) > 0 ? (
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={status?.score_curve}>
                      <CartesianGrid stroke={gridStroke} strokeDasharray="3 3" />
                      <XAxis dataKey="step" stroke={axisStroke} fontSize={11} />
                      <YAxis stroke={axisStroke} fontSize={11} />
                      <Tooltip contentStyle={tooltipStyle} />
                      <Line
                        type="monotone"
                        dataKey="score"
                        stroke="#1d4ed8"
                        strokeWidth={2.5}
                        dot={false}
                        isAnimationActive={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                ) : (
                  <div className="h-full spec-recessed flex items-center justify-center font-mono-tech text-xs text-[var(--ink-muted)]">
                    PENDING COMPLETED EPISODES...
                  </div>
                )}
              </div>
            </div>

            <div className="spec-card p-4">
              <div className="font-mono-tech text-[11px] font-bold uppercase text-[var(--ink-muted)] mb-3">
                FROZEN GREEDY EVAL · SCORE VS STEPS
              </div>
              <div className="h-60">
                {(status?.eval_curve?.length ?? 0) > 0 ? (
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={status?.eval_curve}>
                      <CartesianGrid stroke={gridStroke} strokeDasharray="3 3" />
                      <XAxis dataKey="step" stroke={axisStroke} fontSize={11} />
                      <YAxis stroke={axisStroke} fontSize={11} />
                      <Tooltip contentStyle={tooltipStyle} />
                      <Line
                        type="monotone"
                        dataKey="score"
                        stroke="#ff4f1a"
                        strokeWidth={2.5}
                        dot={{ r: 3 }}
                        isAnimationActive={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                ) : (
                  <div className="h-full spec-recessed flex items-center justify-center font-mono-tech text-xs text-[var(--ink-muted)]">
                    PENDING FROZEN EVALUATION...
                  </div>
                )}
              </div>
            </div>
          </div>

          {currentLayout && p?.last_step && (
            <div className="spec-card p-4 grid grid-cols-1 md:grid-cols-[260px_1fr] gap-4 items-center">
              <StationBoard
                layout={currentLayout}
                state={p.last_step.next_state}
                title="LIVE SAMPLE"
                compact
              />
              <div className="space-y-1.5 font-mono-tech text-xs">
                <div className="font-bold text-[var(--safety-orange)] uppercase">
                  ACTION: {p.last_step.action_label} ({p.last_step.explored ? "EXPLORED" : "GREEDY"}
                  ) · r={p.last_step.reward >= 0 ? "+" : ""}
                  {p.last_step.reward.toFixed(1)} · ε={p.last_step.epsilon.toFixed(3)}
                </div>
                <div className="text-[var(--ink-secondary)]">
                  ({p.last_step.prev_state.x},{p.last_step.prev_state.y}) → (
                  {p.last_step.next_state.x},{p.last_step.next_state.y}) · BAT{" "}
                  {p.last_step.next_state.battery}/10 · {p.last_step.outcome.toUpperCase()}
                </div>
                {p.last_step.events.map((ev, i) => (
                  <div key={i} className="text-[11px] text-[var(--ink-muted)]">
                    • {ev.message}
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
