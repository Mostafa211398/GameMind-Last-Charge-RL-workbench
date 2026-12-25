"use client";

import React, { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { AnimatePresence, motion } from "motion/react";
import { AlertTriangle, CheckCircle2, Circle, Moon, Sliders, Sun, X } from "lucide-react";
import { api } from "@/lib/api";
import { useGameMind } from "@/lib/GameMindContext";
import type { TutorialSessionData } from "@/lib/types";
import { StationBoard } from "./StationBoard";

export function TutorialModal({ open, onClose }: { open: boolean; onClose: () => void }) {
  const router = useRouter();
  const { notify, refreshBootstrap } = useGameMind();
  const [tut, setTut] = useState<TutorialSessionData | null>(null);

  useEffect(() => {
    if (!open) return;
    void api
      .startTutorial()
      .then(setTut)
      .catch((e) => notify(e.message, true));
  }, [open, notify]);

  const sendAction = async (action: number) => {
    try {
      const res = await api.stepTutorial(action);
      setTut(res.tutorial);
    } catch (e) {
      notify(e instanceof Error ? e.message : "Tutorial step failed", true);
    }
  };

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.repeat) return;
      if (e.key === "Escape") {
        onClose();
        return;
      }
      const map: Record<string, number> = {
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
      if (e.key in map) {
        e.preventDefault();
        void sendAction(map[e.key]);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open]);

  const startMission01 = async () => {
    try {
      await api.selectMap("relay-station");
      await api.startPlay(false, "relay-station");
      await refreshBootstrap();
      onClose();
      router.push("/play");
    } catch (e) {
      notify(e instanceof Error ? e.message : "Failed to open Relay Station", true);
    }
  };

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          className="fixed inset-0 z-50 bg-black/65 flex items-center justify-center p-4"
        >
          <motion.div
            initial={{ opacity: 0, y: 12, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 8, scale: 0.98 }}
            transition={{ type: "spring", stiffness: 420, damping: 32 }}
            className="spec-card max-w-4xl w-full p-5 max-h-[92vh] overflow-y-auto"
            style={{ boxShadow: "6px 6px 0 var(--rule-strong)" }}
          >
            <div className="flex items-center justify-between pb-3 border-b-2 border-[var(--rule-strong)]">
              <div>
                <div className="font-mono-tech text-[10px] font-bold uppercase text-[var(--safety-orange)]">
                  OPERATOR BRIEFING · UC-02
                </div>
                <h2 className="font-display text-2xl font-extrabold uppercase tracking-wider leading-tight">
                  Field Manual — Interactive Sandbox
                </h2>
              </div>
              <button
                onClick={onClose}
                className="mech-btn mech-btn-surface p-1.5"
                aria-label="Close tutorial"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-5 mt-4 items-start">
              <div>
                {tut && (
                  <StationBoard
                    layout={tut.layout}
                    state={tut.state}
                    lastResult={tut.last_result}
                    compact
                  />
                )}
              </div>

              <div className="space-y-4 text-xs">
                <div className="spec-recessed p-3 space-y-1.5 font-mono-tech text-[11px]">
                  <div className="font-bold uppercase text-[var(--ink)] mb-1">
                    Station-V1 Operating Rules
                  </div>
                  <div>• MOVE: Arrows / WASD (−1 charge, −0.1)</div>
                  <div>• WAIT: Space (−1 charge, holds position safely)</div>
                  <div>• CORES A &amp; B: Auto-collected once (+3.0 each)</div>
                  <div>• CHARGER C: Refills to 10/10 upon entry from neighbor</div>
                  <div>• PULSE P: Fires on turns 2, 5, 8... (−3 charge, −1.0)</div>
                  <div>• EXIT E: Unlocks with both cores (+12.0 win, ≤32 turns)</div>
                </div>

                <div className="spec-card-hairline p-3 space-y-2">
                  <div className="font-mono-tech text-[11px] font-bold uppercase text-[var(--ink-muted)]">
                    Pre-Flight Checklist
                  </div>
                  {(tut?.checklist ?? []).map((item, idx) => (
                    <div key={idx} className="flex items-center gap-2 font-mono-tech text-xs">
                      {item.done ? (
                        <CheckCircle2 className="w-4 h-4 shrink-0" style={{ color: "var(--forest)" }} />
                      ) : (
                        <Circle className="w-4 h-4 shrink-0" style={{ color: "var(--safety-orange)" }} />
                      )}
                      <span
                        className={item.done ? "line-through opacity-75" : "font-medium"}
                        style={{ color: item.done ? "var(--forest)" : "var(--ink)" }}
                      >
                        {item.label}
                      </span>
                    </div>
                  ))}
                </div>

                <div className="flex flex-wrap gap-1.5">
                  {[
                    { label: "N", id: 0 },
                    { label: "W", id: 3 },
                    { label: "WAIT", id: 4 },
                    { label: "E", id: 1 },
                    { label: "S", id: 2 },
                  ].map((b) => (
                    <button
                      key={b.id}
                      onClick={() => void sendAction(b.id)}
                      className="mech-btn mech-btn-surface px-3 py-1.5 text-xs font-mono-tech"
                    >
                      {b.label}
                    </button>
                  ))}
                </div>

                <div className="flex flex-wrap items-center gap-3 pt-2">
                  <button
                    onClick={() => void startMission01()}
                    className="mech-btn mech-btn-primary px-4 py-2 text-xs font-mono-tech uppercase"
                  >
                    Launch Mission 01 →
                  </button>
                  <button
                    onClick={onClose}
                    className="mech-btn mech-btn-surface px-4 py-2 text-xs font-mono-tech uppercase"
                  >
                    Skip / Close
                  </button>
                </div>
              </div>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}

export function SettingsModal({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { settings, updateSettings, resetSettings } = useGameMind();

  const toggles: {
    key: "reduced_motion" | "high_contrast" | "show_control_hints" | "sound_enabled";
    title: string;
    desc: string;
  }[] = [
    {
      key: "sound_enabled",
      title: "Synthesized Hardware SFX",
      desc: "Offline Web Audio keycap ticks, core chimes, recharge sweeps, and pulse arcs.",
    },
    {
      key: "reduced_motion",
      title: "Reduced Motion",
      desc: "Disables spring motion, burst rings, and page transitions for instant updates.",
    },
    {
      key: "high_contrast",
      title: "High-Contrast Accessibility",
      desc: "Switches ink and paper to pure stark black/white borders for classroom projectors.",
    },
    {
      key: "show_control_hints",
      title: "Show Keyboard Legends",
      desc: "Displays keycap shortcut legends on Play and Duel control pads.",
    },
  ];

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          className="fixed inset-0 z-50 bg-black/65 flex items-center justify-center p-4"
        >
          <motion.div
            initial={{ opacity: 0, y: 12, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 8, scale: 0.98 }}
            transition={{ type: "spring", stiffness: 420, damping: 32 }}
            className="spec-card max-w-lg w-full p-5"
            style={{ boxShadow: "6px 6px 0 var(--rule-strong)" }}
          >
            <div className="flex items-center justify-between pb-3 border-b-2 border-[var(--rule-strong)]">
              <div className="flex items-center gap-2">
                <Sliders className="w-4 h-4 text-[var(--safety-orange)]" />
                <h2 className="font-display text-2xl font-extrabold uppercase tracking-wider leading-none">
                  Console Preferences
                </h2>
              </div>
              <button onClick={onClose} className="mech-btn mech-btn-surface p-1.5">
                <X className="w-4 h-4" />
              </button>
            </div>

            {/* Day Shift / Night Shift Selector */}
            <div className="py-3.5 border-b border-[var(--rule-hairline)] flex items-center justify-between gap-4">
              <div>
                <div className="text-sm font-bold text-[var(--ink)]">Console Palette</div>
                <div className="text-xs text-[var(--ink-muted)]">
                  Archival Paper Day Shift vs Carbon Blueprint Night Shift.
                </div>
              </div>
              <div className="flex gap-1.5">
                <button
                  onClick={() => void updateSettings({ color_mode: "day" })}
                  className={`mech-btn px-3 py-1.5 text-xs font-mono-tech uppercase ${
                    settings.color_mode !== "night" ? "mech-btn-primary" : "mech-btn-surface"
                  }`}
                >
                  <Sun className="w-3.5 h-3.5" /> Day
                </button>
                <button
                  onClick={() => void updateSettings({ color_mode: "night" })}
                  className={`mech-btn px-3 py-1.5 text-xs font-mono-tech uppercase ${
                    settings.color_mode === "night" ? "mech-btn-primary" : "mech-btn-surface"
                  }`}
                >
                  <Moon className="w-3.5 h-3.5" /> Night
                </button>
              </div>
            </div>

            <div className="divide-y divide-[var(--rule-hairline)] my-1">
              {toggles.map((r) => {
                const on = settings[r.key];
                return (
                  <div key={r.key} className="py-3 flex items-center justify-between gap-4">
                    <div>
                      <div className="text-sm font-bold text-[var(--ink)]">{r.title}</div>
                      <div className="text-xs text-[var(--ink-muted)]">{r.desc}</div>
                    </div>
                    <button
                      onClick={() => void updateSettings({ [r.key]: !on })}
                      className={`mech-btn px-3.5 py-1.5 text-xs font-mono-tech uppercase ${
                        on ? "mech-btn-ink" : "mech-btn-surface"
                      }`}
                    >
                      {on ? "ON" : "OFF"}
                    </button>
                  </div>
                );
              })}
            </div>

            <div className="flex items-center justify-between pt-3 border-t-2 border-[var(--rule-strong)]">
              <button
                onClick={() => void resetSettings()}
                className="mech-btn mech-btn-surface px-3.5 py-2 text-xs font-mono-tech uppercase"
              >
                Restore Defaults
              </button>
              <button
                onClick={onClose}
                className="mech-btn mech-btn-primary px-4 py-2 text-xs font-mono-tech uppercase"
              >
                Close
              </button>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}

export function RecoveryModal() {
  const router = useRouter();
  const { bootstrap, recoveryDismissed, dismissRecovery, notify, refreshBootstrap } = useGameMind();
  const unfinished = bootstrap?.unfinished_runs ?? [];
  const target = unfinished.find((r) => r.last_checkpoint_id);

  const handleResume = async () => {
    if (!target || !target.last_checkpoint_id) return;
    try {
      await api.selectMap(target.layout_id);
      await api.startTraining({
        algorithm: target.algorithm as "q_learning" | "sarsa" | "dqn",
        environment_steps: target.budget,
        seed: 11,
        alpha: 0.2,
        dqn_learning_rate: 0.0005,
        gamma: 0.97,
        device: "cpu",
        speed_mode: "max",
        resume_artifact: target.last_checkpoint_id,
        layout_id: target.layout_id,
      });
      dismissRecovery();
      await refreshBootstrap();
      notify(`Resumed ${target.run_id} from checkpoint ${target.last_checkpoint_id}.`);
      router.push("/train");
    } catch (e) {
      notify(e instanceof Error ? e.message : "Failed to resume checkpoint", true);
    }
  };

  return (
    <AnimatePresence>
      {!recoveryDismissed && !bootstrap?.training_active && target && target.last_checkpoint_id && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          className="fixed inset-0 z-50 bg-black/65 flex items-center justify-center p-4"
        >
          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 10 }}
            className="spec-card max-w-md w-full p-5 space-y-4"
            style={{ boxShadow: "6px 6px 0 var(--rule-strong)" }}
          >
            <div className="flex items-center gap-2 text-[var(--safety-orange)]">
              <AlertTriangle className="w-5 h-5" />
              <h2 className="font-display text-2xl font-extrabold uppercase tracking-wider">
                Interrupted Job Recovery
              </h2>
            </div>
            <p className="text-xs font-mono-tech text-[var(--ink-secondary)] leading-relaxed">
              Run <strong className="text-[var(--ink)]">{target.run_id}</strong> ({target.algorithm}
              ) halted at step {target.step_count.toLocaleString()}. Checkpoint{" "}
              <strong className="text-[var(--cobalt)]">{target.last_checkpoint_id}</strong> is
              intact. Uncheckpointed steps may be lost.
            </p>
            <div className="flex justify-end gap-2">
              <button
                onClick={dismissRecovery}
                className="mech-btn mech-btn-surface px-3.5 py-2 text-xs font-mono-tech uppercase"
              >
                Dismiss
              </button>
              <button
                onClick={() => void handleResume()}
                className="mech-btn mech-btn-primary px-4 py-2 text-xs font-mono-tech uppercase"
              >
                Resume Checkpoint
              </button>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}

export function ConfirmModal({
  open,
  title,
  message,
  confirmLabel = "Confirm",
  danger = false,
  onConfirm,
  onCancel,
}: {
  open: boolean;
  title: string;
  message: string;
  confirmLabel?: string;
  danger?: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  return (
    <AnimatePresence>
      {open && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          className="fixed inset-0 z-50 bg-black/65 flex items-center justify-center p-4"
        >
          <motion.div
            initial={{ opacity: 0, scale: 0.97 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0, scale: 0.97 }}
            className="spec-card max-w-md w-full p-5 space-y-4"
            style={{ boxShadow: "6px 6px 0 var(--rule-strong)" }}
          >
            <h3 className="font-display text-2xl font-extrabold uppercase tracking-wider">
              {title}
            </h3>
            <p className="text-xs font-mono-tech text-[var(--ink-secondary)] whitespace-pre-line">
              {message}
            </p>
            <div className="flex justify-end gap-2 pt-1">
              <button
                onClick={onCancel}
                className="mech-btn mech-btn-surface px-3.5 py-2 text-xs font-mono-tech uppercase"
              >
                Cancel
              </button>
              <button
                onClick={onConfirm}
                className={`mech-btn px-4 py-2 text-xs font-mono-tech uppercase ${
                  danger ? "mech-btn-primary" : "mech-btn-ink"
                }`}
              >
                {confirmLabel}
              </button>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
