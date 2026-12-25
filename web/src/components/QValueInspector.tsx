"use client";

import React from "react";
import { motion } from "motion/react";
import { ACTION_LABELS, type TraceStepData } from "@/lib/types";

interface QValueInspectorProps {
  step: TraceStepData | null;
  isTabular?: boolean | null;
}

export function QValueInspector({ step, isTabular }: QValueInspectorProps) {
  const qValues = step?.q_values ?? null;
  const maxAbs = qValues ? Math.max(1.0, ...qValues.map((v) => Math.abs(v))) : 1.0;
  const greedySet = new Set(step?.greedy_actions ?? []);

  return (
    <div className="spec-card p-4 space-y-3.5">
      <div className="flex flex-wrap items-start justify-between gap-2 border-b border-[var(--rule-hairline)] pb-2">
        <div>
          <h3 className="font-display text-lg font-bold uppercase tracking-wider leading-none">
            Bellman Decision Dossier
          </h3>
          <p className="text-[11px] font-mono-tech text-[var(--ink-muted)] mt-1">
            Q(s,a) = est. future discounted return (can be negative; not probabilities).
          </p>
        </div>
        {step?.is_unknown_state && (
          <span
            className="px-2 py-0.5 border border-[var(--rule-strong)] font-mono-tech text-[10px] font-bold uppercase"
            style={{ backgroundColor: "var(--signal-brass-tint)", color: "var(--ink)" }}
          >
            UNSEEN KEY · 0.0 FALLBACK
          </span>
        )}
      </div>

      {/* Spring-Animated 5-Action Diverging Bars */}
      {qValues && qValues.length === 5 ? (
        <div className="space-y-2">
          {qValues.map((val, idx) => {
            const isChosen = step?.action === idx;
            const isGreedy = greedySet.has(idx);
            const pct = Math.min(50, (Math.abs(val) / maxAbs) * 48);
            const fill = isChosen
              ? step?.explored
                ? "var(--signal-brass)"
                : "var(--safety-orange)"
              : val >= 0
                ? "var(--forest)"
                : "var(--crimson)";

            return (
              <div key={idx} className="grid grid-cols-[78px_1fr_70px] items-center gap-2 text-xs">
                <div
                  className={`font-mono-tech flex items-center gap-1 ${
                    isChosen ? "font-bold text-[var(--safety-orange)]" : "text-[var(--ink-secondary)]"
                  }`}
                >
                  <span>{isChosen ? "▶" : isGreedy ? "★" : "·"}</span>
                  <span className="uppercase">{ACTION_LABELS[idx]}</span>
                </div>

                <div
                  className="relative h-5 bg-[var(--surface-recessed)] border overflow-hidden"
                  style={{
                    borderColor: isChosen ? "var(--rule-strong)" : "var(--rule-hairline)",
                    borderWidth: isChosen ? "2px" : "1px",
                  }}
                >
                  <div className="absolute top-0 bottom-0 left-1/2 w-[1.5px] bg-[var(--rule-strong)]/60" />
                  <motion.div
                    initial={false}
                    animate={{
                      left: val >= 0 ? "50%" : `${50 - pct}%`,
                      width: `${pct}%`,
                    }}
                    transition={{ type: "spring", stiffness: 360, damping: 30 }}
                    className="absolute top-0.5 bottom-0.5"
                    style={{ backgroundColor: fill }}
                  />
                </div>

                <div className="text-right font-mono-tech font-bold text-[var(--ink)]">
                  {val >= 0 ? `+${val.toFixed(3)}` : val.toFixed(3)}
                </div>
              </div>
            );
          })}
        </div>
      ) : (
        <div className="spec-recessed p-3 text-xs font-mono-tech text-[var(--ink-muted)]">
          NO Q-VALUES RECORDED FOR THIS TURN (HUMAN MOVE OR INITIAL RESET STATE).
        </div>
      )}

      {/* Selected Step Metadata & Reward Breakdown */}
      {step && (
        <div className="pt-2.5 border-t border-[var(--rule-hairline)] space-y-2.5 text-xs">
          <div className="flex flex-wrap items-center gap-2 font-mono-tech">
            <span className="px-2 py-0.5 bg-[var(--ink)] text-[var(--surface)] font-bold text-[11px] uppercase">
              ACT: {step.action_label}
            </span>
            {step.explored !== null && (
              <span
                className="px-2 py-0.5 border border-[var(--rule-strong)] font-bold text-[11px] uppercase"
                style={{
                  backgroundColor: step.explored
                    ? "var(--signal-brass-tint)"
                    : "var(--forest-tint)",
                  color: "var(--ink)",
                }}
              >
                {step.explored ? "EXPLORED (RANDOM)" : "GREEDY (ARGMAX)"}
              </span>
            )}
            {step.epsilon !== null && (
              <span className="text-[11px] text-[var(--ink-muted)]">
                ε = {step.epsilon.toFixed(3)}
              </span>
            )}
            <span
              className="ml-auto font-bold text-sm"
              style={{ color: step.reward >= 0 ? "var(--forest)" : "var(--crimson)" }}
            >
              r = {step.reward >= 0 ? `+${step.reward.toFixed(1)}` : step.reward.toFixed(1)}
            </span>
          </div>

          <div className="spec-recessed p-2.5 space-y-1">
            <div className="text-[10px] font-mono-tech font-bold uppercase tracking-wider text-[var(--ink-muted)]">
              Transition Event Ledger
            </div>
            {step.events.map((ev, i) => (
              <div key={i} className="flex items-center justify-between gap-2 text-[11px] font-mono-tech">
                <span className="text-[var(--ink-secondary)]">• {ev.message}</span>
                {ev.reward_tenths !== 0 && (
                  <span
                    className="font-bold shrink-0"
                    style={{ color: ev.reward_tenths > 0 ? "var(--forest)" : "var(--crimson)" }}
                  >
                    {ev.reward > 0 ? `+${ev.reward.toFixed(1)}` : ev.reward.toFixed(1)}
                  </span>
                )}
              </div>
            ))}
          </div>

          {step.td_update ? (
            <div
              className="p-2.5 border-2 border-[var(--cobalt)] font-mono-tech text-[11px] space-y-1"
              style={{ backgroundColor: "var(--cobalt-tint)" }}
            >
              <div className="font-bold uppercase text-[var(--cobalt)]">
                Tabular TD Backup Record
              </div>
              <div>
                Q(s,a): {step.td_update.q_before.toFixed(3)} → {step.td_update.q_after.toFixed(3)}
              </div>
              <div>
                target = {step.td_update.target.toFixed(3)} | δ ={" "}
                {step.td_update.td_error >= 0 ? "+" : ""}
                {step.td_update.td_error.toFixed(3)} | α = {step.td_update.alpha}
              </div>
            </div>
          ) : isTabular === false ? (
            <p className="text-[11px] font-mono-tech text-[var(--ink-muted)] border-l-2 border-[var(--rule-strong)] pl-2.5">
              DQN NOTE: Values above are online policy predictions, distinct from replay mini-batch
              Huber loss.
            </p>
          ) : null}
        </div>
      )}
    </div>
  );
}
