"use client";

import React from "react";
import { AnimatePresence, motion } from "motion/react";
import { BatteryCharging, Lock, LockOpen, Zap } from "lucide-react";
import type { HeatmapData, LayoutData, StateData, StepResultData } from "@/lib/types";

interface StationBoardProps {
  layout: LayoutData;
  state: StateData;
  title?: string;
  subtitle?: string;
  trail?: [number, number][];
  lastResult?: StepResultData | null;
  heatmap?: HeatmapData | null;
  showVisits?: boolean;
  scaleOverride?: [number, number] | null;
  compact?: boolean;
  fogOfWar?: boolean;
  revealedCells?: [number, number][];
  showRange?: boolean;
  reachableCells?: [number, number][];
  ghostState?: StateData | null;
  ghostTrail?: [number, number][];
  ghostLabel?: string | null;
  onCellClick?: (x: number, y: number) => void;
}

function turnsUntilPulse(turnsUsed: number): number {
  const rem = (((2 - turnsUsed) % 3) + 3) % 3;
  return rem === 0 ? 3 : rem;
}

function lerp(a: number, b: number, t: number): number {
  const u = Math.max(0, Math.min(1, t));
  return Math.round(a + (b - a) * u);
}

/** Engineering drafting diverging heatmap ramp: Vermilion (-Q) -> Warm Parchment (0) -> Calibration Forest (+Q) */
function schematicHeatmapBg(val: number, vmin: number, vmax: number, allEqual: boolean): string {
  const neutral = [208, 199, 180];
  const neg = [194, 42, 42];
  const pos = [24, 134, 72];
  if (allEqual || Math.abs(vmax - vmin) < 1e-9) {
    return `rgb(${neutral[0]}, ${neutral[1]}, ${neutral[2]})`;
  }
  if (vmin < 0 && vmax > 0) {
    if (val >= 0) {
      const t = val / vmax;
      return `rgb(${lerp(neutral[0], pos[0], t)}, ${lerp(neutral[1], pos[1], t)}, ${lerp(neutral[2], pos[2], t)})`;
    }
    const t = Math.abs(val) / Math.abs(vmin);
    return `rgb(${lerp(neutral[0], neg[0], t)}, ${lerp(neutral[1], neg[1], t)}, ${lerp(neutral[2], neg[2], t)})`;
  }
  const t = (val - vmin) / (vmax - vmin);
  const c1 = vmax <= 0 ? neg : neutral;
  const c2 = vmax <= 0 ? neutral : pos;
  return `rgb(${lerp(c1[0], c2[0], t)}, ${lerp(c1[1], c2[1], t)}, ${lerp(c1[2], c2[2], t)})`;
}

function VectorArrow({ actionId }: { actionId: number }) {
  if (actionId === 4) {
    return (
      <svg viewBox="0 0 24 24" className="w-4 h-4 text-white drop-shadow-[0_1px_2px_rgba(0,0,0,0.85)]">
        <circle cx="12" cy="12" r="4.5" fill="currentColor" stroke="#161513" strokeWidth="2" />
      </svg>
    );
  }
  const rot = actionId === 0 ? 0 : actionId === 1 ? 90 : actionId === 2 ? 180 : 270;
  return (
    <svg
      viewBox="0 0 24 24"
      className="w-5 h-5 text-white drop-shadow-[0_1px_2px_rgba(0,0,0,0.85)]"
      style={{ transform: `rotate(${rot}deg)` }}
    >
      <path
        d="M12 3L18.5 11H14.2V21H9.8V11H5.5L12 3Z"
        fill="currentColor"
        stroke="#161513"
        strokeWidth="1.6"
        strokeLinejoin="miter"
      />
    </svg>
  );
}

export function StationBoard({
  layout,
  state,
  title,
  subtitle,
  trail,
  lastResult,
  heatmap,
  showVisits = false,
  scaleOverride = null,
  compact = false,
  fogOfWar = false,
  revealedCells,
  showRange = false,
  reachableCells,
  ghostState = null,
  ghostTrail,
  ghostLabel = null,
  onCellClick,
}: StationBoardProps) {
  const hasA = (state.core_mask & 1) !== 0;
  const hasB = (state.core_mask & 2) !== 0;
  const unlocked = state.core_mask === 3;
  const pulseCountdown = turnsUntilPulse(state.turns_used);
  const pulseImminent = (state.turns_used + 1) % 3 === 2;

  const revealedSet = React.useMemo(() => {
    if (!fogOfWar) return null;
    const s = new Set<string>();
    for (const [rx, ry] of revealedCells ?? []) s.add(`${rx},${ry}`);
    s.add(`${state.x},${state.y}`);
    return s;
  }, [fogOfWar, revealedCells, state.x, state.y]);

  const reachableSet = React.useMemo(() => {
    if (!showRange || !reachableCells) return null;
    const s = new Set<string>();
    for (const [rx, ry] of reachableCells) s.add(`${rx},${ry}`);
    return s;
  }, [showRange, reachableCells]);

  const vmin = scaleOverride ? scaleOverride[0] : (heatmap?.vmin ?? 0);
  const vmax = scaleOverride ? scaleOverride[1] : (heatmap?.vmax ?? 0);
  const allEqual = scaleOverride
    ? Math.abs(vmax - vmin) < 1e-9
    : (heatmap?.all_values_equal ?? true);

  const batteryPct = Math.max(0, Math.min(100, (state.battery / 10) * 100));
  const batteryColor =
    state.battery > 4
      ? "var(--forest)"
      : state.battery > 2
        ? "var(--signal-brass)"
        : "var(--safety-orange)";

  // Directional bump recoil vector so bumping a wall feels physical
  const bumpKick = (() => {
    if (!lastResult?.bumped) return { x: 0, y: 0 };
    const d: Record<number, [number, number]> = {
      0: [0, -7],
      1: [7, 0],
      2: [0, 7],
      3: [-7, 0],
      4: [0, 0],
    };
    const [dx, dy] = d[lastResult.action] ?? [0, 0];
    return { x: dx, y: dy };
  })();

  const eventBurstKey = lastResult
    ? `${state.turns_used}-${lastResult.action}-${lastResult.pulse_hit ? "p" : ""}${lastResult.recharged ? "r" : ""}${lastResult.picked_core ?? ""}${lastResult.bumped ? "b" : ""}`
    : "init";

  return (
    <div className="flex flex-col gap-2.5 w-full">
      {(title || subtitle) && (
        <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-[var(--rule-hairline)] pb-1.5">
          {title && (
            <h3 className="font-display text-lg font-bold tracking-wider uppercase text-[var(--ink)] leading-none">
              {title}
            </h3>
          )}
          {subtitle && (
            <span className="text-[11px] font-mono-tech font-semibold uppercase text-[var(--ink-secondary)]">
              {subtitle}
            </span>
          )}
        </div>
      )}

      {/* Drafting Plate Wrapper */}
      <div className={`mx-auto w-full ${compact ? "max-w-[390px]" : "max-w-[520px]"}`}>
        {/* Top X-axis Ruler */}
        <div className="grid grid-cols-[22px_1fr] items-center mb-1">
          <span className="font-mono-tech text-[9px] font-bold text-[var(--ink-muted)] text-center">
            XY
          </span>
          <div className="grid grid-cols-7 text-center">
            {[0, 1, 2, 3, 4, 5, 6].map((c) => (
              <span key={c} className="text-[10px] font-mono-tech font-bold text-[var(--ink-muted)]">
                0{c}
              </span>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-[22px_1fr] gap-1 items-stretch">
          {/* Left Y-axis Ruler */}
          <div className="grid grid-rows-7 items-center text-right pr-1">
            {[0, 1, 2, 3, 4, 5, 6].map((r) => (
              <span key={r} className="text-[10px] font-mono-tech font-bold text-[var(--ink-muted)]">
                0{r}
              </span>
            ))}
          </div>

          {/* 7x7 Engineering Schematic Grid */}
          <div
            className="relative aspect-square w-full border-2 border-[var(--rule-strong)] bg-[var(--wall-bg)]"
            style={{ boxShadow: "var(--hard-shadow)" }}
          >
            {/* Corner drafting registration crosshairs */}
            <span className="pointer-events-none absolute -top-2 -left-2 text-[10px] font-mono-tech text-[var(--ink-muted)]">
              +
            </span>
            <span className="pointer-events-none absolute -top-2 -right-2 text-[10px] font-mono-tech text-[var(--ink-muted)]">
              +
            </span>

            <div className="grid grid-cols-7 grid-rows-7 w-full h-full">
              {layout.rows.map((row, y) =>
                row.split("").map((tile, x) => {
                  const hmStatus = heatmap?.cell_status[y]?.[x];
                  const hmVal = heatmap?.values[y]?.[x];
                  const hmAct = heatmap?.best_actions[y]?.[x] ?? -1;
                  const visits = heatmap?.visit_counts?.[y]?.[x];
                  const isHiddenFog = revealedSet !== null && !revealedSet.has(`${x},${y}`);
                  const isReachable = reachableSet !== null && reachableSet.has(`${x},${y}`);
                  const distFromDrone = Math.abs(x - state.x) + Math.abs(y - state.y);
                  const isAdjacentClickable =
                    Boolean(onCellClick) &&
                    ((distFromDrone === 1 && tile !== "#") || distFromDrone === 0);

                  if (isHiddenFog) {
                    return (
                      <div
                        key={`${x}-${y}`}
                        onClick={
                          isAdjacentClickable && onCellClick ? () => onCellClick(x, y) : undefined
                        }
                        className="relative border border-[var(--rule-strong)]/40 flex items-center justify-center select-none"
                        style={{
                          backgroundColor: "var(--wall-bg)",
                          backgroundImage:
                            "repeating-linear-gradient(45deg, transparent, transparent 6px, rgba(255,255,255,0.05) 6px, rgba(255,255,255,0.05) 7px)",
                        }}
                        title={`Unscanned Sector (${x},${y})`}
                      >
                        <span className="font-mono-tech text-[10px] font-bold text-white/25">?</span>
                      </div>
                    );
                  }

                  if (tile === "#") {
                    return (
                      <div
                        key={`${x}-${y}`}
                        className="schematic-wall border border-[var(--rule-strong)]/60 relative"
                        title={`Bulkhead Wall (${x},${y})`}
                      />
                    );
                  }

                  const floorBg = (x + y) % 2 === 0 ? "var(--tile-a)" : "var(--tile-b)";
                  const cellStyle: React.CSSProperties = {
                    backgroundColor:
                      heatmap && hmStatus === "valid" && hmVal !== null && hmVal !== undefined
                        ? schematicHeatmapBg(hmVal, vmin, vmax, allEqual)
                        : heatmap && hmStatus === "impossible"
                          ? "var(--impossible-bg)"
                          : floorBg,
                  };

                  return (
                    <div
                      key={`${x}-${y}`}
                      style={cellStyle}
                      onClick={
                        isAdjacentClickable && onCellClick ? () => onCellClick(x, y) : undefined
                      }
                      className={`relative border border-[var(--rule-hairline)] flex items-center justify-center select-none ${
                        heatmap && hmStatus === "unseen" ? "schematic-unseen" : ""
                      } ${tile === "P" && pulseImminent ? "pulse-arc-imminent" : ""} ${
                        isAdjacentClickable
                          ? "cursor-pointer hover:ring-2 hover:ring-inset hover:ring-[var(--safety-orange)]"
                          : ""
                      }`}
                      title={
                        isAdjacentClickable
                          ? distFromDrone === 0
                            ? `Click to WAIT at (${x},${y})`
                            : `Click to MOVE to (${x},${y})${tile === "P" && pulseImminent ? " — WARNING: PULSE FIRES NEXT TURN!" : ""}`
                          : `(${x},${y}) ${tile}${
                              hmStatus === "valid" && hmVal !== null && hmVal !== undefined
                                ? ` | Q=${hmVal.toFixed(3)}`
                                : ""
                            }`
                      }
                    >
                      {/* Battery Range Finder Blueprint Tint */}
                      {isReachable && (
                        <div
                          className="pointer-events-none absolute inset-0 border border-dashed"
                          style={{
                            borderColor: "var(--cobalt)",
                            backgroundColor: "rgba(29, 78, 216, 0.08)",
                          }}
                        />
                      )}
                      {/* Start Pad S */}
                      {tile === "S" && (
                        <div className="absolute inset-1 border border-dashed border-[var(--ink-muted)] flex items-start justify-start p-0.5">
                          <span className="text-[9px] font-mono-tech font-bold text-[var(--ink-muted)] leading-none">
                            S·0
                          </span>
                        </div>
                      )}

                      {/* Pulse Floor P */}
                      {tile === "P" && (
                        <div
                          className={`absolute inset-0.5 border flex flex-col items-center justify-between p-0.5 ${
                            pulseImminent
                              ? "border-[var(--safety-orange)] caution-stripe"
                              : "border-[var(--crimson)]/50 bg-[var(--crimson-tint)]"
                          }`}
                        >
                          <Zap
                            className="w-3.5 h-3.5"
                            style={{
                              color: pulseImminent ? "var(--safety-orange)" : "var(--crimson)",
                            }}
                          />
                          <span
                            className="text-[9px] font-mono-tech font-bold leading-none px-1 py-0.5"
                            style={{
                              backgroundColor: pulseImminent
                                ? "var(--safety-orange)"
                                : "var(--surface)",
                              color: pulseImminent ? "#ffffff" : "var(--crimson)",
                            }}
                          >
                            {pulseImminent ? `ARC!${pulseCountdown}` : `P:${pulseCountdown}`}
                          </span>
                        </div>
                      )}

                      {/* Charger C */}
                      {tile === "C" && (
                        <div
                          className="absolute inset-1 border-2 flex flex-col items-center justify-center"
                          style={{
                            borderColor: "var(--forest)",
                            backgroundColor: "var(--forest-tint)",
                            color: "var(--forest)",
                          }}
                        >
                          <BatteryCharging className="w-4 h-4" />
                          <span className="text-[9px] font-mono-tech font-extrabold leading-none mt-0.5">
                            CHG
                          </span>
                        </div>
                      )}

                      {/* Core A — Blueprint Cobalt Stamped Diamond */}
                      {tile === "A" && (
                        <motion.div
                          animate={hasA ? { scale: 0.86, y: 0 } : { y: [0, -2.5, 0] }}
                          transition={
                            hasA
                              ? { duration: 0.2 }
                              : { repeat: Infinity, duration: 2.4, ease: "easeInOut" }
                          }
                          className="w-7 h-7 rotate-45 flex items-center justify-center border-2"
                          style={{
                            borderColor: hasA ? "var(--cobalt)" : "var(--ink)",
                            borderStyle: hasA ? "dashed" : "solid",
                            backgroundColor: hasA ? "transparent" : "var(--cobalt)",
                            opacity: hasA ? 0.35 : 1,
                          }}
                        >
                          <span
                            className="-rotate-45 font-display text-sm font-extrabold leading-none"
                            style={{ color: hasA ? "var(--cobalt)" : "#ffffff" }}
                          >
                            A
                          </span>
                        </motion.div>
                      )}

                      {/* Core B — Signal Brass Stamped Square/Badge */}
                      {tile === "B" && (
                        <motion.div
                          animate={hasB ? { scale: 0.86, y: 0 } : { y: [0, -2.5, 0] }}
                          transition={
                            hasB
                              ? { duration: 0.2 }
                              : { repeat: Infinity, duration: 2.6, delay: 0.3, ease: "easeInOut" }
                          }
                          className="w-7 h-7 rounded-full flex items-center justify-center border-2"
                          style={{
                            borderColor: hasB ? "var(--signal-brass)" : "var(--ink)",
                            borderStyle: hasB ? "dashed" : "solid",
                            backgroundColor: hasB ? "transparent" : "var(--signal-brass)",
                            opacity: hasB ? 0.35 : 1,
                          }}
                        >
                          <span
                            className="font-display text-sm font-extrabold leading-none"
                            style={{ color: hasB ? "var(--signal-brass)" : "#161513" }}
                          >
                            B
                          </span>
                        </motion.div>
                      )}

                      {/* Exit E — Bulkhead Gate */}
                      {tile === "E" && (
                        <div
                          className="absolute inset-1 border-2 flex flex-col items-center justify-center"
                          style={{
                            borderColor: unlocked ? "var(--forest)" : "var(--signal-brass)",
                            backgroundColor: unlocked
                              ? "var(--forest-tint)"
                              : "var(--signal-brass-tint)",
                            color: unlocked ? "var(--forest)" : "var(--ink)",
                          }}
                        >
                          {unlocked ? (
                            <LockOpen className="w-4 h-4" />
                          ) : (
                            <Lock className="w-3.5 h-3.5" />
                          )}
                          <span className="text-[9px] font-mono-tech font-extrabold leading-none mt-0.5">
                            {unlocked ? "EXIT" : "LOCK"}
                          </span>
                        </div>
                      )}

                      {/* Heatmap Value & Directional Vector Overlay */}
                      {heatmap && hmStatus === "valid" && hmVal !== null && hmVal !== undefined && (
                        <div className="absolute inset-0 flex flex-col items-center justify-center pointer-events-none">
                          {heatmap.mode === "best" && hmAct >= 0 && (
                            <VectorArrow actionId={hmAct} />
                          )}
                          <span className="absolute top-0.5 right-0.5 px-0.5 text-[9px] font-mono-tech font-bold bg-black/70 text-white leading-tight">
                            {hmVal >= 0 ? `+${hmVal.toFixed(1)}` : hmVal.toFixed(1)}
                          </span>
                          {showVisits && visits !== undefined && (
                            <span className="absolute bottom-0.5 left-0.5 px-0.5 text-[8px] font-mono-tech font-bold bg-black/75 text-amber-300 leading-tight">
                              n={visits}
                            </span>
                          )}
                        </div>
                      )}
                      {heatmap && hmStatus === "unseen" && (
                        <span className="absolute top-0.5 right-1 text-[11px] font-mono-tech font-bold text-[var(--ink-secondary)]">
                          ?
                        </span>
                      )}
                      {heatmap && hmStatus === "impossible" && (
                        <span className="text-xs font-mono-tech font-bold text-[var(--ink-muted)]">
                          —
                        </span>
                      )}
                    </div>
                  );
                })
              )}
            </div>

            {/* Ghost Shadow Trajectory (BFS Optimal or Loaded AI) */}
            {ghostTrail && ghostTrail.length >= 2 && (
              <svg
                viewBox="0 0 700 700"
                className="absolute inset-0 w-full h-full pointer-events-none z-10"
              >
                <polyline
                  points={ghostTrail.map(([tx, ty]) => `${tx * 100 + 50},${ty * 100 + 50}`).join(" ")}
                  fill="none"
                  stroke="var(--signal-brass)"
                  strokeWidth="5"
                  strokeDasharray="6 8"
                  opacity="0.7"
                />
              </svg>
            )}

            {/* Animated Blueprint Trajectory Trail */}
            {trail && trail.length >= 2 && (
              <svg
                viewBox="0 0 700 700"
                className="absolute inset-0 w-full h-full pointer-events-none z-10"
              >
                <motion.polyline
                  key={trail.length}
                  initial={{ pathLength: 0.75, opacity: 0.7 }}
                  animate={{ pathLength: 1, opacity: 0.9 }}
                  transition={{ duration: 0.22, ease: "easeOut" }}
                  points={trail.map(([tx, ty]) => `${tx * 100 + 50},${ty * 100 + 50}`).join(" ")}
                  fill="none"
                  stroke="var(--cobalt)"
                  strokeWidth="7"
                  strokeLinecap="square"
                  strokeLinejoin="miter"
                  strokeDasharray="12 6"
                />
                {trail.map(([tx, ty], i) => (
                  <circle
                    key={i}
                    cx={tx * 100 + 50}
                    cy={ty * 100 + 50}
                    r={i === 0 ? 9 : 5}
                    fill="var(--cobalt)"
                  />
                ))}
              </svg>
            )}

            {/* Translucent Ghost Shadow Drone (BFS or AI Pace) */}
            {ghostState && (
              <motion.div
                className="absolute z-15 pointer-events-none flex items-center justify-center"
                style={{ width: `${100 / 7}%`, height: `${100 / 7}%` }}
                initial={false}
                animate={{
                  left: `${(ghostState.x / 7) * 100}%`,
                  top: `${(ghostState.y / 7) * 100}%`,
                }}
                transition={{ type: "spring", stiffness: 360, damping: 30 }}
                title={ghostLabel ? `Ghost: ${ghostLabel}` : "Ghost Shadow"}
              >
                <div
                  className="w-[66%] h-[66%] border-2 border-dashed flex items-center justify-center"
                  style={{
                    borderColor: "var(--signal-brass)",
                    backgroundColor: "rgba(212, 148, 0, 0.22)",
                  }}
                >
                  <span className="font-mono-tech text-[9px] font-extrabold text-[var(--ink)] bg-[var(--surface)]/85 px-0.5 leading-none">
                    G
                  </span>
                </div>
              </motion.div>
            )}

            {/* Spring-Physics Stamped Maintenance Drone */}
            <motion.div
              className="absolute z-20 pointer-events-none flex items-center justify-center"
              style={{
                width: `${100 / 7}%`,
                height: `${100 / 7}%`,
              }}
              initial={false}
              animate={{
                left: `${(state.x / 7) * 100}%`,
                top: `${(state.y / 7) * 100}%`,
              }}
              transition={{ type: "spring", stiffness: 420, damping: 32, mass: 0.7 }}
            >
              {/* Action Feedback Shockwave / Burst Rings */}
              <AnimatePresence mode="popLayout">
                {lastResult && (lastResult.pulse_hit || lastResult.recharged || lastResult.picked_core) && (
                  <motion.div
                    key={eventBurstKey}
                    initial={{ scale: 0.55, opacity: 0.95 }}
                    animate={{ scale: 1.55, opacity: 0 }}
                    exit={{ opacity: 0 }}
                    transition={{ duration: 0.48, ease: "easeOut" }}
                    className="absolute inset-0 border-3 rounded-sm"
                    style={{
                      borderColor: lastResult.pulse_hit
                        ? "var(--safety-orange)"
                        : lastResult.recharged
                          ? "var(--forest)"
                          : lastResult.picked_core === "A"
                            ? "var(--cobalt)"
                            : "var(--signal-brass)",
                    }}
                  />
                )}
              </AnimatePresence>

              {/* Stamped Mechanical Chassis with Bump Recoil */}
              <motion.div
                key={lastResult?.bumped ? eventBurstKey : "steady"}
                initial={lastResult?.bumped ? { x: bumpKick.x, y: bumpKick.y } : false}
                animate={{ x: 0, y: 0 }}
                transition={{ type: "spring", stiffness: 650, damping: 22 }}
                className="relative w-[74%] h-[74%] border-2 flex flex-col items-center justify-center p-1"
                style={{
                  backgroundColor: "var(--drone-body)",
                  borderColor: lastResult?.pulse_hit ? "var(--safety-orange)" : "var(--drone-inner)",
                  boxShadow: "0 2px 0 rgba(0,0,0,0.45)",
                }}
              >
                {/* Safety Orange Optical Sensor Visor */}
                <div className="w-[74%] h-[34%] bg-[var(--safety-orange)] border border-black/40 flex items-center justify-end pr-0.5">
                  <div className="w-1.5 h-1.5 bg-white" />
                </div>
                {/* On-chassis Battery Bar */}
                <div className="w-[78%] h-[5px] mt-1 bg-black/50 overflow-hidden border border-white/25">
                  <motion.div
                    className="h-full"
                    initial={false}
                    animate={{ width: `${batteryPct}%` }}
                    transition={{ type: "spring", stiffness: 320, damping: 28 }}
                    style={{ backgroundColor: batteryColor }}
                  />
                </div>
              </motion.div>
            </motion.div>
          </div>
        </div>
      </div>

      {/* Heatmap Technical Legend Specification Bar */}
      {heatmap && (
        <div className="spec-recessed p-2.5 text-xs space-y-1.5">
          <div className="font-mono-tech text-[11px] font-bold text-[var(--safety-orange)] uppercase">
            {heatmap.header_summary}
          </div>
          <div className="flex items-center gap-2">
            <span className="font-mono-tech text-[11px] font-bold text-[var(--ink)]">
              {vmin >= 0 ? `+${vmin.toFixed(2)}` : vmin.toFixed(2)}
            </span>
            <div
              className="relative flex-1 h-3 border border-[var(--rule-strong)]"
              style={{
                background:
                  vmin < 0 && vmax > 0
                    ? "linear-gradient(90deg, rgb(194,42,42) 0%, rgb(208,199,180) 50%, rgb(24,134,72) 100%)"
                    : vmax <= 0
                      ? "linear-gradient(90deg, rgb(194,42,42) 0%, rgb(208,199,180) 100%)"
                      : "linear-gradient(90deg, rgb(208,199,180) 0%, rgb(24,134,72) 100%)",
              }}
            >
              {vmin < 0 && vmax > 0 && (
                <div
                  className="absolute top-[-3px] bottom-[-3px] w-0.5 bg-[var(--ink)]"
                  style={{ left: `${((0 - vmin) / (vmax - vmin)) * 100}%` }}
                  title="Zero (0.0)"
                />
              )}
            </div>
            <span className="font-mono-tech text-[11px] font-bold text-[var(--ink)]">
              {vmax >= 0 ? `+${vmax.toFixed(2)}` : vmax.toFixed(2)}
            </span>
          </div>
          <div className="text-[10px] font-mono-tech text-[var(--ink-muted)]">
            HATCH [?] = UNSEEN KEY · [—] = IMPOSSIBLE CELL · VALUES = DISCOUNTED RETURN ESTIMATES
          </div>
        </div>
      )}
    </div>
  );
}
