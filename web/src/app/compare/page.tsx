"use client";

import React, { useCallback, useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Download, Eye, RefreshCw } from "lucide-react";
import { api } from "@/lib/api";
import { useGameMind } from "@/lib/GameMindContext";
import type { CompareResponse } from "@/lib/types";

const ALGO_INK: Record<string, { label: string; color: string }> = {
  dqn: { label: "DQN", color: "#15803d" },
  q_learning: { label: "Q-Learning", color: "#1d4ed8" },
  sarsa: { label: "SARSA", color: "#ff4f1a" },
};

export default function ComparePage() {
  const router = useRouter();
  const { settings, notify } = useGameMind();
  const [data, setData] = useState<CompareResponse | null>(null);
  const [selectedProtocol, setSelectedProtocol] = useState<string>("");
  const [metric, setMetric] = useState<"success" | "score" | "route_gap">("success");
  const [exporting, setExporting] = useState(false);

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

  const loadCompare = useCallback(
    async (proto?: string) => {
      try {
        const res = await api.getCompare(proto || undefined);
        setData(res);
        if (!proto && res.selected_protocol) {
          setSelectedProtocol(res.selected_protocol);
        }
      } catch (e) {
        notify(e instanceof Error ? e.message : "Failed to load comparison data", true);
      }
    },
    [notify]
  );

  useEffect(() => {
    void loadCompare();
  }, [loadCompare]);

  const handleExport = async () => {
    setExporting(true);
    try {
      const res = await api.exportCompare(selectedProtocol || null);
      notify(`Exported ${res.files.length} files & replays to ${res.export_path}`);
      await loadCompare(selectedProtocol);
    } catch (e) {
      notify(e instanceof Error ? e.message : "Export failed", true);
    } finally {
      setExporting(false);
    }
  };

  const algos = data?.algorithms ?? [];
  const routeGapChartData = Object.entries(data?.by_algorithm ?? {}).map(([algo, stats]) => ({
    algorithm: ALGO_INK[algo]?.label ?? algo,
    mean_route_gap: stats.mean_route_gap ?? 0,
  }));

  return (
    <div className="space-y-5">
      {/* Dossier Header & Protocol Controls */}
      <section className="spec-card p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3">
          <div>
            <div className="font-mono-tech text-[10px] font-bold uppercase text-[var(--safety-orange)]">
              06 · RESEARCH DOSSIER
            </div>
            <h1 className="font-display text-2xl font-extrabold uppercase tracking-wider leading-none">
              Algorithm Benchmark Comparison
            </h1>
          </div>

          <select
            value={selectedProtocol}
            onChange={(e) => {
              setSelectedProtocol(e.target.value);
              void loadCompare(e.target.value);
            }}
            className="spec-input px-3 py-1.5 text-xs"
          >
            {(data?.protocols ?? []).map((p) => (
              <option key={p} value={p}>
                PROTOCOL: {p}
              </option>
            ))}
            {(data?.protocols?.length ?? 0) === 0 && <option value="">ALL RUNS</option>}
          </select>

          <div className="flex items-center gap-1.5">
            {(
              [
                ["success", "FROZEN SUCCESS"],
                ["score", "EVAL SCORE"],
                ["route_gap", "ROUTE GAP"],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                onClick={() => setMetric(k)}
                className={`mech-btn px-3 py-1.5 text-[11px] font-mono-tech uppercase ${
                  metric === k ? "mech-btn-ink" : "mech-btn-surface"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={() => void loadCompare(selectedProtocol)}
            className="mech-btn mech-btn-surface px-3 py-1.5 text-xs font-mono-tech uppercase"
          >
            <RefreshCw className="w-3.5 h-3.5" /> REFRESH
          </button>
          <button
            disabled={exporting}
            onClick={() => void handleExport()}
            className="mech-btn mech-btn-primary px-4 py-1.5 text-xs font-mono-tech uppercase"
          >
            <Download className="w-3.5 h-3.5" /> {exporting ? "EXPORTING..." : "EXPORT EVIDENCE"}
          </button>
        </div>
      </section>

      {/* Executive Benchmark Plates */}
      {data && Object.keys(data.by_algorithm).length > 0 && (
        <section className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {Object.entries(data.by_algorithm).map(([algo, st]) => {
            const meta = ALGO_INK[algo] ?? { label: algo, color: "#1d4ed8" };
            return (
              <div
                key={algo}
                className="spec-card p-4 space-y-2 border-l-[6px]"
                style={{ borderLeftColor: meta.color }}
              >
                <div className="flex items-baseline justify-between border-b border-[var(--rule-hairline)] pb-1.5">
                  <h2 className="font-display text-2xl font-extrabold uppercase tracking-wider">
                    {meta.label}
                  </h2>
                  <span
                    className="font-mono-tech text-xs font-bold"
                    style={{ color: "var(--forest)" }}
                  >
                    {st.wins}/{st.completed_runs} WINS ({(st.success_fraction * 100).toFixed(0)}%)
                  </span>
                </div>
                <div className="grid grid-cols-3 gap-2 font-mono-tech text-xs">
                  <div>
                    <div className="text-[10px] text-[var(--ink-muted)]">MEAN SCORE</div>
                    <div className="font-bold text-base">+{st.mean_score.toFixed(2)}</div>
                  </div>
                  <div>
                    <div className="text-[10px] text-[var(--ink-muted)]">ROUTE GAP</div>
                    <div className="font-bold text-base" style={{ color: meta.color }}>
                      {st.mean_route_gap !== null ? st.mean_route_gap.toFixed(2) : "—"}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] text-[var(--ink-muted)]">CPU TIME</div>
                    <div className="font-bold text-base">{st.mean_runtime_sec.toFixed(1)}s</div>
                  </div>
                </div>
                <div className="font-mono-tech text-[10px] text-[var(--ink-muted)] uppercase">
                  EFF{" "}
                  {st.mean_relative_efficiency !== null
                    ? `${(st.mean_relative_efficiency * 100).toFixed(1)}%`
                    : "—"}{" "}
                  · PULSES {st.total_pulse_hits} · BUMPS {st.total_bumps} ·{" "}
                  {Math.round(st.mean_steps_per_sec).toLocaleString()} ST/S
                </div>
              </div>
            );
          })}
        </section>
      )}

      {/* Main Engineering Chart Stage */}
      <section className="spec-card p-5">
        <div className="font-mono-tech text-[11px] font-bold uppercase text-[var(--ink-muted)] mb-4">
          {metric === "success"
            ? "FROZEN GREEDY EVALUATION · SUCCESS FRACTION VS ENVIRONMENT INTERACTIONS"
            : metric === "score"
              ? "FROZEN GREEDY EVALUATION · MEAN SCORE VS ENVIRONMENT INTERACTIONS"
              : "FINAL CHECKPOINT · MEAN ROUTE GAP (TURNS ABOVE SHORTEST PATH)"}
        </div>
        <div className="h-72">
          {metric === "route_gap" ? (
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={routeGapChartData}>
                <CartesianGrid stroke={gridStroke} strokeDasharray="3 3" />
                <XAxis dataKey="algorithm" stroke={axisStroke} fontSize={12} />
                <YAxis stroke={axisStroke} fontSize={12} />
                <Tooltip contentStyle={tooltipStyle} />
                <Bar dataKey="mean_route_gap" name="Mean Route Gap" fill="#ff4f1a" />
              </BarChart>
            </ResponsiveContainer>
          ) : (data?.aligned_curves?.length ?? 0) > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data?.aligned_curves}>
                <CartesianGrid stroke={gridStroke} strokeDasharray="3 3" />
                <XAxis dataKey="step" stroke={axisStroke} fontSize={11} />
                <YAxis
                  stroke={axisStroke}
                  fontSize={11}
                  domain={metric === "success" ? [0, 1] : ["auto", "auto"]}
                />
                <Tooltip contentStyle={tooltipStyle} />
                <Legend />
                {algos.map((algo) => (
                  <Line
                    key={algo}
                    type="monotone"
                    dataKey={metric === "success" ? `${algo}_success` : `${algo}_score`}
                    name={ALGO_INK[algo]?.label ?? algo}
                    stroke={ALGO_INK[algo]?.color ?? "#1d4ed8"}
                    strokeWidth={2.5}
                    dot={{ r: 3 }}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <div className="h-full spec-recessed flex items-center justify-center font-mono-tech text-xs text-[var(--ink-muted)]">
              NO EVALUATION RECORDS YET.
            </div>
          )}
        </div>
      </section>

      {/* Two-Column Lower Dossier: Left = Baselines + Plots, Right = 27-Run Ledger */}
      <div className="grid grid-cols-1 xl:grid-cols-[0.9fr_1.1fr] gap-5 items-start">
        <div className="space-y-5">
          {/* Reference Baselines */}
          {(data?.baselines?.length ?? 0) > 0 && (
            <section className="spec-card p-4 space-y-2.5">
              <h2 className="font-display text-lg font-extrabold uppercase tracking-wider border-b border-[var(--rule-hairline)] pb-1.5">
                Reference Controllers (BFS / Greedy / 30-Seed Random)
              </h2>
              <div className="overflow-x-auto">
                <table className="w-full text-[11px] font-mono-tech text-left">
                  <thead className="text-[var(--ink-muted)] border-b border-[var(--rule-strong)]">
                    <tr>
                      <th className="py-1.5 pr-2">MAP</th>
                      <th className="py-1.5 pr-2">CTRL</th>
                      <th className="py-1.5 pr-2">RESULT</th>
                      <th className="py-1.5 pr-2">SCORE</th>
                      <th className="py-1.5">TURNS</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--rule-hairline)]">
                    {data?.baselines.map((b, i) => (
                      <tr key={i}>
                        <td className="py-1.5 pr-2 truncate max-w-[140px]" title={b.map_id}>
                          {b.map_name ?? b.map_id}
                        </td>
                        <td className="py-1.5 pr-2 font-bold">{b.controller}</td>
                        <td className="py-1.5 pr-2">{b.outcome}</td>
                        <td className="py-1.5 pr-2">{b.mean_score.toFixed(1)}</td>
                        <td className="py-1.5">{b.mean_turns.toFixed(1)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {/* Exported Matplotlib Plates */}
          {data?.selected_protocol && data.exported_plots.length > 0 && (
            <section className="spec-card p-4 space-y-3">
              <h2 className="font-display text-lg font-extrabold uppercase tracking-wider border-b border-[var(--rule-hairline)] pb-1.5">
                Exported Report Figures
              </h2>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                {data.exported_plots.map((fname) => (
                  <div key={fname} className="spec-recessed p-2 space-y-1">
                    <div className="font-mono-tech text-[10px] text-[var(--ink-muted)] truncate">
                      {fname}
                    </div>
                    <img
                      src={`/api/exports/${encodeURIComponent(data.selected_protocol!)}/${encodeURIComponent(fname)}`}
                      alt={fname}
                      className="w-full border border-[var(--rule-strong)] bg-white"
                    />
                  </div>
                ))}
              </div>
            </section>
          )}
        </div>

        {/* Per-Run Evidence Ledger */}
        <section className="spec-card p-4 space-y-2.5">
          <h2 className="font-display text-lg font-extrabold uppercase tracking-wider border-b border-[var(--rule-hairline)] pb-1.5">
            Complete Run Ledger ({data?.runs.length ?? 0} Runs)
          </h2>
          <div className="overflow-x-auto max-h-[600px] overflow-y-auto">
            <table className="w-full text-[11px] font-mono-tech text-left">
              <thead className="sticky top-0 bg-[var(--surface)] text-[var(--ink-muted)] border-b-2 border-[var(--rule-strong)]">
                <tr>
                  <th className="py-1.5 pr-2">AGENT</th>
                  <th className="py-1.5 pr-2">MAP</th>
                  <th className="py-1.5 pr-2">SEED</th>
                  <th className="py-1.5 pr-2">OUTCOME</th>
                  <th className="py-1.5 pr-2">SCORE</th>
                  <th className="py-1.5 pr-2">TURNS</th>
                  <th className="py-1.5 pr-2">GAP</th>
                  <th className="py-1.5">REPLAY</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--rule-hairline)]">
                {(data?.runs ?? []).map((r) => (
                  <tr key={r.run_id} className="hover:bg-[var(--surface-hover)]">
                    <td className="py-1.5 pr-2 font-bold" style={{ color: ALGO_INK[r.agent]?.color }}>
                      {ALGO_INK[r.agent]?.label ?? r.agent}
                    </td>
                    <td className="py-1.5 pr-2 truncate max-w-[150px]" title={r.map_id}>
                      {r.map_name ?? r.map_id}
                    </td>
                    <td className="py-1.5 pr-2">{r.seed}</td>
                    <td
                      className="py-1.5 pr-2 font-bold uppercase"
                      style={{ color: r.won ? "var(--forest)" : "var(--crimson)" }}
                    >
                      {r.outcome}
                    </td>
                    <td className="py-1.5 pr-2">+{r.score.toFixed(1)}</td>
                    <td className="py-1.5 pr-2">
                      {r.turns}/{r.min_turns ?? "?"}
                    </td>
                    <td className="py-1.5 pr-2 font-bold">{r.route_gap ?? "—"}</td>
                    <td className="py-1.5">
                      {r.trace_path && (
                        <button
                          onClick={() =>
                            router.push(`/watch?replay=${encodeURIComponent(r.trace_path)}`)
                          }
                          className="mech-btn mech-btn-surface px-2 py-0.5 text-[10px] uppercase"
                        >
                          <Eye className="w-3 h-3" /> VIEW
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  );
}
