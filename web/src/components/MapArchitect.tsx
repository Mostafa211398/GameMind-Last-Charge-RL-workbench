"use client";

import React, { useCallback, useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import {
  BatteryCharging,
  CheckCircle2,
  Cpu,
  Dices,
  Eraser,
  Eye,
  Play,
  ShieldAlert,
  Zap,
} from "lucide-react";
import { api } from "@/lib/api";
import { useGameMind } from "@/lib/GameMindContext";
import type { LayoutData, MapValidationResponse } from "@/lib/types";

type TileBrush = "#" | "." | "P" | "A" | "B" | "C" | "S" | "E";

const UNIQUE_TILES = new Set<TileBrush>(["S", "E", "A", "B", "C"]);

const BRUSHES: { tile: TileBrush; label: string; hint: string; color: string }[] = [
  { tile: "#", label: "WALL #", hint: "Bulkhead blocker", color: "var(--ink)" },
  { tile: ".", label: "FLOOR .", hint: "Open walkway", color: "var(--ink-secondary)" },
  { tile: "P", label: "PULSE P", hint: "Fires turns 2,5,8...", color: "var(--crimson)" },
  { tile: "A", label: "CORE A", hint: "Unique (+3.0)", color: "var(--cobalt)" },
  { tile: "B", label: "CORE B", hint: "Unique (+3.0)", color: "var(--signal-brass)" },
  { tile: "C", label: "CHARGER", hint: "Unique (10/10)", color: "var(--forest)" },
  { tile: "S", label: "START S", hint: "Unique spawn", color: "var(--ink)" },
  { tile: "E", label: "EXIT E", hint: "Unique gate", color: "var(--forest)" },
];

const BLANK_GRID: string[] = [
  ".......",
  ".A.....",
  ".......",
  "S..C..E",
  ".......",
  ".....B.",
  ".......",
];

interface MapArchitectProps {
  initialLayout?: LayoutData | null;
  onSavedAndPlay?: (layout: LayoutData) => void;
}

export function MapArchitect({ initialLayout, onSavedAndPlay }: MapArchitectProps) {
  const router = useRouter();
  const { notify, refreshBootstrap } = useGameMind();
  const [grid, setGrid] = useState<string[]>(() =>
    initialLayout?.rows?.length === 7 ? [...initialLayout.rows] : [...BLANK_GRID]
  );
  const [brush, setBrush] = useState<TileBrush>("#");
  const [painting, setPainting] = useState(false);
  const [mapName, setMapName] = useState("Custom · Sector Alpha");
  const [validation, setValidation] = useState<MapValidationResponse | null>(null);
  const [validating, setValidating] = useState(false);
  const [showSolution, setShowSolution] = useState(false);
  const [saving, setSaving] = useState(false);

  const runValidate = useCallback(async (rows: string[]) => {
    setValidating(true);
    try {
      const res = await api.validateCustomMap(rows);
      setValidation(res);
    } catch {
      setValidation(null);
    } finally {
      setValidating(false);
    }
  }, []);

  useEffect(() => {
    const id = window.setTimeout(() => {
      void runValidate(grid);
    }, 180);
    return () => window.clearTimeout(id);
  }, [grid, runValidate]);

  useEffect(() => {
    const stop = () => setPainting(false);
    window.addEventListener("mouseup", stop);
    return () => window.removeEventListener("mouseup", stop);
  }, []);

  const applyBrushAt = (x: number, y: number, activeBrush: TileBrush = brush) => {
    setGrid((prev) => {
      const mat = prev.map((r) => r.split(""));
      const existing = mat[y][x] as TileBrush;
      if (existing === activeBrush) return prev;
      // Never erase a unique required tile unless overwriting with another unique tile doesn't lose it.
      if (UNIQUE_TILES.has(existing) && !UNIQUE_TILES.has(activeBrush)) {
        return prev;
      }
      if (UNIQUE_TILES.has(activeBrush)) {
        if (UNIQUE_TILES.has(existing)) {
          // Swap two unique tiles cleanly.
          for (let ry = 0; ry < 7; ry++) {
            for (let rx = 0; rx < 7; rx++) {
              if (mat[ry][rx] === activeBrush) {
                mat[ry][rx] = existing;
              }
            }
          }
          mat[y][x] = activeBrush;
        } else {
          // Relocate unique tile from its previous spot to (x, y).
          for (let ry = 0; ry < 7; ry++) {
            for (let rx = 0; rx < 7; rx++) {
              if (mat[ry][rx] === activeBrush) {
                mat[ry][rx] = ".";
              }
            }
          }
          mat[y][x] = activeBrush;
        }
      } else {
        mat[y][x] = activeBrush;
      }
      return mat.map((r) => r.join(""));
    });
  };

  const handleLoadRandom = async () => {
    try {
      const seed = Math.floor(Math.random() * 9000) + 100;
      const res = await api.generateMap("Standard", seed);
      setGrid([...res.layout.rows]);
      setMapName(`Custom · ${res.layout.name.split(" · ")[1] ?? "Blueprint"}`);
      notify("Loaded seeded blueprint template into Map Architect.");
    } catch (e) {
      notify(e instanceof Error ? e.message : "Could not load template", true);
    }
  };

  const handleSave = async (after: "play" | "train") => {
    if (!validation?.solvable) {
      notify("Map must be BFS-solvable before saving.", true);
      return;
    }
    setSaving(true);
    try {
      const res = await api.saveCustomMap({
        name: mapName.trim() || "Custom Station",
        rows: grid,
        select: true,
      });
      await refreshBootstrap();
      notify(`Saved custom station "${res.layout.name}" (par ${res.layout.min_turns}T).`);
      if (after === "play") {
        if (onSavedAndPlay) {
          onSavedAndPlay(res.layout);
        } else {
          await api.startPlay(false, res.layout.layout_id);
          router.push("/play");
        }
      } else {
        router.push("/train");
      }
    } catch (e) {
      notify(e instanceof Error ? e.message : "Could not save custom map", true);
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[1.15fr_0.85fr] gap-5 items-start">
      {/* LEFT: Interactive 7x7 Blueprint Canvas */}
      <section className="spec-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b-2 border-[var(--rule-strong)] pb-2.5">
          <div>
            <div className="font-mono-tech text-[10px] font-bold uppercase text-[var(--safety-orange)]">
              STATION ARCHITECT · CLICK OR DRAG TO PAINT
            </div>
            <h2 className="font-display text-2xl font-extrabold uppercase tracking-wider leading-none">
              7×7 Blueprint Drafting Grid
            </h2>
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setGrid([...BLANK_GRID])}
              className="mech-btn mech-btn-surface px-2.5 py-1 text-[10px] font-mono-tech uppercase"
            >
              <Eraser className="w-3 h-3" /> CLEAR
            </button>
            {initialLayout && (
              <button
                type="button"
                onClick={() => setGrid([...initialLayout.rows])}
                className="mech-btn mech-btn-surface px-2.5 py-1 text-[10px] font-mono-tech uppercase"
              >
                LOAD ACTIVE
              </button>
            )}
            <button
              type="button"
              onClick={() => void handleLoadRandom()}
              className="mech-btn mech-btn-surface px-2.5 py-1 text-[10px] font-mono-tech uppercase"
            >
              <Dices className="w-3 h-3" /> TEMPLATE
            </button>
          </div>
        </div>

        {/* Interactive Grid */}
        <div className="mx-auto w-full max-w-[490px]">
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

          <div className="grid grid-cols-[22px_1fr] gap-1">
            <div className="grid grid-rows-7 items-center text-right pr-1">
              {[0, 1, 2, 3, 4, 5, 6].map((r) => (
                <span key={r} className="text-[10px] font-mono-tech font-bold text-[var(--ink-muted)]">
                  0{r}
                </span>
              ))}
            </div>

            <div
              className="relative aspect-square w-full border-2 border-[var(--rule-strong)] select-none"
              style={{ boxShadow: "var(--hard-shadow)" }}
            >
              <div className="grid grid-cols-7 grid-rows-7 w-full h-full">
                {grid.map((row, y) =>
                  row.split("").map((tile, x) => {
                    const isWall = tile === "#";
                    const bg = (x + y) % 2 === 0 ? "var(--tile-a)" : "var(--tile-b)";
                    return (
                      <div
                        key={`${x}-${y}`}
                        onMouseDown={() => {
                          setPainting(true);
                          applyBrushAt(x, y);
                        }}
                        onMouseEnter={() => {
                          if (painting && !UNIQUE_TILES.has(brush)) {
                            applyBrushAt(x, y);
                          }
                        }}
                        style={isWall ? undefined : { backgroundColor: bg }}
                        className={`relative border border-[var(--rule-hairline)] flex items-center justify-center cursor-crosshair hover:ring-2 hover:ring-inset hover:ring-[var(--safety-orange)] ${
                          isWall ? "schematic-wall" : ""
                        }`}
                      >
                        {tile === "S" && (
                          <span className="px-1.5 py-0.5 bg-[var(--ink)] text-[var(--surface)] font-mono-tech text-xs font-extrabold">
                            S
                          </span>
                        )}
                        {tile === "E" && (
                          <span
                            className="px-1.5 py-0.5 border-2 font-mono-tech text-xs font-extrabold"
                            style={{
                              borderColor: "var(--forest)",
                              backgroundColor: "var(--forest-tint)",
                              color: "var(--forest)",
                            }}
                          >
                            E
                          </span>
                        )}
                        {tile === "A" && (
                          <div
                            className="w-7 h-7 rotate-45 border-2 border-[var(--ink)] flex items-center justify-center"
                            style={{ backgroundColor: "var(--cobalt)" }}
                          >
                            <span className="-rotate-45 font-display text-sm font-extrabold text-white">
                              A
                            </span>
                          </div>
                        )}
                        {tile === "B" && (
                          <div
                            className="w-7 h-7 rounded-full border-2 border-[var(--ink)] flex items-center justify-center"
                            style={{ backgroundColor: "var(--signal-brass)" }}
                          >
                            <span className="font-display text-sm font-extrabold text-[#161513]">
                              B
                            </span>
                          </div>
                        )}
                        {tile === "C" && (
                          <div
                            className="absolute inset-1 border-2 flex flex-col items-center justify-center"
                            style={{
                              borderColor: "var(--forest)",
                              backgroundColor: "var(--forest-tint)",
                              color: "var(--forest)",
                            }}
                          >
                            <BatteryCharging className="w-3.5 h-3.5" />
                            <span className="text-[8px] font-mono-tech font-bold leading-none">
                              C
                            </span>
                          </div>
                        )}
                        {tile === "P" && (
                          <div className="absolute inset-0.5 border border-[var(--crimson)] bg-[var(--crimson-tint)] flex flex-col items-center justify-center">
                            <Zap className="w-3.5 h-3.5 text-[var(--crimson)]" />
                            <span className="text-[8px] font-mono-tech font-bold text-[var(--crimson)] leading-none">
                              P
                            </span>
                          </div>
                        )}
                      </div>
                    );
                  })
                )}
              </div>

              {/* Optional Live BFS Solution Path Overlay */}
              {showSolution && validation?.solvable && validation.solution_trail.length >= 2 && (
                <svg
                  viewBox="0 0 700 700"
                  className="absolute inset-0 w-full h-full pointer-events-none z-10"
                >
                  <polyline
                    points={validation.solution_trail
                      .map(([tx, ty]) => `${tx * 100 + 50},${ty * 100 + 50}`)
                      .join(" ")}
                    fill="none"
                    stroke="var(--safety-orange)"
                    strokeWidth="8"
                    strokeDasharray="12 6"
                  />
                  {validation.solution_trail.map(([tx, ty], i) => (
                    <circle
                      key={i}
                      cx={tx * 100 + 50}
                      cy={ty * 100 + 50}
                      r={i === 0 ? 10 : 5}
                      fill="var(--safety-orange)"
                    />
                  ))}
                </svg>
              )}
            </div>
          </div>
        </div>
      </section>

      {/* RIGHT: Brush Palette, Live Exact BFS Validator & Save Controls */}
      <section className="space-y-4">
        {/* Brush Palette */}
        <div className="spec-card p-4 space-y-3">
          <div className="font-mono-tech text-[11px] font-bold uppercase text-[var(--ink-muted)] border-b border-[var(--rule-hairline)] pb-1.5">
            TILE BRUSH PALETTE
          </div>
          <div className="grid grid-cols-2 gap-2">
            {BRUSHES.map((b) => {
              const active = brush === b.tile;
              return (
                <button
                  key={b.tile}
                  type="button"
                  onClick={() => setBrush(b.tile)}
                  className={`mech-btn px-3 py-2 text-left justify-between ${
                    active ? "mech-btn-ink" : "mech-btn-surface"
                  }`}
                >
                  <div>
                    <div className="font-mono-tech text-xs font-bold leading-none">{b.label}</div>
                    <div
                      className="font-mono-tech text-[9px] mt-0.5"
                      style={{ opacity: active ? 0.8 : 0.65 }}
                    >
                      {b.hint}
                    </div>
                  </div>
                  <span
                    className="w-3 h-3 border border-current shrink-0"
                    style={{ backgroundColor: b.color }}
                  />
                </button>
              );
            })}
          </div>
          <p className="text-[11px] font-mono-tech text-[var(--ink-muted)]">
            Unique tiles (S, E, A, B, C) relocate automatically so your blueprint always satisfies
            station-v1 rules.
          </p>
        </div>

        {/* Live Exact BFS Solver Plate */}
        <div
          className="spec-card p-4 space-y-3"
          style={{
            borderColor: validation?.solvable
              ? "var(--forest)"
              : validation
                ? "var(--crimson)"
                : "var(--rule-strong)",
          }}
        >
          <div className="flex items-center justify-between">
            <span className="font-mono-tech text-[11px] font-bold uppercase text-[var(--ink-muted)]">
              LIVE EXACT BFS VALIDATOR
            </span>
            <span className="font-mono-tech text-[10px] uppercase text-[var(--ink-muted)]">
              {validating ? "SOLVING..." : "STATION-V1"}
            </span>
          </div>

          {validation?.solvable ? (
            <div className="space-y-2">
              <div
                className="flex items-center gap-2 font-mono-tech text-xs font-bold"
                style={{ color: "var(--forest)" }}
              >
                <CheckCircle2 className="w-4 h-4 shrink-0" />
                <span>
                  SOLVABLE · PAR {validation.min_turns}T ·{" "}
                  {validation.requires_recharge ? "RECHARGE MANDATORY" : "SINGLE-CHARGE POSSIBLE"}
                </span>
              </div>
              <button
                type="button"
                onClick={() => setShowSolution((v) => !v)}
                className={`mech-btn px-3 py-1.5 text-[11px] font-mono-tech uppercase ${
                  showSolution ? "mech-btn-ink" : "mech-btn-surface"
                }`}
              >
                <Eye className="w-3.5 h-3.5" />{" "}
                {showSolution ? "HIDE BFS SOLUTION PATH" : "PREVIEW BFS SOLUTION PATH"}
              </button>
            </div>
          ) : (
            <div
              className="flex items-start gap-2 font-mono-tech text-xs font-bold"
              style={{ color: "var(--crimson)" }}
            >
              <ShieldAlert className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{validation?.error ?? "Checking blueprint solvability..."}</span>
            </div>
          )}
        </div>

        {/* Save & Launch Plate */}
        <div className="spec-card p-4 space-y-3">
          <div className="font-mono-tech text-[11px] font-bold uppercase text-[var(--ink-muted)]">
            REGISTER CUSTOM MISSION
          </div>
          <input
            value={mapName}
            onChange={(e) => setMapName(e.target.value)}
            placeholder="Station name (e.g. Custom · Pulse Maze)"
            className="spec-input w-full px-3 py-2 text-xs"
          />
          <div className="grid grid-cols-2 gap-2">
            <button
              type="button"
              disabled={!validation?.solvable || saving}
              onClick={() => void handleSave("play")}
              className="mech-btn mech-btn-primary py-2.5 text-xs font-mono-tech uppercase"
            >
              <Play className="w-3.5 h-3.5" /> SAVE &amp; PLAY
            </button>
            <button
              type="button"
              disabled={!validation?.solvable || saving}
              onClick={() => void handleSave("train")}
              className="mech-btn mech-btn-ink py-2.5 text-xs font-mono-tech uppercase"
            >
              <Cpu className="w-3.5 h-3.5" /> SAVE &amp; TRAIN AI
            </button>
          </div>
        </div>
      </section>
    </div>
  );
}
