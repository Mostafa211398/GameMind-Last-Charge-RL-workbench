"use client";

import React, { useCallback, useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import {
  CheckCircle2,
  Cpu,
  Dices,
  Eye,
  Gamepad2,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  Swords,
  Trash2,
} from "lucide-react";
import { api } from "@/lib/api";
import { useGameMind } from "@/lib/GameMindContext";
import type { LayoutData, ModelArtifactRecord } from "@/lib/types";
import { StationBoard } from "@/components/StationBoard";
import { ConfirmModal } from "@/components/Modals";

export default function SetupPage() {
  const router = useRouter();
  const { currentLayout, loadedModel, notify, refreshBootstrap } = useGameMind();
  const [maps, setMaps] = useState<LayoutData[]>([]);
  const [deletedBuiltinCount, setDeletedBuiltinCount] = useState(0);
  const [confirmDeleteMap, setConfirmDeleteMap] = useState<LayoutData | null>(null);
  const [models, setModels] = useState<ModelArtifactRecord[]>([]);
  const [difficulty, setDifficulty] = useState<"Training" | "Standard" | "Expert">("Standard");
  const [seedInput, setSeedInput] = useState("42");
  const [generating, setGenerating] = useState(false);
  const [genSummary, setGenSummary] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    try {
      const [mRes, modRes] = await Promise.all([api.listMaps(), api.listModels()]);
      setMaps(mRes.maps);
      setDeletedBuiltinCount(mRes.deleted_builtin_count ?? 0);
      setModels(modRes.models);
    } catch (e) {
      notify(e instanceof Error ? e.message : "Failed to load setup data", true);
    }
  }, [notify]);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const handleSelectMap = async (layoutId: string) => {
    try {
      const res = await api.selectMap(layoutId);
      setGenSummary(null);
      await refreshBootstrap();
      await loadData();
      if (res.compatibility_warning) {
        notify(`Map selected. Model notice: ${res.compatibility_warning}`, true);
      } else {
        notify(`Selected mission ${res.layout.name}.`);
      }
    } catch (e) {
      notify(e instanceof Error ? e.message : "Failed to select map", true);
    }
  };

  const handleGenerate = async (explicitSeed?: string) => {
    const seedVal = explicitSeed ?? seedInput;
    setGenerating(true);
    try {
      const res = await api.generateMap(difficulty, seedVal);
      const msg = res.used_fallback
        ? `100 candidates rejected; loaded labeled ${res.difficulty} FALLBACK (min ${res.solution_length}T).`
        : `Validated ${res.difficulty} layout · seed ${res.seed} · attempt #${res.attempts} · min ${res.solution_length}T.`;
      setGenSummary(msg);
      await refreshBootstrap();
      await loadData();
      notify(msg, res.used_fallback);
    } catch (e) {
      notify(e instanceof Error ? e.message : "Map generation failed", true);
    } finally {
      setGenerating(false);
    }
  };

  const handleNextSeed = () => {
    const n = Number.parseInt(seedInput.trim(), 10);
    const next = Number.isFinite(n) ? String(n + 1) : "1";
    setSeedInput(next);
    void handleGenerate(next);
  };

  const handleLoadModel = async (artifactId: string) => {
    try {
      const res = await api.loadModel(artifactId);
      await refreshBootstrap();
      await loadData();
      notify(
        res.loaded_model.transfer_warning ??
          `Loaded frozen model: ${res.loaded_model.display_label}`
      );
    } catch (e) {
      notify(e instanceof Error ? e.message : "Model incompatible", true);
    }
  };

  const launchPlay = async () => {
    try {
      await api.startPlay(false, currentLayout?.layout_id);
      router.push("/play");
    } catch (e) {
      notify(e instanceof Error ? e.message : "Could not start Play", true);
    }
  };

  const handleDeleteMap = async () => {
    if (!confirmDeleteMap) return;
    const target = confirmDeleteMap;
    setConfirmDeleteMap(null);
    try {
      const res = await api.deleteMap(target.layout_id);
      await refreshBootstrap();
      await loadData();
      notify(res.message);
    } catch (e) {
      notify(e instanceof Error ? e.message : "Could not delete mission", true);
    }
  };

  const handleRestoreBuiltins = async () => {
    try {
      await api.restoreBuiltinMaps();
      await refreshBootstrap();
      await loadData();
      notify("Restored all built-in campaign and fixture missions.");
    } catch (e) {
      notify(e instanceof Error ? e.message : "Could not restore built-in missions", true);
    }
  };

  const previewState = currentLayout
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

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[490px_1fr] gap-6 items-start">
      {/* LEFT: Blueprint Drafting Plate */}
      <section className="spec-card p-5 space-y-4">
        {currentLayout && previewState && (
          <StationBoard
            layout={currentLayout}
            state={previewState}
            title={`DRAFT · ${currentLayout.name}`}
            subtitle={`${currentLayout.difficulty.toUpperCase()} · OPT ${currentLayout.min_turns ?? "?"}T`}
          />
        )}

        {currentLayout && (
          <div className="spec-recessed p-3 space-y-2 font-mono-tech text-xs">
            <div className="grid grid-cols-2 gap-2 border-b border-[var(--rule-hairline)] pb-2">
              <div>
                <span className="text-[10px] text-[var(--ink-muted)] block">LAYOUT ID</span>
                <span className="font-bold break-all">{currentLayout.layout_id}</span>
              </div>
              <div>
                <span className="text-[10px] text-[var(--ink-muted)] block">SEED / HASH</span>
                <span className="font-bold">
                  {currentLayout.seed ?? "FIXTURE"} · {currentLayout.content_hash.slice(0, 8)}
                </span>
              </div>
            </div>
            {currentLayout.is_fallback && (
              <div className="px-2 py-1 bg-[var(--safety-orange)] text-white text-[10px] font-bold uppercase">
                LABELED FALLBACK MAP (100 CANDIDATES EXHAUSTED)
              </div>
            )}
            <p className="font-sans text-xs text-[var(--ink-secondary)]">
              {currentLayout.description ||
                "Collect Cores A and B, time electrical floor pulses (turns 2, 5, 8...), and extract at E within 32 turns."}
            </p>
          </div>
        )}
      </section>

      {/* RIGHT: Drafting Controls */}
      <div className="space-y-5">
        {/* 1. Fixtures & Indexed Layouts */}
        <section className="spec-card p-5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--rule-hairline)] pb-2">
            <h2 className="font-display text-xl font-extrabold uppercase tracking-wider">
              01. Built-In &amp; Indexed Missions
            </h2>
            <div className="flex items-center gap-2">
              {deletedBuiltinCount > 0 && (
                <button
                  type="button"
                  onClick={() => void handleRestoreBuiltins()}
                  className="mech-btn mech-btn-surface px-2.5 py-1 text-[10px] font-mono-tech uppercase"
                  title="Re-add previously deleted built-in missions"
                >
                  <RotateCcw className="w-3 h-3" /> RESTORE BUILT-INS ({deletedBuiltinCount})
                </button>
              )}
              <span className="font-mono-tech text-[10px] text-[var(--ink-muted)]">
                {maps.length} INDEXED
              </span>
            </div>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-2 max-h-56 overflow-y-auto pr-1">
            {maps.map((m) => {
              const active = currentLayout?.content_hash === m.content_hash;
              return (
                <div
                  key={m.layout_id}
                  className={`flex items-stretch border-2 transition-colors ${
                    active
                      ? "border-[var(--safety-orange)] bg-[var(--safety-orange-tint)]"
                      : "border-[var(--rule-hairline)] bg-[var(--surface-recessed)] hover:border-[var(--rule-strong)]"
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => void handleSelectMap(m.layout_id)}
                    className="flex-1 min-w-0 text-left p-2.5 cursor-pointer"
                  >
                    <div className="font-mono-tech text-xs font-bold truncate">{m.name}</div>
                    <div className="font-mono-tech text-[10px] text-[var(--ink-muted)] mt-0.5 uppercase truncate">
                      {m.difficulty} · {m.min_turns ?? "?"}T
                      {m.is_builtin ? " · BUILT-IN" : ""}
                      {m.is_fallback ? " · FALLBACK" : ""}
                    </div>
                  </button>
                  <button
                    type="button"
                    disabled={maps.length <= 1}
                    onClick={() => setConfirmDeleteMap(m)}
                    className="px-2 border-l border-[var(--rule-hairline)] text-[var(--ink-muted)] hover:text-[var(--crimson)] hover:bg-[var(--crimson-tint)] disabled:opacity-30 disabled:cursor-not-allowed transition-colors cursor-pointer shrink-0 flex items-center justify-center"
                    title={
                      maps.length <= 1
                        ? "Cannot delete the last remaining mission"
                        : `Delete mission "${m.name}"`
                    }
                    aria-label={`Delete mission ${m.name}`}
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              );
            })}
          </div>
        </section>

        {/* 2. Seeded Random Map Generator */}
        <section className="spec-card p-5 space-y-3.5">
          <div className="flex items-center justify-between border-b border-[var(--rule-hairline)] pb-2">
            <h2 className="font-display text-xl font-extrabold uppercase tracking-wider">
              02. Seeded Generator (BFS Verified)
            </h2>
            <span className="font-mono-tech text-[10px] text-[var(--ink-muted)]">UC-04 / UC-05</span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {(["Training", "Standard", "Expert"] as const).map((tier) => (
              <button
                key={tier}
                onClick={() => setDifficulty(tier)}
                className={`mech-btn px-3.5 py-1.5 text-xs font-mono-tech uppercase ${
                  difficulty === tier ? "mech-btn-ink" : "mech-btn-surface"
                }`}
              >
                {tier}
              </button>
            ))}
            <span className="text-xs font-mono-tech text-[var(--ink-muted)]">
              {difficulty === "Training"
                ? "2–5 walls · ≤10T"
                : difficulty === "Standard"
                  ? "6–10 walls · 11–18T"
                  : "8–13 walls · 19–28T · CHG required"}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <label className="font-mono-tech text-xs font-bold uppercase">SEED:</label>
            <input
              type="text"
              value={seedInput}
              onChange={(e) => setSeedInput(e.target.value)}
              placeholder="Integer"
              className="spec-input w-32 px-3 py-1.5 text-xs"
            />
            <button
              onClick={() => void handleGenerate()}
              disabled={generating}
              className="mech-btn mech-btn-primary px-4 py-1.5 text-xs font-mono-tech uppercase"
            >
              <Dices className="w-3.5 h-3.5" />
              <span>{generating ? "VALIDATING..." : "GENERATE"}</span>
            </button>
            <button
              onClick={handleNextSeed}
              disabled={generating}
              className="mech-btn mech-btn-surface px-3.5 py-1.5 text-xs font-mono-tech uppercase"
            >
              <RefreshCw className="w-3.5 h-3.5" /> NEXT SEED
            </button>
          </div>

          {genSummary && (
            <div className="spec-recessed p-2.5 font-mono-tech text-xs font-bold text-[var(--cobalt)]">
              RECEIPT: {genSummary}
            </div>
          )}
        </section>

        {/* 3. Policy Compatibility Matrix + Launch Strip */}
        <section className="spec-card p-5 space-y-3">
          <div className="flex items-center justify-between border-b border-[var(--rule-hairline)] pb-2">
            <h2 className="font-display text-xl font-extrabold uppercase tracking-wider">
              03. Policy Compatibility &amp; Launch
            </h2>
            <span className="font-mono-tech text-[11px] text-[var(--ink-muted)]">
              LOADED: {loadedModel?.display_label ?? "NONE"}
            </span>
          </div>

          <div className="space-y-1.5 max-h-52 overflow-y-auto pr-1">
            {[...models]
              .sort((a, b) => Number(b.compatible) - Number(a.compatible))
              .slice(0, 16)
              .map((m) => (
              <div
                key={m.artifact_id}
                className={`flex items-center justify-between gap-3 p-2 border font-mono-tech text-xs ${
                  m.is_loaded
                    ? "border-[var(--safety-orange)] bg-[var(--safety-orange-tint)]"
                    : "border-[var(--rule-hairline)] bg-[var(--surface-recessed)]"
                }`}
              >
                <div className="min-w-0">
                  <div className="font-bold truncate">{m.display_label}</div>
                  <div className="text-[10px] text-[var(--ink-muted)]">
                    {m.kind === "checkpoint" ? "CKPT" : "FINAL"} · {m.layout_name ?? m.layout_id} · step{" "}
                    {m.step.toLocaleString()}
                  </div>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  {m.compatible ? (
                    <span
                      className="inline-flex items-center gap-1 text-[10px] font-bold uppercase"
                      style={{ color: "var(--forest)" }}
                    >
                      <CheckCircle2 className="w-3.5 h-3.5" /> MATCH
                    </span>
                  ) : (
                    <span
                      className="inline-flex items-center gap-1 text-[10px] font-bold uppercase"
                      style={{ color: "var(--crimson)" }}
                    >
                      <ShieldAlert className="w-3.5 h-3.5" /> DIFF MAP
                    </span>
                  )}
                  <button
                    onClick={() => void handleLoadModel(m.artifact_id)}
                    className="mech-btn mech-btn-surface px-2.5 py-1 text-[10px] uppercase"
                  >
                    {m.is_loaded ? "LOADED" : "LOAD"}
                  </button>
                </div>
              </div>
            ))}
          </div>

          <div className="flex flex-wrap gap-2.5 pt-3 border-t-2 border-[var(--rule-strong)]">
            <button
              onClick={() => void launchPlay()}
              className="mech-btn mech-btn-primary px-4 py-2 text-xs font-mono-tech uppercase"
            >
              <Gamepad2 className="w-3.5 h-3.5" /> PLAY MISSION
            </button>
            <button
              onClick={() => router.push("/train")}
              className="mech-btn mech-btn-ink px-4 py-2 text-xs font-mono-tech uppercase"
            >
              <Cpu className="w-3.5 h-3.5" /> TRAIN THIS MAP
            </button>
            <button
              onClick={() => router.push("/watch")}
              className="mech-btn mech-btn-surface px-4 py-2 text-xs font-mono-tech uppercase"
            >
              <Eye className="w-3.5 h-3.5" /> WATCH AI
            </button>
            <button
              onClick={() =>
                router.push(
                  loadedModel?.artifact_id
                    ? `/challenge?artifact=${encodeURIComponent(loadedModel.artifact_id)}`
                    : "/challenge"
                )
              }
              className="mech-btn mech-btn-surface px-4 py-2 text-xs font-mono-tech uppercase"
            >
              <Swords className="w-3.5 h-3.5" /> DUEL AI
            </button>
          </div>
        </section>
      </div>

      <ConfirmModal
        open={confirmDeleteMap !== null}
        title="Delete Mission?"
        message={`Remove "${confirmDeleteMap?.name}" from Built-In & Indexed Missions?\nSaved runs and models stay intact in 07 MODELS${
          confirmDeleteMap?.is_builtin ? ", and built-in maps can be restored anytime." : "."
        }`}
        confirmLabel="Delete Mission"
        danger
        onConfirm={() => void handleDeleteMap()}
        onCancel={() => setConfirmDeleteMap(null)}
      />
    </div>
  );
}
