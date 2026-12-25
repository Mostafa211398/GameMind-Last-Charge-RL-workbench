"use client";

import React, { useCallback, useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { CheckCircle2, Eye, Pin, Play, ShieldAlert, Swords, Trash2 } from "lucide-react";
import { api } from "@/lib/api";
import { useGameMind } from "@/lib/GameMindContext";
import type { ModelArtifactRecord } from "@/lib/types";
import { ConfirmModal } from "@/components/Modals";

export default function ModelsPage() {
  const router = useRouter();
  const { currentLayout, notify, refreshBootstrap } = useGameMind();
  const [models, setModels] = useState<ModelArtifactRecord[]>([]);
  const [algoFilter, setAlgoFilter] = useState("all");
  const [currentMapOnly, setCurrentMapOnly] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [renameText, setRenameText] = useState("");
  const [extraSteps, setExtraSteps] = useState("50000");
  const [confirmDelete, setConfirmDelete] = useState<ModelArtifactRecord | null>(null);

  const loadModels = useCallback(async () => {
    try {
      const res = await api.listModels({
        algorithm: algoFilter,
        current_map_only: currentMapOnly,
      });
      setModels(res.models);
      if (res.models.length > 0 && !res.models.some((m) => m.artifact_id === selectedId)) {
        setSelectedId(res.models[0].artifact_id);
        setRenameText(res.models[0].display_label);
      }
    } catch (e) {
      notify(e instanceof Error ? e.message : "Failed to load models", true);
    }
  }, [algoFilter, currentMapOnly, selectedId, notify]);

  useEffect(() => {
    void loadModels();
  }, [loadModels, currentLayout?.layout_id]);

  const selected = models.find((m) => m.artifact_id === selectedId) ?? models[0] ?? null;

  const handleLoadAndGo = async (art: ModelArtifactRecord, dest: "/watch" | "/challenge") => {
    try {
      // Automatically switch to the artifact's mission if it's a single-map model on another layout.
      if (art.map_scope !== "multi" && currentLayout?.layout_id !== art.layout_id) {
        await api.selectMap(art.layout_id);
      }
      await api.loadModel(art.artifact_id);
      await refreshBootstrap();
      await loadModels();
      router.push(`${dest}?artifact=${encodeURIComponent(art.artifact_id)}`);
    } catch (e) {
      notify(e instanceof Error ? e.message : "Failed to load model", true);
    }
  };

  const handleResumeCheckpoint = async (art: ModelArtifactRecord) => {
    try {
      const parsedExtra = Number.parseInt(extraSteps, 10);
      const addSteps = Number.isFinite(parsedExtra) && parsedExtra >= 1000 ? parsedExtra : 50000;
      const targetBudget = art.step + addSteps;
      await api.selectMap(art.layout_id);
      await api.startTraining({
        algorithm: art.algorithm,
        environment_steps: targetBudget,
        seed: 11,
        alpha: 0.2,
        dqn_learning_rate: 0.0005,
        gamma: 0.97,
        device: "cpu",
        speed_mode: "max",
        resume_artifact: art.artifact_id,
        layout_id: art.layout_id,
      });
      await refreshBootstrap();
      notify(
        `Continuing ${art.algorithm.toUpperCase()} from step ${art.step.toLocaleString()} → ${targetBudget.toLocaleString()} (+${addSteps.toLocaleString()}).`
      );
      router.push("/train");
    } catch (e) {
      notify(e instanceof Error ? e.message : "Resume failed", true);
    }
  };

  const handleRename = async () => {
    if (!selected) return;
    try {
      await api.patchModel(selected.artifact_id, { display_label: renameText });
      await loadModels();
      await refreshBootstrap();
      notify(`Renamed artifact to "${renameText.trim()}".`);
    } catch (e) {
      notify(e instanceof Error ? e.message : "Rename failed", true);
    }
  };

  const handleTogglePin = async (art: ModelArtifactRecord) => {
    try {
      await api.patchModel(art.artifact_id, { pinned: !art.pinned });
      await loadModels();
    } catch (e) {
      notify(e instanceof Error ? e.message : "Pin toggle failed", true);
    }
  };

  const handleDelete = async () => {
    if (!confirmDelete) return;
    const target = confirmDelete;
    setConfirmDelete(null);
    try {
      const res = await api.deleteModel(target.artifact_id);
      notify(res.message);
      setSelectedId(null);
      await loadModels();
      await refreshBootstrap();
    } catch (e) {
      notify(e instanceof Error ? e.message : "Removal blocked", true);
    }
  };

  return (
    <div className="space-y-4">
      {/* Filter Ribbon */}
      <section className="spec-card p-3.5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <div className="pr-2">
            <div className="font-mono-tech text-[10px] font-bold uppercase text-[var(--safety-orange)]">
              07 · ARTIFACT CATALOG
            </div>
            <h1 className="font-display text-2xl font-extrabold uppercase tracking-wider leading-none">
              Model &amp; Checkpoint Library
            </h1>
          </div>
          {(
            [
              ["all", "ALL"],
              ["q_learning", "Q-LEARNING"],
              ["sarsa", "SARSA"],
              ["dqn", "DQN"],
            ] as const
          ).map(([k, lbl]) => (
            <button
              key={k}
              onClick={() => setAlgoFilter(k)}
              className={`mech-btn px-3 py-1.5 text-[11px] font-mono-tech ${
                algoFilter === k ? "mech-btn-ink" : "mech-btn-surface"
              }`}
            >
              {lbl}
            </button>
          ))}
        </div>

        <button
          onClick={() => setCurrentMapOnly((v) => !v)}
          className={`mech-btn px-3.5 py-1.5 text-[11px] font-mono-tech uppercase ${
            currentMapOnly ? "mech-btn-primary" : "mech-btn-surface"
          }`}
        >
          {currentMapOnly ? `MAP: ${currentLayout?.layout_id}` : "ALL MAPS"}
        </button>
      </section>

      {/* Main Split: Technical Catalog Ledger + Pinned Spec Sheet */}
      <div className="grid grid-cols-1 lg:grid-cols-[1fr_390px] gap-5 items-start">
        <section className="spec-card overflow-hidden">
          <div className="max-h-[72vh] overflow-y-auto">
            {models.length === 0 ? (
              <div className="p-8 font-mono-tech text-xs text-[var(--ink-muted)]">
                NO SAVED ARTIFACTS MATCH THIS FILTER.
              </div>
            ) : (
              <table className="w-full text-xs font-mono-tech text-left">
                <thead className="sticky top-0 bg-[var(--surface-recessed)] border-b-2 border-[var(--rule-strong)] text-[10px] uppercase text-[var(--ink-muted)]">
                  <tr>
                    <th className="py-2 px-3">LABEL</th>
                    <th className="py-2 px-2">KIND</th>
                    <th className="py-2 px-2">ALGO</th>
                    <th className="py-2 px-2">STEP</th>
                    <th className="py-2 px-2">STATUS</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--rule-hairline)]">
                  {models.map((art) => {
                    const active = selected?.artifact_id === art.artifact_id;
                    return (
                      <tr
                        key={art.artifact_id}
                        onClick={() => {
                          setSelectedId(art.artifact_id);
                          setRenameText(art.display_label);
                        }}
                        className={`cursor-pointer transition-colors ${
                          active
                            ? "bg-[var(--safety-orange-tint)]"
                            : "hover:bg-[var(--surface-hover)]"
                        }`}
                      >
                        <td className="py-2.5 px-3">
                          <div className="flex items-center gap-1.5 font-bold">
                            {art.pinned && (
                              <Pin className="w-3 h-3 shrink-0 text-[var(--safety-orange)]" />
                            )}
                            <span className="truncate max-w-[260px]">{art.display_label}</span>
                          </div>
                          <div className="text-[10px] text-[var(--ink-muted)]">
                            {art.layout_name ?? art.layout_id}
                          </div>
                        </td>
                        <td className="py-2.5 px-2 uppercase text-[10px] font-bold">
                          <span className="px-1.5 py-0.5 border border-[var(--rule-strong)] bg-[var(--surface)]">
                            {art.kind === "checkpoint" ? "CKPT" : "INF"}
                          </span>
                        </td>
                        <td className="py-2.5 px-2 uppercase font-bold">{art.algorithm}</td>
                        <td className="py-2.5 px-2">{art.step.toLocaleString()}</td>
                        <td className="py-2.5 px-2">
                          {art.compatible ? (
                            <span
                              className="inline-flex items-center gap-1 text-[10px] font-bold"
                              style={{ color: "var(--forest)" }}
                            >
                              <CheckCircle2 className="w-3.5 h-3.5" /> OK
                            </span>
                          ) : (
                            <span
                              className="inline-flex items-center gap-1 text-[10px] font-bold"
                              style={{ color: "var(--crimson)" }}
                            >
                              <ShieldAlert className="w-3.5 h-3.5" /> DIFF
                            </span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            )}
          </div>
        </section>

        {/* Pinned Specification Sheet */}
        {selected && (
          <section className="spec-card p-5 space-y-4">
            <div className="border-b-2 border-[var(--rule-strong)] pb-2">
              <div className="font-mono-tech text-[10px] font-bold uppercase text-[var(--safety-orange)]">
                SPECIFICATION SHEET
              </div>
              <h2 className="font-display text-xl font-extrabold uppercase tracking-wider break-words">
                {selected.display_label}
              </h2>
            </div>

            <div className="spec-recessed p-3 space-y-1.5 font-mono-tech text-[11px]">
              <div className="text-[var(--ink-muted)] break-all">ID: {selected.artifact_id}</div>
              <div>
                ALGO: <strong className="uppercase">{selected.algorithm}</strong> · KIND:{" "}
                <strong className="uppercase">{selected.kind}</strong>
              </div>
              <div>
                MAP: <strong>{selected.layout_name ?? selected.layout_id}</strong> (
                {selected.map_scope})
              </div>
              <div>
                ENCODER: <strong>{selected.encoder_version}</strong> · {selected.ruleset}
              </div>
              <div>STEP: {selected.step.toLocaleString()}</div>
              <div
                className="font-bold pt-1"
                style={{ color: selected.compatible ? "var(--forest)" : "var(--crimson)" }}
              >
                {selected.compatibility_message}
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <button
                onClick={() => void handleLoadAndGo(selected, "/watch")}
                className="mech-btn mech-btn-primary py-2 text-xs font-mono-tech uppercase"
              >
                <Eye className="w-3.5 h-3.5" /> WATCH
              </button>
              <button
                onClick={() => void handleLoadAndGo(selected, "/challenge")}
                className="mech-btn mech-btn-ink py-2 text-xs font-mono-tech uppercase"
              >
                <Swords className="w-3.5 h-3.5" /> DUEL AI
              </button>
              <button
                disabled={selected.kind !== "checkpoint"}
                onClick={() => void handleResumeCheckpoint(selected)}
                className="mech-btn mech-btn-surface py-2 text-xs font-mono-tech uppercase"
                title={
                  selected.kind !== "checkpoint"
                    ? "Exact resume requires a full training checkpoint (UC-25)"
                    : "Continue training this checkpoint for additional steps"
                }
              >
                <Play className="w-3.5 h-3.5" /> CONTINUE
              </button>
              <button
                onClick={() => void handleTogglePin(selected)}
                className="mech-btn mech-btn-surface py-2 text-xs font-mono-tech uppercase"
              >
                <Pin className="w-3.5 h-3.5" /> {selected.pinned ? "UNPIN" : "PIN"}
              </button>
            </div>

            {selected.kind === "checkpoint" && (
              <div className="spec-recessed p-2.5 space-y-2">
                <div className="flex items-center justify-between gap-2 font-mono-tech text-[10px] font-bold uppercase text-[var(--ink-muted)]">
                  <span>CONTINUE BUDGET (+ EXTRA STEPS)</span>
                  <span className="text-[var(--safety-orange)]">
                    →{" "}
                    {(
                      selected.step +
                      Math.max(1000, Number.parseInt(extraSteps, 10) || 50000)
                    ).toLocaleString()}
                  </span>
                </div>
                <div className="flex items-center gap-1.5">
                  <input
                    value={extraSteps}
                    onChange={(e) => setExtraSteps(e.target.value)}
                    placeholder="50000"
                    className="spec-input flex-1 px-2 py-1 text-xs"
                    aria-label="Additional training steps"
                  />
                  {["50000", "100000", "150000"].map((preset) => (
                    <button
                      key={preset}
                      type="button"
                      onClick={() => setExtraSteps(preset)}
                      className={`mech-btn px-2 py-1 text-[10px] font-mono-tech ${
                        extraSteps === preset ? "mech-btn-ink" : "mech-btn-surface"
                      }`}
                    >
                      +{Number(preset) / 1000}K
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div className="flex gap-2 pt-2 border-t border-[var(--rule-hairline)]">
              <input
                value={renameText}
                onChange={(e) => setRenameText(e.target.value)}
                placeholder="Display label"
                className="spec-input flex-1 px-2.5 py-1.5 text-xs"
              />
              <button
                onClick={() => void handleRename()}
                className="mech-btn mech-btn-surface px-3 py-1.5 text-xs font-mono-tech uppercase"
              >
                RENAME
              </button>
            </div>

            <button
              onClick={() => setConfirmDelete(selected)}
              className="mech-btn mech-btn-surface w-full py-2 text-xs font-mono-tech uppercase"
              style={{ color: "var(--crimson)", borderColor: "var(--crimson)" }}
            >
              <Trash2 className="w-3.5 h-3.5" /> REMOVE LOCAL COPY
            </button>
          </section>
        )}
      </div>

      <ConfirmModal
        open={confirmDelete !== null}
        title="Remove Saved Artifact?"
        message={`Delete local copy "${confirmDelete?.display_label}"?\nHistorical run logs and benchmark metrics remain intact.`}
        confirmLabel="Remove"
        danger
        onConfirm={() => void handleDelete()}
        onCancel={() => setConfirmDelete(null)}
      />
    </div>
  );
}
