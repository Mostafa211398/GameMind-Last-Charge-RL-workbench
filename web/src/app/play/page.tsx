"use client";

import React, { useCallback, useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { AnimatePresence, motion } from "motion/react";
import {
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  Compass,
  EyeOff,
  Flame,
  Gamepad2,
  Ghost,
  Lightbulb,
  Map as MapIcon,
  Pause,
  Play as PlayIcon,
  Radar,
  RotateCcw,
  Square,
  Star,
  Trophy,
  Undo2,
  Volume2,
  VolumeX,
  Wrench,
  XCircle,
  Zap,
} from "lucide-react";
import { api } from "@/lib/api";
import { useGameMind } from "@/lib/GameMindContext";
import { soundFx } from "@/lib/sound";
import type { CampaignResponse, LayoutData, PlaySessionData } from "@/lib/types";
import { StationBoard } from "@/components/StationBoard";
import { ConfirmModal } from "@/components/Modals";
import { MapArchitect } from "@/components/MapArchitect";

type PlayTab = "cockpit" | "campaign" | "architect";

function StarStrip({ count, size = "md" }: { count: number; size?: "sm" | "md" | "lg" }) {
  const cls = size === "lg" ? "w-6 h-6" : size === "sm" ? "w-3.5 h-3.5" : "w-4 h-4";
  return (
    <div className="inline-flex items-center gap-0.5" aria-label={`${count} of 3 stars`}>
      {[1, 2, 3].map((n) => {
        const earned = n <= count;
        return (
          <Star
            key={n}
            className={cls}
            style={{
              color: earned ? "var(--signal-brass)" : "var(--rule-hairline)",
              fill: earned ? "var(--signal-brass)" : "transparent",
            }}
          />
        );
      })}
    </div>
  );
}

export default function PlayPage() {
  const router = useRouter();
  const { settings, updateSettings, notify, refreshBootstrap } = useGameMind();
  const [tab, setTab] = useState<PlayTab>("cockpit");
  const [session, setSession] = useState<PlaySessionData | null>(null);
  const [campaign, setCampaign] = useState<CampaignResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [confirmRestart, setConfirmRestart] = useState(false);
  const [hintText, setHintText] = useState<string | null>(null);
  const [pressedAction, setPressedAction] = useState<number | null>(null);
  const [showRange, setShowRange] = useState(false);
  const [fogPref, setFogPref] = useState(false);
  const [ghostPref, setGhostPref] = useState<"none" | "bfs" | "ai">("none");

  const soundOn = settings.sound_enabled ?? true;

  const loadPlayAndCampaign = useCallback(async () => {
    try {
      const [s, c] = await Promise.all([api.getPlay(), api.getCampaign()]);
      setSession(s);
      setCampaign(c);
      setFogPref(s.fog_of_war);
      setGhostPref(s.ghost_mode);
    } catch (e) {
      notify(e instanceof Error ? e.message : "Failed to load Play cockpit", true);
    }
  }, [notify]);

  useEffect(() => {
    void loadPlayAndCampaign();
  }, [loadPlayAndCampaign]);

  const sendAction = useCallback(
    async (action: number) => {
      if (busy || !session || session.paused || !session.is_live) return;
      setBusy(true);
      setHintText(null);
      setPressedAction(action);
      window.setTimeout(() => setPressedAction((cur) => (cur === action ? null : cur)), 130);
      try {
        const res = await api.stepPlay(action);
        setSession(res.session);
        soundFx.playForStepResult(soundOn, res.session.last_result);
        if (!res.session.is_live) {
          await refreshBootstrap();
          const c = await api.getCampaign().catch(() => null);
          if (c) setCampaign(c);
        }
      } catch (e) {
        notify(e instanceof Error ? e.message : "Move failed", true);
      } finally {
        setBusy(false);
      }
    },
    [busy, session, soundOn, notify, refreshBootstrap]
  );

  const togglePause = useCallback(async () => {
    try {
      const s = await api.pausePlay();
      setSession(s);
    } catch (e) {
      notify(e instanceof Error ? e.message : "Pause failed", true);
    }
  }, [notify]);

  const handleUndo = useCallback(async () => {
    if (!session?.can_undo || busy) return;
    setBusy(true);
    setHintText(null);
    try {
      const res = await api.undoPlay();
      setSession(res.session);
      soundFx.undo(soundOn);
    } catch (e) {
      notify(e instanceof Error ? e.message : "Undo unavailable", true);
    } finally {
      setBusy(false);
    }
  }, [session?.can_undo, busy, soundOn, notify]);

  const startSortie = useCallback(
    async (opts?: {
      practice?: boolean;
      layoutId?: string;
      fog?: boolean;
      ghost?: "none" | "bfs" | "ai";
    }) => {
      setConfirmRestart(false);
      setHintText(null);
      const nextPractice = opts?.practice ?? session?.practice_mode ?? false;
      const nextFog = opts?.fog ?? fogPref;
      const nextGhost = opts?.ghost ?? ghostPref;
      setFogPref(nextFog);
      setGhostPref(nextGhost);
      try {
        const s = await api.startPlay(nextPractice, opts?.layoutId, {
          fog_of_war: nextFog,
          ghost_mode: nextGhost,
        });
        setSession(s);
        setGhostPref(s.ghost_mode);
        setTab("cockpit");
        await refreshBootstrap();
        if (nextGhost === "ai" && s.ghost_mode === "none") {
          notify("No compatible trained AI model exists on this map yet; Ghost set to OFF.");
        }
      } catch (e) {
        notify(e instanceof Error ? e.message : "Could not start mission", true);
      }
    },
    [session?.practice_mode, fogPref, ghostPref, notify, refreshBootstrap]
  );

  const handleStartGauntlet = async () => {
    setHintText(null);
    try {
      const s = await api.startGauntlet({
        fog_of_war: fogPref,
        ghost_mode: ghostPref === "ai" ? "bfs" : ghostPref,
      });
      setSession(s);
      setTab("cockpit");
      await refreshBootstrap();
      notify("Endless Gauntlet initiated! Survive escalating stations to build your streak.");
    } catch (e) {
      notify(e instanceof Error ? e.message : "Could not launch Endless Gauntlet", true);
    }
  };

  const handleNextGauntlet = async () => {
    setHintText(null);
    try {
      const s = await api.nextGauntlet();
      setSession(s);
      await refreshBootstrap();
      notify(`Gauntlet Stage #${s.gauntlet?.stage_number}: ${s.layout.name} (${s.gauntlet?.tier})`);
    } catch (e) {
      notify(e instanceof Error ? e.message : "Could not advance Gauntlet", true);
    }
  };

  const requestHint = async () => {
    try {
      const res = await api.playHint();
      setHintText(
        `${res.model} → ${res.hint.action_label.toUpperCase()} (Q=${res.hint.q_values[res.hint.action].toFixed(2)})`
      );
    } catch (e) {
      notify(e instanceof Error ? e.message : "Hints unavailable", true);
    }
  };

  const handleBoardCellClick = (tx: number, ty: number) => {
    if (!session || !session.is_live || session.paused || busy) return;
    const dx = tx - session.state.x;
    const dy = ty - session.state.y;
    if (dx === 0 && dy === 0) {
      void sendAction(4);
    } else if (dx === 0 && dy === -1) {
      void sendAction(0);
    } else if (dx === 1 && dy === 0) {
      void sendAction(1);
    } else if (dx === 0 && dy === 1) {
      void sendAction(2);
    } else if (dx === -1 && dy === 0) {
      void sendAction(3);
    }
  };

  // Keyboard listener suppressing auto-repeat (e.repeat) and text focus (T18)
  useEffect(() => {
    if (tab !== "cockpit") return;
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.repeat) return;
      if (e.key === "Escape") {
        e.preventDefault();
        void togglePause();
        return;
      }
      if (e.key === "r" || e.key === "R") {
        e.preventDefault();
        setShowRange((v) => !v);
        return;
      }
      if (e.key === "z" || e.key === "Z") {
        if (session?.can_undo) {
          e.preventDefault();
          void handleUndo();
        }
        return;
      }
      const keyMap: Record<string, number> = {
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
      if (e.key in keyMap) {
        e.preventDefault();
        void sendAction(keyMap[e.key]);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [tab, sendAction, togglePause, handleUndo, session?.can_undo]);

  if (!session) {
    return (
      <div className="spec-card p-8 font-mono-tech text-xs text-[var(--ink-muted)]">
        INITIALIZING DRONE COCKPIT...
      </div>
    );
  }

  const hasA = (session.state.core_mask & 1) !== 0;
  const hasB = (session.state.core_mask & 2) !== 0;
  const inGauntlet = Boolean(session.gauntlet?.active);

  return (
    <div className="space-y-4">
      {/* TOP PLAY HUB NAVIGATION TABS */}
      <section className="spec-card p-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={() => setTab("cockpit")}
            className={`mech-btn px-3.5 py-1.5 text-xs font-mono-tech uppercase ${
              tab === "cockpit" ? "mech-btn-primary" : "mech-btn-surface"
            }`}
          >
            <Gamepad2 className="w-3.5 h-3.5" /> SORTIE COCKPIT
          </button>
          <button
            onClick={() => {
              setTab("campaign");
              void api.getCampaign().then(setCampaign).catch(() => {});
            }}
            className={`mech-btn px-3.5 py-1.5 text-xs font-mono-tech uppercase ${
              tab === "campaign" ? "mech-btn-primary" : "mech-btn-surface"
            }`}
          >
            <MapIcon className="w-3.5 h-3.5" /> SECTOR CAMPAIGN{" "}
            {campaign && (
              <span className="px-1.5 py-0.5 text-[10px] bg-[var(--ink)] text-[var(--surface)]">
                {campaign.total_stars}/{campaign.max_stars}★
              </span>
            )}
          </button>
          <button
            onClick={() => setTab("architect")}
            className={`mech-btn px-3.5 py-1.5 text-xs font-mono-tech uppercase ${
              tab === "architect" ? "mech-btn-primary" : "mech-btn-surface"
            }`}
          >
            <Wrench className="w-3.5 h-3.5" /> MAP ARCHITECT
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={() => void handleStartGauntlet()}
            className={`mech-btn px-3 py-1.5 text-[11px] font-mono-tech uppercase ${
              inGauntlet && tab === "cockpit" ? "mech-btn-ink" : "mech-btn-surface"
            }`}
            title="Survive consecutive escalating procedurally generated maps"
          >
            <Flame className="w-3.5 h-3.5 text-[var(--safety-orange)]" /> ENDLESS GAUNTLET
            {campaign && campaign.gauntlet_stats.best_streak > 0 && (
              <span className="text-[10px] text-[var(--signal-brass)]">
                (BEST {campaign.gauntlet_stats.best_streak})
              </span>
            )}
          </button>
          <button
            onClick={() => void updateSettings({ sound_enabled: !soundOn })}
            className="mech-btn mech-btn-surface px-2.5 py-1.5 text-[11px] font-mono-tech uppercase"
            title="Toggle synthesized offline Field-Manual sound effects"
          >
            {soundOn ? <Volume2 className="w-3.5 h-3.5 text-[var(--forest)]" /> : <VolumeX className="w-3.5 h-3.5" />}
            <span>{soundOn ? "SFX ON" : "MUTE"}</span>
          </button>
        </div>
      </section>

      {/* TAB 2: 8-SECTOR CAMPAIGN LADDER */}
      {tab === "campaign" && campaign && (
        <div className="space-y-4">
          <section className="spec-card p-4 flex flex-wrap items-center justify-between gap-4">
            <div>
              <div className="font-mono-tech text-[10px] font-bold uppercase text-[var(--safety-orange)]">
                STATION-V1 OPERATIONS · 8 VERIFIED SECTORS
              </div>
              <h1 className="font-display text-3xl font-extrabold uppercase tracking-wider leading-none mt-0.5">
                Sector Campaign Ladder
              </h1>
              <p className="text-xs font-mono-tech text-[var(--ink-muted)] mt-1">
                ★ Extract · ★★ Clean (0 Pulses &amp; 0 Bumps) · ★★★ Match BFS Par Turns
              </p>
            </div>
            <div className="flex items-center gap-4">
              <div className="spec-recessed px-4 py-2 text-center font-mono-tech">
                <div className="text-[10px] text-[var(--ink-muted)] uppercase">MEDALS EARNED</div>
                <div className="font-display text-3xl font-extrabold leading-none text-[var(--signal-brass)]">
                  {campaign.total_stars} / {campaign.max_stars} ★
                </div>
              </div>
              <div className="spec-recessed px-4 py-2 text-center font-mono-tech">
                <div className="text-[10px] text-[var(--ink-muted)] uppercase">GAUNTLET RECORD</div>
                <div className="font-display text-3xl font-extrabold leading-none text-[var(--safety-orange)]">
                  {campaign.gauntlet_stats.best_streak} STREAK
                </div>
              </div>
            </div>
          </section>

          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
            {campaign.sectors.map((sec) => {
              const isCurrent = session.layout.layout_id === sec.layout.layout_id;
              return (
                <div
                  key={sec.layout.layout_id}
                  className="spec-card p-4 flex flex-col justify-between gap-3"
                  style={{
                    borderColor: isCurrent ? "var(--safety-orange)" : "var(--rule-strong)",
                  }}
                >
                  <div className="space-y-2">
                    <div className="flex items-center justify-between gap-2">
                      <span className="px-2 py-0.5 bg-[var(--ink)] text-[var(--surface)] font-mono-tech text-[10px] font-bold">
                        {sec.code} · {sec.layout.difficulty.toUpperCase()}
                      </span>
                      <StarStrip count={sec.best_stars} size="sm" />
                    </div>
                    <h2 className="font-display text-2xl font-extrabold uppercase tracking-wider leading-tight">
                      {sec.layout.name.replace(/^S\d{2}\s*·\s*/, "")}
                    </h2>
                    <p className="text-xs text-[var(--ink-secondary)] leading-relaxed">
                      {sec.briefing}
                    </p>
                  </div>

                  <div className="space-y-2.5 pt-2 border-t border-[var(--rule-hairline)]">
                    <div className="flex flex-wrap items-center justify-between gap-1 font-mono-tech text-[10px] font-bold">
                      <span>PAR: {sec.layout.min_turns}T</span>
                      <span
                        style={{
                          color: sec.requires_recharge ? "var(--safety-orange)" : "var(--forest)",
                        }}
                      >
                        {sec.requires_recharge ? "RECHARGE MANDATORY" : "1-CHARGE POSSIBLE"}
                      </span>
                    </div>
                    <div className="spec-recessed px-2.5 py-1.5 font-mono-tech text-[10px] flex justify-between">
                      <span>
                        BEST:{" "}
                        {sec.best_turns !== null ? `${sec.best_turns}T` : "—"}
                      </span>
                      <span>
                        SCORE:{" "}
                        {sec.best_score !== null
                          ? `${sec.best_score >= 0 ? "+" : ""}${sec.best_score.toFixed(1)}`
                          : "—"}
                      </span>
                      <span>WINS: {sec.wins}</span>
                    </div>
                    <button
                      onClick={() =>
                        void startSortie({ practice: false, layoutId: sec.layout.layout_id })
                      }
                      className={`mech-btn w-full py-2 text-xs font-mono-tech uppercase ${
                        isCurrent ? "mech-btn-primary" : "mech-btn-ink"
                      }`}
                    >
                      <PlayIcon className="w-3.5 h-3.5" /> DEPLOY {sec.code}
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* TAB 3: INTERACTIVE MAP ARCHITECT */}
      {tab === "architect" && (
        <MapArchitect
          initialLayout={session.layout}
          onSavedAndPlay={(savedLayout: LayoutData) => {
            void startSortie({ practice: false, layoutId: savedLayout.layout_id });
          }}
        />
      )}

      {/* TAB 1: SORTIE COCKPIT */}
      {tab === "cockpit" && (
        <>
          {/* GAUNTLET STREAK BANNER OR TACTICAL MODIFIER RIBBON */}
          {inGauntlet && session.gauntlet ? (
            <section
              className="spec-card p-3 flex flex-wrap items-center justify-between gap-3 font-mono-tech text-xs"
              style={{
                backgroundColor: "var(--safety-orange-tint)",
                borderColor: "var(--safety-orange)",
              }}
            >
              <div className="flex flex-wrap items-center gap-3">
                <span className="px-2 py-0.5 bg-[var(--safety-orange)] text-white font-bold uppercase">
                  ENDLESS GAUNTLET · STAGE #{session.gauntlet.stage_number} (
                  {session.gauntlet.tier.toUpperCase()})
                </span>
                <span className="font-bold">
                  STREAK: {session.gauntlet.streak} · BEST: {session.gauntlet.best_streak}
                </span>
                <span className="font-bold text-[var(--forest)]">
                  TOTAL SCORE:{" "}
                  {session.gauntlet.total_score >= 0 ? "+" : ""}
                  {session.gauntlet.total_score.toFixed(1)}
                </span>
              </div>
              <button
                onClick={() => void startSortie({ practice: false })}
                className="mech-btn mech-btn-surface px-3 py-1 text-[10px] uppercase"
              >
                EXIT GAUNTLET
              </button>
            </section>
          ) : (
            <section className="spec-card p-2.5 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono-tech">
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="font-bold uppercase text-[var(--ink-muted)] px-1">MODIFIERS:</span>
                <button
                  onClick={() => void startSortie({ fog: !fogPref })}
                  className={`mech-btn px-2.5 py-1 text-[10px] uppercase ${
                    session.fog_of_war ? "mech-btn-ink" : "mech-btn-surface"
                  }`}
                  title="Sensor Blackout: reveal cells only within Manhattan distance 2"
                >
                  <EyeOff className="w-3 h-3" /> FOG {session.fog_of_war ? "ON" : "OFF"}
                </button>
                {(
                  [
                    ["none", "GHOST: OFF"],
                    ["bfs", "GHOST: BFS"],
                    ["ai", "GHOST: AI"],
                  ] as const
                ).map(([gm, lbl]) => (
                  <button
                    key={gm}
                    onClick={() => void startSortie({ ghost: gm })}
                    className={`mech-btn px-2.5 py-1 text-[10px] uppercase ${
                      session.ghost_mode === gm ? "mech-btn-ink" : "mech-btn-surface"
                    }`}
                  >
                    <Ghost className="w-3 h-3" /> {lbl}
                  </button>
                ))}
                <button
                  onClick={() => setShowRange((v) => !v)}
                  className={`mech-btn px-2.5 py-1 text-[10px] uppercase ${
                    showRange ? "mech-btn-ink" : "mech-btn-surface"
                  }`}
                  title="Toggle Battery Range Finder overlay (Hotkey: R)"
                >
                  <Radar className="w-3 h-3" /> RANGE (R)
                </button>
              </div>

              {/* Live 3-Star Targets & Charger Safety Indicator */}
              <div className="flex flex-wrap items-center gap-3 px-1">
                <span
                  className="font-bold uppercase text-[10px] px-2 py-0.5 border border-[var(--rule-strong)]"
                  style={{
                    backgroundColor: session.can_reach_charger
                      ? "var(--forest-tint)"
                      : "var(--crimson-tint)",
                    color: session.can_reach_charger ? "var(--forest)" : "var(--crimson)",
                  }}
                >
                  {session.can_reach_charger ? "CHARGER IN RANGE" : "CHARGER OUT OF RANGE"}
                </span>
                <span className="text-[10px] text-[var(--ink-muted)] hidden sm:inline">
                  ★ WIN · ★★ 0 PULSE/BUMP · ★★★ ≤{session.layout.min_turns ?? "?"}T
                </span>
                {session.record && (
                  <div className="inline-flex items-center gap-1.5">
                    <span className="text-[10px] text-[var(--ink-muted)]">BEST:</span>
                    <StarStrip count={session.record.best_stars} size="sm" />
                  </div>
                )}
              </div>
            </section>
          )}

          {/* TOP HORIZONTAL TELEMETRY RIBBON */}
          <section className="spec-card grid grid-cols-2 lg:grid-cols-[1.6fr_1fr_0.8fr_1fr_0.8fr] divide-y lg:divide-y-0 lg:divide-x-2 divide-[var(--rule-strong)]">
            {/* 10-Cell Segmented Battery Ledger */}
            <div className="p-3.5 col-span-2 lg:col-span-1 space-y-2">
              <div className="flex items-center justify-between font-mono-tech text-[10px] font-bold uppercase">
                <span className="text-[var(--ink-muted)]">BATTERY CELL LEDGER</span>
                <span
                  className="text-xs"
                  style={{
                    color:
                      session.state.battery > 4
                        ? "var(--forest)"
                        : session.state.battery > 2
                          ? "var(--signal-brass)"
                          : "var(--safety-orange)",
                  }}
                >
                  {String(session.state.battery).padStart(2, "0")} / 10 CHG
                </span>
              </div>
              <div className="grid grid-cols-10 gap-1">
                {Array.from({ length: 10 }).map((_, idx) => {
                  const filled = idx < session.state.battery;
                  const cellCol =
                    session.state.battery > 4
                      ? "var(--forest)"
                      : session.state.battery > 2
                        ? "var(--signal-brass)"
                        : "var(--safety-orange)";
                  return (
                    <motion.div
                      key={idx}
                      initial={false}
                      animate={{
                        scale: filled ? 1 : 0.85,
                        opacity: filled ? 1 : 0.22,
                      }}
                      transition={{ type: "spring", stiffness: 500, damping: 28 }}
                      className="h-5 border border-[var(--rule-strong)]"
                      style={{ backgroundColor: filled ? cellCol : "transparent" }}
                    />
                  );
                })}
              </div>
            </div>

            {/* Core Inventory Lock-In Sockets */}
            <div className="p-3.5 space-y-1.5">
              <div className="font-mono-tech text-[10px] font-bold uppercase text-[var(--ink-muted)]">
                MEMORY CORES
              </div>
              <div className="grid grid-cols-2 gap-1.5 font-mono-tech text-xs font-bold">
                <motion.div
                  animate={{ scale: hasA ? [1, 1.08, 1] : 1 }}
                  transition={{ duration: 0.25 }}
                  className="px-2 py-1 border-2 text-center"
                  style={{
                    borderColor: hasA ? "var(--cobalt)" : "var(--rule-hairline)",
                    backgroundColor: hasA ? "var(--cobalt)" : "var(--surface-recessed)",
                    color: hasA ? "#ffffff" : "var(--ink-muted)",
                  }}
                >
                  A: {hasA ? "HELD" : "—"}
                </motion.div>
                <motion.div
                  animate={{ scale: hasB ? [1, 1.08, 1] : 1 }}
                  transition={{ duration: 0.25 }}
                  className="px-2 py-1 border-2 text-center"
                  style={{
                    borderColor: hasB ? "var(--ink)" : "var(--rule-hairline)",
                    backgroundColor: hasB ? "var(--signal-brass)" : "var(--surface-recessed)",
                    color: hasB ? "#161513" : "var(--ink-muted)",
                  }}
                >
                  B: {hasB ? "HELD" : "—"}
                </motion.div>
              </div>
            </div>

            {/* Turn Odometer */}
            <div className="p-3.5 flex flex-col justify-between">
              <div className="font-mono-tech text-[10px] font-bold uppercase text-[var(--ink-muted)]">
                TURN CLOCK
              </div>
              <div className="font-display text-3xl font-extrabold leading-none">
                {String(session.turns_used).padStart(2, "0")}
                <span className="text-base text-[var(--ink-muted)]"> / 32</span>
              </div>
            </div>

            {/* Pulse Forecast */}
            <div
              className={`p-3.5 flex flex-col justify-between ${
                session.pulse_fires_next_turn ? "caution-stripe" : ""
              }`}
            >
              <div className="font-mono-tech text-[10px] font-bold uppercase text-[var(--ink-muted)] flex items-center gap-1">
                <Zap
                  className="w-3 h-3"
                  style={{
                    color: session.pulse_fires_next_turn ? "var(--safety-orange)" : "var(--crimson)",
                  }}
                />
                <span>PULSE FORECAST</span>
              </div>
              <div
                className="font-display text-2xl font-extrabold uppercase leading-none"
                style={{
                  color: session.pulse_fires_next_turn ? "var(--safety-orange)" : "var(--ink)",
                }}
              >
                {session.pulse_fires_next_turn
                  ? "ARC NEXT TURN!"
                  : `SAFE · IN ${session.turns_until_pulse}T`}
              </div>
            </div>

            {/* Score Odometer */}
            <div className="p-3.5 flex flex-col justify-between bg-[var(--surface-recessed)]">
              <div className="font-mono-tech text-[10px] font-bold uppercase text-[var(--ink-muted)]">
                SCORE
              </div>
              <div
                className="font-display text-3xl font-extrabold leading-none"
                style={{ color: session.score >= 0 ? "var(--forest)" : "var(--crimson)" }}
              >
                {session.score >= 0 ? `+${session.score.toFixed(1)}` : session.score.toFixed(1)}
              </div>
            </div>
          </section>

          {/* MAIN COCKPIT STAGE */}
          <div className="grid grid-cols-1 lg:grid-cols-[1.35fr_0.85fr] gap-5 items-start">
            {/* Hero Interactive Schematic Board */}
            <section className="spec-card p-5 relative">
              <StationBoard
                layout={session.layout}
                state={session.state}
                lastResult={session.last_result}
                trail={session.trail}
                fogOfWar={session.fog_of_war}
                revealedCells={session.revealed_cells}
                showRange={showRange}
                reachableCells={session.reachable_cells}
                ghostState={session.ghost?.state ?? null}
                ghostTrail={session.ghost?.trail}
                ghostLabel={session.ghost?.label ?? null}
                onCellClick={session.is_live && !session.paused ? handleBoardCellClick : undefined}
                title={`${session.layout.name}${session.practice_mode ? " · PRACTICE" : ""}`}
                subtitle={`POS (${session.state.x},${session.state.y}) · PAR ${session.layout.min_turns ?? "?"}T${
                  session.ghost ? ` · GHOST ${session.ghost.total_turns}T` : ""
                }`}
              />

              {/* Pause Overlay */}
              <AnimatePresence>
                {session.paused && session.is_live && (
                  <motion.div
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    exit={{ opacity: 0 }}
                    className="absolute inset-0 bg-[var(--paper)]/90 flex flex-col items-center justify-center gap-4 z-30 border-4 border-[var(--safety-orange)]"
                  >
                    <div className="font-display text-4xl font-extrabold tracking-widest uppercase border-2 border-[var(--rule-strong)] px-5 py-1.5 bg-[var(--surface)]">
                      MISSION PAUSED
                    </div>
                    <div className="flex gap-2.5">
                      <button
                        onClick={() => void togglePause()}
                        className="mech-btn mech-btn-primary px-5 py-2 text-xs font-mono-tech uppercase"
                      >
                        Resume (Esc)
                      </button>
                      <button
                        onClick={() => void startSortie({ practice: session.practice_mode })}
                        className="mech-btn mech-btn-surface px-4 py-2 text-xs font-mono-tech uppercase"
                      >
                        Restart Map
                      </button>
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>

              {/* In-Cockpit Mission Complete / Defeat Overlay */}
              <AnimatePresence>
                {!session.is_live && (
                  <motion.div
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    exit={{ opacity: 0 }}
                    className="absolute inset-0 bg-[var(--paper)]/92 flex flex-col items-center justify-center p-6 z-30"
                  >
                    <motion.div
                      initial={{ scale: 1.2, rotate: -4, opacity: 0 }}
                      animate={{ scale: 1, rotate: -1, opacity: 1 }}
                      transition={{ type: "spring", stiffness: 440, damping: 24 }}
                      className="spec-card p-6 max-w-md w-full text-center space-y-4"
                      style={{
                        borderWidth: "3px",
                        borderColor:
                          session.outcome === "win" ? "var(--forest)" : "var(--safety-orange)",
                        boxShadow: "6px 6px 0 var(--rule-strong)",
                      }}
                    >
                      <div className="flex items-center justify-center gap-2">
                        {session.outcome === "win" ? (
                          <Trophy className="w-7 h-7 text-[var(--forest)]" />
                        ) : (
                          <XCircle className="w-7 h-7 text-[var(--safety-orange)]" />
                        )}
                        <div className="font-display text-3xl font-extrabold uppercase tracking-wider">
                          {session.outcome === "win"
                            ? "EXTRACTION COMPLETE"
                            : session.outcome_label.toUpperCase()}
                        </div>
                      </div>

                      {!session.practice_mode && (
                        <div className="flex flex-col items-center gap-1">
                          <StarStrip count={session.star_rating} size="lg" />
                          <div className="font-mono-tech text-[11px] text-[var(--ink-muted)]">
                            {session.turns_used}T (PAR {session.layout.min_turns ?? "?"}T) · SCORE{" "}
                            {session.score >= 0 ? "+" : ""}
                            {session.score.toFixed(1)} · PULSES {session.pulse_hits} · BUMPS{" "}
                            {session.bumps}
                          </div>
                        </div>
                      )}

                      {inGauntlet && session.gauntlet && (
                        <div className="spec-recessed p-2.5 font-mono-tech text-xs font-bold">
                          {session.gauntlet.stage_won ? (
                            <span style={{ color: "var(--forest)" }}>
                              GAUNTLET STREAK: {session.gauntlet.streak} · TOTAL{" "}
                              {session.gauntlet.total_score >= 0 ? "+" : ""}
                              {session.gauntlet.total_score.toFixed(1)}
                            </span>
                          ) : (
                            <span style={{ color: "var(--crimson)" }}>
                              GAUNTLET ENDED · FINAL STREAK: {session.gauntlet.streak} (BEST{" "}
                              {session.gauntlet.best_streak})
                            </span>
                          )}
                        </div>
                      )}

                      <div className="flex flex-wrap justify-center gap-2 pt-1">
                        {inGauntlet && session.gauntlet?.stage_won ? (
                          <button
                            onClick={() => void handleNextGauntlet()}
                            className="mech-btn mech-btn-primary px-4 py-2 text-xs font-mono-tech uppercase"
                          >
                            NEXT GAUNTLET STAGE →
                          </button>
                        ) : inGauntlet ? (
                          <button
                            onClick={() => void handleStartGauntlet()}
                            className="mech-btn mech-btn-primary px-4 py-2 text-xs font-mono-tech uppercase"
                          >
                            NEW GAUNTLET RUN
                          </button>
                        ) : session.outcome === "win" && session.next_sector ? (
                          <button
                            onClick={() =>
                              void startSortie({
                                practice: false,
                                layoutId: session.next_sector!.layout_id,
                              })
                            }
                            className="mech-btn mech-btn-primary px-4 py-2 text-xs font-mono-tech uppercase"
                          >
                            NEXT: {session.next_sector.code} →
                          </button>
                        ) : null}

                        <button
                          onClick={() => void startSortie({ practice: session.practice_mode })}
                          className="mech-btn mech-btn-ink px-4 py-2 text-xs font-mono-tech uppercase"
                        >
                          <RotateCcw className="w-3.5 h-3.5" /> RETRY
                        </button>
                        <button
                          onClick={() => router.push("/results")}
                          className="mech-btn mech-btn-surface px-4 py-2 text-xs font-mono-tech uppercase"
                        >
                          FLIGHT SHEET
                        </button>
                      </div>
                    </motion.div>
                  </motion.div>
                )}
              </AnimatePresence>
            </section>

            {/* Right Hardware Console */}
            <section className="space-y-4">
              {/* Mechanical Keycap Pad */}
              <div className="spec-card p-4 space-y-3.5">
                <div className="flex items-center justify-between border-b border-[var(--rule-hairline)] pb-1.5">
                  <span className="font-mono-tech text-[11px] font-bold uppercase text-[var(--ink-muted)]">
                    MANUAL FLIGHT CONTROLS
                  </span>
                  <span className="font-mono-tech text-[10px] uppercase text-[var(--safety-orange)] font-bold">
                    CLICK BOARD OR KEYS
                  </span>
                </div>

                <div className="flex flex-col sm:flex-row items-center gap-4">
                  {/* Keycap Cross */}
                  <div className="grid grid-cols-3 gap-2 w-48 shrink-0">
                    <div />
                    <button
                      onClick={() => void sendAction(0)}
                      disabled={busy || session.paused || !session.is_live}
                      className={`mech-btn mech-btn-surface h-14 flex-col gap-0.5 ${
                        pressedAction === 0 ? "is-pressed bg-[var(--safety-orange-tint)]" : ""
                      }`}
                      title="North (W / ↑)"
                    >
                      <ArrowUp className="w-4 h-4" />
                      <span className="font-mono-tech text-[10px]">W / N</span>
                    </button>
                    <div />

                    <button
                      onClick={() => void sendAction(3)}
                      disabled={busy || session.paused || !session.is_live}
                      className={`mech-btn mech-btn-surface h-14 flex-col gap-0.5 ${
                        pressedAction === 3 ? "is-pressed bg-[var(--safety-orange-tint)]" : ""
                      }`}
                      title="West (A / ←)"
                    >
                      <ArrowLeft className="w-4 h-4" />
                      <span className="font-mono-tech text-[10px]">A / W</span>
                    </button>
                    <button
                      onClick={() => void sendAction(4)}
                      disabled={busy || session.paused || !session.is_live}
                      className={`mech-btn mech-btn-ink h-14 flex-col gap-0.5 ${
                        pressedAction === 4 ? "is-pressed" : ""
                      }`}
                      title="Wait (Space)"
                    >
                      <Square className="w-3.5 h-3.5" />
                      <span className="font-mono-tech text-[10px]">WAIT</span>
                    </button>
                    <button
                      onClick={() => void sendAction(1)}
                      disabled={busy || session.paused || !session.is_live}
                      className={`mech-btn mech-btn-surface h-14 flex-col gap-0.5 ${
                        pressedAction === 1 ? "is-pressed bg-[var(--safety-orange-tint)]" : ""
                      }`}
                      title="East (D / →)"
                    >
                      <ArrowRight className="w-4 h-4" />
                      <span className="font-mono-tech text-[10px]">D / E</span>
                    </button>

                    <div />
                    <button
                      onClick={() => void sendAction(2)}
                      disabled={busy || session.paused || !session.is_live}
                      className={`mech-btn mech-btn-surface h-14 flex-col gap-0.5 ${
                        pressedAction === 2 ? "is-pressed bg-[var(--safety-orange-tint)]" : ""
                      }`}
                      title="South (S / ↓)"
                    >
                      <ArrowDown className="w-4 h-4" />
                      <span className="font-mono-tech text-[10px]">S / S</span>
                    </button>
                    <div />
                  </div>

                  {/* Auxiliary Switches */}
                  <div className="flex flex-col gap-2 w-full">
                    <button
                      onClick={() => void togglePause()}
                      className="mech-btn mech-btn-surface py-2 text-xs font-mono-tech uppercase"
                    >
                      {session.paused ? (
                        <>
                          <PlayIcon className="w-3.5 h-3.5" /> RESUME
                        </>
                      ) : (
                        <>
                          <Pause className="w-3.5 h-3.5" /> PAUSE (ESC)
                        </>
                      )}
                    </button>
                    <button
                      onClick={() =>
                        session.is_live && session.turns_used > 0
                          ? setConfirmRestart(true)
                          : void startSortie({ practice: session.practice_mode })
                      }
                      className="mech-btn mech-btn-surface py-2 text-xs font-mono-tech uppercase"
                    >
                      <RotateCcw className="w-3.5 h-3.5" /> RESET MAP
                    </button>
                    {!inGauntlet && (
                      <button
                        onClick={() => void startSortie({ practice: !session.practice_mode })}
                        className={`mech-btn py-1.5 text-[11px] font-mono-tech uppercase ${
                          session.practice_mode ? "mech-btn-ink" : "mech-btn-surface"
                        }`}
                      >
                        <Compass className="w-3.5 h-3.5" />{" "}
                        {session.practice_mode ? "STANDARD MODE" : "PRACTICE (UNDO+HINTS)"}
                      </button>
                    )}
                    {session.practice_mode && (
                      <button
                        disabled={!session.can_undo || busy}
                        onClick={() => void handleUndo()}
                        className="mech-btn mech-btn-surface py-1.5 text-[11px] font-mono-tech uppercase"
                      >
                        <Undo2 className="w-3.5 h-3.5" /> UNDO TURN (Z)
                      </button>
                    )}
                    {session.can_hint && (
                      <button
                        onClick={() => void requestHint()}
                        className="mech-btn mech-btn-primary py-1.5 text-[11px] font-mono-tech uppercase"
                      >
                        <Lightbulb className="w-3.5 h-3.5" /> AI SUGGESTION
                      </button>
                    )}
                  </div>
                </div>

                {hintText && (
                  <div
                    className="p-2 border-2 border-[var(--rule-strong)] font-mono-tech text-xs font-bold"
                    style={{ backgroundColor: "var(--signal-brass-tint)" }}
                  >
                    ADVISOR: {hintText}
                  </div>
                )}

                {session.ghost && (
                  <div className="spec-recessed px-2.5 py-1.5 font-mono-tech text-[11px] flex items-center justify-between">
                    <span>
                      GHOST [G]: <strong>{session.ghost.label}</strong>
                    </span>
                    <span className="text-[var(--ink-muted)]">
                      PAR {session.ghost.total_turns}T
                    </span>
                  </div>
                )}

                {settings.show_control_hints && (
                  <div className="text-[10px] font-mono-tech text-[var(--ink-muted)] border-t border-[var(--rule-hairline)] pt-2">
                    KEYS: WASD/ARROWS = MOVE · SPACE = WAIT · R = RANGE · Z = UNDO (PRACTICE) · ESC = PAUSE
                  </div>
                )}
              </div>

              {/* Printer-Tape Telemetry Event Log */}
              <div className="spec-card p-4 space-y-2">
                <div className="flex items-center justify-between border-b border-[var(--rule-hairline)] pb-1.5">
                  <span className="font-mono-tech text-[11px] font-bold uppercase text-[var(--ink-muted)]">
                    FLIGHT RECORDER TAPE
                  </span>
                  <span className="font-mono-tech text-[10px] text-[var(--ink-muted)]">
                    {session.event_log.length} ENTRIES
                  </span>
                </div>
                <div className="spec-recessed p-2.5 h-52 overflow-y-auto space-y-1 font-mono-tech text-[11px]">
                  <AnimatePresence initial={false}>
                    {[...session.event_log].reverse().map((line, i) => {
                      const isBad =
                        line.includes("pulse") ||
                        line.includes("Blocked") ||
                        line.includes("depleted") ||
                        line.includes("deadline");
                      const isGood =
                        line.includes("Collected") ||
                        line.includes("Extracted") ||
                        line.includes("refilled");
                      return (
                        <motion.div
                          key={`${session.event_log.length - i}-${line}`}
                          initial={{ opacity: 0, x: -6 }}
                          animate={{ opacity: 1, x: 0 }}
                          transition={{ duration: 0.14 }}
                          className="border-b border-[var(--rule-hairline)]/60 pb-1 last:border-b-0"
                          style={{
                            color: isBad
                              ? "var(--crimson)"
                              : isGood
                                ? "var(--forest)"
                                : "var(--ink-secondary)",
                            fontWeight: isBad || isGood ? 700 : 400,
                          }}
                        >
                          {line}
                        </motion.div>
                      );
                    })}
                  </AnimatePresence>
                </div>
              </div>
            </section>
          </div>
        </>
      )}

      <ConfirmModal
        open={confirmRestart}
        title="Reset Active Mission?"
        message="Reset battery, cores, turns, and score back to Turn 00 on this map?"
        confirmLabel="Reset"
        danger
        onConfirm={() => void startSortie({ practice: session.practice_mode })}
        onCancel={() => setConfirmRestart(false)}
      />
    </div>
  );
}
