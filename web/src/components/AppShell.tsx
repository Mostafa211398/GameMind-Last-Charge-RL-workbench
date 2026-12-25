"use client";

import React, { useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { AnimatePresence, motion } from "motion/react";
import {
  HelpCircle,
  Menu,
  Moon,
  Settings,
  Sun,
  X,
} from "lucide-react";
import { useGameMind } from "@/lib/GameMindContext";
import { RecoveryModal, SettingsModal, TutorialModal } from "./Modals";

const RAIL_SECTIONS = [
  { code: "00", href: "/", label: "HOME", sub: "Attract & Index" },
  { code: "01", href: "/setup", label: "SETUP", sub: "Drafting Bench" },
  { code: "02", href: "/play", label: "PLAY", sub: "Drone Cockpit" },
  { code: "03", href: "/train", label: "TRAIN", sub: "RL Workbench" },
  { code: "04", href: "/watch", label: "WATCH", sub: "Film Inspector" },
  { code: "05", href: "/challenge", label: "DUEL", sub: "Human vs AI" },
  { code: "06", href: "/compare", label: "COMPARE", sub: "Benchmark Lab" },
  { code: "07", href: "/models", label: "MODELS", sub: "Artifact Catalog" },
] as const;

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const {
    currentLayout,
    loadedModel,
    settings,
    updateSettings,
    toast,
    clearToast,
    tutorialOpen,
    setTutorialOpen,
    settingsOpen,
    setSettingsOpen,
  } = useGameMind();

  const isNight = settings.color_mode === "night";

  const toggleShift = () => {
    void updateSettings({ color_mode: isNight ? "day" : "night" });
  };

  const renderRailContents = (isMobile = false) => (
    <div className="flex flex-col h-full justify-between">
      {/* Top Spec Plate + Numbered Navigation */}
      <div>
        <Link
          href="/"
          onClick={() => isMobile && setMobileMenuOpen(false)}
          className="block p-4 border-b-2 border-[var(--rule-strong)] bg-[var(--surface-recessed)] group"
        >
          <div className="flex items-center justify-between">
            <span className="font-mono-tech text-[10px] font-bold tracking-widest uppercase text-[var(--ink-muted)]">
              DOC · FM-01
            </span>
            <span className="inline-flex items-center gap-1 font-mono-tech text-[10px] font-bold text-[var(--safety-orange)]">
              <span className="w-2 h-2 rounded-full bg-[var(--safety-orange)] inline-block" />
              STATION-V1
            </span>
          </div>
          <div className="font-display text-3xl font-extrabold leading-none tracking-wider uppercase mt-1.5 text-[var(--ink)] group-hover:text-[var(--safety-orange)] transition-colors">
            GAMEMIND
          </div>
          <div className="font-mono-tech text-[11px] uppercase tracking-widest text-[var(--ink-secondary)] mt-0.5">
            LAST CHARGE · REV 02
          </div>
        </Link>

        {/* Numbered Engineering Rail */}
        <nav className="py-2" aria-label="Primary sections">
          {RAIL_SECTIONS.map((item) => {
            const active =
              item.href === "/" ? pathname === "/" : pathname.startsWith(item.href);
            return (
              <Link
                key={item.href}
                href={item.href}
                onClick={() => isMobile && setMobileMenuOpen(false)}
                className={`relative flex items-center gap-3 px-4 py-2.5 border-b border-[var(--rule-hairline)]/70 transition-colors ${
                  active
                    ? "bg-[var(--surface-recessed)] text-[var(--ink)]"
                    : "text-[var(--ink-secondary)] hover:bg-[var(--surface-hover)] hover:text-[var(--ink)]"
                }`}
              >
                {active && (
                  <motion.div
                    layoutId={isMobile ? "rail-active-mobile" : "rail-active-bar"}
                    transition={{ type: "spring", stiffness: 520, damping: 38 }}
                    className="absolute left-0 top-0 bottom-0 w-1.5 bg-[var(--safety-orange)]"
                  />
                )}
                <span
                  className={`font-mono-tech text-xs font-bold w-6 shrink-0 ${
                    active ? "text-[var(--safety-orange)]" : "text-[var(--ink-muted)]"
                  }`}
                >
                  {item.code}
                </span>
                <div className="min-w-0 leading-tight">
                  <div className="font-display text-lg font-bold tracking-wider leading-none">
                    {item.label}
                  </div>
                  <div className="font-mono-tech text-[10px] text-[var(--ink-muted)] truncate mt-0.5">
                    {item.sub}
                  </div>
                </div>
              </Link>
            );
          })}
        </nav>
      </div>

      {/* Bottom Instrument Rack */}
      <div className="p-3 border-t-2 border-[var(--rule-strong)] bg-[var(--surface-recessed)] space-y-2.5">
        {/* Active Mission & Loaded Policy Mini-Readout */}
        <div className="bg-[var(--surface)] border border-[var(--rule-hairline)] p-2 space-y-1 text-[10px] font-mono-tech">
          <div className="flex items-center justify-between gap-1">
            <span className="text-[var(--ink-muted)] uppercase">MAP</span>
            <Link
              href="/setup"
              onClick={() => isMobile && setMobileMenuOpen(false)}
              className="font-bold text-[var(--ink)] hover:text-[var(--safety-orange)] truncate"
              title={currentLayout?.layout_id}
            >
              {currentLayout?.name ?? "—"}
            </Link>
          </div>
          <div className="flex items-center justify-between gap-1">
            <span className="text-[var(--ink-muted)] uppercase">AI</span>
            <Link
              href="/models"
              onClick={() => isMobile && setMobileMenuOpen(false)}
              className="font-bold truncate"
              style={{
                color: loadedModel?.compatible ? "var(--forest)" : "var(--signal-brass)",
              }}
              title={loadedModel?.display_label ?? loadedModel?.compatibility_message}
            >
              {loadedModel?.display_label ?? (loadedModel?.algorithm ? loadedModel.algorithm.toUpperCase() : "NONE")}
            </Link>
          </div>
        </div>

        {/* Day / Night Shift Mechanical Flip */}
        <button
          onClick={toggleShift}
          className="mech-btn mech-btn-surface w-full py-1.5 px-2.5 text-[11px] font-mono-tech uppercase justify-between"
          title="Switch between Field Manual Day Shift and Carbon Blueprint Night Shift"
        >
          <span className="inline-flex items-center gap-1.5">
            {isNight ? (
              <Moon className="w-3.5 h-3.5 text-[var(--signal-brass)]" />
            ) : (
              <Sun className="w-3.5 h-3.5 text-[var(--safety-orange)]" />
            )}
            <span>{isNight ? "NIGHT SHIFT" : "DAY SHIFT"}</span>
          </span>
          <span className="px-1.5 py-0.5 text-[9px] bg-[var(--ink)] text-[var(--surface)]">
            FLIP
          </span>
        </button>

        {/* Help + Settings */}
        <div className="grid grid-cols-2 gap-1.5">
          <button
            onClick={() => {
              if (isMobile) setMobileMenuOpen(false);
              setTutorialOpen(true);
            }}
            className="mech-btn mech-btn-surface py-1.5 text-[11px] font-mono-tech uppercase"
          >
            <HelpCircle className="w-3.5 h-3.5" />
            <span>HELP</span>
          </button>
          <button
            onClick={() => {
              if (isMobile) setMobileMenuOpen(false);
              setSettingsOpen(true);
            }}
            className="mech-btn mech-btn-surface py-1.5 text-[11px] font-mono-tech uppercase"
          >
            <Settings className="w-3.5 h-3.5" />
            <span>PREFS</span>
          </button>
        </div>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen flex flex-col lg:flex-row">
      {/* Desktop Left Vertical Engineering Rail */}
      <aside className="hidden lg:block w-[224px] shrink-0 border-r-2 border-[var(--rule-strong)] bg-[var(--surface)] sticky top-0 h-screen overflow-y-auto z-30">
        {renderRailContents(false)}
      </aside>

      {/* Compact Mobile/Tablet Header Bar */}
      <header className="lg:hidden sticky top-0 z-40 border-b-2 border-[var(--rule-strong)] bg-[var(--surface)] px-4 h-13 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <button
            onClick={() => setMobileMenuOpen(true)}
            className="mech-btn mech-btn-surface p-1.5"
            aria-label="Open navigation menu"
          >
            <Menu className="w-4 h-4" />
          </button>
          <Link href="/" className="font-display text-2xl font-extrabold tracking-wider uppercase">
            GAMEMIND <span className="text-[var(--safety-orange)]">·</span>
          </Link>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={toggleShift}
            className="mech-btn mech-btn-surface p-1.5"
            aria-label="Toggle Day/Night shift"
          >
            {isNight ? <Moon className="w-4 h-4" /> : <Sun className="w-4 h-4" />}
          </button>
          <button
            onClick={() => setSettingsOpen(true)}
            className="mech-btn mech-btn-surface p-1.5"
            aria-label="Settings"
          >
            <Settings className="w-4 h-4" />
          </button>
        </div>
      </header>

      {/* Mobile Drawer */}
      <AnimatePresence>
        {mobileMenuOpen && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="lg:hidden fixed inset-0 z-50 bg-black/60 flex"
            onClick={() => setMobileMenuOpen(false)}
          >
            <motion.aside
              initial={{ x: -250 }}
              animate={{ x: 0 }}
              exit={{ x: -250 }}
              transition={{ type: "spring", stiffness: 420, damping: 36 }}
              onClick={(e) => e.stopPropagation()}
              className="w-[244px] h-full bg-[var(--surface)] border-r-2 border-[var(--rule-strong)] relative overflow-y-auto"
            >
              <button
                onClick={() => setMobileMenuOpen(false)}
                className="absolute top-3 right-3 p-1 border border-[var(--rule-strong)] bg-[var(--surface)]"
                aria-label="Close navigation menu"
              >
                <X className="w-4 h-4" />
              </button>
              {renderRailContents(true)}
            </motion.aside>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Main Content Stage */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Industrial Status / Error Toast Strip */}
        <AnimatePresence>
          {toast && (
            <motion.div
              initial={{ opacity: 0, y: -12 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -12 }}
              transition={{ duration: 0.16 }}
              className="border-b-2 border-[var(--rule-strong)] px-5 py-2 text-xs font-mono-tech flex items-center justify-between gap-4"
              style={{
                backgroundColor: toast.isError ? "var(--crimson)" : "var(--ink)",
                color: toast.isError ? "#ffffff" : "var(--surface)",
              }}
            >
              <div className="flex items-center gap-2 min-w-0">
                <span className="font-bold shrink-0">
                  {toast.isError ? "[FAULT]" : "[LOG]"}
                </span>
                <span className="truncate">{toast.message}</span>
              </div>
              <button
                onClick={clearToast}
                className="p-0.5 hover:opacity-75 shrink-0"
                aria-label="Dismiss notification"
              >
                <X className="w-4 h-4" />
              </button>
            </motion.div>
          )}
        </AnimatePresence>

        <motion.main
          key={pathname}
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.2, ease: "easeOut" }}
          className="flex-1 w-full max-w-[1380px] mx-auto px-4 sm:px-6 py-5"
        >
          {children}
        </motion.main>
      </div>

      <TutorialModal open={tutorialOpen} onClose={() => setTutorialOpen(false)} />
      <SettingsModal open={settingsOpen} onClose={() => setSettingsOpen(false)} />
      <RecoveryModal />
    </div>
  );
}
