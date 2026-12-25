"use client";

import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { MotionConfig } from "motion/react";
import { api } from "./api";
import type { BootstrapData, LayoutData, LoadedModelSummary, UserSettingsData } from "./types";

interface ToastState {
  message: string;
  isError: boolean;
}

interface GameMindContextValue {
  bootstrap: BootstrapData | null;
  loading: boolean;
  currentLayout: LayoutData | null;
  loadedModel: LoadedModelSummary | null;
  settings: UserSettingsData;
  toast: ToastState | null;
  tutorialOpen: boolean;
  settingsOpen: boolean;
  recoveryDismissed: boolean;
  setTutorialOpen: (open: boolean) => void;
  setSettingsOpen: (open: boolean) => void;
  dismissRecovery: () => void;
  notify: (message: string, isError?: boolean) => void;
  clearToast: () => void;
  refreshBootstrap: () => Promise<void>;
  updateSettings: (patch: Partial<UserSettingsData>) => Promise<void>;
  resetSettings: () => Promise<void>;
}

const DEFAULT_SETTINGS: UserSettingsData = {
  reduced_motion: false,
  high_contrast: false,
  show_control_hints: true,
  sound_enabled: true,
  color_mode: "day",
  last_mission_id: "relay-station",
  default_device: "cpu",
};

const GameMindContext = createContext<GameMindContextValue | null>(null);

export function GameMindProvider({ children }: { children: React.ReactNode }) {
  const [bootstrap, setBootstrap] = useState<BootstrapData | null>(null);
  const [loading, setLoading] = useState(true);
  const [toast, setToast] = useState<ToastState | null>(null);
  const [tutorialOpen, setTutorialOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [recoveryDismissed, setRecoveryDismissed] = useState(false);

  const notify = useCallback((message: string, isError = false) => {
    setToast({ message, isError });
  }, []);

  const clearToast = useCallback(() => setToast(null), []);

  const refreshBootstrap = useCallback(async () => {
    try {
      const data = await api.bootstrap();
      setBootstrap(data);
      if (data.storage_notice) {
        setToast({ message: data.storage_notice, isError: true });
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Could not reach GameMind Python backend";
      setToast({ message: `Backend unreachable: ${msg}`, isError: true });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshBootstrap();
  }, [refreshBootstrap]);

  const settings: UserSettingsData = {
    ...DEFAULT_SETTINGS,
    ...(bootstrap?.settings ?? {}),
  };

  // Sync Field Manual Day/Night Shift, High Contrast, and Reduced Motion attributes on <html>
  useEffect(() => {
    if (typeof document === "undefined") return;
    document.documentElement.dataset.theme = settings.color_mode === "night" ? "night" : "day";
    document.documentElement.dataset.contrast = settings.high_contrast ? "high" : "standard";
    document.documentElement.dataset.motion = settings.reduced_motion ? "reduced" : "full";
  }, [settings.color_mode, settings.high_contrast, settings.reduced_motion]);

  const updateSettings = useCallback(
    async (patch: Partial<UserSettingsData>) => {
      // Optimistically apply visual toggle immediately for snappy tactile feedback
      setBootstrap((prev) =>
        prev ? { ...prev, settings: { ...DEFAULT_SETTINGS, ...prev.settings, ...patch } } : prev
      );
      try {
        const res = await api.patchSettings(patch);
        setBootstrap((prev) => (prev ? { ...prev, settings: res.settings } : prev));
      } catch (err) {
        notify(err instanceof Error ? err.message : "Failed to save settings", true);
      }
    },
    [notify]
  );

  const resetSettings = useCallback(async () => {
    try {
      const res = await api.resetSettings();
      setBootstrap((prev) => (prev ? { ...prev, settings: res.settings } : prev));
      notify("Restored default Field Manual & accessibility settings.");
    } catch (err) {
      notify(err instanceof Error ? err.message : "Failed to reset settings", true);
    }
  }, [notify]);

  return (
    <GameMindContext.Provider
      value={{
        bootstrap,
        loading,
        currentLayout: bootstrap?.current_layout ?? null,
        loadedModel: bootstrap?.loaded_model ?? null,
        settings,
        toast,
        tutorialOpen,
        settingsOpen,
        recoveryDismissed,
        setTutorialOpen,
        setSettingsOpen,
        dismissRecovery: () => setRecoveryDismissed(true),
        notify,
        clearToast,
        refreshBootstrap,
        updateSettings,
        resetSettings,
      }}
    >
      <MotionConfig reducedMotion={settings.reduced_motion ? "always" : "user"}>
        {children}
      </MotionConfig>
    </GameMindContext.Provider>
  );
}

export function useGameMind(): GameMindContextValue {
  const ctx = useContext(GameMindContext);
  if (!ctx) {
    throw new Error("useGameMind must be used inside GameMindProvider");
  }
  return ctx;
}
