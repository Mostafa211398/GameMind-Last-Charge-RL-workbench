/**
 * 100% offline Web Audio API Field-Manual mechanical sound synthesizer.
 * Zero audio files, zero network fetches; respects user sound_enabled setting.
 */

import type { StepResultData } from "./types";

let sharedCtx: AudioContext | null = null;

function getCtx(): AudioContext | null {
  if (typeof window === "undefined") return null;
  const Ctor =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!Ctor) return null;
  if (!sharedCtx) {
    try {
      sharedCtx = new Ctor();
    } catch {
      return null;
    }
  }
  if (sharedCtx.state === "suspended") {
    void sharedCtx.resume().catch(() => {});
  }
  return sharedCtx;
}

function tone(
  freq: number,
  durationSec: number,
  opts?: {
    type?: OscillatorType;
    gain?: number;
    endFreq?: number;
    delaySec?: number;
  }
): void {
  const ctx = getCtx();
  if (!ctx) return;
  const now = ctx.currentTime + (opts?.delaySec ?? 0);
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.type = opts?.type ?? "triangle";
  osc.frequency.setValueAtTime(freq, now);
  if (opts?.endFreq !== undefined) {
    osc.frequency.exponentialRampToValueAtTime(Math.max(20, opts.endFreq), now + durationSec);
  }
  const peak = opts?.gain ?? 0.08;
  gain.gain.setValueAtTime(0.0001, now);
  gain.gain.linearRampToValueAtTime(peak, now + 0.008);
  gain.gain.exponentialRampToValueAtTime(0.0001, now + durationSec);

  osc.connect(gain);
  gain.connect(ctx.destination);
  osc.start(now);
  osc.stop(now + durationSec + 0.02);
}

export const soundFx = {
  step(enabled: boolean): void {
    if (!enabled) return;
    tone(290, 0.045, { type: "square", gain: 0.035, endFreq: 190 });
  },

  wait(enabled: boolean): void {
    if (!enabled) return;
    tone(420, 0.04, { type: "sine", gain: 0.04, endFreq: 380 });
  },

  undo(enabled: boolean): void {
    if (!enabled) return;
    tone(360, 0.06, { type: "triangle", gain: 0.05, endFreq: 240 });
  },

  bump(enabled: boolean): void {
    if (!enabled) return;
    tone(115, 0.11, { type: "sawtooth", gain: 0.09, endFreq: 55 });
  },

  core(enabled: boolean, core: "A" | "B"): void {
    if (!enabled) return;
    const base = core === "A" ? 587.33 : 659.25; // D5 or E5
    tone(base, 0.09, { type: "triangle", gain: 0.09 });
    tone(base * 1.5, 0.16, { type: "triangle", gain: 0.085, delaySec: 0.065 });
  },

  recharge(enabled: boolean): void {
    if (!enabled) return;
    tone(220, 0.22, { type: "sine", gain: 0.08, endFreq: 660 });
    tone(330, 0.18, { type: "triangle", gain: 0.05, endFreq: 880, delaySec: 0.05 });
  },

  pulseHit(enabled: boolean): void {
    if (!enabled) return;
    tone(190, 0.14, { type: "sawtooth", gain: 0.11, endFreq: 75 });
    tone(740, 0.07, { type: "square", gain: 0.06, endFreq: 140, delaySec: 0.02 });
  },

  win(enabled: boolean): void {
    if (!enabled) return;
    tone(523.25, 0.12, { type: "triangle", gain: 0.09, delaySec: 0.0 });
    tone(659.25, 0.12, { type: "triangle", gain: 0.09, delaySec: 0.09 });
    tone(783.99, 0.14, { type: "triangle", gain: 0.095, delaySec: 0.18 });
    tone(1046.5, 0.28, { type: "triangle", gain: 0.1, delaySec: 0.27 });
  },

  fail(enabled: boolean): void {
    if (!enabled) return;
    tone(310, 0.14, { type: "sawtooth", gain: 0.08, endFreq: 210, delaySec: 0.0 });
    tone(210, 0.24, { type: "sawtooth", gain: 0.08, endFreq: 95, delaySec: 0.13 });
  },

  playForStepResult(enabled: boolean, res: StepResultData | null | undefined): void {
    if (!enabled || !res) return;
    if (res.outcome === "win") {
      this.win(true);
      return;
    }
    if (res.outcome === "battery_empty" || res.outcome === "deadline_expired") {
      this.fail(true);
      return;
    }
    if (res.pulse_hit) {
      this.pulseHit(true);
      return;
    }
    if (res.recharged) {
      this.recharge(true);
      return;
    }
    if (res.picked_core === "A" || res.picked_core === "B") {
      this.core(true, res.picked_core);
      return;
    }
    if (res.bumped) {
      this.bump(true);
      return;
    }
    if (res.action === 4) {
      this.wait(true);
      return;
    }
    this.step(true);
  },
};
