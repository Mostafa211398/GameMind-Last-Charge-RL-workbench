# GameMind: Last Charge — UI & Visual Design System (`DESIGN.md`)

> **Design Identity:** *Field Manual / Industrial Blueprint* (`DOC · FM-01 · STATION-V1`)
> **Frontend Stack:** Next.js 15 (App Router), React 19, TypeScript, Tailwind CSS v4, `motion` (Framer Motion v12), Lucide Icons, Recharts, 100% offline `@fontsource` typography.
> **Primary Sources:** [globals.css](web/src/app/globals.css), [layout.tsx](web/src/app/layout.tsx), [AppShell.tsx](web/src/components/AppShell.tsx), [StationBoard.tsx](web/src/components/StationBoard.tsx), [QValueInspector.tsx](web/src/components/QValueInspector.tsx), [Modals.tsx](web/src/components/Modals.tsx), and [GameMindContext.tsx](web/src/lib/GameMindContext.tsx).

---

## Table of Contents

1. [Design Philosophy & Visual Identity](#1-design-philosophy--visual-identity)
2. [Color System & CSS Design Tokens](#2-color-system--css-design-tokens)
3. [Typography & Offline Font Architecture](#3-typography--offline-font-architecture)
4. [Surface, Grid & Tactile Component Grammar](#4-surface-grid--tactile-component-grammar)
5. [Global Shell & Navigation Architecture (`AppShell`)](#5-global-shell--navigation-architecture-appshell)
6. [Core Domain Components](#6-core-domain-components)
7. [Page-by-Page Spatial Positioning Map (All 9 Routes)](#7-page-by-page-spatial-positioning-map-all-9-routes)
8. [Motion & Animation Choreography](#8-motion--animation-choreography)
9. [Accessibility & Theme Persistence Architecture](#9-accessibility--theme-persistence-architecture)

---

## 1. Design Philosophy & Visual Identity

GameMind's interface intentionally rejects generic "AI dashboard" tropes (midnight navy `#0B0F1A`, neon cyan/purple gradients, blurry glassmorphism cards, pill-shaped buttons, and repetitive 3×2 summary grids). Because *Last Charge* is an autonomous maintenance robot benchmark with exact discrete physics, battery accounting, and Bellman equations, the UI is designed as a **tactile engineering field manual and industrial test console**.

### Visual Lineage
- **Braun / Dieter Rams Instrument Plates** — functional ink hierarchy, crisp rules, zero decorative clutter.
- **Swiss International Typographic Style** — numbered sections (`00`–`07`), tabular monospaced readouts, tight uppercase display headings.
- **Apollo / NASA Flight Checklists** — stamped checklists, coordinate rulers (`00`–`06`), registration crosshairs (`+`), and thermal printer-tape event logs.
- **Teenage Engineering Hardware Accents** — warm archival stone surfaces punctuated by a single **International Safety Orange** (`#FF4F1A`) signature accent and physical-depress buttons.

### Core Design Laws
1. **Single Primary Accent**: International Safety Orange (`#FF4F1A`) is reserved for primary actions, active navigation rail indicators, the drone's optical visor, and imminent pulse warnings.
2. **Sharp Architectural Geometry**: Containers use `2px` border radius, `2px` solid ink rules (`--rule-strong`), and hard `2px`/`3px` non-blurred offset shadows (`--hard-shadow`)—never soft neon glows.
3. **Functional Engineering Inks Only**: Every secondary hue maps strictly to a game or RL semantic meaning (Cobalt = Core A / trajectory, Brass = Core B / exploration, Forest = Charger / unlocked Exit / positive Q, Crimson = Pulse hazard / negative Q / fault).
4. **Two Authored Shifts + High Contrast**: Warm archival paper **Day Shift** is the default; **Night Shift** offers a matte carbon-graphite drafting board; **High-Contrast** (`UC-13`) switches to pure stark black/white rules for classroom projectors.
5. **100% Offline Execution**: Every font weight and visual asset is bundled inside `web/node_modules`—zero external CDN requests at build time or runtime.

---

## 2. Color System & CSS Design Tokens

All colors are driven by CSS custom properties defined in [web/src/app/globals.css](web/src/app/globals.css) and switched via attributes on `<html>`:
- `data-theme="day" | "night"`
- `data-contrast="standard" | "high"`
- `data-motion="full" | "reduced"`

### 2.1 Surface, Ink & Rule Tokens

| Token | Day Shift (`day`) | Night Shift (`night`) | High-Contrast Day | High-Contrast Night | Role |
|---|---|---|---|---|---|
| `--paper` | `#ede6d6` | `#141311` | `#ffffff` | `#000000` | Main viewport drafting canvas |
| `--surface` | `#f7f2e7` | `#1d1b18` | `#ffffff` | `#0a0a0a` | Primary `.spec-card` plate fill |
| `--surface-recessed` | `#e2dac6` | `#272420` | `#f1f1f1` | `#161616` | Recessed telemetry strips, table headers |
| `--surface-hover` | `#eae2d0` | `#2e2a25` | `#eae2d0` | `#2e2a25` | Interactive row / button hover fill |
| `--ink` | `#161513` | `#ede6d6` | `#000000` | `#ffffff` | Primary typography & active ink |
| `--ink-secondary` | `#433f37` | `#c2b9a7` | `#111111` | `#f0f0f0` | Secondary copy, subtitles, log entries |
| `--ink-muted` | `#706a5e` | `#8c8475` | `#222222` | `#d4d4d4` | Coordinate indices, labels, metadata |
| `--rule-hairline` | `#c9bfa9` | `#38342d` | `#000000` | `#ffffff` | Interior dividers, cell borders |
| `--rule-strong` | `#161513` | `#ede6d6` | `#000000` | `#ffffff` | Structural `2px` plate borders & rails |
| `--grid-line` | `rgba(22,21,19,0.065)` | `rgba(237,230,214,0.045)` | inherited | inherited | Minor `24px` drafting grid lines |
| `--grid-major` | `rgba(22,21,19,0.12)` | `rgba(237,230,214,0.09)` | inherited | inherited | Major `120px` drafting grid lines |

### 2.2 Functional Engineering Inks

| Token | Day Shift | Night Shift | High-Contrast Day | High-Contrast Night | Semantic Usage |
|---|---|---|---|---|---|
| `--safety-orange` | `#ff4f1a` | `#ff5b28` | `#d93800` | `#ff6e40` | Primary CTAs, active rail bar, drone visor, SARSA chart line, imminent `ARC!` pulse warning |
| `--safety-orange-hover` | `#e53e0c` | `#ff7145` | inherited | inherited | Primary CTA hover fill |
| `--signal-brass` | `#d49400` | `#f2be22` | inherited | inherited | Core **B** token, locked Exit warning, medium battery (3–4), `EXPLORED` action fill |
| `--cobalt` | `#1d4ed8` | `#60a5fa` | `#0033cc` | `#7dd3fc` | Core **A** diamond, SVG trajectory path, tabular TD backup block, Q-Learning chart line |
| `--forest` | `#15803d` | `#4ade80` | `#006622` | `#6ee7b7` | Charger **C**, unlocked Exit **E**, healthy battery (5–10), win stamp, DQN chart line, positive Q |
| `--crimson` | `#c81e1e` | `#f87171` | `#b00000` | `#ff8080` | Pulse tile **P**, faults/errors, negative Q, loss indicators |

Each functional ink also ships a translucent `-tint` token (`rgba(..., 0.12)` to `0.16`) for subtle plate fills without overpowering carbon/bone text.

### 2.3 Schematic Board, Shadow & Chart Tokens

| Token | Day Shift | Night Shift | Usage |
|---|---|---|---|
| `--tile-a` / `--tile-b` | `#f3ede0` / `#ebe3d2` | `#201e1a` / `#1a1815` | Subtle checkerboard floor parity `(x + y) % 2` |
| `--wall-bg` / `--wall-hatch` | `#262420` / `#575248` | `#0c0b09` / `#4d473d` | Bulkhead wall `#` fill + `-45deg` diagonal hatch |
| `--unseen-bg` / `--unseen-hatch` | `#ddd5c2` / `#9e9583` | `#292621` / `#6e675a` | Unvisited tabular heatmap state `?` pattern |
| `--impossible-bg` | `#cfc6b2` | `#151412` | Logically impossible heatmap cell `—` |
| `--drone-body` / `--drone-inner` | `#161513` / `#f7f2e7` | `#ede6d6` / `#141311` | Maintenance drone chassis & border |
| `--hard-shadow` / `--hard-shadow-sm` | `3px 3px 0 #161513` / `2px 2px 0` | `3px 3px 0 #000000` / `2px 2px 0` | Mechanical offset shadows for boards & buttons |
| `--chart-grid` / `--chart-axis` | `#cfc6b2` / `#524d43` | `#38342d` / `#a9a08f` | Recharts CartesianGrid & axis strokes |

---

## 3. Typography & Offline Font Architecture

Fonts are loaded directly from local npm packages in [web/src/app/layout.tsx](web/src/app/layout.tsx) (no `next/font/google` runtime or build-time network fetches):

| Role | Package & Weights | Utility / CSS Rule | Usage |
|---|---|---|---|
| **Display / Headings** | `@fontsource/barlow-condensed` (`600`, `700`, `800`) | `.font-display` (`letter-spacing: 0.03em`, uppercase) | Masthead (`LAST CHARGE`), section headers, KPI numerals, rail labels, rubber-stamp seals |
| **UI Body / Prose** | `@fontsource/ibm-plex-sans` (`400`, `500`, `600`, `700`) | `html, body` default font stack | Explanations, descriptions, control captions, modal guidance |
| **Technical Telemetry** | `@fontsource/ibm-plex-mono` (`400`, `500`, `600`, `700`) | `.font-mono-tech` | Coordinates (`00`–`06`), Q-values, turn counters (`T00`–`T14`), seeds, logs, tables, badges, inputs |

---

## 4. Surface, Grid & Tactile Component Grammar

Defined in [web/src/app/globals.css](web/src/app/globals.css):

| Class | Visual Specification | Behavioral / Semantic Role |
|---|---|---|
| `.draft-grid` | Dual CSS `linear-gradient` grid (`24px` minor cells + `120px` major cells) over `--paper` | Engineering graph-paper viewport background |
| `.spec-card` | `background: var(--surface)`, `border: 2px solid var(--rule-strong)`, `border-radius: 2px` | Primary structural panel / specification sheet |
| `.spec-card-hairline` | `background: var(--surface)`, `border: 1.5px solid var(--rule-hairline)`, `border-radius: 2px` | Secondary nested section plate |
| `.spec-recessed` | `background: var(--surface-recessed)`, `border: 1.5px solid var(--rule-hairline)`, `border-radius: 2px` | Status strips, telemetry tape, heatmap legend, code blocks |
| `.mech-btn` | `2px solid var(--rule-strong)`, `2px` radius, `box-shadow: var(--hard-shadow-sm)` | Hardware push-button: lifts `(-1px, -1px)` with `--hard-shadow` on hover; physically depresses `(+2px, +2px)` collapsing shadow to `0px` on `:active` or `.is-pressed` |
| `.mech-btn-primary` | `--safety-orange` fill, `#ffffff` ink | Primary action (Start, Pilot, Generate, Launch, Confirm danger) |
| `.mech-btn-ink` | `--ink` fill, `--surface` inverted text | High-contrast secondary action (Inspect, Active toggle) |
| `.mech-btn-surface` | `--surface` fill, `--ink` text | Standard hardware button / keycap / filter toggle |
| `.schematic-wall` | `--wall-bg` with `-45deg` `5px/2px` repeating diagonal hatch | Solid architectural bulkhead (`#`) |
| `.schematic-unseen` | `--unseen-bg` with `-45deg` diagonal hatch | Unvisited tabular state (`?`) in Q-value heatmap |
| `.caution-stripe` | `-45deg` `6px` Safety Orange translucent hazard stripe | Applied to Pulse tile `P` when firing on the upcoming turn |
| `.pulse-arc-imminent` | Stepped `0.85s steps(2, end) infinite` border pulse (`@keyframes arc-warning`) | High-urgency visual warning on imminent `ARC!1` pulse tiles |
| `.spec-input` | `1.5px solid var(--rule-strong)`, monospace, Safety Orange focus ring | Seed, hyperparameter, rename, and dropdown controls |

---

## 5. Global Shell & Navigation Architecture (`AppShell`)

Implemented in [web/src/components/AppShell.tsx](web/src/components/AppShell.tsx).

```text
+--------------------+--------------------------------------------------------------------+
| 224px LEFT RAIL    | [OPTIONAL INDUSTRIAL TOAST STRIP: [LOG] / [FAULT]               x] |
| (sticky h-screen)  +--------------------------------------------------------------------+
|                    |                                                                    |
| DOC · FM-01        |                                                                    |
| GAMEMIND           |                  MAIN WORKBENCH STAGE                              |
| LAST CHARGE REV 02 |                  (max-w-[1380px] centered,                         |
| ------------------ |                   route-keyed motion fade/rise)                    |
| | 00 HOME          |                                                                    |
| | 01 SETUP         |                                                                    |
| | 02 PLAY          |                                                                    |
| | 03 TRAIN         |                                                                    |
| | 04 WATCH         |                                                                    |
| | 05 DUEL          |                                                                    |
| | 06 COMPARE       |                                                                    |
| | 07 MODELS        |                                                                    |
| ------------------ |                                                                    |
| MAP: relay-station |                                                                    |
| AI:  DQN           |                                                                    |
| [DAY SHIFT | FLIP] |                                                                    |
| [HELP]   [PREFS]   |                                                                    |
+--------------------+--------------------------------------------------------------------+
```

- **Desktop (`lg` and up)**: Persistent `224px` sticky left rail (`border-r-2 border-[var(--rule-strong)]`) with a `6px`-wide Safety Orange active bar that spring-glides vertically across sections via Framer Motion `layoutId="rail-active-bar"`.
- **Tablet & Mobile (`< lg`)**: Collapses into a compact sticky top bar (`h-13`) with menu trigger, `GAMEMIND` brand link, Day/Night toggle, and Prefs trigger; opening the menu reveals a `244px` spring slide-out drawer (`x: -250 → 0`).
- **Bottom Instrument Rack**: Shows clickable active `MAP` (`/setup`) and loaded `AI` (`/models`, color-coded green when compatible, brass when incompatible/unloaded), a mechanical **Day/Night Shift FLIP** switch, and **HELP** / **PREFS** buttons.
- **Global Modals**: `TutorialModal` (`UC-02`), `SettingsModal` (`UC-13`), and `RecoveryModal` (`UC-27`, auto-prompts if an interrupted training checkpoint is detected on startup) mount once inside `AppShell`.

---

## 6. Core Domain Components

### 6.1 Architectural Schematic Board (`StationBoard.tsx`)
- **Drafting Frame**: `max-w-[520px]` standard (`max-w-[390px]` compact), framed with `00`–`06` X and Y monospaced coordinate rulers, corner `+` registration crosshairs, `2px` strong border, and `--hard-shadow`.
- **Tile Visual Grammar**:
  - `S` (Start): Dashed inset frame stamped `S·0`.
  - `#` (Wall): `.schematic-wall` cross-hatched dark bulkhead.
  - `.` (Floor): Subtle alternating `--tile-a` / `--tile-b` checkerboard.
  - `A` (Core A): Rotated `45deg` Blueprint Cobalt diamond with upright `A`; gently floats when uncollected and turns dashed/35% opacity once collected.
  - `B` (Core B): Circular Signal Brass token stamped `B`; gently floats (phase-offset) when uncollected and dims/dashes once collected.
  - `C` (Charger): Calibration Forest Green double-bordered pad with `BatteryCharging` icon + `CHG`.
  - `P` (Pulse Floor): Fault Crimson tile with `Zap` icon and live countdown (`P:3`, `P:2`); switches to `.caution-stripe` + `.pulse-arc-imminent` + Safety Orange `ARC!1` badge when firing next turn (`(turns_used + 1) % 3 === 2`).
  - `E` (Exit): Signal Brass `LOCK` pad with closed padlock until `core_mask === 3`, then flips to Forest Green `EXIT` with open padlock.
- **Drone Token**: Stamped mechanical chassis (`74% × 74%` of cell) with a Safety Orange optical visor and a live spring-animated battery bar (Forest `> 4`, Brass `3–4`, Safety Orange `≤ 2`).
- **Trajectory Overlay**: SVG `polyline` (`viewBox="0 0 700 700"`) in dashed Blueprint Cobalt (`strokeDasharray="12 6"`) with start/turn waypoint dots.
- **Q-Value Heatmap Overlay**:
  - Diverging engineering color ramp: Negative `-Q` = Vermilion `rgb(194, 42, 42)` → Neutral `0` = Warm Parchment `rgb(208, 199, 180)` → Positive `+Q` = Calibration Forest `rgb(24, 134, 72)`.
  - Best mode overlays crisp stroked directional vector arrows (`N`/`E`/`S`/`W` arrow, `Wait` dot) + numeric top-right Q badge (`+12.4`) + optional `n=<visits>` tabular count badge.
  - Unvisited tabular keys render `.schematic-unseen` + `?`; impossible states render `--impossible-bg` + `—`.
  - Technical legend bar beneath the board displays `vmin`, `vmax`, a zero-tick marker when spanning negative-to-positive, and the backend `header_summary`.

### 6.2 Bellman Decision Dossier (`QValueInspector.tsx`)
- Renders 5 horizontal diverging bars (`NORTH`, `EAST`, `SOUTH`, `WEST`, `WAIT`) anchored to a center `0.0` hairline spine.
- Chosen action is highlighted with `▶` and filled in Safety Orange (greedy) or Signal Brass (random exploration); tied greedy actions carry `★`.
- Displays step metadata (`ACT`, `GREEDY (ARGMAX)` / `EXPLORED (RANDOM)`, `ε`, immediate reward `r`), a recessed **Transition Event Ledger**, and either the Blueprint Cobalt **Tabular TD Backup Record** (`Q_before → Q_after`, `target`, `δ`, `α`) or the DQN prediction separation note.

### 6.3 Modals (`Modals.tsx`)
- All modals use a dark `bg-black/65` scrim, `spec-card` container with an oversized `6px 6px 0 var(--rule-strong)` shadow, and `AnimatePresence` spring entry/exit:
  - `TutorialModal`: 2-column interactive sandbox board + rules ledger + live Pre-Flight Checklist (`UC-02`).
  - `SettingsModal`: Day/Night Console Palette flip + Reduced Motion, High-Contrast Accessibility, and Keyboard Legends toggles + Restore Defaults (`UC-13`).
  - `RecoveryModal`: Interrupted training run warning with checkpoint ID and one-click Resume (`UC-27`).
  - `ConfirmModal`: Destructive/restart confirmation dialog (resetting a live mission or removing a model artifact).

---

## 7. Page-by-Page Spatial Positioning Map (All 9 Routes)

| Code | Route & File | Archetype | Spatial Layout & Purpose |
|---|---|---|---|
| `00` | `/` ([page.tsx](web/src/app/page.tsx)) | **Attract-Mode Split Home** | 2-column (`1.12fr / 0.88fr`): **Left** runs a live looping frozen-policy demo on the active map with Play/Pause, telemetry tape, and Pilot/Race/Manual CTAs. **Right** displays the Swiss `LAST CHARGE` masthead, 3-cell hardware spec readout (Bench Runs, Saved Artifacts, Map Optimum), and a clean numbered typographic directory (`01`–`07`). |
| `01` | `/setup` ([setup/page.tsx](web/src/app/setup/page.tsx)) | **Drafting Bench** | 2-column (`1.05fr / 0.95fr`): **Left** shows the full-size architectural blueprint preview of the active layout + quick launch bar (Play, Train, Watch, Duel). **Right** stacks Built-In Fixtures, Seeded Random Map Generator (`Training`/`Standard`/`Expert` + Seed + Next Seed + BFS validation summary), and the Policy Compatibility Matrix. |
| `02` | `/play` ([play/page.tsx](web/src/app/play/page.tsx)) | **Drone Cockpit** | Top full-width **10-Cell Segmented Battery Ledger** + Turn/Cores/Score/Pulse header strip, followed by 2 columns: **Left** oversized hero `StationBoard`, **Right** tactile physical-depress keycap D-pad (`W`/`A`/`S`/`D`/`SPACE`), Pause/Hint/Restart deck, and scrollable thermal printer-tape event log. |
| `03` | `/train` ([train/page.tsx](web/src/app/train/page.tsx)) | **Two-Tier Telemetry Workbench** | Top **5-Cell Live Telemetry Strip** (Step Progress + progress bar, Speed `steps/s`, Frozen Eval Win/Score, Exploration `ε`, Current Loss / Q-Table Size). Below: compact parameter control rack (Algorithm, Steps, Seed, `α`/`lr`, `γ`, Device, Speed `Slow`/`1×`/`5×`/`Max`, Start/Pause/Save/Stop) alongside Field Manual Recharts learning curves and a live sample-evaluation mini-board. |
| `04` | `/watch` ([watch/page.tsx](web/src/app/watch/page.tsx)) | **Film-Strip Inspector** | Top source & heatmap control bar (Frozen Policy selector, Saved Replay selector, `H` Heatmap Best/Action toggle, Visit Counts, Verification badge). Middle 2-column stage: `StationBoard` (with heatmap) + `QValueInspector`. Bottom full-width horizontal **Sprocket Film-Strip Dock** (`T00`–`T14+`) with clickable turn frames and event stamps (`+A`, `+B`, `CHG`, `ARC`, `WIN`). |
| `05` | `/challenge` ([challenge/page.tsx](web/src/app/challenge/page.tsx)) | **Broadcast Versus Arena** | Full-width **Broadcast Scoreboard Banner** (`HUMAN PILOT` vs `FROZEN AI` with turn/core/score/battery deltas and Hints-Locked seal). Middle twin-board stage separated by a vertical `VS` spine. Bottom unified keycap control deck (while live) or rotated rubber-stamp winner banner + paired turn-by-turn replay scrubber + Practice Rematch controls (when finished). |
| `06` | `/compare` ([compare/page.tsx](web/src/app/compare/page.tsx)) | **Research Dossier** | Protocol selector & metric tabs (`FROZEN SUCCESS`, `EVAL SCORE`, `ROUTE GAP`) + one-click Export button. **Three Executive Algorithm Plates** (`DQN` Forest, `SARSA` Safety Orange, `Q-Learning` Cobalt). Interactive Recharts stage (Line/Bar plots). Bottom 2-column section: Reference Baselines & Exported Matplotlib PNG gallery alongside the full 27-run ledger with direct Replay links. |
| `07` | `/models` ([models/page.tsx](web/src/app/models/page.tsx)) | **Artifact Catalog** | Filter ribbon (All / Q-Learning / SARSA / DQN + Current Map Only toggle). 2-column master-detail view: **Left** dense monospaced catalog table (kind, algorithm, layout, step, compatibility status, pin); **Right** pinned specification inspection sheet (metadata, metrics, Rename, Pin, Watch, Duel, Resume Checkpoint, Delete). |
| — | `/results` ([results/page.tsx](web/src/app/results/page.tsx)) | **Flight-Recorder Sheet** | 2-column (`1.1fr / 0.9fr`): **Left** final flight path `StationBoard` with full Cobalt dashed trajectory; **Right** spring-slammed rotated outcome stamp (`EXTRACTION COMPLETE` / `BATTERY EMPTY` / `DUEL RESULT`), 4-cell ledger (Undiscounted Score, Discounted Return `γ=0.97`, Turns/Gap, Cores/Battery), incident summary, and Replay/Retry/Setup/Home actions. |

### Recharts Color Language (`/train` & `/compare`)
- **DQN**: `#15803d` (Calibration Forest Green)
- **Q-Learning**: `#1d4ed8` (Blueprint Cobalt)
- **SARSA**: `#ff4f1a` (International Safety Orange)
- **Tooltip Container**: `2px solid` strong ink border, `2px` radius, `--surface` background, monospace `12px` text (theme-aware Day/Night).

---

## 8. Motion & Animation Choreography

Animations use `motion` (`motion/react` v12) for physics-driven state feedback and minimal CSS keyframes for repetitive hazard cues. Every animation conveys physical state rather than idle decoration:

| Element | File | Mechanism | Exact Parameters |
|---|---|---|---|
| Active Rail Bar | [AppShell.tsx](web/src/components/AppShell.tsx) | `motion.div` shared `layoutId` | `spring`, `stiffness: 520, damping: 38` |
| Mobile Nav Drawer | [AppShell.tsx](web/src/components/AppShell.tsx) | `AnimatePresence` slide | `x: -250 → 0`, `spring`, `stiffness: 420, damping: 36` |
| Route Stage Entry | [AppShell.tsx](web/src/components/AppShell.tsx) | `motion.main` keyed by `pathname` | `opacity: 0 → 1`, `y: 6 → 0`, `duration: 0.2s`, `easeOut` |
| Toast Notification | [AppShell.tsx](web/src/components/AppShell.tsx) | `AnimatePresence` drop-down | `opacity: 0 → 1`, `y: -12 → 0`, `duration: 0.16s` |
| Drone Cell Glide | [StationBoard.tsx](web/src/components/StationBoard.tsx) | `motion.div` `left`/`top` % | `spring`, `stiffness: 420, damping: 32, mass: 0.7` |
| Wall Bump Recoil | [StationBoard.tsx](web/src/components/StationBoard.tsx) | `motion.div` directional kick | Initial `±7px` along blocked axis → `0`, `spring`, `stiffness: 650, damping: 22` |
| Event Shockwave | [StationBoard.tsx](web/src/components/StationBoard.tsx) | `AnimatePresence` expanding ring | `scale: 0.55 → 1.55`, `opacity: 0.95 → 0`, `duration: 0.48s` (colored by Pulse / Recharge / Core A / Core B) |
| On-Chassis Battery | [StationBoard.tsx](web/src/components/StationBoard.tsx) | `motion.div` `width` % | `spring`, `stiffness: 320, damping: 28` |
| Uncollected Cores | [StationBoard.tsx](web/src/components/StationBoard.tsx) | `motion.div` idle float | `y: [0, -2.5, 0]`, `repeat: Infinity`, `2.4s` (A) / `2.6s` + `0.3s` delay (B) |
| Trajectory Path | [StationBoard.tsx](web/src/components/StationBoard.tsx) | `motion.polyline` `pathLength` | `0.75 → 1`, `opacity: 0.7 → 0.9`, `duration: 0.22s`, `easeOut` |
| Pulse Imminent Arc | [globals.css](web/src/app/globals.css) | CSS `@keyframes arc-warning` | `0.85s steps(2, end) infinite` border & inset glow |
| Bellman Q-Value Bars | [QValueInspector.tsx](web/src/components/QValueInspector.tsx) | `motion.div` `left`/`width` | `spring`, `stiffness: 360, damping: 30` |
| Modal Dialogs | [Modals.tsx](web/src/components/Modals.tsx) | `AnimatePresence` scale/rise | `y: 12 → 0`, `scale: 0.98 → 1`, `spring`, `stiffness: 420, damping: 32` |
| Outcome Rubber Stamp | [results/page.tsx](web/src/app/results/page.tsx) | `motion.div` stamp slam | `scale: 1.35 → 1`, `rotate: -6° → -1.5°`, `spring`, `stiffness: 460, damping: 24` |
| Keycap Tactile Press | [play/page.tsx](web/src/app/play/page.tsx), [challenge/page.tsx](web/src/app/challenge/page.tsx) | CSS `.is-pressed` (`130ms`) | `translate(2px, 2px)`, hard shadow collapses to `0px` |
| Home Directory List | [page.tsx](web/src/app/page.tsx) | `motion.div` stagger | `x: -6 → 0`, `opacity: 0 → 1`, `delay: idx * 0.03s`, `duration: 0.18s` |

---

## 9. Accessibility & Theme Persistence Architecture

Preferences are persisted in SQLite (`runs/gamemind.db`) and synced live onto `<html>` and `<MotionConfig>` via [GameMindContext.tsx](web/src/lib/GameMindContext.tsx):

```mermaid
sequenceDiagram
    participant User
    participant UI as AppShell / SettingsModal
    participant Ctx as GameMindContext
    participant Proxy as Next.js /api/[...path]
    participant API as FastAPI PATCH /api/settings
    participant DB as SQLite user_settings

    User->>UI: Click Day/Night FLIP or Accessibility Toggle
    UI->>Ctx: updateSettings({ color_mode | high_contrast | reduced_motion })
    Ctx->>Proxy: PATCH /api/settings
    Proxy->>API: Forward to GAMEMIND_API_URL
    API->>DB: Persist UserSettings row
    DB-->>API: Confirmed
    API-->>Ctx: Updated UserSettings JSON
    Ctx->>Ctx: Set document.documentElement data-theme / data-contrast / data-motion
    Ctx->>Ctx: Update <MotionConfig reducedMotion={reduced_motion ? "always" : "user"}>
```

- **Reduced Motion (`UC-13`)**: Enabling Reduced Motion simultaneously sets `<MotionConfig reducedMotion="always">` (suppressing all Framer Motion springs/transforms) and `data-motion="reduced"` on `<html>` (clamping all CSS transitions and `@keyframes` to `0.001ms`).
- **Keyboard Safety (`T18`)**: Play, Challenge, Tutorial, and Watch keyboard listeners ignore held-key repeats (`e.repeat`) and automatically suppress movement/playback hotkeys whenever focus is inside an `INPUT`, `TEXTAREA`, or `SELECT` element.
