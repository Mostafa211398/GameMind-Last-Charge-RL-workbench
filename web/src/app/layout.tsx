import type { Metadata } from "next";
import "@fontsource/barlow-condensed/600.css";
import "@fontsource/barlow-condensed/700.css";
import "@fontsource/barlow-condensed/800.css";
import "@fontsource/ibm-plex-sans/400.css";
import "@fontsource/ibm-plex-sans/500.css";
import "@fontsource/ibm-plex-sans/600.css";
import "@fontsource/ibm-plex-sans/700.css";
import "@fontsource/ibm-plex-mono/400.css";
import "@fontsource/ibm-plex-mono/500.css";
import "@fontsource/ibm-plex-mono/600.css";
import "@fontsource/ibm-plex-mono/700.css";
import "./globals.css";
import { GameMindProvider } from "@/lib/GameMindContext";
import { AppShell } from "@/components/AppShell";

export const metadata: Metadata = {
  title: "GAMEMIND — LAST CHARGE · Field Manual & RL Workbench",
  description:
    "Industrial Blueprint reinforcement learning game, Q-value schematic inspector, human vs AI duel arena, and reproducible benchmark workbench.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" data-theme="day" data-contrast="standard" data-motion="full">
      <body className="draft-grid antialiased">
        <GameMindProvider>
          <AppShell>{children}</AppShell>
        </GameMindProvider>
      </body>
    </html>
  );
}
