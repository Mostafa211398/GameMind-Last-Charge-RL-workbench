"""BFS-verified 8-Sector Campaign Ladder and 3-Star Engineering Medal calculation for station-v1."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from gamemind.domain.state import RULESET_VERSION, Layout


@dataclass(frozen=True)
class CampaignSector:
    """One handcrafted campaign mission with verified par turns and tactical briefing."""

    sector_number: int
    code: str
    layout: Layout
    briefing: str
    requires_recharge: bool


def compute_star_rating(
    *,
    won: bool,
    turns_used: int,
    min_turns: int | None,
    pulse_hits: int,
    bumps: int,
) -> int:
    """Compute canonical 0..3 star engineering medal rating for a Play sortie.

    - 1 Star: Mission extracted (won).
    - 2 Stars: Clean extraction (0 pulse hits AND 0 wall bumps).
    - 3 Stars: Clean extraction AND matched/beat exact BFS par turns.
    """
    if not won:
        return 0
    stars = 1
    if pulse_hits == 0 and bumps == 0:
        stars = 2
        if min_turns is not None and turns_used <= min_turns:
            stars = 3
    return stars


CAMPAIGN_SECTORS: tuple[CampaignSector, ...] = (
    CampaignSector(
        sector_number=1,
        code="S01",
        layout=Layout(
            rows=(
                ".P.....",
                ".C.....",
                ".#.....",
                "S..#..E",
                "..B....",
                ".#A....",
                "...#...",
            ),
            layout_id="training-s101-555e6edf",
            name="S01 · Starter Deck",
            ruleset=RULESET_VERSION,
            difficulty="Training",
            seed=101,
            generator_version="gen-v1",
            attempt_number=3,
            is_fallback=False,
            min_turns=10,
            description="Open southern bay warm-up. Collect B & A and exit on a single 10-unit battery.",
        ),
        briefing="Warm-up sortie: plan a clean southern sweep through B and A to reach Exit E in 10 turns without recharging.",
        requires_recharge=False,
    ),
    CampaignSector(
        sector_number=2,
        code="S02",
        layout=Layout(
            rows=(
                ".....#.",
                ".##....",
                "...#...",
                "S.#.A.E",
                "....C..",
                ".....P#",
                ".B.....",
            ),
            layout_id="standard-s202-d80ccd95",
            name="S02 · Split Corridor",
            ruleset=RULESET_VERSION,
            difficulty="Standard",
            seed=202,
            generator_version="gen-v1",
            attempt_number=1,
            is_fallback=False,
            min_turns=12,
            description="Split corridors with a southern core and central charger. Visit B then recharge via C to A & E.",
        ),
        briefing="Core B sits deep southwest while Core A guards the eastern exit. Route through Charger C cleanly to finish in 12 turns.",
        requires_recharge=True,
    ),
    CampaignSector(
        sector_number=3,
        code="S03",
        layout=Layout(
            rows=(
                "...#...",
                ".A.P.B.",
                "#.#.#.#",
                "S..C..E",
                ".#...#.",
                "...P...",
                "..#.#..",
            ),
            layout_id="relay-station",
            name="S03 · Relay Station",
            ruleset=RULESET_VERSION,
            difficulty="Standard",
            seed=None,
            generator_version="builtin-v1",
            attempt_number=0,
            is_fallback=False,
            min_turns=14,
            description="Signature station-v1 puzzle: the direct northern shortcut dies on Core B; detour through Charger C.",
        ),
        briefing="Iconic puzzle: avoid the turn-5 northern pulse trap after Core A, dip into Charger C, then claim Core B and Exit E in 14 turns.",
        requires_recharge=True,
    ),
    CampaignSector(
        sector_number=4,
        code="S04",
        layout=Layout(
            rows=(
                "..#..#.",
                ".A#..B.",
                "..P..#.",
                "S.#C..E",
                "..P..#.",
                ".#...#.",
                ".......",
            ),
            layout_id="sector-04-pulse-chokepoint",
            name="S04 · Pulse Chokepoint",
            ruleset=RULESET_VERSION,
            difficulty="Standard",
            seed=None,
            generator_version="campaign-v1",
            attempt_number=0,
            is_fallback=False,
            min_turns=14,
            description="Dual pulse floors guard the central corridor. Time your crossings and top off at Charger C.",
        ),
        briefing="Recharge mandatory: thread between twin vertical pulse tiles P, refuel at C, and extract cleanly without taking an arc.",
        requires_recharge=True,
    ),
    CampaignSector(
        sector_number=5,
        code="S05",
        layout=Layout(
            rows=(
                ".A.#..#",
                ".#.#.P.",
                ".#.P.#.",
                "S..C..E",
                ".#.P.#.",
                ".P.#.#.",
                "#..#.B.",
            ),
            layout_id="sector-05-twin-wing",
            name="S05 · Twin Wing Detour",
            ruleset=RULESET_VERSION,
            difficulty="Standard",
            seed=None,
            generator_version="campaign-v1",
            attempt_number=0,
            is_fallback=False,
            min_turns=18,
            description="Cores A and B sit in opposite corners behind staggered pulse gates.",
        ),
        briefing="Long diagonal wings separated by 4 pulse floors. Time both legs around Charger C to hit the 18-turn zero-pulse par.",
        requires_recharge=True,
    ),
    CampaignSector(
        sector_number=6,
        code="S06",
        layout=Layout(
            rows=(
                "......#",
                "A.##..C",
                ".P#.P#P",
                "S.#.#.E",
                "...B...",
                ".......",
                "..#....",
            ),
            layout_id="expert-s303-69a7680e",
            name="S06 · Vault Gauntlet",
            ruleset=RULESET_VERSION,
            difficulty="Expert",
            seed=303,
            generator_version="gen-v1",
            attempt_number=34,
            is_fallback=False,
            min_turns=20,
            description="Expert benchmark vault: three pulse choke tiles and an isolated northeast charger bay.",
        ),
        briefing="First Expert sector: navigate the triple-pulse barrier to reach Charger C in the far northeast corner before extracting.",
        requires_recharge=True,
    ),
    CampaignSector(
        sector_number=7,
        code="S07",
        layout=Layout(
            rows=(
                "A....#.",
                ".###.#.",
                "...P...",
                "S.#C#.E",
                "...P...",
                ".#.###.",
                ".#....B",
            ),
            layout_id="sector-07-capacitor-spine",
            name="S07 · Capacitor Spine",
            ruleset=RULESET_VERSION,
            difficulty="Expert",
            seed=None,
            generator_version="campaign-v1",
            attempt_number=0,
            is_fallback=False,
            min_turns=20,
            description="Symmetrical dual-wing lock with Charger C sealed inside twin vertical bulkheads.",
        ),
        briefing="Charger C can only be entered vertically through pulse-guarded portals. Use Wait wisely to avoid bumps and pulses.",
        requires_recharge=True,
    ),
    CampaignSector(
        sector_number=8,
        code="S08",
        layout=Layout(
            rows=(
                ".A.#..#",
                "##.#...",
                "...P.##",
                "S..C..E",
                "##.P...",
                "...#.##",
                "#..#.B.",
            ),
            layout_id="sector-08-core-reactor",
            name="S08 · Core Reactor",
            ruleset=RULESET_VERSION,
            difficulty="Expert",
            seed=None,
            generator_version="campaign-v1",
            attempt_number=0,
            is_fallback=False,
            min_turns=26,
            description="Grand Finale: 26-turn deep reactor maze requiring disciplined multi-leg recharging and pulse timing.",
        ),
        briefing="Grand Finale (26T par, 32T deadline): only 6 spare turns. Master Wait timing and multiple Charger C passes for 3 stars.",
        requires_recharge=True,
    ),
)

CAMPAIGN_BY_ID: dict[str, CampaignSector] = {s.layout.layout_id: s for s in CAMPAIGN_SECTORS}


def get_next_campaign_sector(layout_id: str) -> CampaignSector | None:
    """Return the next sector in S01..S08 after `layout_id`, or None if final/non-campaign."""
    cur = CAMPAIGN_BY_ID.get(layout_id)
    if cur is None or cur.sector_number >= len(CAMPAIGN_SECTORS):
        return None
    return CAMPAIGN_SECTORS[cur.sector_number]


def serialize_campaign_sector(
    sector: CampaignSector,
    record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rec = record or {}
    return {
        "sector_number": sector.sector_number,
        "code": sector.code,
        "layout": sector.layout.to_dict(),
        "briefing": sector.briefing,
        "requires_recharge": sector.requires_recharge,
        "best_stars": int(rec.get("best_stars", 0)),
        "best_turns": rec.get("best_turns"),
        "best_score": rec.get("best_score"),
        "wins": int(rec.get("wins", 0)),
        "attempts": int(rec.get("attempts", 0)),
    }
