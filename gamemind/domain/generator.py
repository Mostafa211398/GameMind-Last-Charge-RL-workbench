"""Seeded random map generator and difficulty validator for station-v1."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Iterable

from gamemind.domain.solver import all_required_reachable, solve
from gamemind.storage.naming import friendly_generated_map_name
from gamemind.domain.state import (
    ACTION_DELTAS,
    BOARD_HEIGHT,
    BOARD_WIDTH,
    HORIZON,
    RULESET_VERSION,
    Layout,
    compute_layout_hash,
)

GENERATOR_VERSION = "gen-v1"
START_POS = (0, 3)
EXIT_POS = (6, 3)
DEFAULT_MAX_ATTEMPTS = 100
_CARDINAL_DELTAS = ACTION_DELTAS[:4]


@dataclass(frozen=True)
class DifficultyPreset:
    """Acceptance and obstacle bounds for a difficulty tier."""

    name: str
    min_walls: int
    max_walls: int
    min_pulses: int
    max_pulses: int
    min_turns: int
    max_turns: int
    require_recharge: bool


PRESETS: dict[str, DifficultyPreset] = {
    "Training": DifficultyPreset(
        name="Training",
        min_walls=2,
        max_walls=5,
        min_pulses=0,
        max_pulses=1,
        min_turns=1,
        max_turns=10,
        require_recharge=False,
    ),
    "Standard": DifficultyPreset(
        name="Standard",
        min_walls=6,
        max_walls=10,
        min_pulses=1,
        max_pulses=3,
        min_turns=11,
        max_turns=18,
        require_recharge=False,
    ),
    "Expert": DifficultyPreset(
        name="Expert",
        min_walls=8,
        max_walls=13,
        min_pulses=2,
        max_pulses=4,
        min_turns=19,
        max_turns=28,
        require_recharge=True,
    ),
}

# Verified fallback maps (explicitly labeled is_fallback=True when returned).
_FALLBACK_ROWS: dict[str, tuple[str, ...]] = {
    "Training": (
        "#.....#",
        ".......",
        "..A....",
        "S..CB.E",
        ".......",
        ".P.....",
        "...#...",
    ),
    "Standard": (
        "..#....",
        ".A.#.B.",
        ".#.#.#.",
        "S..C..E",
        ".#.P.#.",
        "...#...",
        "....P..",
    ),
    "Expert": (
        "A..#...",
        ".###.#.",
        "....P..",
        "S.#C..E",
        ".##.###",
        "....P..",
        "...P.B.",
    ),
}


@dataclass(frozen=True)
class GenerationResult:
    """Outcome of a seeded random map generation request."""

    layout: Layout
    accepted: bool
    used_fallback: bool
    attempts: int
    rejected_count: int
    seed: int
    difficulty: str
    solution_length: int


def get_fallback_layout(difficulty: str, seed: int | None = None) -> Layout:
    """Return a tested fallback layout explicitly marked with is_fallback=True."""
    if difficulty not in PRESETS:
        raise ValueError(f"Unknown difficulty preset {difficulty!r}; choose from {list(PRESETS)}")
    rows = _FALLBACK_ROWS[difficulty]
    sol = solve(
        Layout(rows=rows, layout_id="fallback-check", difficulty=difficulty),
        allow_recharge=True,
        max_turns=HORIZON,
        verify=False,
    )
    if sol is None:
        raise RuntimeError(f"Fallback layout for {difficulty} is unexpectedly unsolvable")
    content_hash = compute_layout_hash(rows)
    return Layout(
        rows=rows,
        layout_id=f"fallback-{difficulty.lower()}-{content_hash[:8]}",
        name=friendly_generated_map_name(difficulty, seed, is_fallback=True),
        ruleset=RULESET_VERSION,
        difficulty=difficulty,
        seed=seed,
        generator_version=GENERATOR_VERSION,
        attempt_number=DEFAULT_MAX_ATTEMPTS,
        is_fallback=True,
        min_turns=len(sol),
        description=f"Verified fallback layout for {difficulty} difficulty.",
    )


def _has_free_neighbor(grid: list[list[str]], pos: tuple[int, int]) -> bool:
    x, y = pos
    for dx, dy in _CARDINAL_DELTAS:
        nx, ny = x + dx, y + dy
        if 0 <= nx < BOARD_WIDTH and 0 <= ny < BOARD_HEIGHT and grid[ny][nx] != "#":
            return True
    return False


def _build_random_candidate(rng: random.Random, preset: DifficultyPreset) -> tuple[str, ...]:
    grid = [["." for _ in range(BOARD_WIDTH)] for _ in range(BOARD_HEIGHT)]
    sx, sy = START_POS
    ex, ey = EXIT_POS
    grid[sy][sx] = "S"
    grid[ey][ex] = "E"

    free_cells = [
        (x, y)
        for y in range(BOARD_HEIGHT)
        for x in range(BOARD_WIDTH)
        if (x, y) not in (START_POS, EXIT_POS)
    ]
    rng.shuffle(free_cells)

    ax, ay = free_cells.pop()
    bx, by = free_cells.pop()
    cx, cy = free_cells.pop()
    grid[ay][ax] = "A"
    grid[by][bx] = "B"
    grid[cy][cx] = "C"

    wall_count = rng.randint(preset.min_walls, preset.max_walls)
    pulse_count = rng.randint(preset.min_pulses, preset.max_pulses)

    placed_walls = 0
    remaining: list[tuple[int, int]] = []
    for x, y in free_cells:
        if placed_walls < wall_count:
            grid[y][x] = "#"
            if _has_free_neighbor(grid, START_POS) and _has_free_neighbor(grid, EXIT_POS):
                placed_walls += 1
            else:
                grid[y][x] = "."
                remaining.append((x, y))
        else:
            remaining.append((x, y))

    for x, y in remaining[:pulse_count]:
        grid[y][x] = "P"

    return tuple("".join(row) for row in grid)


def _build_expert_guided_candidate(
    rng: random.Random, preset: DifficultyPreset
) -> tuple[str, ...]:
    """Structured candidate generator for Expert maps after naive random rejects.

    Places A and B in separated wings (top/bottom or far corners) and C centrally
    with corridor-forming walls, while leaving full verification strictly to the
    same BFS and no-charger checks.
    """
    grid = [["." for _ in range(BOARD_WIDTH)] for _ in range(BOARD_HEIGHT)]
    sx, sy = START_POS
    ex, ey = EXIT_POS
    grid[sy][sx] = "S"
    grid[ey][ex] = "E"

    # Place A in upper band, B in lower band (or vice versa) far from S and E.
    upper_targets = [(0, 0), (1, 0), (5, 0), (6, 0), (0, 1), (6, 1)]
    lower_targets = [(0, 6), (1, 6), (5, 6), (6, 6), (0, 5), (6, 5)]
    if rng.random() < 0.5:
        a_pos = rng.choice(upper_targets)
        b_pos = rng.choice(lower_targets)
    else:
        a_pos = rng.choice(lower_targets)
        b_pos = rng.choice(upper_targets)

    # Central charger band so S -> core -> C -> core -> C -> E is feasible within 10 charge legs.
    charger_candidates = [(2, 3), (3, 3), (4, 3), (3, 2), (3, 4), (2, 2), (2, 4)]
    c_pos = rng.choice([p for p in charger_candidates if p not in (a_pos, b_pos)])

    grid[a_pos[1]][a_pos[0]] = "A"
    grid[b_pos[1]][b_pos[0]] = "B"
    grid[c_pos[1]][c_pos[0]] = "C"

    # Encourage horizontal barrier walls on rows 1, 2, 4, 5 to create longer detours.
    barrier_pool = [
        (x, y)
        for y in (1, 2, 4, 5)
        for x in range(1, BOARD_WIDTH - 1)
        if grid[y][x] == "."
    ]
    other_pool = [
        (x, y)
        for y in range(BOARD_HEIGHT)
        for x in range(BOARD_WIDTH)
        if grid[y][x] == "." and (x, y) not in barrier_pool
    ]
    rng.shuffle(barrier_pool)
    rng.shuffle(other_pool)
    wall_candidates = barrier_pool + other_pool

    wall_count = rng.randint(preset.min_walls, preset.max_walls)
    pulse_count = rng.randint(preset.min_pulses, preset.max_pulses)

    placed_walls = 0
    remaining: list[tuple[int, int]] = []
    for x, y in wall_candidates:
        if placed_walls < wall_count:
            grid[y][x] = "#"
            if _has_free_neighbor(grid, START_POS) and _has_free_neighbor(grid, EXIT_POS):
                placed_walls += 1
            else:
                grid[y][x] = "."
                remaining.append((x, y))
        else:
            remaining.append((x, y))

    rng.shuffle(remaining)
    for x, y in remaining[:pulse_count]:
        grid[y][x] = "P"

    return tuple("".join(row) for row in grid)


def validate_layout_for_preset(
    layout: Layout,
    preset: DifficultyPreset,
) -> tuple[bool, int | None, str]:
    """Validate a layout strictly against preset rules without relaxing constraints."""
    if not all_required_reachable(layout):
        return False, None, "unreachable_required_tile"

    sol = solve(layout, allow_recharge=True, max_turns=preset.max_turns, verify=False)
    if sol is None:
        return False, None, "unsolvable_within_max_turns"

    min_turns = len(sol)
    if min_turns < preset.min_turns:
        return False, min_turns, "too_short_for_preset"

    if preset.require_recharge:
        no_charge_sol = solve(
            layout,
            allow_recharge=False,
            max_turns=HORIZON,
            verify=False,
        )
        if no_charge_sol is not None:
            return False, min_turns, "solvable_without_recharge"

    return True, min_turns, "accepted"


def generate_layout(
    difficulty: str,
    seed: int,
    *,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> GenerationResult:
    """Generate and validate a deterministic random map for the requested preset."""
    if difficulty not in PRESETS:
        raise ValueError(f"Unknown difficulty preset {difficulty!r}; choose from {list(PRESETS)}")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"Seed must be an integer, got {seed!r}")
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")

    preset = PRESETS[difficulty]
    rng = random.Random(seed)
    rejected = 0

    for attempt in range(1, max_attempts + 1):
        if difficulty == "Expert" and attempt > max_attempts // 2:
            rows = _build_expert_guided_candidate(rng, preset)
        else:
            rows = _build_random_candidate(rng, preset)

        candidate = Layout(
            rows=rows,
            layout_id=f"cand-{attempt}",
            difficulty=difficulty,
            seed=seed,
            generator_version=GENERATOR_VERSION,
            attempt_number=attempt,
        )
        ok, min_turns, _reason = validate_layout_for_preset(candidate, preset)
        if ok and min_turns is not None:
            content_hash = compute_layout_hash(rows)
            accepted_layout = Layout(
                rows=rows,
                layout_id=f"{difficulty.lower()}-s{seed}-{content_hash[:8]}",
                name=friendly_generated_map_name(difficulty, seed, is_fallback=False),
                ruleset=RULESET_VERSION,
                difficulty=difficulty,
                seed=seed,
                generator_version=GENERATOR_VERSION,
                attempt_number=attempt,
                is_fallback=False,
                min_turns=min_turns,
                description=(
                    f"Validated {difficulty} map (seed {seed}, attempt {attempt}, "
                    f"min turns {min_turns})."
                ),
            )
            return GenerationResult(
                layout=accepted_layout,
                accepted=True,
                used_fallback=False,
                attempts=attempt,
                rejected_count=rejected,
                seed=seed,
                difficulty=difficulty,
                solution_length=min_turns,
            )
        rejected += 1

    fallback = get_fallback_layout(difficulty, seed=seed)
    return GenerationResult(
        layout=fallback,
        accepted=False,
        used_fallback=True,
        attempts=max_attempts,
        rejected_count=rejected,
        seed=seed,
        difficulty=difficulty,
        solution_length=fallback.min_turns or 0,
    )


def deduplicate_layouts(layouts: Iterable[Layout]) -> list[Layout]:
    """Deduplicate layouts by exact 7x7 board content hash while preserving order."""
    seen: set[str] = set()
    unique: list[Layout] = []
    for layout in layouts:
        h = layout.content_hash
        if h not in seen:
            seen.add(h)
            unique.append(layout)
    return unique
