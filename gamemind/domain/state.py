"""Core immutable state, layout, action, and outcome definitions for station-v1."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
import hashlib
import json
from pathlib import Path
from typing import Any

RULESET_VERSION = "station-v1"
BOARD_WIDTH = 7
BOARD_HEIGHT = 7
MAX_BATTERY = 10
HORIZON = 32
PULSE_PERIOD = 3
PULSE_REMAINDER = 2  # Active on turns 2, 5, 8, 11, ..., 32
PULSE_DAMAGE = 3

CORE_A_BIT = 1
CORE_B_BIT = 2
ALL_CORES_MASK = CORE_A_BIT | CORE_B_BIT

VALID_TILES = frozenset({".", "#", "S", "E", "A", "B", "C", "P"})
REQUIRED_UNIQUE_TILES = ("S", "E", "A", "B", "C")


class Action(IntEnum):
    """Fixed five-action space for station-v1."""

    NORTH = 0
    EAST = 1
    SOUTH = 2
    WEST = 3
    WAIT = 4

    @property
    def label(self) -> str:
        return ACTION_LABELS[self.value]

    @property
    def short(self) -> str:
        return ACTION_LETTERS[self.value]

    @property
    def delta(self) -> tuple[int, int]:
        return ACTION_DELTAS[self.value]


ACTION_ORDER: tuple[int, ...] = (0, 1, 2, 3, 4)
ACTION_LABELS: tuple[str, ...] = ("North", "East", "South", "West", "Wait")
ACTION_LETTERS: str = "NESW."
ACTION_DELTAS: tuple[tuple[int, int], ...] = (
    (0, -1),  # North
    (1, 0),   # East
    (0, 1),   # South
    (-1, 0),  # West
    (0, 0),   # Wait
)


def action_from_letter(letter: str) -> Action:
    """Convert single compass character ('N', 'E', 'S', 'W', '.') to Action."""
    idx = ACTION_LETTERS.find(letter)
    if idx == -1:
        raise ValueError(f"Unknown action letter: {letter!r}")
    return Action(idx)


class Outcome(str, Enum):
    """Mission status after a transition."""

    ONGOING = "ongoing"
    WIN = "win"
    BATTERY_EMPTY = "battery_empty"
    DEADLINE_EXPIRED = "deadline_expired"

    @property
    def is_terminal(self) -> bool:
        return self is not Outcome.ONGOING

    @property
    def display_name(self) -> str:
        return {
            Outcome.ONGOING: "In Progress",
            Outcome.WIN: "Extraction Complete",
            Outcome.BATTERY_EMPTY: "Battery Depleted",
            Outcome.DEADLINE_EXPIRED: "Deadline Expired",
        }[self]


class EventKind(str, Enum):
    """Ordered transition events recorded for explanations and traces."""

    STEP_COST = "step_cost"
    MOVE = "move"
    WAIT = "wait"
    BUMP = "bump"
    PULSE_HIT = "pulse_hit"
    RECHARGE = "recharge"
    PICKUP_A = "pickup_a"
    PICKUP_B = "pickup_b"
    LOCKED_EXIT = "locked_exit"
    EXTRACT_WIN = "extract_win"
    BATTERY_FAILURE = "battery_failure"
    DEADLINE_FAILURE = "deadline_failure"


@dataclass(frozen=True, slots=True)
class StepEvent:
    """Single atomic consequence inside a transition."""

    kind: EventKind
    reward_tenths: int
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "reward_tenths": self.reward_tenths,
            "reward": self.reward_tenths / 10.0,
            "message": self.message,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StepEvent":
        return cls(
            kind=EventKind(data["kind"]),
            reward_tenths=int(data["reward_tenths"]),
            message=str(data["message"]),
        )


def compute_layout_hash(rows: tuple[str, ...]) -> str:
    """Deterministic short content hash of a 7x7 board."""
    payload = "\n".join(rows).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


@dataclass(frozen=True)
class Layout:
    """Immutable 7x7 station map with verified required tiles and metadata."""

    rows: tuple[str, ...]
    layout_id: str
    name: str = "Station Layout"
    ruleset: str = RULESET_VERSION
    difficulty: str = "Standard"
    seed: int | None = None
    generator_version: str = "manual"
    attempt_number: int = 0
    is_fallback: bool = False
    min_turns: int | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if self.ruleset != RULESET_VERSION:
            raise ValueError(
                f"Unsupported ruleset {self.ruleset!r}; expected {RULESET_VERSION!r}"
            )
        if len(self.rows) != BOARD_HEIGHT:
            raise ValueError(f"Layout must have {BOARD_HEIGHT} rows, got {len(self.rows)}")
        counts: dict[str, int] = {tile: 0 for tile in REQUIRED_UNIQUE_TILES}
        for y, row in enumerate(self.rows):
            if len(row) != BOARD_WIDTH:
                raise ValueError(
                    f"Row {y} must have {BOARD_WIDTH} columns, got {len(row)}"
                )
            for x, ch in enumerate(row):
                if ch not in VALID_TILES:
                    raise ValueError(f"Invalid tile {ch!r} at ({x}, {y})")
                if ch in counts:
                    counts[ch] += 1
        for tile, count in counts.items():
            if count != 1:
                raise ValueError(f"Layout must contain exactly one {tile!r}, found {count}")

    @property
    def width(self) -> int:
        return BOARD_WIDTH

    @property
    def height(self) -> int:
        return BOARD_HEIGHT

    @property
    def content_hash(self) -> str:
        return compute_layout_hash(self.rows)

    def tile_at(self, x: int, y: int) -> str:
        return self.rows[y][x]

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < BOARD_WIDTH and 0 <= y < BOARD_HEIGHT

    def is_walkable(self, x: int, y: int) -> bool:
        return self.in_bounds(x, y) and self.rows[y][x] != "#"

    def find_tile(self, symbol: str) -> tuple[int, int]:
        for y, row in enumerate(self.rows):
            x = row.find(symbol)
            if x != -1:
                return (x, y)
        raise ValueError(f"Tile {symbol!r} not found in layout")

    @property
    def start_pos(self) -> tuple[int, int]:
        return self.find_tile("S")

    @property
    def exit_pos(self) -> tuple[int, int]:
        return self.find_tile("E")

    @property
    def core_a_pos(self) -> tuple[int, int]:
        return self.find_tile("A")

    @property
    def core_b_pos(self) -> tuple[int, int]:
        return self.find_tile("B")

    @property
    def charger_pos(self) -> tuple[int, int]:
        return self.find_tile("C")

    @property
    def pulse_positions(self) -> tuple[tuple[int, int], ...]:
        positions: list[tuple[int, int]] = []
        for y, row in enumerate(self.rows):
            for x, ch in enumerate(row):
                if ch == "P":
                    positions.append((x, y))
        return tuple(positions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layout_id": self.layout_id,
            "name": self.name,
            "ruleset": self.ruleset,
            "difficulty": self.difficulty,
            "seed": self.seed,
            "generator_version": self.generator_version,
            "attempt_number": self.attempt_number,
            "is_fallback": self.is_fallback,
            "min_turns": self.min_turns,
            "description": self.description,
            "content_hash": self.content_hash,
            "rows": list(self.rows),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Layout":
        rows = tuple(str(r) for r in data["rows"])
        layout_id = str(data.get("layout_id") or f"map-{compute_layout_hash(rows)}")
        return cls(
            rows=rows,
            layout_id=layout_id,
            name=str(data.get("name", layout_id)),
            ruleset=str(data.get("ruleset", RULESET_VERSION)),
            difficulty=str(data.get("difficulty", "Standard")),
            seed=data.get("seed"),
            generator_version=str(data.get("generator_version", "manual")),
            attempt_number=int(data.get("attempt_number", 0)),
            is_fallback=bool(data.get("is_fallback", False)),
            min_turns=int(data["min_turns"]) if data.get("min_turns") is not None else None,
            description=str(data.get("description", "")),
        )

    @classmethod
    def from_json_file(cls, path: str | Path) -> "Layout":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    def to_json_file(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


@dataclass(frozen=True, slots=True)
class State:
    """Markov decision state for station-v1: (x, y, battery, core_mask, turns_used)."""

    x: int
    y: int
    battery: int
    core_mask: int
    turns_used: int

    def as_tuple(self) -> tuple[int, int, int, int, int]:
        return (self.x, self.y, self.battery, self.core_mask, self.turns_used)

    @property
    def has_a(self) -> bool:
        return bool(self.core_mask & CORE_A_BIT)

    @property
    def has_b(self) -> bool:
        return bool(self.core_mask & CORE_B_BIT)

    @property
    def has_all_cores(self) -> bool:
        return self.core_mask == ALL_CORES_MASK

    @property
    def cores_collected(self) -> int:
        return int(self.has_a) + int(self.has_b)

    @property
    def turns_remaining(self) -> int:
        return max(0, HORIZON - self.turns_used)

    @property
    def next_pulse_phase(self) -> int:
        """Phase of the upcoming turn (0, 1, or 2; 2 means pulse fires next turn)."""
        return (self.turns_used + 1) % PULSE_PERIOD

    @property
    def pulse_fires_next_turn(self) -> bool:
        return self.next_pulse_phase == PULSE_REMAINDER

    @property
    def turns_until_pulse(self) -> int:
        """Number of turns until the next pulse fires (1 means fires on the next action)."""
        rem = (PULSE_REMAINDER - self.turns_used) % PULSE_PERIOD
        return PULSE_PERIOD if rem == 0 else rem

    def to_dict(self) -> dict[str, int]:
        return {
            "x": self.x,
            "y": self.y,
            "battery": self.battery,
            "core_mask": self.core_mask,
            "turns_used": self.turns_used,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "State":
        return cls(
            x=int(data["x"]),
            y=int(data["y"]),
            battery=int(data["battery"]),
            core_mask=int(data["core_mask"]),
            turns_used=int(data["turns_used"]),
        )


@dataclass(frozen=True)
class StepResult:
    """Immutable result returned by the authoritative transition function."""

    prev_state: State
    action: Action
    next_state: State
    reward_tenths: int
    outcome: Outcome
    events: tuple[StepEvent, ...]
    bumped: bool = False
    pulse_hit: bool = False
    recharged: bool = False
    picked_core: str | None = None

    @property
    def reward(self) -> float:
        return self.reward_tenths / 10.0

    @property
    def terminated(self) -> bool:
        return self.outcome.is_terminal

    def to_dict(self) -> dict[str, Any]:
        return {
            "prev_state": self.prev_state.to_dict(),
            "action": int(self.action),
            "action_label": self.action.label,
            "next_state": self.next_state.to_dict(),
            "reward_tenths": self.reward_tenths,
            "reward": self.reward,
            "outcome": self.outcome.value,
            "events": [ev.to_dict() for ev in self.events],
            "bumped": self.bumped,
            "pulse_hit": self.pulse_hit,
            "recharged": self.recharged,
            "picked_core": self.picked_core,
        }
