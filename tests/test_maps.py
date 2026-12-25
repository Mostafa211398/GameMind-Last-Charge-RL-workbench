"""Automated test T07: random map generation, difficulty bounds, recharge requirement, and sealed exit."""

from __future__ import annotations

from pathlib import Path
import json

from gamemind.domain.generator import (
    PRESETS,
    deduplicate_layouts,
    generate_layout,
    get_fallback_layout,
    validate_layout_for_preset,
)
from gamemind.domain.rules import simulate_actions
from gamemind.domain.solver import requires_recharge, solve
from gamemind.domain.state import Layout, Outcome


def test_t07_map_validation_100_seeds_per_preset_and_sealed_exit() -> None:
    """T07: Test 100 seeds per preset + sealed exit; replay every accepted solver solution."""
    # 1. Enclosed exit must be rejected by solver & preset validator
    sealed = Layout(
        rows=(
            ".......",
            ".A...B.",
            ".....##",
            "S..C.#E",
            ".....##",
            ".......",
            ".......",
        ),
        layout_id="sealed-exit",
    )
    assert solve(sealed) is None
    for preset in PRESETS.values():
        ok, _, reason = validate_layout_for_preset(sealed, preset)
        assert not ok
        assert reason == "unreachable_required_tile"

    # 2. Verify all three fallbacks satisfy their preset rules
    for name, preset in PRESETS.items():
        fb = get_fallback_layout(name, seed=0)
        assert fb.is_fallback is True
        ok, min_t, _ = validate_layout_for_preset(fb, preset)
        assert ok, f"Fallback for {name} failed validation"
        assert min_t == fb.min_turns

    # 3. Validate 100 deterministic seeds per preset (Training, Standard, Expert)
    for preset_name, preset in PRESETS.items():
        accepted_count = 0
        fallback_count = 0
        total_rejections = 0

        for seed in range(1, 101):
            res = generate_layout(preset_name, seed)
            total_rejections += res.rejected_count
            sol = solve(res.layout, allow_recharge=True, verify=True)
            assert sol is not None
            _, _, outcome = simulate_actions(res.layout, sol)
            assert outcome is Outcome.WIN
            assert preset.min_turns <= len(sol) <= preset.max_turns

            if preset.require_recharge:
                assert requires_recharge(res.layout)
                assert solve(res.layout, allow_recharge=False, verify=False) is None

            if res.used_fallback:
                fallback_count += 1
                assert res.layout.is_fallback is True
            else:
                accepted_count += 1
                assert res.layout.is_fallback is False
                assert res.attempts >= 1

        assert accepted_count + fallback_count == 100
        # Determinism check: repeating seed 1 returns exact same board
        rep = generate_layout(preset_name, 1)
        first = generate_layout(preset_name, 1)
        assert rep.layout.rows == first.layout.rows
        assert rep.attempts == first.attempts


def test_deduplication_and_benchmark_manifest_integrity() -> None:
    relay = Layout.from_json_file(Path("maps/relay_station.json"))
    dup = Layout(rows=relay.rows, layout_id="relay-copy")
    unique = deduplicate_layouts([relay, dup])
    assert len(unique) == 1

    manifest_path = Path("maps/benchmark_manifest.json")
    if manifest_path.exists():
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        maps = [Layout.from_dict(m) for m in raw["maps"]]
        assert len(deduplicate_layouts(maps)) == len(maps)
        for m in maps:
            sol = solve(m)
            assert sol is not None
            assert len(sol) == m.min_turns
