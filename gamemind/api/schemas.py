"""Pydantic request schemas for the local GameMind HTTP/WebSocket API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class SettingsPatchRequest(BaseModel):
    reduced_motion: bool | None = None
    high_contrast: bool | None = None
    show_control_hints: bool | None = None
    sound_enabled: bool | None = None
    color_mode: Literal["day", "night"] | None = None
    last_mission_id: str | None = None
    default_device: Literal["cpu", "cuda"] | None = None


class MapSelectRequest(BaseModel):
    layout_id: str


class MapGenerateRequest(BaseModel):
    difficulty: Literal["Training", "Standard", "Expert"] = "Standard"
    seed: str | int = 42


class MapValidateRequest(BaseModel):
    rows: list[str]


class CustomMapSaveRequest(BaseModel):
    name: str
    rows: list[str]
    description: str = ""
    select: bool = True


class PlayStartRequest(BaseModel):
    practice_mode: bool = False
    layout_id: str | None = None
    fog_of_war: bool = False
    ghost_mode: Literal["none", "bfs", "ai"] = "none"


class GauntletStartRequest(BaseModel):
    seed: int | None = None
    fog_of_war: bool = False
    ghost_mode: Literal["none", "bfs", "ai"] = "none"


class ActionStepRequest(BaseModel):
    action: Any


class PauseRequest(BaseModel):
    paused: bool | None = None


class ChallengeStartRequest(BaseModel):
    artifact_id: str | None = None
    practice: bool = False


class AiDuelStartRequest(BaseModel):
    left_id: str
    right_id: str
    layout_id: str | None = None


class HeatmapRequest(BaseModel):
    artifact_id: str | None = None
    layout_id: str | None = None
    battery: int = Field(..., ge=0, le=10)
    core_mask: int = Field(..., ge=0, le=3)
    turns_used: int = Field(..., ge=0, le=32)
    mode: Literal["best", "action"] = "best"
    selected_action: int | None = Field(default=None, ge=0, le=4)


class WatchEvaluateRequest(BaseModel):
    artifact_id: str | None = None
    layout_id: str | None = None


class TrainStartRequest(BaseModel):
    algorithm: Literal["q_learning", "sarsa", "dqn"] = "q_learning"
    environment_steps: int = 150000
    seed: int = 11
    alpha: float = 0.2
    dqn_learning_rate: float = 0.0005
    gamma: float = 0.97
    device: Literal["cpu", "cuda"] = "cpu"
    speed_mode: Literal["slow", "1x", "5x", "max"] = "max"
    resume_artifact: str | None = None
    layout_id: str | None = None


class TrainCommandRequest(BaseModel):
    cmd: Literal["pause", "resume", "set_speed", "save", "stop"]
    speed_mode: Literal["slow", "1x", "5x", "max"] | None = None
    kind: Literal["checkpoint", "inference"] = "checkpoint"
    label: str | None = None


class ModelPatchRequest(BaseModel):
    display_label: str | None = None
    pinned: bool | None = None


class ExportRequest(BaseModel):
    protocol_id: str | None = None
    output_dir: str | None = None
