"""Engine-agnostic Pydantic v2 schemas for GoAssist MCP tools."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class EngineStatus(BaseModel):
    status: Literal["ok", "disconnected", "error"]
    engine: str = "godot"
    engine_version: str = "4.3.0"
    protocol_version: str = "1.0"
    active_scene: str = ""
    has_edited_scene: bool = False
    host: str = "127.0.0.1"
    port: int = 6543
    mode: Literal["live", "mock", "offline"] = "mock"
    detail: str = ""


class SceneNodeInfo(BaseModel):
    name: str
    type: str
    path: str
    script: str = ""
    properties: dict[str, Any] = Field(default_factory=dict)
    children: list[SceneNodeInfo] = Field(default_factory=list)


SceneNodeInfo.model_rebuild()


class SceneTreeResponse(BaseModel):
    has_scene: bool = False
    scene_path: str = ""
    root: SceneNodeInfo | None = None


class CreateNodeResult(BaseModel):
    created: bool
    node_name: str
    node_type: str
    node_path: str
    owner_set: bool = True


class SetPropertyResult(BaseModel):
    updated: bool
    node_path: str
    property_name: str
    value: Any


class AttachScriptResult(BaseModel):
    attached: bool
    node_path: str
    script_path: str
    bytes_written: int


class ConnectSignalResult(BaseModel):
    connected: bool
    source_path: str
    signal_name: str
    target_path: str
    method_name: str
    flags: str = "CONNECT_PERSIST"


class ProjectFilesResult(BaseModel):
    files: list[str] = Field(default_factory=list)
    count: int = 0


class StaticCheckIssue(BaseModel):
    severity: Literal["error", "warning"]
    code: str
    line: int = 1
    message: str
    suggestion: str = ""


class StaticCheckResult(BaseModel):
    valid: bool
    script_path: str
    godot_cli_checked: bool = False
    errors: list[StaticCheckIssue] = Field(default_factory=list)
    warnings: list[StaticCheckIssue] = Field(default_factory=list)
    summary: str = ""
