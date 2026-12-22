"""Strict Pydantic v2 schemas for GoAssist 4-agent pipeline."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class MLPrediction(BaseModel):
    intent: Literal[
        "scene_node_creation",
        "physics_movement_script",
        "signals_and_ui",
        "debugging_error_fix",
        "architecture_question",
    ]
    confidence: float = Field(ge=0.0, le=1.0)
    complexity: Literal["low", "medium", "high"]
    inference_time_ms: float = Field(ge=0.0)
    model_name: str = "heuristic-fallback"
    probabilities: dict[str, float] = Field(default_factory=dict)


class RAGDocument(BaseModel):
    doc_id: str
    class_name: str
    section: str
    godot_version: str = "4.3"
    source_url: str
    content: str
    score: float = 0.0


class NodeSpec(BaseModel):
    parent_path: str = "."
    node_type: str
    node_name: str
    properties: dict[str, Any] = Field(default_factory=dict)


class SignalSpec(BaseModel):
    source_path: str
    signal_name: str
    target_path: str
    method_name: str


class PropertyUpdateSpec(BaseModel):
    node_path: str
    property_name: str
    value: Any


class ArchitecturePlan(BaseModel):
    goal: str
    intent: str
    create_nodes: list[NodeSpec] = Field(default_factory=list)
    modify_properties: list[PropertyUpdateSpec] = Field(default_factory=list)
    connect_signals: list[SignalSpec] = Field(default_factory=list)
    target_node_path: str = "."
    script_path: str = "res://scripts/generated.gd"
    godot4_apis: list[str] = Field(default_factory=list)
    step_plan: list[str] = Field(default_factory=list)
    requires_scene_mutation: bool = True
    requires_script: bool = True


class ToolCallRecord(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    success: bool
    duration_ms: float = 0.0
    summary: str = ""
    error: str = ""


class SceneBuildReport(BaseModel):
    created_nodes: list[str] = Field(default_factory=list)
    modified_properties: list[str] = Field(default_factory=list)
    connected_signals: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    tool_outputs: list[ToolCallRecord] = Field(default_factory=list)


class ScriptGenerationReport(BaseModel):
    script_path: str
    target_node_path: str
    script_content: str
    attached: bool = False
    explanation: str = ""
    cited_urls: list[str] = Field(default_factory=list)


class ReviewIssue(BaseModel):
    severity: Literal["error", "warning"]
    code: str
    line: int = 1
    message: str
    suggestion: str = ""


class ReviewVerdict(BaseModel):
    status: Literal["APPROVED", "NEEDS_REVISION", "UNCERTAIN"]
    confidence: float = Field(ge=0.0, le=1.0)
    route_target: Literal["none", "gdscript_coder", "scene_builder"] = "none"
    issues: list[ReviewIssue] = Field(default_factory=list)
    fix_instructions: str = ""
    godot3_regressions_found: int = 0
    scene_tree_verified: bool = False


class LLMUsage(BaseModel):
    backend: str = "mock"
    model: str = "mock-gdscript4"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0


class AgentTraceStep(BaseModel):
    agent_name: str
    role: str
    status: Literal["completed", "retrying", "warning", "failed"] = "completed"
    duration_ms: float = 0.0
    attempt: int = 1
    summary: str
    output_payload: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class GoAssistResponse(BaseModel):
    session_id: str
    sanitized_prompt: str
    ml_prediction: MLPrediction
    architecture_plan: ArchitecturePlan
    scene_build_report: SceneBuildReport
    generated_script: str = ""
    script_path: str = ""
    review_verdict: ReviewVerdict
    retry_count: int = 0
    rag_docs: list[RAGDocument] = Field(default_factory=list)
    scene_tree: dict[str, Any] = Field(default_factory=dict)
    mcp_tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    agent_trace: list[AgentTraceStep] = Field(default_factory=list)
    llm_usage: LLMUsage = Field(default_factory=LLMUsage)
    guardrail_warnings: list[str] = Field(default_factory=list)
    final_response: str
