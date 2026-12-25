"""4-Agent LangGraph Orchestrator for GoAssist."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from agents.guardrails import validate_and_sanitize_input, validate_output
from agents.llm_client import LLMClient
from agents.memory import SessionMemoryStore
from agents.schemas import (
    AgentTraceStep,
    ArchitecturePlan,
    GoAssistResponse,
    LLMUsage,
    MLPrediction,
    RAGDocument,
    ReviewIssue,
    ReviewVerdict,
    SceneBuildReport,
    ScriptGenerationReport,
    ToolCallRecord,
)
from mcp_server.server import GoAssistMCPToolbox


class GoAssistState(TypedDict, total=False):
    session_id: str
    user_prompt: str
    sanitized_prompt: str
    ml_prediction: dict[str, Any]
    scene_tree: dict[str, Any]
    rag_docs: list[dict[str, Any]]
    architecture_plan: dict[str, Any]
    scene_actions_log: list[dict[str, Any]]
    scene_build_report: dict[str, Any]
    generated_script: str
    script_path: str
    script_explanation: str
    cited_urls: list[str]
    review_verdict: dict[str, Any]
    retry_count: int
    max_retries: int
    agent_trace: list[dict[str, Any]]
    llm_usage: dict[str, Any]
    guardrail_warnings: list[str]
    final_response: str


def _heuristic_ml_predict(prompt: str) -> MLPrediction:
    """Deterministic <1ms fallback classifier used before Milestone 4 model artifacts are trained."""
    t0 = time.perf_counter()
    low = prompt.lower()
    if any(k in low for k in ("error", "fix", "debug", "bug", "yield", "erreur", "corrig", "crash")):
        intent = "debugging_error_fix"
        complexity = "medium"
    elif any(k in low for k in ("signal", "button", "ui", "hud", "label", "bouton", "interface")):
        intent = "signals_and_ui"
        complexity = "medium"
    elif any(k in low for k in ("why", "how", "best practice", "explain", "architecture", "pourquoi", "comment")):
        intent = "architecture_question"
        complexity = "low"
    elif any(k in low for k in ("move", "wasd", "velocity", "jump", "characterbody", "physics", "déplacement")):
        intent = "physics_movement_script"
        complexity = "medium"
    else:
        intent = "scene_node_creation"
        complexity = "low"
    elapsed = max(0.05, (time.perf_counter() - t0) * 1000.0)
    return MLPrediction(
        intent=intent,  # type: ignore[arg-type]
        confidence=0.82,
        complexity=complexity,  # type: ignore[arg-type]
        inference_time_ms=round(elapsed, 3),
        model_name="heuristic-pre-ml",
        probabilities={intent: 0.82},
    )


def _accumulate_usage(prev: dict[str, Any] | None, add: LLMUsage) -> dict[str, Any]:
    base = LLMUsage.model_validate(prev) if prev else LLMUsage(backend=add.backend, model=add.model)
    merged = LLMUsage(
        backend=add.backend,
        model=add.model,
        prompt_tokens=base.prompt_tokens + add.prompt_tokens,
        completion_tokens=base.completion_tokens + add.completion_tokens,
        total_tokens=base.total_tokens + add.total_tokens,
        latency_ms=round(base.latency_ms + add.latency_ms, 2),
    )
    return merged.model_dump()


def _node_exists_in_tree(tree: dict[str, Any], target_path: str) -> bool:
    if not tree.get("has_scene") or not tree.get("root"):
        return False
    if target_path in ("", "."):
        return True
    clean = target_path[2:] if target_path.startswith("./") else target_path

    def _walk(node: dict[str, Any]) -> bool:
        if node.get("path") == clean or node.get("name") == clean:
            return True
        return any(_walk(child) for child in node.get("children", []))

    return _walk(tree["root"])


def _extract_scene_node_types(scene_dict: dict[str, Any]) -> list[str]:
    """Collect unique Godot node class types present in the current SceneTree."""
    types: list[str] = []
    seen: set[str] = set()

    def _walk(node: dict[str, Any] | None) -> None:
        if not isinstance(node, dict):
            return
        nt = str(node.get("type") or "").strip()
        if nt and nt not in seen:
            seen.add(nt)
            types.append(nt)
        for child in node.get("children", []):
            _walk(child)

    _walk(scene_dict.get("root"))
    return types


_NODE_TYPE_ALIASES: dict[str, str] = {
    "Character2D": "CharacterBody2D",
    "Character3D": "CharacterBody3D",
    "KinematicBody2D": "CharacterBody2D",
    "KinematicBody3D": "CharacterBody3D",
    "Rigid2D": "RigidBody2D",
    "Rigid3D": "RigidBody3D",
    "Static2D": "StaticBody2D",
    "Static3D": "StaticBody3D",
    "Spatial": "Node3D",
    "Sprite": "Sprite2D",
    "AnimatedSprite": "AnimatedSprite2D",
    "Position2D": "Marker2D",
    "Position3D": "Marker3D",
    "Particles2D": "GPUParticles2D",
    "Particles": "GPUParticles3D",
    "Collision2D": "CollisionShape2D",
    "Collision3D": "CollisionShape3D",
}


def _normalize_godot4_node_type(node_type: str) -> str:
    cleaned = str(node_type or "").strip()
    return _NODE_TYPE_ALIASES.get(cleaned, cleaned)


class GoAssistOrchestrator:
    """Compiles and executes the 4-agent LangGraph workflow with bounded self-correction."""

    def __init__(
        self,
        toolbox: GoAssistMCPToolbox,
        llm_client: LLMClient | None = None,
        memory_store: SessionMemoryStore | None = None,
        ml_predict_fn: Callable[[str], MLPrediction] | None = None,
        rag_search_fn: Callable[[str, int, str | None], list[dict[str, Any]]] | None = None,
        property_retriever: Any | None = None,
        max_retries: int = 2,
    ) -> None:
        self.toolbox = toolbox
        self.llm = llm_client or LLMClient()
        self.memory = memory_store or SessionMemoryStore()
        if ml_predict_fn is not None:
            self.ml_predict_fn = ml_predict_fn
        else:
            try:
                from ml.inference import get_default_classifier

                self.ml_predict_fn = get_default_classifier().predict
            except Exception:
                self.ml_predict_fn = _heuristic_ml_predict
        if rag_search_fn is not None:
            self.rag_search_fn = rag_search_fn
        elif toolbox.rag_search_fn is not None:
            self.rag_search_fn = toolbox.rag_search_fn
        else:
            try:
                from rag.retriever import search_godot4_docs

                self.rag_search_fn = search_godot4_docs
                toolbox.rag_search_fn = search_godot4_docs
            except Exception:
                self.rag_search_fn = None
        if property_retriever is not None:
            self.property_retriever = property_retriever
        else:
            try:
                from ml.property_retriever import GodotPropertyRetriever

                self.property_retriever = GodotPropertyRetriever.load()
            except Exception:
                self.property_retriever = None
        self.max_retries = max_retries
        self.graph = self._build_graph()

    def _retrieve_engine_properties(
        self, prompt: str, scene_dict: dict[str, Any], limit: int = 6
    ) -> list[dict[str, Any]]:
        """Query the 4,665-symbol Godot 4.7.2 catalog grounded in current SceneTree node types."""
        if self.property_retriever is None:
            return []
        try:
            by_symbol: dict[str, dict[str, Any]] = {}
            for hit in self.property_retriever.search(prompt, top_k=4):
                by_symbol[str(hit["full_symbol"])] = hit
            for nt in _extract_scene_node_types(scene_dict)[:5]:
                for hit in self.property_retriever.search(prompt, node_type=nt, top_k=2):
                    sym = str(hit["full_symbol"])
                    prev = by_symbol.get(sym)
                    if prev is None or float(hit.get("score", 0.0)) > float(prev.get("score", 0.0)):
                        by_symbol[sym] = hit
            ranked = sorted(by_symbol.values(), key=lambda x: float(x.get("score", 0.0)), reverse=True)
            return ranked[:limit]
        except Exception:
            return []

    def _build_graph(self) -> Any:
        builder = StateGraph(GoAssistState)
        builder.add_node("architect_node", self._architect_node)
        builder.add_node("scene_builder_node", self._scene_builder_node)
        builder.add_node("gdscript_coder_node", self._gdscript_coder_node)
        builder.add_node("reviewer_node", self._reviewer_node)

        builder.add_edge(START, "architect_node")
        builder.add_edge("architect_node", "scene_builder_node")
        builder.add_edge("scene_builder_node", "gdscript_coder_node")
        builder.add_edge("gdscript_coder_node", "reviewer_node")
        builder.add_conditional_edges(
            "reviewer_node",
            self._route_after_review,
            {
                "gdscript_coder_node": "gdscript_coder_node",
                "scene_builder_node": "scene_builder_node",
                "end": END,
            },
        )
        return builder.compile(checkpointer=self.memory.checkpointer)

    @staticmethod
    def _route_after_review(state: GoAssistState) -> str:
        verdict = state.get("review_verdict") or {}
        status = verdict.get("status", "APPROVED")
        retry_count = int(state.get("retry_count", 0))
        max_retries = int(state.get("max_retries", 2))
        if status == "NEEDS_REVISION" and retry_count <= max_retries:
            if verdict.get("route_target") == "scene_builder":
                return "scene_builder_node"
            return "gdscript_coder_node"
        return "end"

    async def _architect_node(self, state: GoAssistState) -> dict[str, Any]:
        t0 = time.perf_counter()
        prompt = state["sanitized_prompt"]
        session_id = state["session_id"]
        ml_pred = MLPrediction.model_validate(state["ml_prediction"])

        # 1. Inspect current SceneTree via MCP
        scene_resp = await self.toolbox.get_scene_tree()
        scene_dict = scene_resp.model_dump()

        # 2. Retrieve Godot 4 official docs via RAG
        rag_raw: list[dict[str, Any]] = []
        if self.rag_search_fn is not None:
            rag_raw = await self.toolbox.search_godot4_docs(prompt, top_k=4, class_filter=None)
        elif hasattr(self.toolbox, "rag_search_fn") and self.toolbox.rag_search_fn is not None:
            rag_raw = await self.toolbox.search_godot4_docs(prompt, top_k=4, class_filter=None)

        if not rag_raw:
            rag_raw = [
                RAGDocument(
                    doc_id="CharacterBody2D_seed",
                    class_name="CharacterBody2D",
                    section="methods",
                    godot_version="4.3",
                    source_url="https://docs.godotengine.org/en/stable/classes/class_characterbody2d.html",
                    content="CharacterBody2D uses velocity property and parameterless move_and_slide().",
                    score=0.95,
                ).model_dump()
            ]

        prop_hits = self._retrieve_engine_properties(prompt, scene_dict, limit=6)
        engine_props_block = ""
        if prop_hits:
            lines = [
                f"- {h['full_symbol']} ({h['value_type']}, {h['kind']}): {str(h.get('description', ''))[:140]}"
                for h in prop_hits
            ]
            engine_props_block = "\nEngine Context (exact Godot 4.7.2 properties/signals):\n" + "\n".join(lines) + "\n"

        memory_ctx = self.memory.get_context_summary(session_id)
        system_prompt = (
            "You are Agent 1 (Architecte) for Godot 4.3. Plan safe atomic SceneTree mutations and GDScript 4 "
            "architecture. NEVER edit .tscn files as raw text. Only use Godot 4 classes (CharacterBody2D, Node3D, etc.). "
            "To modify a property on an EXISTING node (like setting Player/Sprite2D texture to 'res://OC.png'), add it to modify_properties=[{'node_path': 'Player/Sprite2D', 'property_name': 'texture', 'value': 'res://OC.png'}]. "
            "To assign a texture to a new Sprite2D, set properties={'texture': 'res://icon.svg'} — never create placeholder nodes named 'RandomTexture'. "
            "To assign a CollisionShape2D shape, set properties={'shape': {'type': 'RectangleShape2D', 'size': {'x': 32, 'y': 32}}} or {'type': 'CircleShape2D', 'radius': 16}."
        )
        user_msg = (
            f"Developer request: {prompt}\n"
            f"ML intent={ml_pred.intent} (confidence={ml_pred.confidence:.2f}, complexity={ml_pred.complexity})\n"
            f"Current SceneTree: {scene_dict}\n"
            f"{engine_props_block}"
            f"{memory_ctx}"
        )
        plan, usage = await self.llm.generate_structured(
            role="architect",
            system_prompt=system_prompt,
            user_prompt=user_msg,
            schema=ArchitecturePlan,
            context={
                "intent": ml_pred.intent,
                "scene_tree": scene_dict,
                "rag_docs": rag_raw,
                "engine_properties": prop_hits,
            },
        )

        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = list(state.get("agent_trace") or [])
        trace.append(
            AgentTraceStep(
                agent_name="architect_node",
                role="Architecte (Routeur)",
                status="completed",
                duration_ms=elapsed,
                attempt=1,
                summary=f"Planned {len(plan.create_nodes)} node(s) and script '{plan.script_path or 'none'}'",
                output_payload=plan.model_dump(),
            ).model_dump()
        )
        return {
            "scene_tree": scene_dict,
            "rag_docs": rag_raw,
            "architecture_plan": plan.model_dump(),
            "agent_trace": trace,
            "llm_usage": _accumulate_usage(state.get("llm_usage"), usage),
        }

    async def _scene_builder_node(self, state: GoAssistState) -> dict[str, Any]:
        t0 = time.perf_counter()
        plan = ArchitecturePlan.model_validate(state["architecture_plan"])
        created_nodes: list[str] = []
        modified_properties: list[str] = []
        connected_signals: list[str] = []
        errors: list[str] = []
        tool_records: list[ToolCallRecord] = []

        if plan.requires_scene_mutation:
            current_tree = (await self.toolbox.get_scene_tree()).model_dump()
            for node_spec in plan.create_nodes:
                expected_path = (
                    node_spec.node_name
                    if node_spec.parent_path in (".", "")
                    else f"{node_spec.parent_path}/{node_spec.node_name}"
                )
                if _node_exists_in_tree(current_tree, expected_path):
                    continue
                try:
                    norm_type = _normalize_godot4_node_type(node_spec.node_type)
                    res = await self.toolbox.create_node(
                        parent_path=node_spec.parent_path,
                        node_type=norm_type,
                        node_name=node_spec.node_name,
                        properties=node_spec.properties,
                    )
                    created_nodes.append(res.node_path)
                    for p_name in node_spec.properties:
                        modified_properties.append(f"{res.node_path}.{p_name}")
                    tool_records.append(
                        ToolCallRecord(
                            tool_name="create_node",
                            arguments=node_spec.model_dump(),
                            success=True,
                            summary=f"Created {res.node_type} at {res.node_path}",
                        )
                    )
                except Exception as exc:
                    errors.append(str(exc))
                    tool_records.append(
                        ToolCallRecord(
                            tool_name="create_node",
                            arguments=node_spec.model_dump(),
                            success=False,
                            error=str(exc),
                        )
                    )

            for prop_upd in plan.modify_properties:
                try:
                    p_res = await self.toolbox.set_node_property(
                        node_path=prop_upd.node_path,
                        property_name=prop_upd.property_name,
                        value=prop_upd.value,
                    )
                    modified_properties.append(f"{p_res.node_path}.{p_res.property_name}")
                    tool_records.append(
                        ToolCallRecord(
                            tool_name="set_node_property",
                            arguments=prop_upd.model_dump(),
                            success=True,
                            summary=f"Set {p_res.node_path}.{p_res.property_name}",
                        )
                    )
                except Exception as exc:
                    errors.append(str(exc))
                    tool_records.append(
                        ToolCallRecord(
                            tool_name="set_node_property",
                            arguments=prop_upd.model_dump(),
                            success=False,
                            error=str(exc),
                        )
                    )

            for sig in plan.connect_signals:
                try:
                    s_res = await self.toolbox.connect_signal(
                        source_path=sig.source_path,
                        signal_name=sig.signal_name,
                        target_path=sig.target_path,
                        method_name=sig.method_name,
                    )
                    connected_signals.append(
                        f"{s_res.source_path}.{s_res.signal_name} -> {s_res.target_path}.{s_res.method_name}"
                    )
                    tool_records.append(
                        ToolCallRecord(
                            tool_name="connect_signal",
                            arguments=sig.model_dump(),
                            success=True,
                            summary=f"Connected {s_res.signal_name}",
                        )
                    )
                except Exception as exc:
                    errors.append(str(exc))
                    tool_records.append(
                        ToolCallRecord(
                            tool_name="connect_signal",
                            arguments=sig.model_dump(),
                            success=False,
                            error=str(exc),
                        )
                    )

        report = SceneBuildReport(
            created_nodes=created_nodes,
            modified_properties=modified_properties,
            connected_signals=connected_signals,
            errors=errors,
            tool_outputs=tool_records,
        )
        updated_tree = (await self.toolbox.get_scene_tree()).model_dump()
        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = list(state.get("agent_trace") or [])
        trace.append(
            AgentTraceStep(
                agent_name="scene_builder_node",
                role="Constructeur de scène",
                status="failed" if errors else "completed",
                duration_ms=elapsed,
                attempt=int(state.get("retry_count", 0)) + 1,
                summary=(
                    f"Created {len(created_nodes)} node(s), connected {len(connected_signals)} signal(s)"
                    if plan.requires_scene_mutation
                    else "Skipped scene mutation (architecture question)"
                ),
                output_payload=report.model_dump(),
            ).model_dump()
        )
        actions_log = list(state.get("scene_actions_log") or []) + [
            r.model_dump() for r in tool_records
        ]
        return {
            "scene_tree": updated_tree,
            "scene_build_report": report.model_dump(),
            "scene_actions_log": actions_log,
            "agent_trace": trace,
        }

    async def _gdscript_coder_node(self, state: GoAssistState) -> dict[str, Any]:
        t0 = time.perf_counter()
        plan = ArchitecturePlan.model_validate(state["architecture_plan"])
        ml_pred = MLPrediction.model_validate(state["ml_prediction"])
        rag_docs = state.get("rag_docs") or []
        prev_verdict = state.get("review_verdict") or {}
        attempt = int(state.get("retry_count", 0)) + 1

        if not plan.requires_script:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            trace = list(state.get("agent_trace") or [])
            trace.append(
                AgentTraceStep(
                    agent_name="gdscript_coder_node",
                    role="Codeur GDScript",
                    status="completed",
                    duration_ms=elapsed,
                    attempt=attempt,
                    summary="No script required for architectural guidance query.",
                    output_payload={"skipped": True},
                ).model_dump()
            )
            return {
                "generated_script": "",
                "script_path": "",
                "script_explanation": "Architecture guidance synthesized from Godot 4 documentation.",
                "cited_urls": [d.get("source_url", "") for d in rag_docs if d.get("source_url")],
                "agent_trace": trace,
            }

        fix_note = ""
        if prev_verdict.get("fix_instructions"):
            fix_note = f"\nPrevious review issues to fix:\n{prev_verdict['fix_instructions']}"

        system_prompt = (
            "You are Agent 3 (Codeur GDScript) for Godot 4.3. Write strict typed GDScript 4 "
            "using @export, @onready, await, Callable signal.connect(), and parameterless move_and_slide(). "
            "Never use Godot 3 syntax (yield, export var, onready var, KinematicBody2D, .instance())."
        )
        user_msg = (
            f"Goal: {plan.goal}\n"
            f"Target node: {plan.target_node_path}, Script path: {plan.script_path}\n"
            f"APIs: {plan.godot4_apis}\n"
            f"User prompt: {state['sanitized_prompt']}{fix_note}"
        )
        report, usage = await self.llm.generate_structured(
            role="gdscript_coder",
            system_prompt=system_prompt,
            user_prompt=user_msg,
            schema=ScriptGenerationReport,
            context={
                "intent": ml_pred.intent,
                "architecture_plan": plan.model_dump(),
                "scene_build_report": state.get("scene_build_report") or {},
                "rag_docs": rag_docs,
                "fix_instructions": prev_verdict.get("fix_instructions", ""),
            },
        )

        target_path = report.target_node_path or plan.target_node_path
        script_path = report.script_path or plan.script_path
        attached = False
        attach_err = ""
        try:
            await self.toolbox.attach_script(
                node_path=target_path,
                script_path=script_path,
                script_content=report.script_content,
            )
            attached = True
        except Exception as exc:
            attach_err = str(exc)

        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = list(state.get("agent_trace") or [])
        trace.append(
            AgentTraceStep(
                agent_name="gdscript_coder_node",
                role="Codeur GDScript",
                status="retrying" if attempt > 1 else "completed",
                duration_ms=elapsed,
                attempt=attempt,
                summary=(
                    f"Generated & attached {script_path} (attempt {attempt})"
                    if attached
                    else f"Generated {script_path} but attach failed: {attach_err}"
                ),
                output_payload={
                    "script_path": script_path,
                    "target_node_path": target_path,
                    "attached": attached,
                    "lines": len(report.script_content.splitlines()),
                },
            ).model_dump()
        )
        return {
            "generated_script": report.script_content,
            "script_path": script_path,
            "script_explanation": report.explanation,
            "cited_urls": report.cited_urls,
            "agent_trace": trace,
            "llm_usage": _accumulate_usage(state.get("llm_usage"), usage),
        }

    async def _reviewer_node(self, state: GoAssistState) -> dict[str, Any]:
        t0 = time.perf_counter()
        plan = ArchitecturePlan.model_validate(state["architecture_plan"])
        script_content = state.get("generated_script") or ""
        script_path = state.get("script_path") or plan.script_path or "res://scripts/generated.gd"
        retry_count = int(state.get("retry_count", 0))
        max_retries = int(state.get("max_retries", 2))

        issues: list[ReviewIssue] = []
        godot3_count = 0
        route_target: str = "none"

        # 1. Refresh SceneTree via MCP & check target node existence
        latest_tree = (await self.toolbox.get_scene_tree()).model_dump()
        scene_ok = True
        if plan.requires_scene_mutation and plan.target_node_path not in ("", "."):
            if not _node_exists_in_tree(latest_tree, plan.target_node_path):
                scene_ok = False
                route_target = "scene_builder"
                issues.append(
                    ReviewIssue(
                        severity="error",
                        code="MISSING_SCENE_NODE",
                        line=1,
                        message=f"Target node '{plan.target_node_path}' is missing in SceneTree.",
                        suggestion="Ensure Scene Builder creates the target node before attaching scripts.",
                    )
                )

        # 2. Static GDScript 4 check via MCP tool
        if plan.requires_script:
            static_res = await self.toolbox.check_script_static(script_content, script_path)
            for err in static_res.errors:
                if err.code.startswith("GD3_"):
                    godot3_count += 1
                if route_target == "none":
                    route_target = "gdscript_coder"
                issues.append(
                    ReviewIssue(
                        severity="error",
                        code=err.code,
                        line=err.line,
                        message=err.message,
                        suggestion=err.suggestion,
                    )
                )
            for warn in static_res.warnings:
                issues.append(
                    ReviewIssue(
                        severity="warning",
                        code=warn.code,
                        line=warn.line,
                        message=warn.message,
                        suggestion=warn.suggestion,
                    )
                )

            # 3. Output Guardrails check
            rag_docs = [RAGDocument.model_validate(d) for d in (state.get("rag_docs") or [])]
            out_warnings = validate_output(
                script_content=script_content,
                explanation=state.get("script_explanation") or "",
                cited_urls=state.get("cited_urls") or [],
                rag_docs=rag_docs,
            )
            guardrail_warnings = list(state.get("guardrail_warnings") or []) + out_warnings
        else:
            guardrail_warnings = list(state.get("guardrail_warnings") or [])

        error_issues = [i for i in issues if i.severity == "error"]
        next_retry = retry_count
        if not error_issues:
            status = "APPROVED"
            confidence = 0.96
            fix_instructions = ""
            route_target = "none"
        elif retry_count < max_retries:
            status = "NEEDS_REVISION"
            confidence = 0.45
            next_retry = retry_count + 1
            fix_instructions = "\n".join(
                f"- Line {i.line} [{i.code}]: {i.message} ({i.suggestion})"
                for i in error_issues
            )
        else:
            status = "UNCERTAIN"
            confidence = 0.30
            fix_instructions = "Max self-correction retries exhausted; manual inspection required."
            route_target = "none"

        verdict = ReviewVerdict(
            status=status,  # type: ignore[arg-type]
            confidence=confidence,
            route_target=route_target,  # type: ignore[arg-type]
            issues=issues,
            fix_instructions=fix_instructions,
            godot3_regressions_found=godot3_count,
            scene_tree_verified=scene_ok,
        )

        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = list(state.get("agent_trace") or [])
        trace.append(
            AgentTraceStep(
                agent_name="reviewer_node",
                role="Réviseur & Débogueur",
                status="completed" if status == "APPROVED" else ("retrying" if status == "NEEDS_REVISION" else "warning"),
                duration_ms=elapsed,
                attempt=retry_count + 1,
                summary=f"Verdict: {status} ({len(error_issues)} error(s), {godot3_count} Godot3 regression(s))",
                output_payload=verdict.model_dump(),
            ).model_dump()
        )

        final_response = self._format_final_response(
            plan=plan,
            verdict=verdict,
            script_path=script_path,
            script_content=script_content,
            explanation=state.get("script_explanation") or "",
            rag_docs=state.get("rag_docs") or [],
        )
        return {
            "scene_tree": latest_tree,
            "review_verdict": verdict.model_dump(),
            "retry_count": next_retry,
            "agent_trace": trace,
            "guardrail_warnings": guardrail_warnings,
            "final_response": final_response,
        }

    @staticmethod
    def _format_final_response(
        plan: ArchitecturePlan,
        verdict: ReviewVerdict,
        script_path: str,
        script_content: str,
        explanation: str,
        rag_docs: list[dict[str, Any]],
    ) -> str:
        lines = [f"**Goal:** {plan.goal}", f"**Review Status:** {verdict.status} (confidence {verdict.confidence:.0%})"]
        if plan.create_nodes:
            created_summary = ", ".join(f"{n.node_name} ({n.node_type})" for n in plan.create_nodes)
            lines.append(f"**Scene Nodes:** {created_summary}")
        if script_content:
            lines.append(f"**Attached Script:** `{script_path}`")
        if explanation:
            lines.append(f"**Summary:** {explanation}")
        if verdict.status == "UNCERTAIN" and verdict.issues:
            lines.append("**Unresolved Issues (Manual Review Suggested):**")
            for issue in verdict.issues:
                lines.append(f"- Line {issue.line} [{issue.code}]: {issue.message}")
        if rag_docs:
            sources = sorted({str(d.get("source_url", "")) for d in rag_docs if d.get("source_url")})
            if sources:
                lines.append("**Godot 4 Sources:** " + ", ".join(sources[:3]))
        return "\n".join(lines)

    async def run(self, user_prompt: str, session_id: str | None = None) -> GoAssistResponse:
        sid = session_id or str(uuid.uuid4())
        self.toolbox.clear_audit_log()

        sanitized = validate_and_sanitize_input(user_prompt)
        ml_pred = self.ml_predict_fn(sanitized.sanitized_prompt)

        initial_state: GoAssistState = {
            "session_id": sid,
            "user_prompt": user_prompt,
            "sanitized_prompt": sanitized.sanitized_prompt,
            "ml_prediction": ml_pred.model_dump(),
            "retry_count": 0,
            "max_retries": self.max_retries,
            "agent_trace": [],
            "scene_actions_log": [],
            "guardrail_warnings": list(sanitized.warnings),
        }
        config = {"configurable": {"thread_id": sid}}
        final_state = await self.graph.ainvoke(initial_state, config=config)

        plan = ArchitecturePlan.model_validate(final_state["architecture_plan"])
        build_report = SceneBuildReport.model_validate(final_state["scene_build_report"])
        verdict = ReviewVerdict.model_validate(final_state["review_verdict"])
        usage = LLMUsage.model_validate(final_state.get("llm_usage") or {})
        rag_docs = [RAGDocument.model_validate(d) for d in (final_state.get("rag_docs") or [])]
        trace = [AgentTraceStep.model_validate(t) for t in (final_state.get("agent_trace") or [])]
        mcp_calls = [
            ToolCallRecord.model_validate(entry.model_dump()) for entry in self.toolbox.audit_log
        ]

        self.memory.record_turn(
            session_id=sid,
            prompt=sanitized.sanitized_prompt,
            intent=ml_pred.intent,
            script_path=final_state.get("script_path") or "",
            generated_script=final_state.get("generated_script") or "",
            review_status=verdict.status,
            summary=plan.goal,
        )

        return GoAssistResponse(
            session_id=sid,
            sanitized_prompt=sanitized.sanitized_prompt,
            ml_prediction=ml_pred,
            architecture_plan=plan,
            scene_build_report=build_report,
            generated_script=final_state.get("generated_script") or "",
            script_path=final_state.get("script_path") or "",
            review_verdict=verdict,
            retry_count=int(final_state.get("retry_count", 0)),
            rag_docs=rag_docs,
            scene_tree=final_state.get("scene_tree") or {},
            mcp_tool_calls=mcp_calls,
            agent_trace=trace,
            llm_usage=usage,
            guardrail_warnings=final_state.get("guardrail_warnings") or [],
            final_response=final_state.get("final_response") or "",
        )
