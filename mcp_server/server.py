"""GoAssist MCP Server (official `mcp` SDK) and in-process async toolbox wrapper."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any

from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, Field

from mcp_server.bridge_client import GodotBridgeClient
from mcp_server.engine_interface import EngineBridgeProtocol
from mcp_server.schemas import (
    AttachScriptResult,
    ConnectSignalResult,
    CreateNodeResult,
    EngineStatus,
    ProjectFilesResult,
    SceneTreeResponse,
    SetPropertyResult,
    StaticCheckResult,
)
from mcp_server.static_validator import check_script_static


class MCPToolAuditEntry(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    success: bool
    duration_ms: float
    summary: str = ""
    error: str = ""


class GoAssistMCPToolbox:
    """Engine-agnostic async toolbox used by both the MCP server and LangGraph agents."""

    def __init__(
        self,
        bridge: EngineBridgeProtocol,
        rag_search_fn: Callable[[str, int, str | None], list[dict[str, Any]]] | None = None,
        project_dir: str | None = None,
        godot_bin: str | None = None,
    ) -> None:
        self.bridge = bridge
        self.rag_search_fn = rag_search_fn
        self.project_dir = project_dir
        self.godot_bin = godot_bin
        self.audit_log: list[MCPToolAuditEntry] = []

    def clear_audit_log(self) -> None:
        self.audit_log.clear()

    async def _run_audited(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        coro_fn: Callable[[], Any],
        summary_fn: Callable[[Any], str],
    ) -> Any:
        t0 = time.perf_counter()
        try:
            res = await coro_fn()
            elapsed = (time.perf_counter() - t0) * 1000.0
            self.audit_log.append(
                MCPToolAuditEntry(
                    tool_name=tool_name,
                    arguments=arguments,
                    success=True,
                    duration_ms=round(elapsed, 2),
                    summary=summary_fn(res),
                )
            )
            return res
        except Exception as exc:
            elapsed = (time.perf_counter() - t0) * 1000.0
            self.audit_log.append(
                MCPToolAuditEntry(
                    tool_name=tool_name,
                    arguments=arguments,
                    success=False,
                    duration_ms=round(elapsed, 2),
                    error=str(exc),
                )
            )
            raise

    async def ping_engine(self) -> EngineStatus:
        return await self._run_audited(
            "ping_engine",
            {},
            lambda: self.bridge.ping(),
            lambda r: f"Engine {r.engine} {r.engine_version} ({r.mode})",
        )

    async def get_scene_tree(self) -> SceneTreeResponse:
        return await self._run_audited(
            "get_scene_tree",
            {},
            lambda: self.bridge.get_scene_tree(),
            lambda r: f"Scene '{r.scene_path}' (has_scene={r.has_scene})",
        )

    async def create_node(
        self,
        parent_path: str,
        node_type: str,
        node_name: str,
        properties: dict[str, Any] | None = None,
    ) -> CreateNodeResult:
        args = {
            "parent_path": parent_path,
            "node_type": node_type,
            "node_name": node_name,
            "properties": properties or {},
        }
        return await self._run_audited(
            "create_node",
            args,
            lambda: self.bridge.create_node(parent_path, node_type, node_name, properties),
            lambda r: f"Created {r.node_type} '{r.node_name}' at '{r.node_path}'",
        )

    async def set_node_property(
        self,
        node_path: str,
        property_name: str,
        value: Any,
    ) -> SetPropertyResult:
        args = {"node_path": node_path, "property_name": property_name, "value": value}
        return await self._run_audited(
            "set_node_property",
            args,
            lambda: self.bridge.set_node_property(node_path, property_name, value),
            lambda r: f"Set {r.node_path}.{r.property_name}",
        )

    async def attach_script(
        self,
        node_path: str,
        script_path: str,
        script_content: str,
    ) -> AttachScriptResult:
        args = {
            "node_path": node_path,
            "script_path": script_path,
            "bytes": len(script_content.encode("utf-8")),
        }
        return await self._run_audited(
            "attach_script",
            args,
            lambda: self.bridge.attach_script(node_path, script_path, script_content),
            lambda r: f"Attached {r.script_path} to {r.node_path} ({r.bytes_written}B)",
        )

    async def connect_signal(
        self,
        source_path: str,
        signal_name: str,
        target_path: str,
        method_name: str,
    ) -> ConnectSignalResult:
        args = {
            "source_path": source_path,
            "signal_name": signal_name,
            "target_path": target_path,
            "method_name": method_name,
        }
        return await self._run_audited(
            "connect_signal",
            args,
            lambda: self.bridge.connect_signal(source_path, signal_name, target_path, method_name),
            lambda r: f"Connected {r.source_path}.{r.signal_name} -> {r.target_path}.{r.method_name}",
        )

    async def list_project_files(
        self,
        extensions: list[str] | None = None,
    ) -> ProjectFilesResult:
        args = {"extensions": extensions or [".tscn", ".gd"]}
        return await self._run_audited(
            "list_project_files",
            args,
            lambda: self.bridge.list_project_files(extensions),
            lambda r: f"Listed {r.count} project files",
        )

    async def check_script_static(
        self,
        script_content: str,
        script_path: str = "res://scripts/generated.gd",
    ) -> StaticCheckResult:
        t0 = time.perf_counter()
        result = check_script_static(
            script_content=script_content,
            script_path=script_path,
            project_dir=self.project_dir,
            godot_bin=self.godot_bin,
        )
        elapsed = (time.perf_counter() - t0) * 1000.0
        self.audit_log.append(
            MCPToolAuditEntry(
                tool_name="check_script_static",
                arguments={"script_path": script_path, "lines": len(script_content.splitlines())},
                success=result.valid,
                duration_ms=round(elapsed, 2),
                summary=result.summary,
                error="" if result.valid else result.summary,
            )
        )
        return result

    async def search_godot4_docs(
        self,
        query: str,
        top_k: int = 4,
        class_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        t0 = time.perf_counter()
        if self.rag_search_fn is None:
            docs: list[dict[str, Any]] = []
        else:
            docs = self.rag_search_fn(query, top_k, class_filter)
        elapsed = (time.perf_counter() - t0) * 1000.0
        self.audit_log.append(
            MCPToolAuditEntry(
                tool_name="search_godot4_docs",
                arguments={"query": query, "top_k": top_k, "class_filter": class_filter},
                success=True,
                duration_ms=round(elapsed, 2),
                summary=f"Retrieved {len(docs)} doc chunk(s)",
            )
        )
        return docs


def create_mcp_server(toolbox: GoAssistMCPToolbox | None = None) -> MCPServer:
    """Create the official MCP Server exposing all GoAssist Godot 4 tools."""
    if toolbox is None:
        host = os.getenv("GODOT_BRIDGE_HOST", "127.0.0.1")
        port = int(os.getenv("GODOT_BRIDGE_PORT", "6543"))
        mode = os.getenv("GODOT_BRIDGE_MODE", "live")
        bridge = GodotBridgeClient(host=host, port=port, mode=mode)
        rag_fn = None
        try:
            from rag.retriever import search_godot4_docs as _rag_search

            rag_fn = _rag_search
        except Exception:
            rag_fn = None
        toolbox = GoAssistMCPToolbox(
            bridge=bridge,
            rag_search_fn=rag_fn,
            project_dir=os.getenv("GODOT_PROJECT_DIR") or None,
            godot_bin=os.getenv("GODOT_BIN") or None,
        )

    mcp = MCPServer(
        name="goassist",
        title="GoAssist Godot 4 MCP Server",
        description="Safe atomic scene manipulation, GDScript 4 static validation, and Godot 4 doc retrieval.",
        version="0.1.0",
    )

    @mcp.tool()
    async def ping_engine() -> dict[str, Any]:
        """Verify engine bridge connectivity and active scene."""
        return (await toolbox.ping_engine()).model_dump()

    @mcp.tool()
    async def get_scene_tree() -> dict[str, Any]:
        """Return the current hierarchical SceneTree from the connected engine."""
        return (await toolbox.get_scene_tree()).model_dump()

    @mcp.tool()
    async def create_node(
        parent_path: str,
        node_type: str,
        node_name: str,
        properties: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create a typed Godot 4 node under parent_path with undo/redo support."""
        return (
            await toolbox.create_node(parent_path, node_type, node_name, properties)
        ).model_dump()

    @mcp.tool()
    async def set_node_property(
        node_path: str,
        property_name: str,
        value: Any,
    ) -> dict[str, Any]:
        """Set a property on an existing scene node."""
        return (await toolbox.set_node_property(node_path, property_name, value)).model_dump()

    @mcp.tool()
    async def attach_script(
        node_path: str,
        script_path: str,
        script_content: str,
    ) -> dict[str, Any]:
        """Write a GDScript file inside res:// and attach it to target node."""
        return (
            await toolbox.attach_script(node_path, script_path, script_content)
        ).model_dump()

    @mcp.tool()
    async def connect_signal(
        source_path: str,
        signal_name: str,
        target_path: str,
        method_name: str,
    ) -> dict[str, Any]:
        """Connect a Godot 4 signal persistently between two scene nodes."""
        return (
            await toolbox.connect_signal(source_path, signal_name, target_path, method_name)
        ).model_dump()

    @mcp.tool()
    async def list_project_files(extensions: list[str] | None = None) -> dict[str, Any]:
        """List .tscn and .gd project files inside res://."""
        return (await toolbox.list_project_files(extensions)).model_dump()

    @mcp.tool()
    async def check_script_static_tool(
        script_content: str,
        script_path: str = "res://scripts/generated.gd",
    ) -> dict[str, Any]:
        """Run Godot 4 CLI (if installed) and deterministic GDScript 4 static linter."""
        return (await toolbox.check_script_static(script_content, script_path)).model_dump()

    @mcp.tool()
    async def search_godot4_docs(
        query: str,
        top_k: int = 4,
        class_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant Godot 4 official class documentation chunks."""
        return await toolbox.search_godot4_docs(query, top_k, class_filter)

    return mcp


def main() -> None:
    server = create_mcp_server()
    server.run()


if __name__ == "__main__":
    main()
