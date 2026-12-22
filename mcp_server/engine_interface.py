"""Engine-agnostic bridge protocol decoupling GoAssist AI agents from the target game engine."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from mcp_server.schemas import (
    AttachScriptResult,
    ConnectSignalResult,
    CreateNodeResult,
    EngineStatus,
    ProjectFilesResult,
    SceneTreeResponse,
    SetPropertyResult,
)


@runtime_checkable
class EngineBridgeProtocol(Protocol):
    """Contract any game engine connector (Godot 4, Unreal Engine V2, etc.) must satisfy."""

    async def ping(self) -> EngineStatus:
        """Verify engine connectivity and active scene/level metadata."""
        ...

    async def get_scene_tree(self) -> SceneTreeResponse:
        """Return the current hierarchical scene/actor tree."""
        ...

    async def create_node(
        self,
        parent_path: str,
        node_type: str,
        node_name: str,
        properties: dict[str, Any] | None = None,
    ) -> CreateNodeResult:
        """Instantiate and attach a new typed node/actor safely with undo support."""
        ...

    async def set_node_property(
        self,
        node_path: str,
        property_name: str,
        value: Any,
    ) -> SetPropertyResult:
        """Mutate a typed property on an existing node/actor."""
        ...

    async def attach_script(
        self,
        node_path: str,
        script_path: str,
        script_content: str,
    ) -> AttachScriptResult:
        """Write a script inside the project sandbox and attach it to a node."""
        ...

    async def connect_signal(
        self,
        source_path: str,
        signal_name: str,
        target_path: str,
        method_name: str,
    ) -> ConnectSignalResult:
        """Bind a persisted signal/delegate from source node to target method."""
        ...

    async def list_project_files(
        self,
        extensions: list[str] | None = None,
    ) -> ProjectFilesResult:
        """List relevant project scene/script assets inside the project directory."""
        ...
