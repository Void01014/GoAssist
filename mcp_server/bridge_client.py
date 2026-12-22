"""Async TCP JSON-RPC 2.0 client communicating with the Godot 4 EditorPlugin or Mock Bridge."""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

from mcp_server.schemas import (
    AttachScriptResult,
    ConnectSignalResult,
    CreateNodeResult,
    EngineStatus,
    ProjectFilesResult,
    SceneTreeResponse,
    SetPropertyResult,
)


class BridgeConnectionError(RuntimeError):
    """Raised when the Godot Editor bridge TCP endpoint cannot be reached."""


class BridgeRPCError(RuntimeError):
    """Raised when the Godot Editor bridge returns a JSON-RPC error response."""

    def __init__(self, code: int, message: str) -> None:
        self.code = code
        super().__init__(f"Godot Bridge RPC Error ({code}): {message}")


class GodotBridgeClient:
    """Non-blocking async TCP JSON-RPC client for Godot 4 EditorPlugin."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 6543,
        timeout: float = 5.0,
        mode: str = "live",
    ) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout
        self.mode = mode

    async def _call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        req_id = str(uuid.uuid4())
        payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params or {},
        }
        raw_req = (json.dumps(payload) + "\n").encode("utf-8")

        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(self.host, self.port),
                timeout=self.timeout,
            )
        except OSError as exc:
            raise BridgeConnectionError(
                f"Cannot connect to Godot Bridge at {self.host}:{self.port}. "
                "Open Godot 4 with the GoAssist Bridge plugin enabled or switch to mock mode."
            ) from exc
        except TimeoutError as exc:
            raise BridgeConnectionError(
                f"Timed out connecting to Godot Bridge at {self.host}:{self.port}."
            ) from exc

        try:
            writer.write(raw_req)
            await asyncio.wait_for(writer.drain(), timeout=self.timeout)
            raw_resp = await asyncio.wait_for(reader.readline(), timeout=self.timeout)
            if not raw_resp:
                raise BridgeConnectionError("Godot Bridge closed connection without a response.")
            data = json.loads(raw_resp.decode("utf-8"))
        except TimeoutError as exc:
            raise BridgeConnectionError(
                f"Timed out waiting for response to '{method}' from {self.host}:{self.port}."
            ) from exc
        except json.JSONDecodeError as exc:
            raise BridgeConnectionError(f"Malformed JSON from Godot Bridge: {exc}") from exc
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

        if "error" in data and data["error"] is not None:
            err = data["error"]
            raise BridgeRPCError(int(err.get("code", -32000)), str(err.get("message", "Unknown")))
        return dict(data.get("result", {}))

    async def ping(self) -> EngineStatus:
        res = await self._call("ping")
        res.setdefault("mode", self.mode if res.get("mode") is None else res["mode"])
        return EngineStatus.model_validate(res)

    async def get_scene_tree(self) -> SceneTreeResponse:
        res = await self._call("get_scene_tree")
        return SceneTreeResponse.model_validate(res)

    async def create_node(
        self,
        parent_path: str,
        node_type: str,
        node_name: str,
        properties: dict[str, Any] | None = None,
    ) -> CreateNodeResult:
        res = await self._call(
            "create_node",
            {
                "parent_path": parent_path,
                "node_type": node_type,
                "node_name": node_name,
                "properties": properties or {},
            },
        )
        return CreateNodeResult.model_validate(res)

    async def set_node_property(
        self,
        node_path: str,
        property_name: str,
        value: Any,
    ) -> SetPropertyResult:
        res = await self._call(
            "set_node_property",
            {
                "node_path": node_path,
                "property_name": property_name,
                "value": value,
            },
        )
        return SetPropertyResult.model_validate(res)

    async def attach_script(
        self,
        node_path: str,
        script_path: str,
        script_content: str,
    ) -> AttachScriptResult:
        res = await self._call(
            "attach_script",
            {
                "node_path": node_path,
                "script_path": script_path,
                "script_content": script_content,
            },
        )
        return AttachScriptResult.model_validate(res)

    async def connect_signal(
        self,
        source_path: str,
        signal_name: str,
        target_path: str,
        method_name: str,
    ) -> ConnectSignalResult:
        res = await self._call(
            "connect_signal",
            {
                "source_path": source_path,
                "signal_name": signal_name,
                "target_path": target_path,
                "method_name": method_name,
            },
        )
        return ConnectSignalResult.model_validate(res)

    async def list_project_files(
        self,
        extensions: list[str] | None = None,
    ) -> ProjectFilesResult:
        res = await self._call(
            "list_project_files",
            {"extensions": extensions or [".tscn", ".gd"]},
        )
        return ProjectFilesResult.model_validate(res)
