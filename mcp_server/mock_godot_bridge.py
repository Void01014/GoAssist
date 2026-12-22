"""Simulated Godot 4 Scene Engine speaking the exact TCP JSON-RPC 2.0 protocol.

Enables full live TCP + MCP + LangGraph integration testing in CI and local dev
without launching the Godot Editor GUI, while enforcing identical Godot 4 class
checks and `res://` path-traversal security rules.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

VALID_GODOT4_NODE_TYPES: set[str] = {
    "Node",
    "Node2D",
    "Node3D",
    "CharacterBody2D",
    "CharacterBody3D",
    "RigidBody2D",
    "RigidBody3D",
    "StaticBody2D",
    "StaticBody3D",
    "Area2D",
    "Area3D",
    "CollisionShape2D",
    "CollisionShape3D",
    "CollisionPolygon2D",
    "Sprite2D",
    "AnimatedSprite2D",
    "Camera2D",
    "Camera3D",
    "Timer",
    "AnimationPlayer",
    "AudioStreamPlayer",
    "AudioStreamPlayer2D",
    "AudioStreamPlayer3D",
    "CanvasLayer",
    "Control",
    "Panel",
    "PanelContainer",
    "VBoxContainer",
    "HBoxContainer",
    "MarginContainer",
    "Label",
    "RichTextLabel",
    "Button",
    "TextureRect",
    "ProgressBar",
    "LineEdit",
    "TileMapLayer",
    "Parallax2D",
    "Marker2D",
    "Marker3D",
    "RayCast2D",
    "RayCast3D",
    "Path2D",
    "PathFollow2D",
    "NavigationAgent2D",
    "GPUParticles2D",
    "CPUParticles2D",
    "PointLight2D",
    "DirectionalLight3D",
    "MeshInstance3D",
}

DEFAULT_NODE_SIGNALS: dict[str, set[str]] = {
    "Node": {"ready", "tree_entered", "tree_exited"},
    "Timer": {"timeout", "ready"},
    "Button": {"pressed", "button_down", "button_up", "toggled"},
    "Area2D": {"body_entered", "body_exited", "area_entered", "area_exited"},
    "Area3D": {"body_entered", "body_exited", "area_entered", "area_exited"},
    "AnimationPlayer": {"animation_finished", "animation_started"},
    "AnimatedSprite2D": {"animation_finished", "frame_changed"},
    "LineEdit": {"text_changed", "text_submitted"},
    "Control": {"gui_input", "mouse_entered", "mouse_exited"},
}


def _validate_res_path(path: str) -> str | None:
    if not path:
        return "Path cannot be empty."
    if not path.startswith("res://"):
        return "Security error: path must stay inside res://."
    if ".." in path or "\\" in path or "\x00" in path:
        return "Security error: path traversal or invalid separator detected."
    return None


class MockSceneNode:
    def __init__(self, name: str, node_type: str, properties: dict[str, Any] | None = None) -> None:
        self.name = name
        self.node_type = node_type
        self.script: str = ""
        self.properties: dict[str, Any] = dict(properties or {})
        self.children: list[MockSceneNode] = []

    def to_dict(self, rel_path: str = ".") -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.node_type,
            "path": rel_path,
            "script": self.script,
            "properties": copy.deepcopy(self.properties),
            "children": [
                child.to_dict(child.name if rel_path == "." else f"{rel_path}/{child.name}")
                for child in self.children
            ],
        }


class MockGodotBridgeServer:
    """In-memory Godot 4 SceneTree & virtual `res://` filesystem over TCP JSON-RPC."""

    def __init__(self, host: str = "127.0.0.1", port: int = 6543) -> None:
        self.host = host
        self.requested_port = port
        self.port = port
        self._server: asyncio.AbstractServer | None = None
        self.active_scene_path = "res://scenes/main.tscn"
        self.root = MockSceneNode("Main", "Node2D")
        self.virtual_files: dict[str, str] = {
            "res://scenes/main.tscn": '[gd_scene format=3]\n\n[node name="Main" type="Node2D"]\n',
        }
        self.signal_connections: list[dict[str, str]] = []
        self.undo_history: list[str] = []

    def reset_scene(self, root_name: str = "Main", root_type: str = "Node2D") -> None:
        self.root = MockSceneNode(root_name, root_type)
        self.virtual_files = {
            "res://scenes/main.tscn": f'[gd_scene format=3]\n\n[node name="{root_name}" type="{root_type}"]\n',
        }
        self.signal_connections.clear()
        self.undo_history.clear()

    async def start(self) -> int:
        self._server = await asyncio.start_server(self._handle_client, self.host, self.requested_port)
        sockets = self._server.sockets
        if sockets:
            self.port = int(sockets[0].getsockname()[1])
        return self.port

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            while True:
                line = await reader.readline()
                if not line:
                    break
                raw = line.decode("utf-8").strip()
                if not raw:
                    continue
                response = self._process_raw(raw)
                writer.write((json.dumps(response) + "\n").encode("utf-8"))
                await writer.drain()
        except Exception as exc:
            logger.debug("MockGodotBridge client disconnected: %s", exc)
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    def _process_raw(self, raw: str) -> dict[str, Any]:
        try:
            req = json.loads(raw)
            if not isinstance(req, dict):
                raise ValueError("Payload must be a JSON object.")
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}

        req_id = req.get("id")
        method = str(req.get("method", ""))
        params = req.get("params") if isinstance(req.get("params"), dict) else {}

        outcome = self._dispatch(method, params)
        if "error" in outcome:
            return {"jsonrpc": "2.0", "id": req_id, "error": outcome["error"]}
        return {"jsonrpc": "2.0", "id": req_id, "result": outcome["result"]}

    def _resolve_node(self, node_path: str) -> MockSceneNode | None:
        if node_path in ("", ".", self.root.name):
            return self.root
        clean = node_path[2:] if node_path.startswith("./") else node_path
        if clean.startswith(f"{self.root.name}/"):
            clean = clean[len(self.root.name) + 1 :]
        parts = [p for p in clean.split("/") if p]
        curr = self.root
        for part in parts:
            match = next((c for c in curr.children if c.name == part), None)
            if match is None:
                return None
            curr = match
        return curr

    def _rel_path(self, target: MockSceneNode) -> str:
        if target is self.root:
            return "."

        def _walk(node: MockSceneNode, prefix: str) -> str | None:
            for child in node.children:
                p = child.name if prefix == "." else f"{prefix}/{child.name}"
                if child is target:
                    return p
                found = _walk(child, p)
                if found is not None:
                    return found
            return None

        return _walk(self.root, ".") or target.name

    def _dispatch(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "ping":
            return {
                "result": {
                    "status": "ok",
                    "engine": "godot",
                    "engine_version": "4.3.0-mock",
                    "protocol_version": "1.0",
                    "active_scene": self.active_scene_path,
                    "has_edited_scene": True,
                    "host": self.host,
                    "port": self.port,
                    "mode": "mock",
                }
            }
        if method == "get_scene_tree":
            return {
                "result": {
                    "has_scene": True,
                    "scene_path": self.active_scene_path,
                    "root": self.root.to_dict("."),
                }
            }
        if method == "create_node":
            return self._cmd_create_node(params)
        if method == "set_node_property":
            return self._cmd_set_node_property(params)
        if method == "attach_script":
            return self._cmd_attach_script(params)
        if method == "connect_signal":
            return self._cmd_connect_signal(params)
        if method == "list_project_files":
            exts = tuple(params.get("extensions", [".tscn", ".gd"]))
            files = sorted(f for f in self.virtual_files if f.endswith(exts))
            return {"result": {"files": files, "count": len(files)}}
        return {"error": {"code": -32601, "message": f"Method not found: {method}"}}

    def _cmd_create_node(self, params: dict[str, Any]) -> dict[str, Any]:
        parent_path = str(params.get("parent_path", "."))
        node_type = str(params.get("node_type", ""))
        node_name = str(params.get("node_name", ""))
        properties = params.get("properties") if isinstance(params.get("properties"), dict) else {}

        if not node_type or not node_name:
            return {"error": {"code": -32602, "message": "node_type and node_name are required."}}
        if node_type not in VALID_GODOT4_NODE_TYPES:
            return {
                "error": {
                    "code": -32602,
                    "message": f"Invalid or Godot 3 deprecated node_type: {node_type}",
                }
            }
        parent = self._resolve_node(parent_path)
        if parent is None:
            return {"error": {"code": -32002, "message": f"Parent node not found: {parent_path}"}}

        # Handle duplicate sibling name cleanly like Godot
        existing_names = {c.name for c in parent.children}
        final_name = node_name
        idx = 2
        while final_name in existing_names:
            final_name = f"{node_name}{idx}"
            idx += 1

        new_node = MockSceneNode(final_name, node_type, properties)
        parent.children.append(new_node)
        rel_path = self._rel_path(new_node)
        self.undo_history.append(f"create_node:{rel_path}")
        return {
            "result": {
                "created": True,
                "node_name": final_name,
                "node_type": node_type,
                "node_path": rel_path,
                "owner_set": True,
            }
        }

    def _cmd_set_node_property(self, params: dict[str, Any]) -> dict[str, Any]:
        node_path = str(params.get("node_path", ""))
        prop_name = str(params.get("property_name", ""))
        if not node_path or not prop_name or "value" not in params:
            return {
                "error": {
                    "code": -32602,
                    "message": "node_path, property_name, and value are required.",
                }
            }
        target = self._resolve_node(node_path)
        if target is None:
            return {"error": {"code": -32002, "message": f"Target node not found: {node_path}"}}
        target.properties[prop_name] = params["value"]
        self.undo_history.append(f"set_node_property:{node_path}.{prop_name}")
        return {
            "result": {
                "updated": True,
                "node_path": self._rel_path(target),
                "property_name": prop_name,
                "value": params["value"],
            }
        }

    def _cmd_attach_script(self, params: dict[str, Any]) -> dict[str, Any]:
        node_path = str(params.get("node_path", ""))
        script_path = str(params.get("script_path", ""))
        script_content = str(params.get("script_content", ""))

        err = _validate_res_path(script_path)
        if err:
            return {"error": {"code": -32003, "message": err}}
        if not script_path.endswith(".gd"):
            return {"error": {"code": -32602, "message": "script_path must end with .gd"}}
        if not script_content.strip():
            return {"error": {"code": -32602, "message": "script_content cannot be empty."}}

        target = self._resolve_node(node_path)
        if target is None:
            return {"error": {"code": -32002, "message": f"Target node not found: {node_path}"}}

        self.virtual_files[script_path] = script_content
        target.script = script_path
        self.undo_history.append(f"attach_script:{node_path}->{script_path}")
        return {
            "result": {
                "attached": True,
                "node_path": self._rel_path(target),
                "script_path": script_path,
                "bytes_written": len(script_content.encode("utf-8")),
            }
        }

    def _cmd_connect_signal(self, params: dict[str, Any]) -> dict[str, Any]:
        source_path = str(params.get("source_path", ""))
        signal_name = str(params.get("signal_name", ""))
        target_path = str(params.get("target_path", ""))
        method_name = str(params.get("method_name", ""))
        if not all([source_path, signal_name, target_path, method_name]):
            return {
                "error": {
                    "code": -32602,
                    "message": "source_path, signal_name, target_path, and method_name are required.",
                }
            }
        source = self._resolve_node(source_path)
        if source is None:
            return {"error": {"code": -32002, "message": f"Source node not found: {source_path}"}}
        target = self._resolve_node(target_path)
        if target is None:
            return {"error": {"code": -32002, "message": f"Target node not found: {target_path}"}}

        allowed_signals = DEFAULT_NODE_SIGNALS.get(source.node_type, {"ready", "tree_entered", "tree_exited"})
        # Allow custom signals declared on script or default node signals
        if signal_name not in allowed_signals and not source.script:
            return {
                "error": {
                    "code": -32602,
                    "message": f"Signal '{signal_name}' not found on {source_path} ({source.node_type}).",
                }
            }

        self.signal_connections.append(
            {
                "source_path": source_path,
                "signal_name": signal_name,
                "target_path": target_path,
                "method_name": method_name,
            }
        )
        self.undo_history.append(f"connect_signal:{source_path}.{signal_name}")
        return {
            "result": {
                "connected": True,
                "source_path": source_path,
                "signal_name": signal_name,
                "target_path": target_path,
                "method_name": method_name,
                "flags": "CONNECT_PERSIST",
            }
        }


async def _serve_forever() -> None:
    server = MockGodotBridgeServer()
    port = await server.start()
    print(f"[MockGodotBridge] Listening on 127.0.0.1:{port}")
    try:
        await asyncio.Event().wait()
    finally:
        await server.stop()


def main() -> None:
    asyncio.run(_serve_forever())


if __name__ == "__main__":
    main()
