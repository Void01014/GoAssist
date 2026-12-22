"""Milestone 1 verification tests: Mock Godot TCP Bridge, MCP Server/Toolbox, and Static Validator."""

from __future__ import annotations

import pytest

from mcp_server.bridge_client import BridgeConnectionError, BridgeRPCError, GodotBridgeClient
from mcp_server.engine_interface import EngineBridgeProtocol
from mcp_server.mock_godot_bridge import MockGodotBridgeServer
from mcp_server.server import GoAssistMCPToolbox, create_mcp_server
from mcp_server.static_validator import check_script_static

VALID_GODOT4_PLAYER_SCRIPT = """extends CharacterBody2D

@export var speed: float = 220.0
@onready var sprite: Sprite2D = $Sprite2D

signal health_changed(new_value: int)


func _physics_process(_delta: float) -> void:
\tvar direction := Input.get_vector("ui_left", "ui_right", "ui_up", "ui_down")
\tvelocity = direction * speed
\tmove_and_slide()
"""

BUGGY_GODOT3_SCRIPT = """extends KinematicBody2D

export var speed = 200
onready var timer = $Timer

func _ready():
\ttimer.connect("timeout", self, "_on_timeout")
\tyield(get_tree().create_timer(1.0), "timeout")

func _physics_process(delta):
\tvar vel = Vector2.RIGHT * speed
\tmove_and_slide(vel, Vector2.UP)
"""


@pytest.mark.asyncio
async def test_full_mcp_and_mock_bridge_pipeline() -> None:
    bridge_server = MockGodotBridgeServer(host="127.0.0.1", port=0)
    port = await bridge_server.start()
    try:
        client = GodotBridgeClient(host="127.0.0.1", port=port, mode="mock")
        assert isinstance(client, EngineBridgeProtocol)

        toolbox = GoAssistMCPToolbox(bridge=client)
        mcp = create_mcp_server(toolbox)
        tools = await mcp.list_tools()
        tool_names = {t.name for t in tools}
        assert {
            "ping_engine",
            "get_scene_tree",
            "create_node",
            "set_node_property",
            "attach_script",
            "connect_signal",
            "list_project_files",
            "check_script_static_tool",
        }.issubset(tool_names)

        # 1. Ping
        status = await toolbox.ping_engine()
        assert status.status == "ok"
        assert status.engine == "godot"
        assert status.port == port

        # 2. Create CharacterBody2D + CollisionShape2D + Timer
        player_res = await toolbox.create_node(".", "CharacterBody2D", "Player")
        assert player_res.created is True
        assert player_res.owner_set is True
        assert player_res.node_path == "Player"

        col_res = await toolbox.create_node("Player", "CollisionShape2D", "CollisionShape2D")
        assert col_res.node_path == "Player/CollisionShape2D"

        timer_res = await toolbox.create_node("Player", "Timer", "DashTimer", {"wait_time": 0.5})
        assert timer_res.node_path == "Player/DashTimer"

        # 3. Set property
        prop_res = await toolbox.set_node_property(
            "Player", "position", {"type": "Vector2", "x": 120.0, "y": 80.0}
        )
        assert prop_res.updated is True
        assert prop_res.value["x"] == 120.0

        # 4. Static check + Attach script
        static_res = await toolbox.check_script_static(
            VALID_GODOT4_PLAYER_SCRIPT, "res://scripts/player.gd"
        )
        assert static_res.valid is True
        assert static_res.errors == []

        attach_res = await toolbox.attach_script(
            "Player", "res://scripts/player.gd", VALID_GODOT4_PLAYER_SCRIPT
        )
        assert attach_res.attached is True
        assert attach_res.script_path == "res://scripts/player.gd"

        # 5. Connect signal
        sig_res = await toolbox.connect_signal(
            "Player/DashTimer", "timeout", "Player", "_on_dash_timer_timeout"
        )
        assert sig_res.connected is True
        assert sig_res.flags == "CONNECT_PERSIST"

        # 6. Verify SceneTree & project files
        tree = await toolbox.get_scene_tree()
        assert tree.has_scene is True
        assert tree.root is not None
        assert tree.root.children[0].name == "Player"
        assert tree.root.children[0].script == "res://scripts/player.gd"
        assert len(tree.root.children[0].children) == 2

        files = await toolbox.list_project_files()
        assert "res://scripts/player.gd" in files.files
        assert len(toolbox.audit_log) == 10
    finally:
        await bridge_server.stop()


@pytest.mark.asyncio
async def test_security_and_invalid_class_rejections() -> None:
    bridge_server = MockGodotBridgeServer(host="127.0.0.1", port=0)
    port = await bridge_server.start()
    try:
        client = GodotBridgeClient(host="127.0.0.1", port=port, mode="mock")
        toolbox = GoAssistMCPToolbox(bridge=client)

        # Path traversal must be rejected
        with pytest.raises(BridgeRPCError, match="Security error"):
            await toolbox.attach_script(".", "res://../outside.gd", "extends Node2D\n")

        with pytest.raises(BridgeRPCError, match="Security error"):
            await toolbox.attach_script(".", "/etc/passwd.gd", "extends Node2D\n")

        # Godot 3 deprecated class must be rejected
        with pytest.raises(BridgeRPCError, match="KinematicBody2D"):
            await toolbox.create_node(".", "KinematicBody2D", "OldPlayer")
    finally:
        await bridge_server.stop()


@pytest.mark.asyncio
async def test_unreachable_bridge_raises_clear_error() -> None:
    client = GodotBridgeClient(host="127.0.0.1", port=65499, timeout=0.5)
    with pytest.raises(BridgeConnectionError, match="Cannot connect to Godot Bridge"):
        await client.ping()


def test_static_validator_catches_godot3_and_security_issues() -> None:
    res = check_script_static(BUGGY_GODOT3_SCRIPT, "res://scripts/bad_player.gd")
    assert res.valid is False
    codes = {issue.code for issue in res.errors}
    assert {
        "GD3_KINEMATIC2D",
        "GD3_EXPORT",
        "GD3_ONREADY",
        "GD3_CONNECT",
        "GD3_YIELD",
        "GD3_MOVE_AND_SLIDE",
    }.issubset(codes)

    # Path traversal & OS.execute checks
    evil = 'extends Node\nfunc _ready() -> void:\n\tOS.execute("rm", ["-rf", "/"])\n'
    evil_res = check_script_static(evil, "res://../../evil.gd")
    assert evil_res.valid is False
    evil_codes = {issue.code for issue in evil_res.errors}
    assert "SEC_PATH_TRAVERSAL" in evil_codes
    assert "SEC_OS_EXECUTE" in evil_codes

    # Bracket & missing extends check
    broken = "func foo(\n\tvar x = 1\n"
    broken_res = check_script_static(broken, "res://scripts/broken.gd")
    assert broken_res.valid is False
    broken_codes = {issue.code for issue in broken_res.errors}
    assert "MISSING_EXTENDS" in broken_codes
    assert "UNCLOSED_BRACKET" in broken_codes
