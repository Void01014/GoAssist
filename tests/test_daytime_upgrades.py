"""Tests for Milestone 2 & 3 decks, LoRA adapter blending, property retriever wiring, and hf_peft config."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from pptx import Presentation
from safetensors.torch import load_file, save_file

from agents.graph import GoAssistOrchestrator, _extract_scene_node_types
from agents.llm_client import LLMClient, LLMSettings
from mcp_server.bridge_client import GodotBridgeClient
from mcp_server.mock_godot_bridge import MockGodotBridgeServer
from mcp_server.server import GoAssistMCPToolbox
from ml.blend_lora_adapters import DEFAULT_OUT as BLEND_OUT_DIR
from ml.blend_lora_adapters import blend_lora_adapters
from ml.build_milestone2_deck import OUT_PPTX as M2_PPTX
from ml.build_milestone3_deck import OUT_PPTX as M3_PPTX


def _assert_deck_valid(pptx_path: Path, expected_slides: int = 10) -> None:
    assert pptx_path.is_file(), f"Missing deck: {pptx_path}"
    prs = Presentation(str(pptx_path))
    assert len(prs.slides) == expected_slides
    w_in = prs.slide_width / 914400.0
    h_in = prs.slide_height / 914400.0
    oob: list[tuple[int, str]] = []
    for s_idx, slide in enumerate(prs.slides, start=1):
        for shp in slide.shapes:
            left = shp.left / 914400.0
            top = shp.top / 914400.0
            right = left + shp.width / 914400.0
            bottom = top + shp.height / 914400.0
            if left < -0.02 or top < -0.02 or right > w_in + 0.05 or bottom > h_in + 0.05:
                oob.append((s_idx, shp.name))
    assert oob == [], f"Out-of-bounds shapes in {pptx_path.name}: {oob}"


def test_milestone2_and_3_decks_clean_bounds() -> None:
    _assert_deck_valid(M2_PPTX, expected_slides=10)
    _assert_deck_valid(M3_PPTX, expected_slides=10)


def test_blend_lora_adapters_math_and_real_artifact(tmp_path: Path) -> None:
    a_dir = tmp_path / "a"
    b_dir = tmp_path / "b"
    out_dir = tmp_path / "out"
    a_dir.mkdir()
    b_dir.mkdir()
    cfg = {"r": 16, "lora_alpha": 32, "target_modules": ["q_proj"]}
    (a_dir / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (b_dir / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    save_file({"w": torch.full((2, 2), 10.0, dtype=torch.bfloat16)}, str(a_dir / "adapter_model.safetensors"))
    save_file({"w": torch.full((2, 2), 20.0, dtype=torch.bfloat16)}, str(b_dir / "adapter_model.safetensors"))

    manifest = blend_lora_adapters(a_dir, b_dir, out_dir, alpha=0.65)
    assert manifest["tensor_count"] == 1
    out_t = load_file(str(out_dir / "adapter_model.safetensors"), device="cpu")["w"].float()
    assert torch.allclose(out_t, torch.full((2, 2), 13.5), atol=0.1)

    assert (BLEND_OUT_DIR / "adapter_config.json").is_file()
    assert (BLEND_OUT_DIR / "adapter_model.safetensors").is_file()


@pytest.mark.asyncio
async def test_orchestrator_live_property_retriever_wiring() -> None:
    bridge = MockGodotBridgeServer(host="127.0.0.1", port=0)
    port = await bridge.start()
    try:
        client = GodotBridgeClient(host="127.0.0.1", port=port, mode="mock")
        toolbox = GoAssistMCPToolbox(bridge=client)
        orch = GoAssistOrchestrator(toolbox=toolbox, llm_client=LLMClient(LLMSettings(backend="mock")))

        scene_dict = {
            "has_scene": True,
            "root": {
                "name": "World",
                "type": "Node2D",
                "children": [
                    {"name": "Player", "type": "CharacterBody2D", "children": [{"name": "Sprite2D", "type": "Sprite2D", "children": []}]}
                ],
            },
        }
        assert _extract_scene_node_types(scene_dict) == ["Node2D", "CharacterBody2D", "Sprite2D"]
        hits = orch._retrieve_engine_properties("flip the character sprite horizontally", scene_dict, limit=6)
        symbols = [h["full_symbol"] for h in hits]
        assert "Sprite2D.flip_h" in symbols

        # Ensure mock workflow still completes end-to-end cleanly
        res = await orch.run(user_prompt="Create a player CharacterBody2D with WASD movement")
        assert res.review_verdict.status == "APPROVED"
    finally:
        await bridge.stop()


def test_hf_peft_llm_settings_validates() -> None:
    settings = LLMSettings(backend="hf_peft", model="Qwen/Qwen2.5-Coder-1.5B-Instruct", lora_adapter="ml/artifacts/overnight_stage2_sft")
    assert settings.backend == "hf_peft"
