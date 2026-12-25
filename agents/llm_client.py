"""Swappable OpenAI-compatible LLM adapter supporting vLLM, Ollama, and deterministic Mock mode."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from typing import Any, Literal, TypeVar

import httpx
from pydantic import BaseModel, Field

from agents.schemas import LLMUsage

T = TypeVar("T", bound=BaseModel)


_HF_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}


def _load_local_hf_peft(model_name: str, adapter_path: str) -> tuple[Any, Any]:
    """Lazily load a local 4-bit HF model + optional PEFT LoRA adapter into cache."""
    key = (model_name, adapter_path)
    if key in _HF_CACHE:
        return _HF_CACHE[key]

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    is_prequant_4bit = "bnb-4bit" in model_name.lower() or "-4bit" in model_name.lower()
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    load_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "trust_remote_code": True,
        "use_kernels": False,
    }
    if is_prequant_4bit:
        load_kwargs["torch_dtype"] = compute_dtype
    else:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
    base = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    model = PeftModel.from_pretrained(base, adapter_path) if adapter_path else base
    model.eval()
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.max_length = None
    _HF_CACHE[key] = (model, tokenizer)
    return model, tokenizer


class LLMSettings(BaseModel):
    backend: Literal["mock", "ollama", "vllm", "hf_peft"] = Field(
        default_factory=lambda: os.getenv("LLM_BACKEND", "mock").lower()  # type: ignore[arg-type]
    )
    base_url: str = Field(
        default_factory=lambda: os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
    )
    model: str = Field(
        default_factory=lambda: os.getenv("LLM_MODEL", "qwen2.5-coder:7b")
    )
    api_key: str = Field(
        default_factory=lambda: os.getenv("LLM_API_KEY", "not-needed")
    )
    lora_adapter: str = Field(
        default_factory=lambda: os.getenv("LLM_LORA_ADAPTER", "")
    )
    timeout: float = Field(
        default_factory=lambda: float(os.getenv("LLM_TIMEOUT", "60.0"))
    )


def extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Extract and parse JSON from raw LLM output, stripping markdown code fences if present."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidate = cleaned[start : end + 1]
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed

    raise ValueError(f"Could not extract valid JSON object from LLM response: {raw_text[:240]}")


class LLMClient:
    """Unified LLM adapter with Pydantic structured output enforcement and token/latency tracking."""

    def __init__(self, settings: LLMSettings | None = None, inject_bug_once: bool = False) -> None:
        self.settings = settings or LLMSettings()
        self.inject_bug_once = inject_bug_once
        self._bug_injected = False

    def reset_bug_injection(self, inject_bug_once: bool = True) -> None:
        self.inject_bug_once = inject_bug_once
        self._bug_injected = False

    async def generate_structured(
        self,
        role: str,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
        context: dict[str, Any] | None = None,
    ) -> tuple[T, LLMUsage]:
        t0 = time.perf_counter()
        if self.settings.backend == "mock":
            payload = self._mock_structured(role, user_prompt, context or {})
            validated = schema.model_validate(payload)
            elapsed = (time.perf_counter() - t0) * 1000.0
            prompt_toks = max(24, len(user_prompt.split()) * 2)
            comp_toks = max(32, len(json.dumps(payload).split()) * 2)
            usage = LLMUsage(
                backend="mock",
                model="mock-gdscript4",
                prompt_tokens=prompt_toks,
                completion_tokens=comp_toks,
                total_tokens=prompt_toks + comp_toks,
                latency_ms=round(elapsed, 2),
            )
            return validated, usage

        if self.settings.backend == "hf_peft":
            return await self._call_local_hf_peft(system_prompt, user_prompt, schema, t0, context=context)

        return await self._call_openai_compatible(system_prompt, user_prompt, schema, t0)

    async def _call_local_hf_peft(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
        t0: float,
        context: dict[str, Any] | None = None,
    ) -> tuple[T, LLMUsage]:
        model_name = self.settings.model
        adapter_path = self.settings.lora_adapter
        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": (
                    f"{system_prompt}\n\n"
                    "Respond ONLY with a single valid JSON object matching this JSON Schema:\n"
                    f"{schema_json}"
                ),
            },
            {"role": "user", "content": user_prompt},
        ]

        def _generate(msgs: list[dict[str, str]]) -> tuple[str, int, int]:
            import torch

            model, tokenizer = _load_local_hf_peft(model_name, adapter_path)
            rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(rendered, return_tensors="pt").to(model.device)
            plen = int(inputs["input_ids"].shape[1])
            with torch.no_grad():
                seq = model.generate(
                    **inputs,
                    max_new_tokens=900,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            gen_ids = seq[0][plen:]
            return tokenizer.decode(gen_ids, skip_special_tokens=True), plen, int(gen_ids.shape[0])

        # Local 7B is trained on native GDScript output (not JSON-escaped multi-line code strings)
        if schema.__name__ == "ScriptGenerationReport":
            ctx = context or {}
            arch_plan = ctx.get("architecture_plan") or {}
            script_path = str(
                arch_plan.get("script_path") or ctx.get("script_path") or "res://scripts/generated.gd"
            )
            target_node_path = str(
                arch_plan.get("target_node_path") or ctx.get("target_node_path") or "."
            )
            code_messages = [
                {
                    "role": "system",
                    "content": (
                        f"{system_prompt}\n\n"
                        "Output ONLY valid, complete, idiomatic Godot 4.3+ GDScript code inside a "
                        "```gdscript code block. Do NOT wrap your response in JSON."
                    ),
                },
                {"role": "user", "content": user_prompt},
            ]
            content, ptok, ctok = await asyncio.to_thread(_generate, code_messages)
            code_match = re.search(r"```(?:gdscript|gd)?\s*([\s\S]*?)\s*```", content, re.IGNORECASE)
            if code_match:
                code = code_match.group(1).strip()
            elif content.lstrip().startswith('{"script_path"') or '"script_content"' in content:
                try:
                    parsed = extract_json_payload(content)
                    code = str(parsed.get("script_content", "")).strip()
                except Exception:
                    sc_match = re.search(r'"script_content"\s*:\s*"([\s\S]*)', content)
                    if sc_match:
                        raw_sc = sc_match.group(1)
                        # Trim trailing JSON close if present
                        raw_sc = re.sub(r'"\s*(?:,\s*"[a-z_]+"\s*:[\s\S]*)?\}?\s*$', "", raw_sc)
                        code = raw_sc.replace("\\n", "\n").replace("\\t", "\t").replace('\\"', '"').strip()
                    else:
                        code = content.strip()
            else:
                code = content.strip()

            validated = schema.model_validate(
                {
                    "script_path": script_path,
                    "target_node_path": target_node_path,
                    "script_content": code,
                    "explanation": "Generated by local GoAssist 7B",
                }
            )
            elapsed = (time.perf_counter() - t0) * 1000.0
            label = f"{model_name}+{adapter_path}" if adapter_path else model_name
            return validated, LLMUsage(
                backend="hf_peft",
                model=label,
                prompt_tokens=ptok,
                completion_tokens=ctok,
                total_tokens=ptok + ctok,
                latency_ms=round(elapsed, 2),
            )

        total_prompt = 0
        total_comp = 0
        last_error: Exception | None = None
        for attempt in range(2):
            content, ptok, ctok = await asyncio.to_thread(_generate, messages)
            total_prompt += ptok
            total_comp += ctok
            try:
                parsed = extract_json_payload(content)
                validated = schema.model_validate(parsed)
                elapsed = (time.perf_counter() - t0) * 1000.0
                label = f"{model_name}+{adapter_path}" if adapter_path else model_name
                return validated, LLMUsage(
                    backend="hf_peft",
                    model=label,
                    prompt_tokens=total_prompt,
                    completion_tokens=total_comp,
                    total_tokens=total_prompt + total_comp,
                    latency_ms=round(elapsed, 2),
                )
            except Exception as exc:
                if schema.__name__ == "ScriptGenerationReport":
                    code_match = re.search(r"```(?:gdscript|gd)?\s*([\s\S]*?)\s*```", content, re.IGNORECASE)
                    code = code_match.group(1).strip() if code_match else content.strip()
                    if code.startswith("extends ") or "\nextends " in code:
                        ctx = context or {}
                        validated = schema.model_validate(
                            {
                                "script_path": str(ctx.get("script_path") or "res://scripts/generated.gd"),
                                "target_node_path": str(ctx.get("target_node_path") or "."),
                                "script_content": code,
                                "explanation": "Generated by local GoAssist 7B",
                            }
                        )
                        elapsed = (time.perf_counter() - t0) * 1000.0
                        label = f"{model_name}+{adapter_path}" if adapter_path else model_name
                        return validated, LLMUsage(
                            backend="hf_peft",
                            model=label,
                            prompt_tokens=total_prompt,
                            completion_tokens=total_comp,
                            total_tokens=total_prompt + total_comp,
                            latency_ms=round(elapsed, 2),
                        )
                last_error = exc
                if attempt == 0:
                    messages.append({"role": "assistant", "content": content})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Your previous JSON failed validation with error: {exc}. "
                                "Return ONLY a corrected raw JSON object matching the schema."
                            ),
                        }
                    )
        raise ValueError(f"Local hf_peft structured output failed after retry: {last_error}")

    async def _call_openai_compatible(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
        t0: float,
    ) -> tuple[T, LLMUsage]:
        model_name = self.settings.lora_adapter or self.settings.model
        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": (
                    f"{system_prompt}\n\n"
                    "Respond ONLY with a single valid JSON object matching this JSON Schema:\n"
                    f"{schema_json}"
                ),
            },
            {"role": "user", "content": user_prompt},
        ]

        url = f"{self.settings.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.settings.api_key}",
            "Content-Type": "application/json",
        }

        total_prompt_tokens = 0
        total_completion_tokens = 0
        last_error: Exception | None = None

        async with httpx.AsyncClient(timeout=self.settings.timeout) as client:
            for attempt in range(2):
                body = {
                    "model": model_name,
                    "messages": messages,
                    "temperature": 0.1,
                }
                resp = await client.post(url, headers=headers, json=body)
                resp.raise_for_status()
                data = resp.json()
                usage_raw = data.get("usage") or {}
                total_prompt_tokens += int(usage_raw.get("prompt_tokens", 0))
                total_completion_tokens += int(usage_raw.get("completion_tokens", 0))
                content = str(data["choices"][0]["message"]["content"])

                try:
                    parsed = extract_json_payload(content)
                    validated = schema.model_validate(parsed)
                    elapsed = (time.perf_counter() - t0) * 1000.0
                    return validated, LLMUsage(
                        backend=self.settings.backend,
                        model=model_name,
                        prompt_tokens=total_prompt_tokens,
                        completion_tokens=total_completion_tokens,
                        total_tokens=total_prompt_tokens + total_completion_tokens,
                        latency_ms=round(elapsed, 2),
                    )
                except Exception as exc:
                    last_error = exc
                    if attempt == 0:
                        messages.append({"role": "assistant", "content": content})
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"Your previous JSON failed validation with error: {exc}. "
                                    "Return ONLY a corrected raw JSON object matching the schema."
                                ),
                            }
                        )

        raise ValueError(f"LLM structured output failed after repair retry: {last_error}")

    def _mock_structured(
        self, role: str, user_prompt: str, context: dict[str, Any]
    ) -> dict[str, Any]:
        lower = user_prompt.lower()
        intent = str(context.get("intent", "physics_movement_script"))

        if role == "architect":
            return self._mock_architecture_plan(lower, intent)
        if role == "gdscript_coder":
            return self._mock_script_generation(lower, intent, context)
        raise ValueError(f"Unsupported mock LLM role: {role}")

    def _mock_architecture_plan(self, lower: str, intent: str) -> dict[str, Any]:
        if intent == "architecture_question":
            return {
                "goal": "Explain Godot 4 architecture and best practices clearly without mutating the scene.",
                "intent": intent,
                "create_nodes": [],
                "connect_signals": [],
                "target_node_path": ".",
                "script_path": "",
                "godot4_apis": ["CharacterBody2D", "Signal", "Input"],
                "step_plan": [
                    "Inspect current SceneTree",
                    "Retrieve Godot 4 official docs",
                    "Synthesize architectural recommendation",
                ],
                "requires_scene_mutation": False,
                "requires_script": False,
            }

        if intent == "signals_and_ui" or "button" in lower or "hud" in lower or "ui" in lower:
            return {
                "goal": "Create a CanvasLayer HUD with Label and Button connected via Godot 4 Callable signals.",
                "intent": intent,
                "create_nodes": [
                    {"parent_path": ".", "node_type": "CanvasLayer", "node_name": "HUD"},
                    {
                        "parent_path": "HUD",
                        "node_type": "Label",
                        "node_name": "ScoreLabel",
                        "properties": {"text": "Score: 0"},
                    },
                    {
                        "parent_path": "HUD",
                        "node_type": "Button",
                        "node_name": "StartButton",
                        "properties": {"text": "Start Game"},
                    },
                ],
                "connect_signals": [
                    {
                        "source_path": "HUD/StartButton",
                        "signal_name": "pressed",
                        "target_path": "HUD",
                        "method_name": "_on_start_button_pressed",
                    }
                ],
                "target_node_path": "HUD",
                "script_path": "res://scripts/hud.gd",
                "godot4_apis": ["CanvasLayer", "Button.pressed", "Label", "Signal.connect"],
                "step_plan": [
                    "Create HUD CanvasLayer with ScoreLabel and StartButton",
                    "Attach Godot 4 HUD controller script",
                    "Connect StartButton.pressed signal persistently",
                    "Validate GDScript 4 and verify SceneTree",
                ],
                "requires_scene_mutation": True,
                "requires_script": True,
            }

        if "timer" in lower or "spawn" in lower:
            return {
                "goal": "Create a Spawner node with a Timer connected via Godot 4 timeout signal.",
                "intent": intent,
                "create_nodes": [
                    {"parent_path": ".", "node_type": "Node2D", "node_name": "Spawner"},
                    {
                        "parent_path": "Spawner",
                        "node_type": "Timer",
                        "node_name": "SpawnTimer",
                        "properties": {"wait_time": 1.5, "autostart": True},
                    },
                ],
                "connect_signals": [
                    {
                        "source_path": "Spawner/SpawnTimer",
                        "signal_name": "timeout",
                        "target_path": "Spawner",
                        "method_name": "_on_spawn_timer_timeout",
                    }
                ],
                "target_node_path": "Spawner",
                "script_path": "res://scripts/spawner.gd",
                "godot4_apis": ["Timer.timeout", "Node2D", "Signal.connect"],
                "step_plan": [
                    "Create Spawner Node2D and child SpawnTimer",
                    "Attach GDScript 4 spawner controller",
                    "Connect SpawnTimer.timeout signal",
                    "Run static validation and SceneTree verification",
                ],
                "requires_scene_mutation": True,
                "requires_script": True,
            }

        if intent == "debugging_error_fix" or "fix" in lower or "yield" in lower or "error" in lower:
            return {
                "goal": "Diagnose and repair Godot 3->4 GDScript regressions cleanly.",
                "intent": intent,
                "create_nodes": [
                    {"parent_path": ".", "node_type": "CharacterBody2D", "node_name": "Player"},
                    {
                        "parent_path": "Player",
                        "node_type": "CollisionShape2D",
                        "node_name": "CollisionShape2D",
                    },
                ],
                "connect_signals": [],
                "target_node_path": "Player",
                "script_path": "res://scripts/player_fixed.gd",
                "godot4_apis": ["CharacterBody2D.move_and_slide", "@export", "@onready", "await"],
                "step_plan": [
                    "Ensure CharacterBody2D node exists in scene",
                    "Generate migrated Godot 4 GDScript replacing legacy APIs",
                    "Verify with static GDScript 4 validator",
                ],
                "requires_scene_mutation": True,
                "requires_script": True,
            }

        if "area2d" in lower or "coin" in lower or "pickup" in lower:
            return {
                "goal": "Create an Area2D collectible with CollisionShape2D and body_entered signal handler.",
                "intent": intent,
                "create_nodes": [
                    {"parent_path": ".", "node_type": "Area2D", "node_name": "Pickup"},
                    {
                        "parent_path": "Pickup",
                        "node_type": "CollisionShape2D",
                        "node_name": "CollisionShape2D",
                    },
                    {"parent_path": "Pickup", "node_type": "Sprite2D", "node_name": "Sprite2D"},
                ],
                "connect_signals": [
                    {
                        "source_path": "Pickup",
                        "signal_name": "body_entered",
                        "target_path": "Pickup",
                        "method_name": "_on_body_entered",
                    }
                ],
                "target_node_path": "Pickup",
                "script_path": "res://scripts/pickup.gd",
                "godot4_apis": ["Area2D.body_entered", "CollisionShape2D", "Sprite2D"],
                "step_plan": [
                    "Create Area2D Pickup with CollisionShape2D and Sprite2D",
                    "Attach GDScript 4 pickup handler",
                    "Connect body_entered signal",
                    "Validate script and scene tree",
                ],
                "requires_scene_mutation": True,
                "requires_script": True,
            }

        # Default: 2D Player CharacterBody2D with CollisionShape2D and WASD movement
        return {
            "goal": "Build a Godot 4 CharacterBody2D player with CollisionShape2D, Sprite2D, and movement script.",
            "intent": intent,
            "create_nodes": [
                {"parent_path": ".", "node_type": "CharacterBody2D", "node_name": "Player"},
                {
                    "parent_path": "Player",
                    "node_type": "CollisionShape2D",
                    "node_name": "CollisionShape2D",
                },
                {"parent_path": "Player", "node_type": "Sprite2D", "node_name": "Sprite2D"},
            ],
            "connect_signals": [],
            "target_node_path": "Player",
            "script_path": "res://scripts/player.gd",
            "godot4_apis": [
                "CharacterBody2D.move_and_slide",
                "Input.get_vector",
                "@export",
                "@onready",
            ],
            "step_plan": [
                "Create Player (CharacterBody2D) with CollisionShape2D and Sprite2D",
                "Write typed Godot 4 movement script using velocity and move_and_slide()",
                "Attach script via MCP attach_script",
                "Run GDScript 4 static validation and SceneTree verification",
            ],
            "requires_scene_mutation": True,
            "requires_script": True,
        }

    def _mock_script_generation(
        self, lower: str, intent: str, context: dict[str, Any]
    ) -> dict[str, Any]:
        plan_dict = context.get("architecture_plan") or {}
        script_path = str(plan_dict.get("script_path") or "res://scripts/player.gd")
        target_node = str(plan_dict.get("target_node_path") or "Player")
        rag_docs = context.get("rag_docs") or []
        cited = [d.get("source_url", "") for d in rag_docs[:2] if d.get("source_url")]

        # Support Forced Reviewer Loop test (attempt 1 injects Godot 3 bug, attempt 2 repairs it)
        if self.inject_bug_once and not self._bug_injected:
            self._bug_injected = True
            buggy_code = """extends CharacterBody2D

export var speed: float = 220.0
onready var sprite: Sprite2D = $Sprite2D


func _ready() -> void:
\tyield(get_tree().create_timer(0.2), "timeout")


func _physics_process(_delta: float) -> void:
\tvar dir := Input.get_vector("ui_left", "ui_right", "ui_up", "ui_down")
\tvelocity = dir * speed
\tmove_and_slide()
"""
            return {
                "script_path": script_path,
                "target_node_path": target_node,
                "script_content": buggy_code,
                "attached": False,
                "explanation": "Initial draft script (before static review).",
                "cited_urls": cited,
            }

        if "hud.gd" in script_path:
            code = """extends CanvasLayer

signal game_started

@onready var score_label: Label = $ScoreLabel
@onready var start_button: Button = $StartButton

var score: int = 0


func _ready() -> void:
\tstart_button.pressed.connect(_on_start_button_pressed)
\t_update_score_text()


func add_score(amount: int) -> void:
\tscore += amount
\t_update_score_text()


func _update_score_text() -> void:
\tscore_label.text = "Score: %d" % score


func _on_start_button_pressed() -> void:
\tgame_started.emit()
"""
            explanation = "Created a Godot 4 CanvasLayer HUD script using @onready and Callable signal.connect()."
        elif "spawner.gd" in script_path:
            code = """extends Node2D

@export var spawn_interval: float = 1.5
@onready var spawn_timer: Timer = $SpawnTimer

signal spawned_entity(spawn_position: Vector2)


func _ready() -> void:
\tspawn_timer.wait_time = spawn_interval
\tspawn_timer.timeout.connect(_on_spawn_timer_timeout)


func _on_spawn_timer_timeout() -> void:
\tspawned_entity.emit(global_position)
"""
            explanation = "Created a Godot 4 Spawner script connecting Timer.timeout via Callable."
        elif "pickup.gd" in script_path:
            code = """extends Area2D

signal collected(collector: Node2D)

@export var points: int = 10


func _ready() -> void:
\tbody_entered.connect(_on_body_entered)


func _on_body_entered(body: Node2D) -> void:
\tif body is CharacterBody2D:
\t\tcollected.emit(body)
\t\tqueue_free()
"""
            explanation = "Created a Godot 4 Area2D collectible script using body_entered.connect()."
        else:
            code = """extends CharacterBody2D

@export var speed: float = 240.0
@onready var sprite: Sprite2D = $Sprite2D


func _ready() -> void:
\tawait get_tree().process_frame


func _physics_process(_delta: float) -> void:
\tvar direction := Input.get_vector("ui_left", "ui_right", "ui_up", "ui_down")
\tvelocity = direction * speed
\tif direction.x != 0.0 and sprite != null:
\t\tsprite.flip_h = direction.x < 0.0
\tmove_and_slide()
"""
            explanation = (
                "Generated typed Godot 4 CharacterBody2D movement script using @export, @onready, "
                "await, Input.get_vector(), and parameterless move_and_slide()."
            )

        return {
            "script_path": script_path,
            "target_node_path": target_node,
            "script_content": code,
            "attached": False,
            "explanation": explanation,
            "cited_urls": cited,
        }
