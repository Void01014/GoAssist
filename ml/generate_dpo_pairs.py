"""Exercise 5 — Compiler-in-the-Loop DPO Pair Generator.

Samples K candidate GDScript 4 completions per prompt from either an OpenAI-compatible
endpoint (`--llm-base-url`, `--llm-model`) or a local HF/PEFT model (`--hf-model`, `--adapter-path`),
compiles every candidate using real `Godot_v4.7.2 --headless --check-only` (via `check_script_static`),
and writes `(prompt, chosen=compiled_cleanly, rejected=failed_godot_cli)` pairs for `DPOTrainer`.

Strictly excludes all prompt IDs from `ml/benchmark_godot4.py` to prevent benchmark contamination.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

import httpx

from mcp_server.static_validator import check_script_static

CURRICULUM_DIR = Path(__file__).resolve().parent / "data" / "curriculum"
_CODE_FENCE_RE = re.compile(r"```(?:gdscript|gd)?\s*([\s\S]*?)\s*```", re.I)

# Dedicated training prompts for DPO (disjoint from ml/benchmark_godot4.py)
DPO_TRAINING_PROMPTS: list[dict[str, str]] = [
    {"id": "dpo_dash", "prompt": "Write a Godot 4 CharacterBody2D script with a dash cooldown using Timer or await get_tree().create_timer() and parameterless move_and_slide()."},
    {"id": "dpo_knockback", "prompt": "Write a Godot 4 CharacterBody2D script with a apply_knockback(force: Vector2) method that decays smoothly and calls move_and_slide()."},
    {"id": "dpo_patrol", "prompt": "Write a Godot 4 CharacterBody2D enemy patrol script oscillating between two Marker2D points using global_position and move_and_slide()."},
    {"id": "dpo_ladder", "prompt": "Write a Godot 4 CharacterBody2D climbing script with @export var climb_speed: float = 120.0 and Input.get_axis()."},
    {"id": "dpo_bullet", "prompt": "Write a Godot 4 Area2D bullet script that moves forward in _physics_process(delta), connects body_entered, and frees itself on hit."},
    {"id": "dpo_hitbox", "prompt": "Write a Godot 4 Area2D hitbox component with @export var damage: int = 10 emitting signal hit_target(body: Node2D, dmg: int)."},
    {"id": "dpo_dialog", "prompt": "Write a Godot 4 Control dialogue panel with @onready var label: RichTextLabel = $RichTextLabel (bbcode_enabled = true) and NextButton.pressed."},
    {"id": "dpo_pause", "prompt": "Write a Godot 4 CanvasLayer pause menu that toggles get_tree().paused on ui_cancel and connects ResumeButton.pressed."},
    {"id": "dpo_turret", "prompt": "Write a Godot 4 Node2D turret script with @export var bullet_scene: PackedScene that rotates toward a target and instantiates bullets on Timer.timeout."},
    {"id": "dpo_footstep", "prompt": "Write a Godot 4 Node2D controller with @onready var sfx: AudioStreamPlayer2D = $FootstepSFX and a play_step() helper using randomize pitch_scale."},
    {"id": "dpo_cb3d_fly", "prompt": "Write a Godot 4 CharacterBody3D free-camera movement script using Input.get_vector() and parameterless move_and_slide()."},
    {"id": "dpo_save_cfg", "prompt": "Write a Godot 4 Node script that saves and loads player volume and fullscreen settings using ConfigFile at user://settings.cfg."},
    {"id": "dpo_repair_vel", "prompt": "Fix this broken Godot 4 script:\n```gdscript\nextends CharacterBody2D\nvar velocity = Vector2.ZERO\nexport var move_speed = 180\nfunc _physics_process(d):\n\tvelocity = Vector2(1, 0) * move_speed\n\tvelocity = move_and_slide(velocity, Vector2.UP)\n```"},
    {"id": "dpo_repair_yield", "prompt": "Migrate this Godot 3 code to Godot 4:\n```gdscript\nextends Node2D\nonready var anim = $AnimationPlayer\nfunc play_and_wait():\n\tanim.play('open')\n\tyield(anim, 'animation_finished')\n```"},
    {"id": "dpo_repair_conn", "prompt": "Migrate this Godot 3 button handler to Godot 4:\n```gdscript\nextends Control\nonready var btn = $Button\nfunc _ready():\n\tbtn.connect('pressed', self, '_on_btn')\nfunc _on_btn():\n\tprint('clicked')\n```"},
]


def _extract_code(raw: str) -> str:
    m = _CODE_FENCE_RE.search(raw)
    return m.group(1).strip() if m else raw.strip()


def _sample_openai_compatible(
    base_url: str,
    model: str,
    prompt: str,
    k: int,
    temperature: float,
    api_key: str = "not-needed",
) -> list[str]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    samples: list[str] = []
    with httpx.Client(timeout=120.0) as client:
        for _ in range(k):
            resp = client.post(
                url,
                headers=headers,
                json={
                    "model": model,
                    "temperature": temperature,
                    "messages": [
                        {"role": "system", "content": "You are a Godot 4.3+ GDScript expert. Output ONLY valid GDScript 4 code."},
                        {"role": "user", "content": prompt},
                    ],
                },
            )
            resp.raise_for_status()
            samples.append(str(resp.json()["choices"][0]["message"]["content"]))
    return samples


def _sample_hf_peft(
    model_name: str,
    adapter_path: str,
    prompt: str,
    k: int,
    temperature: float,
) -> list[str]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb,
        device_map="auto",
        trust_remote_code=True,
        use_kernels=False,
    )
    model = PeftModel.from_pretrained(base, adapter_path) if adapter_path else base
    model.eval()

    text = tok.apply_chat_template(
        [
            {"role": "system", "content": "You are a Godot 4.3+ GDScript expert. Output ONLY valid GDScript 4 code."},
            {"role": "user", "content": prompt},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tok(text, return_tensors="pt").to(model.device)
    outputs: list[str] = []
    with torch.no_grad():
        gen = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=True,
            temperature=temperature,
            num_return_sequences=k,
        )
        for seq in gen:
            outputs.append(tok.decode(seq[inputs["input_ids"].shape[1] :], skip_special_tokens=True))
    return outputs


def generate_dpo_dataset(
    out_path: Path,
    k: int = 4,
    temperature: float = 0.7,
    godot_bin: str | None = None,
    llm_base_url: str = "",
    llm_model: str = "",
    hf_model: str = "",
    adapter_path: str = "",
) -> dict[str, Any]:
    resolved_godot = godot_bin or os.getenv("GODOT_BIN", "")
    pairs: list[dict[str, Any]] = []
    tasks_with_contrast = 0

    for item in DPO_TRAINING_PROMPTS:
        if llm_base_url and llm_model:
            raw_samples = _sample_openai_compatible(llm_base_url, llm_model, item["prompt"], k=k, temperature=temperature)
        elif hf_model:
            raw_samples = _sample_hf_peft(hf_model, adapter_path, item["prompt"], k=k, temperature=temperature)
        else:
            raise ValueError("Provide either (--llm-base-url and --llm-model) or --hf-model.")

        chosen_list: list[str] = []
        rejected_list: list[str] = []
        for raw in raw_samples:
            code = _extract_code(raw)
            check = check_script_static(code, f"res://scripts/{item['id']}.gd", godot_bin=resolved_godot or None)
            if check.valid:
                chosen_list.append(f"```gdscript\n{code}\n```")
            else:
                rejected_list.append(f"```gdscript\n{code}\n```")

        if chosen_list and rejected_list:
            tasks_with_contrast += 1
            for ch in chosen_list[:2]:
                for rj in rejected_list[:2]:
                    pairs.append(
                        {
                            "task_id": item["id"],
                            "prompt": item["prompt"],
                            "chosen": ch,
                            "rejected": rj,
                        }
                    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(p) for p in pairs) + "\n", encoding="utf-8")
    return {
        "tasks_evaluated": len(DPO_TRAINING_PROMPTS),
        "tasks_with_contrast": tasks_with_contrast,
        "dpo_pairs_written": len(pairs),
        "godot_bin_used": bool(resolved_godot),
        "out_path": str(out_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Compiler-in-the-Loop DPO preference pairs.")
    parser.add_argument("--out-path", default=str(CURRICULUM_DIR / "ex5_dpo_live.jsonl"))
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--godot-bin", default=os.getenv("GODOT_BIN", ""))
    parser.add_argument("--llm-base-url", default="")
    parser.add_argument("--llm-model", default="")
    parser.add_argument("--hf-model", default="")
    parser.add_argument("--adapter-path", default="")
    args = parser.parse_args()

    stats = generate_dpo_dataset(
        out_path=Path(args.out_path),
        k=args.k,
        temperature=args.temperature,
        godot_bin=args.godot_bin or None,
        llm_base_url=args.llm_base_url,
        llm_model=args.llm_model,
        hf_model=args.hf_model,
        adapter_path=args.adapter_path,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
