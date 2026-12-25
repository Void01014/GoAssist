"""Multi-Stage QLoRA Curriculum Trainer (`cpt | fim | sft | dpo`) for Local 1.5B & Vast.ai 7B.

Features:
- `--mode cpt`: Raw next-token continued pretraining with sequence packing.
- `--mode fim`: Targeted Smart FIM on Qwen `<|fim_prefix|>...<|fim_suffix|>...<|fim_middle|>`
  with optional **FIM middle-only loss masking** (zero wasted gradients on prefix/suffix!).
- `--mode sft`: ChatML supervised fine-tuning with **assistant-only loss masking**
  (zero wasted gradients on system/user prompts!).
- `--mode dpo`: Compiler-in-the-Loop DPO (`trl.DPOTrainer`) on `(chosen=compiled, rejected=failed)`.
- `--preset local-1.5b|vast-7b`: Tuned defaults for RTX 2000 Ada (8 GB) vs. Vast.ai RTX 4090 (24 GB).
- `--init-adapter <path>`: Stack Stage 2 (SFT) or Stage 3 (DPO) cleanly onto Stage 1 LoRA weights.

Usage examples:
    # Stage 1 (Smart FIM, local 8GB laptop ablation):
    python -m ml.train_qlora_vast --mode fim --preset local-1.5b \\
        --train-file ml/data/curriculum/ex1_smart_fim_train.jsonl \\
        --val-file ml/data/curriculum/ex1_smart_fim_val.jsonl \\
        --output-dir ml/artifacts/stage1_fim_1.5b --fim-middle-only-loss

    # Stage 2 (Surgical SFT stacked on Stage 1):
    python -m ml.train_qlora_vast --mode sft --preset local-1.5b \\
        --init-adapter ml/artifacts/stage1_fim_1.5b \\
        --train-file ml/data/curriculum/sft_curriculum_train.jsonl \\
        --val-file ml/data/curriculum/sft_curriculum_val.jsonl \\
        --output-dir ml/artifacts/stage2_sft_1.5b

    # Stage 3 (Compiler-DPO stacked on Stage 2):
    python -m ml.train_qlora_vast --mode dpo --preset vast-7b \\
        --init-adapter ml/artifacts/stage2_sft_7b \\
        --train-file ml/data/curriculum/ex5_dpo_bootstrap_train.jsonl \\
        --val-file ml/data/curriculum/ex5_dpo_bootstrap_val.jsonl \\
        --output-dir ml/artifacts/stage3_dpo_7b
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

PRESETS: dict[str, dict[str, Any]] = {
    "local-1.5b": {
        "model_name": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "batch_size": 1,
        "grad_accum": 16,
        "max_seq_len": 1024,
        "lora_r": 16,
        "lora_alpha": 32,
        "gradient_checkpointing": True,
    },
    "vast-7b": {
        "model_name": "Qwen/Qwen2.5-Coder-7B-Instruct",
        "batch_size": 2,
        "grad_accum": 8,
        "max_seq_len": 2048,
        "lora_r": 32,
        "lora_alpha": 64,
        "gradient_checkpointing": True,
    },
}


def mask_labels_after_marker(input_ids: list[int], marker_ids: list[int]) -> list[int]:
    """Return labels with all tokens up to and including `marker_ids` masked to -100.

    Used for both:
    - SFT assistant-only loss masking (marker = `<|im_start|>assistant\n`)
    - FIM middle-only loss masking (marker = `<|fim_middle|>`)

    If the marker is not found, returns all -100 to prevent leaking prompt tokens into loss.
    """
    m_len = len(marker_ids)
    if m_len == 0 or len(input_ids) < m_len:
        return [-100] * len(input_ids)

    match_end = -1
    for idx in range(len(input_ids) - m_len, -1, -1):
        if input_ids[idx : idx + m_len] == marker_ids:
            match_end = idx + m_len
            break

    if match_end == -1:
        return [-100] * len(input_ids)

    return [-100] * match_end + list(input_ids[match_end:])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GoAssist Multi-Stage QLoRA Curriculum Trainer.")
    parser.add_argument("--mode", choices=["cpt", "fim", "sft", "dpo"], default="fim")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="vast-7b")
    parser.add_argument("--model-name", default="")
    parser.add_argument("--init-adapter", default="", help="Optional LoRA adapter to continue training from.")
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--val-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=-1, help="If > 0, stop after N optimizer steps (smoke test).")
    parser.add_argument("--max-train-samples", type=int, default=0, help="If > 0, cap training rows before tokenization.")
    parser.add_argument("--max-val-samples", type=int, default=0, help="If > 0, cap validation rows before tokenization.")
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--grad-accum", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.0)
    parser.add_argument("--max-seq-len", type=int, default=0)
    parser.add_argument("--lora-r", type=int, default=0)
    parser.add_argument("--lora-alpha", type=int, default=0)
    parser.add_argument("--dpo-beta", type=float, default=0.1)
    parser.add_argument("--packing", action="store_true", default=False)
    parser.add_argument("--fim-middle-only-loss", action="store_true", default=False)
    parser.add_argument(
        "--turbo-cloud",
        action="store_true",
        default=False,
        help="48GB/80GB cloud GPU speed mode: native bf16 + sdpa + dynamic padding + no grad checkpointing + adamw_torch_fused.",
    )
    parser.add_argument(
        "--save-steps",
        type=int,
        default=0,
        help="If > 0, save intermediate checkpoints every N optimizer steps (save_total_limit=2).",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        default="",
        help="Pass 'auto' to resume if a checkpoint-* directory exists in --output-dir, or an explicit path.",
    )
    return parser.parse_args(argv)


def _default_lr_for_mode(mode: str) -> float:
    return {
        "cpt": 1e-4,
        "fim": 1e-4,
        "sft": 5e-5,
        "dpo": 5e-6,
    }[mode]


def main() -> None:
    args = parse_args()
    preset = PRESETS[args.preset]

    model_name = args.model_name or str(preset["model_name"])
    batch_size = args.batch_size or int(preset["batch_size"])
    grad_accum = args.grad_accum or int(preset["grad_accum"])
    max_seq_len = args.max_seq_len or int(preset["max_seq_len"])
    lora_r = args.lora_r or int(preset["lora_r"])
    lora_alpha = args.lora_alpha or int(preset["lora_alpha"])
    lr = args.lr or _default_lr_for_mode(args.mode)
    use_packing = args.packing or (args.mode in ("cpt", "fim") and not args.fim_middle_only_loss)

    import mlflow
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for QLoRA training.")

    db_path = Path("mlflow.db").resolve().as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")
    mlflow.set_experiment("goassist-curriculum-qlora")

    bf16_ok = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16_ok else torch.float16
    optim_name = "adamw_torch_fused" if args.turbo_cloud else "paged_adamw_8bit"

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.turbo_cloud:
        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=compute_dtype,
            attn_implementation="sdpa",
            device_map="auto",
            trust_remote_code=True,
            use_kernels=False,
        )
        print(f"[turbo-cloud] Loaded {model_name} in native {compute_dtype} with SDPA + dynamic padding + {optim_name}", flush=True)
    else:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            use_kernels=False,
        )
        base_model = prepare_model_for_kbit_training(base_model)
        if preset["gradient_checkpointing"]:
            base_model.gradient_checkpointing_enable()

    lora_config: LoraConfig | None = None
    if args.init_adapter:
        model = PeftModel.from_pretrained(base_model, args.init_adapter, is_trainable=True)
    else:
        model = base_model
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )

    dataset = load_dataset("json", data_files={"train": args.train_file, "validation": args.val_file})
    # Shuffle deterministically BEFORE subsampling so fixed-step ablations cover all repos uniformly
    dataset["train"] = dataset["train"].shuffle(seed=args.seed)
    dataset["validation"] = dataset["validation"].shuffle(seed=args.seed)
    if args.max_train_samples > 0 and len(dataset["train"]) > args.max_train_samples:
        dataset["train"] = dataset["train"].select(range(args.max_train_samples))
    if args.max_val_samples > 0 and len(dataset["validation"]) > args.max_val_samples:
        dataset["validation"] = dataset["validation"].select(range(args.max_val_samples))
    eval_strat = "no" if args.max_steps > 0 else "epoch"
    save_strat = "steps" if args.save_steps > 0 else ("no" if args.max_steps > 0 else "epoch")
    save_kwargs: dict[str, Any] = (
        {"save_steps": args.save_steps, "save_total_limit": 2} if args.save_steps > 0 else {}
    )
    log_steps = 1 if (0 < args.max_steps <= 20) else (5 if args.mode == "dpo" else 10)
    bf16 = torch.cuda.is_bf16_supported()
    run_name = f"{args.mode}-{args.preset}-{Path(args.output_dir).name}"

    resume_arg: bool | str | None = None
    if args.resume_from_checkpoint == "auto":
        out_path = Path(args.output_dir)
        has_ckpt = out_path.is_dir() and any(
            p.is_dir() and p.name.startswith("checkpoint-") for p in out_path.iterdir()
        )
        if has_ckpt:
            resume_arg = True
            print(f"[resume] Resuming {args.mode} from latest checkpoint in {out_path}", flush=True)
    elif args.resume_from_checkpoint:
        resume_arg = args.resume_from_checkpoint
        print(f"[resume] Resuming {args.mode} from explicit checkpoint {resume_arg}", flush=True)

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(
            {
                "mode": args.mode,
                "preset": args.preset,
                "model_name": model_name,
                "init_adapter": args.init_adapter or "none",
                "epochs": args.epochs,
                "max_steps": args.max_steps,
                "train_samples": len(dataset["train"]),
                "val_samples": len(dataset["validation"]),
                "lr": lr,
                "max_seq_len": max_seq_len,
                "packing": use_packing,
                "fim_middle_only_loss": args.fim_middle_only_loss,
                "lora_r": lora_r,
                "lora_alpha": lora_alpha,
            }
        )

        if args.mode == "dpo":
            dpo_cfg = DPOConfig(
                output_dir=args.output_dir,
                num_train_epochs=args.epochs,
                max_steps=args.max_steps,
                per_device_train_batch_size=batch_size,
                gradient_accumulation_steps=grad_accum,
                learning_rate=lr,
                beta=args.dpo_beta,
                max_length=max_seq_len,
                logging_steps=log_steps,
                eval_strategy=eval_strat,
                save_strategy=save_strat,
                bf16=bf16,
                fp16=not bf16,
                optim=optim_name,
                report_to="none",
                **save_kwargs,
            )
            trainer = DPOTrainer(
                model=model,
                args=dpo_cfg,
                train_dataset=dataset["train"],
                eval_dataset=dataset["validation"],
                processing_class=tokenizer,
                peft_config=lora_config,
            )
        elif (args.mode == "fim" and args.fim_middle_only_loss) or args.mode == "sft":
            # Masked-loss tokenization (FIM middle-only or SFT assistant-only)
            marker_str = "<|fim_middle|>" if args.mode == "fim" else "<|im_start|>assistant\n"
            marker_ids = tokenizer.encode(marker_str, add_special_tokens=False)

            def _tokenize_masked(example: dict[str, Any]) -> dict[str, Any]:
                if args.mode == "sft":
                    text = tokenizer.apply_chat_template(
                        example["messages"], tokenize=False, add_generation_prompt=False
                    )
                else:
                    text = str(example["text"])
                enc = tokenizer(
                    text,
                    truncation=True,
                    max_length=max_seq_len,
                    padding=False if args.turbo_cloud else "max_length",
                )
                input_ids = list(enc["input_ids"])
                labels = mask_labels_after_marker(input_ids, marker_ids)
                # Mask pad tokens too
                pad_id = tokenizer.pad_token_id
                labels = [-100 if tid == pad_id else lbl for tid, lbl in zip(input_ids, labels, strict=True)]
                return {"input_ids": input_ids, "attention_mask": enc["attention_mask"], "labels": labels}

            tok_ds = dataset.map(_tokenize_masked, remove_columns=dataset["train"].column_names)
            before_tr, before_va = len(tok_ds["train"]), len(tok_ds["validation"])
            tok_ds = tok_ds.filter(lambda ex: any(lbl != -100 for lbl in ex["labels"]))
            print(
                f"[{args.mode}] Kept non-empty masked rows: "
                f"train={len(tok_ds['train'])}/{before_tr}, val={len(tok_ds['validation'])}/{before_va}"
            )
            if lora_config is not None:
                from peft import get_peft_model

                model = get_peft_model(model, lora_config)

            train_args = TrainingArguments(
                output_dir=args.output_dir,
                num_train_epochs=args.epochs,
                max_steps=args.max_steps,
                per_device_train_batch_size=batch_size,
                gradient_accumulation_steps=grad_accum,
                learning_rate=lr,
                logging_steps=log_steps,
                eval_strategy=eval_strat,
                save_strategy=save_strat,
                bf16=bf16,
                fp16=not bf16,
                optim=optim_name,
                report_to="none",
                **save_kwargs,
            )
            collator = (
                DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, label_pad_token_id=-100)
                if args.turbo_cloud
                else None
            )
            trainer = Trainer(
                model=model,
                args=train_args,
                train_dataset=tok_ds["train"],
                eval_dataset=tok_ds["validation"],
                data_collator=collator,
            )
        else:
            # Packed CPT / FIM training
            sft_cfg = SFTConfig(
                output_dir=args.output_dir,
                num_train_epochs=args.epochs,
                max_steps=args.max_steps,
                per_device_train_batch_size=batch_size,
                gradient_accumulation_steps=grad_accum,
                learning_rate=lr,
                max_length=max_seq_len,
                packing=use_packing,
                dataset_text_field="text",
                logging_steps=log_steps,
                eval_strategy=eval_strat,
                save_strategy=save_strat,
                bf16=bf16,
                fp16=not bf16,
                optim=optim_name,
                report_to="none",
                **save_kwargs,
            )
            trainer = SFTTrainer(
                model=model,
                args=sft_cfg,
                train_dataset=dataset["train"],
                eval_dataset=dataset["validation"],
                processing_class=tokenizer,
                peft_config=lora_config,
            )

        out = trainer.train(resume_from_checkpoint=resume_arg)
        mlflow.log_metric("train_loss", float(out.training_loss))
        trainer.model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        print(f"[{args.mode}] Adapter saved cleanly to {args.output_dir}")


if __name__ == "__main__":
    main()
