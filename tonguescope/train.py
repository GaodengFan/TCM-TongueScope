"""Supervised QLoRA fine-tuning on local TonguExpert manifests."""

import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import Trainer, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint

from .modeling import DEFAULT_IMAGE_TOKENS, TongueCollator, load_model, load_processor
from .paths import MANIFEST_DIR, MODEL_DIR, OUTPUT_DIR

LORA_TARGETS = r"model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"


def read_manifest(path: Path, limit: int | None = None) -> list[dict]:
    try:
        with path.open(encoding="utf-8") as source:
            images = [json.loads(line) for line in source if line.strip()]
    except FileNotFoundError as exc:
        raise ValueError(f"Missing {path}. Run python -m tonguescope.prepare first.") from exc
    rows = [
        {"image": row["image"], "field": field, "answer": value}
        for row in images
        for field, value in row["features"].items()
    ]
    if not rows:
        raise ValueError(f"No examples in {path}")
    return rows[:limit]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--manifest-dir", type=Path, default=MANIFEST_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--epochs", type=float, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--max-image-tokens", type=int, default=DEFAULT_IMAGE_TOKENS)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-val-samples", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Resume the latest checkpoint in output-dir.")
    parser.add_argument("--no-4bit", action="store_true", help="Use unquantized LoRA on a larger GPU.")
    args = parser.parse_args()
    positive = (args.epochs, args.learning_rate, args.batch_size, args.gradient_accumulation_steps)
    if min(positive) <= 0 or any(
        limit is not None and limit <= 0 for limit in (args.max_train_samples, args.max_val_samples)
    ):
        parser.error("epochs, learning rate, batch size, accumulation and sample limits must be positive")
    if args.max_steps != -1 and args.max_steps < 1:
        parser.error("--max-steps must be positive or -1 for epoch-based training")
    return args


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    checkpoint = get_last_checkpoint(str(output_dir)) if output_dir.is_dir() else None
    if args.resume and checkpoint is None:
        raise ValueError(f"No checkpoint found in {output_dir}")
    if not args.resume and output_dir.is_dir() and any(output_dir.iterdir()):
        raise ValueError(f"{output_dir} contains a previous run. Use --resume or choose another --output-dir.")

    train_rows = read_manifest(args.manifest_dir / "train.jsonl", args.max_train_samples)
    val_rows = read_manifest(args.manifest_dir / "val.jsonl", args.max_val_samples)
    set_seed(args.seed)
    processor = load_processor(args.model_dir, padding_side="right", max_image_tokens=args.max_image_tokens)
    model = load_model(args.model_dir.resolve(), quantized=not args.no_4bit)
    checkpointing_kwargs = {"use_reentrant": False}
    dtype = model.visual.get_dtype()
    if not args.no_4bit:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=False
        )
        model.visual.to(dtype=dtype)

    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            target_modules=LORA_TARGETS,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
        ),
    )
    model.print_trainable_parameters()

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs=checkpointing_kwargs,
            learning_rate=args.learning_rate,
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
            optim="adamw_torch",
            bf16=dtype == torch.bfloat16,
            fp16=dtype == torch.float16,
            logging_steps=10,
            logging_first_step=True,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            prediction_loss_only=True,
            remove_unused_columns=False,
            label_names=["labels"],
            report_to="none",
            seed=args.seed,
        ),
        train_dataset=train_rows,
        eval_dataset=val_rows,
        data_collator=TongueCollator(processor),
        processing_class=processor,
    )
    train_result = trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_metrics("eval", trainer.evaluate())
    model.config.use_cache = True
    adapter_dir = output_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    print(f"Saved adapter and processor to {adapter_dir}")


if __name__ == "__main__":
    main()
