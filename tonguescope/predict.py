"""Run local tongue attribute inference or evaluate a held-out manifest."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel

from .modeling import load_model, load_processor, read_image, user_messages
from .paths import DATA_DIR, MODEL_DIR, OUTPUT_DIR
from .schema import FIELD_VALUES


@torch.inference_mode()
def predict(model, processor, path: Path, fields=tuple(FIELD_VALUES)) -> dict[str, str | None]:
    image = read_image(path)
    results = {}
    for field in fields:
        prompt = processor.apply_chat_template(user_messages(field), tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(model.device)
        sequences = model.generate(
            **inputs, max_new_tokens=12, do_sample=False, temperature=None, top_p=None, top_k=None
        )
        response = processor.batch_decode(
            sequences[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
        )[0].strip()
        results[field] = response if response in FIELD_VALUES[field] else None
    return results


def evaluate(model, processor, manifest: Path, limit: int | None) -> dict:
    with manifest.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()][:limit]
    if not rows:
        raise ValueError(f"No examples in {manifest}")

    correct: Counter = Counter()
    counts: Counter = Counter()
    invalid: Counter = Counter()
    exact_matches = 0
    for row in rows:
        gold = row["features"]
        prediction = predict(model, processor, DATA_DIR / row["image"], fields=tuple(gold))
        counts.update(gold.keys())
        invalid.update(field for field, value in prediction.items() if value is None)
        correct.update(field for field in gold if prediction[field] == gold[field])
        exact_matches += prediction == gold

    return {
        "samples": len(rows),
        "exact_match_on_labeled_fields": exact_matches / len(rows),
        "fields": {
            field: {
                "labeled_samples": counts[field],
                "invalid_outputs": invalid[field],
                "accuracy": correct[field] / counts[field] if counts[field] else None,
            }
            for field in FIELD_VALUES
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image", type=Path)
    inputs.add_argument("--manifest", type=Path)
    parser.add_argument("--limit", type=int, help="Evaluate only the first N rows of the manifest.")
    parser.add_argument("--model-dir", default=MODEL_DIR, type=Path)
    parser.add_argument("--adapter-dir", default=OUTPUT_DIR / "adapter", type=Path)
    parser.add_argument("--no-4bit", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and (args.manifest is None or args.limit < 1):
        parser.error("--limit requires --manifest and a positive integer")
    if not (args.adapter_dir / "adapter_config.json").is_file():
        parser.error(f"Adapter missing in {args.adapter_dir}. Run python -m tonguescope.train first.")

    processor = load_processor(args.adapter_dir, padding_side="left")
    base_model = load_model(args.model_dir.resolve(), quantized=not args.no_4bit)
    model = PeftModel.from_pretrained(base_model, args.adapter_dir, local_files_only=True).eval()
    if args.image:
        result = predict(model, processor, args.image)
    else:
        result = evaluate(model, processor, args.manifest, args.limit)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
