"""Run local tongue attribute inference or evaluate a held-out manifest."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel

from .modeling import DEFAULT_IMAGE_TOKENS, load_model, load_processor, read_image, user_messages
from .paths import DATA_DIR, MODEL_DIR, OUTPUT_DIR
from .schema import DIAGNOSIS_FIELD, FIELD_VALUES, LABELS

ATTRIBUTE_FIELDS = tuple(field for field, _ in LABELS.values())


@torch.inference_mode()
def predict(model, processor, path: Path, fields=ATTRIBUTE_FIELDS) -> dict[str, str | None]:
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


def evaluate(model, processor, manifest: Path, limit: int | None, predictions_path: Path | None = None) -> dict:
    with manifest.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()][:limit]
    if not rows:
        raise ValueError(f"No examples in {manifest}")

    correct: Counter = Counter()
    counts: Counter = Counter()
    invalid: Counter = Counter()
    exact_matches = 0
    predictions = []
    confusion = Counter()
    for row in rows:
        gold = row["features"]
        prediction = predict(model, processor, DATA_DIR / row["image"], fields=tuple(gold))
        counts.update(gold.keys())
        invalid.update(field for field, value in prediction.items() if value is None)
        correct.update(field for field in gold if prediction[field] == gold[field])
        exact_matches += prediction == gold
        predictions.append({"id": row["id"], "image": row["image"], "gold": gold, "prediction": prediction})
        if DIAGNOSIS_FIELD in gold:
            confusion[(gold[DIAGNOSIS_FIELD], prediction[DIAGNOSIS_FIELD])] += 1

    if predictions_path:
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        predictions_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions), encoding="utf-8"
        )
    result = {
        "samples": len(rows),
        "exact_match_on_labeled_fields": exact_matches / len(rows),
        "fields": {
            field: {
                "labeled_samples": counts[field],
                "correct": correct[field],
                "invalid_outputs": invalid[field],
                "accuracy": correct[field] / counts[field] if counts[field] else None,
            }
            for field in FIELD_VALUES
        },
    }
    if counts[DIAGNOSIS_FIELD]:
        positive, negative = FIELD_VALUES[DIAGNOSIS_FIELD]
        tp = confusion[(positive, positive)]
        tn = confusion[(negative, negative)]
        positives = sum(n for (gold, _), n in confusion.items() if gold == positive)
        negatives = sum(n for (gold, _), n in confusion.items() if gold == negative)
        sensitivity = tp / positives if positives else None
        specificity = tn / negatives if negatives else None
        result["diagnosis"] = {
            "accuracy": correct[DIAGNOSIS_FIELD] / counts[DIAGNOSIS_FIELD],
            "sensitivity": sensitivity,
            "specificity": specificity,
            "balanced_accuracy": (sensitivity + specificity) / 2 if positives and negatives else None,
            "confusion_matrix": {
                gold: {str(pred): confusion[(gold, pred)] for pred in (positive, negative, None)}
                for gold in (positive, negative)
            },
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image", type=Path)
    inputs.add_argument("--manifest", type=Path)
    parser.add_argument("--limit", type=int, help="Evaluate only the first N rows of the manifest.")
    parser.add_argument("--model-dir", default=MODEL_DIR, type=Path)
    parser.add_argument("--adapter-dir", default=OUTPUT_DIR / "adapter", type=Path)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--base-model", action="store_true", help="Evaluate the base model without an adapter.")
    parser.add_argument("--diagnosis", action="store_true", help="Predict the T2DM diagnosis for a single image.")
    parser.add_argument("--predictions", type=Path, help="Save per-image evaluation predictions as JSONL.")
    parser.add_argument("--metrics", type=Path, help="Save evaluation metrics as JSON.")
    args = parser.parse_args()
    if args.limit is not None and (args.manifest is None or args.limit < 1):
        parser.error("--limit requires --manifest and a positive integer")
    if not args.base_model and not (args.adapter_dir / "adapter_config.json").is_file():
        parser.error(f"Adapter missing in {args.adapter_dir}. Run python -m tonguescope.train first.")

    processor_path = args.model_dir if args.base_model else args.adapter_dir
    processor = load_processor(
        processor_path, padding_side="left",
        max_image_tokens=DEFAULT_IMAGE_TOKENS if args.base_model else None,
    )
    base_model = load_model(args.model_dir.resolve(), quantized=not args.no_4bit)
    model = base_model
    if not args.base_model:
        model = PeftModel.from_pretrained(base_model, args.adapter_dir, local_files_only=True)
    model.eval()
    if args.image:
        fields = (DIAGNOSIS_FIELD,) if args.diagnosis else ATTRIBUTE_FIELDS
        result = predict(model, processor, args.image, fields=fields)
    else:
        result = evaluate(model, processor, args.manifest, args.limit, args.predictions)
    if args.metrics:
        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        args.metrics.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
