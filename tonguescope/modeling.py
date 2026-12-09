"""Qwen2-VL loading, multimodal prompts and response-only supervision."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration

from .paths import DATA_DIR, MODEL_DIR
from .schema import question

MIN_IMAGE_TOKENS = 64
DEFAULT_IMAGE_TOKENS = 256
PIXELS_PER_TOKEN = 28 * 28


def load_processor(path: Path, *, padding_side: str, max_image_tokens: int | None = None):
    image_options = {}
    if max_image_tokens is not None:
        if max_image_tokens < MIN_IMAGE_TOKENS:
            raise ValueError(f"max_image_tokens must be at least {MIN_IMAGE_TOKENS}")
        image_options = {
            "min_pixels": MIN_IMAGE_TOKENS * PIXELS_PER_TOKEN,
            "max_pixels": max_image_tokens * PIXELS_PER_TOKEN,
        }
    processor = AutoProcessor.from_pretrained(
        path,
        use_fast=False,
        local_files_only=True,
        **image_options,
    )
    image_processor = processor.image_processor
    image_processor.size = {
        "shortest_edge": image_processor.min_pixels,
        "longest_edge": image_processor.max_pixels,
    }
    processor.tokenizer.padding_side = padding_side
    return processor


def load_model(path: Path = MODEL_DIR, *, quantized: bool):
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch installation and an NVIDIA GPU are required.")

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    options: dict[str, Any] = {}
    if quantized:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
            llm_int8_skip_modules=["visual", "lm_head"],
        )
    return Qwen2VLForConditionalGeneration.from_pretrained(
        path,
        torch_dtype=dtype,
        device_map={"": torch.cuda.current_device()},
        attn_implementation="sdpa",
        local_files_only=True,
        use_safetensors=True,
        **options,
    )


def user_messages(field: str) -> list[dict]:
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question(field)}]}]


def read_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


@dataclass
class TongueCollator:
    processor: Any

    def __call__(self, rows: list[dict]) -> dict[str, torch.Tensor]:
        prompts = []
        texts = []
        images = []
        for row in rows:
            messages = user_messages(row["field"])
            prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            conversation = [*messages, {"role": "assistant", "content": row["answer"]}]
            text = self.processor.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=False
            )
            if not text.startswith(prompt):
                raise ValueError("The chat template changed the prompt when adding the answer.")
            prompts.append(prompt)
            texts.append(text)
            images.append(read_image(DATA_DIR / row["image"]))

        inputs = self.processor(text=texts, images=images, padding=True, return_tensors="pt")
        # A single image placeholder expands to grid_t * grid_h * grid_w / merge_size² tokens.
        tokenizer = self.processor.tokenizer
        tokenized_prompts = tokenizer(prompts, add_special_tokens=False)["input_ids"]
        image_token_id = tokenizer.convert_tokens_to_ids(self.processor.image_token)
        merge_area = self.processor.image_processor.merge_size**2
        input_ids = inputs["input_ids"]
        labels = input_ids.clone().masked_fill(~inputs["attention_mask"].bool(), -100)

        for index, (prompt_ids, grid) in enumerate(zip(tokenized_prompts, inputs["image_grid_thw"], strict=True)):
            image_position = prompt_ids.index(image_token_id)
            image_tokens = int(grid.prod().item()) // merge_area
            expanded_prompt = (
                prompt_ids[:image_position] + [image_token_id] * image_tokens + prompt_ids[image_position + 1 :]
            )
            prompt_length = len(expanded_prompt)
            if input_ids[index, :prompt_length].tolist() != expanded_prompt:
                raise ValueError("The tokenized prompt does not match the training sequence prefix.")
            labels[index, :prompt_length] = -100
            if not labels[index].ne(-100).any():
                raise ValueError("Training sequence contains no answer tokens.")

        inputs["labels"] = labels
        return dict(inputs)
