"""Local storage paths shared by the command-line entry points."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
MODEL_DIR = ROOT / "models" / "Qwen2-VL-2B-Instruct"
DATA_DIR = ROOT / "data" / "tonguexpert"
ARCHIVE = DATA_DIR / "raw" / "TonguExpertDatabase.zip"
IMAGE_DIR = DATA_DIR / "images"
MANIFEST_DIR = DATA_DIR / "prepared"
OUTPUT_DIR = ROOT / "outputs" / "qwen2-vl-tonguexpert"
