import argparse
import json
import math
import csv
import random
import re
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch
from PIL import Image, ImageOps

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train_image2latex import (
    TOKENIZER_FILE,
    ImageToLatex,
    LatexTokenizer,
    LegacyLatexTokenizer,
    generate_tokens,
)


# ==================== CONFIG ====================

ROOT = Path(__file__).resolve().parent

parser = argparse.ArgumentParser(description="Recognize LaTeX formulas from 10 randomly selected images.")
parser.add_argument("--model-dir", type=Path, default=ROOT, help="Training --output-dir")
parser.add_argument("--input-dir", type=Path, help="Image directory (default: im2latex_cleaned/images under --model-dir)")
parser.add_argument("--output-dir", type=Path, default=ROOT / "test-results")
args = parser.parse_args()

CHECKPOINT = args.model_dir / "im2latex_checkpoints/best_model.pt"
PREPARED_DIR = args.model_dir / "im2latex_cleaned"
INPUT_DIR = args.input_dir if args.input_dir is not None else PREPARED_DIR / "images"
OUTPUT_DIR = args.output_dir

extensions = {
    ".png", ".jpg", ".jpeg",
    ".bmp", ".webp", ".tif", ".tiff"
}

if not INPUT_DIR.is_dir():
    parser.error(f"Image directory does not exist: {INPUT_DIR}")

available_images = [
    path for path in INPUT_DIR.iterdir()
    if path.is_file() and path.suffix.lower() in extensions
]
if not available_images:
    parser.error(f"No supported image files in {INPUT_DIR}")

image_paths = random.sample(available_images, k=min(10, len(available_images)))
print(f"Selected {len(image_paths)} of {len(available_images)} images from {INPUT_DIR}")

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Device:", DEVICE)


# ==================== LOAD MODEL ====================

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

tokenizer_sha256 = checkpoint.get("tokenizer_sha256")
if tokenizer_sha256 is None:
    with (PREPARED_DIR / "vocab.json").open(encoding="utf-8") as f:
        tokenizer = LegacyLatexTokenizer(json.load(f))
else:
    tokenizer = LatexTokenizer(PREPARED_DIR / TOKENIZER_FILE)
    if tokenizer.sha256 != tokenizer_sha256:
        parser.exit(1, "Tokenizer does not match this checkpoint. Use the original training directory.\n")

model = ImageToLatex(vocab_size=tokenizer.vocab_size, pad=tokenizer.pad).to(DEVICE)
model.load_state_dict(checkpoint["model"])
model.eval()

print("Model loaded successfully")
print("Epoch:", checkpoint.get("epoch"))
if "val_exact_match" in checkpoint:
    print(f"Validation exact match: {checkpoint['val_exact_match']:.2%}")
    print(f"Validation token error rate: {checkpoint['val_token_error_rate']:.2%}")
else:
    print("Validation loss:", checkpoint.get("val_loss", checkpoint.get("best_val_loss")))


# ==================== PREPROCESS ====================

def preprocess_image(path, margin=5, threshold=245):
    with Image.open(path) as im:
        rgba = Image.new("RGBA", im.size, "white")
        rgba.alpha_composite(im.convert("RGBA"))
        gray = ImageOps.grayscale(rgba.convert("RGB"))

    arr = np.asarray(gray)

    ys, xs = np.where(arr < threshold)

    if len(xs) == 0:
        raise ValueError("Blank image")

    x0 = max(0, int(xs.min()) - margin)
    y0 = max(0, int(ys.min()) - margin)
    x1 = min(gray.width, int(xs.max()) + margin + 1)
    y1 = min(gray.height, int(ys.max()) + margin + 1)

    gray = gray.crop((x0, y0, x1, y1))

    arr = np.array(gray, copy=True)

    image = torch.from_numpy(arr).float() / 255.0

    h, w = image.shape

    H = math.ceil(h / 8) * 8
    W = math.ceil(w / 16) * 16

    images = torch.ones(1, 1, H, W)
    images[0, 0, :h, :w] = image

    image_mask = torch.zeros(
        1, H, W, dtype=torch.bool
    )

    image_mask[0, :h, :w] = True

    return (
        images.to(DEVICE),
        image_mask.to(DEVICE)
    )


# ==================== INFERENCE ====================

@torch.inference_mode()
def predict(path):
    images, image_mask = preprocess_image(path)

    tokens, = generate_tokens(model, images, image_mask, tokenizer)
    return tokenizer.decode(tokens), tokenizer.eos in tokens, len(tokens)


# ==================== RENDER LATEX ====================

def render_latex(latex, output_path):
    latex = latex.strip()

    if latex.startswith("$") and latex.endswith("$"):
        latex = latex.strip("$").strip()

    # MathText can parse whitespace after a script operator as the script itself.
    latex = re.sub(r"\\[^a-zA-Z]|([_^])\s+", lambda match: match[1] or match[0], latex)

    fig = plt.figure(figsize=(12, 3))

    try:
        fig.text(
            0.5,
            0.5,
            f"${latex}$",
            fontsize=24,
            ha="center",
            va="center"
        )

        fig.savefig(
            output_path,
            dpi=200,
            bbox_inches="tight",
            pad_inches=0.2,
            facecolor="white"
        )
    finally:
        plt.close(fig)


# ==================== PROCESS SAMPLED IMAGES ====================

results = []

for index, path in enumerate(image_paths, start=1):
    print("\n" + "=" * 60)
    print(f"[{index}/{len(image_paths)}] {path.name}")

    result = {
        "image": path.name,
        "latex": "",
        "generated_tokens": 0,
        "reached_eos": False,
        "inference_error": "",
        "render_error": ""
    }

    try:
        original_path = OUTPUT_DIR / f"{path.stem}_original{path.suffix}"
        copyfile(path, original_path)
        print("Original:", original_path)

        latex, reached_eos, token_count = predict(path)

        result["latex"] = latex
        result["generated_tokens"] = token_count
        result["reached_eos"] = reached_eos

        print("LaTeX:", latex)
        print("Generated tokens:", token_count)
        print("Reached EOS:", reached_eos)

        if not reached_eos:
            print("Warning: Maximum token limit reached")

        latex_path = OUTPUT_DIR / f"{path.stem}.tex"

        latex_path.write_text(
            latex,
            encoding="utf-8"
        )

        try:
            render_path = (
                OUTPUT_DIR / f"{path.stem}_predicted.png"
            )

            render_latex(latex, render_path)

            print("Rendered:", render_path)

        except Exception as e:
            result["render_error"] = str(e)
            print("Render failed:", e)

    except Exception as e:
        result["inference_error"] = str(e)
        print("Inference failed:", e)

    results.append(result)


# ==================== SAVE RESULTS ====================

csv_path = OUTPUT_DIR / "results.csv"

with open(csv_path, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "image",
            "latex",
            "generated_tokens",
            "reached_eos",
            "inference_error",
            "render_error"
        ]
    )

    writer.writeheader()
    writer.writerows(results)

print("\n" + "=" * 60)
print("Total images:", len(results))
print("Inference success:", sum(
    not r["inference_error"] for r in results
))
print("Inference failed:", sum(
    bool(r["inference_error"]) for r in results
))
print("Render failed:", sum(
    bool(r["render_error"]) for r in results
))
print("Results saved to:", OUTPUT_DIR)
