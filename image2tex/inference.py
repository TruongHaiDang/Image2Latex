"""Recognize LaTeX from images using Image2Tex."""

import argparse
import math
import sys
from pathlib import Path

import torch

from .data import image_tensor, load_image
from .model import EOS, load_checkpoint


def predict(model, tokenizer, source, temperature=0.2):
    image = load_image(source, model.config)
    device = next(model.parameters()).device
    tensor = image_tensor(image, model.config).unsqueeze(0).to(device)
    ids = model.generate(tensor, temperature)
    reached_eos = EOS in ids
    if reached_eos:
        ids = ids[:ids.index(EOS)]
    if tokenizer.decoder is None:
        # Older vocabularies store spaces as explicit byte-level markers.
        ids_to_text = tokenizer.decode(ids, skip_special_tokens=True)
        latex = ids_to_text.replace(" ", "").replace("Ġ", " ")
    else:
        latex = tokenizer.decode(ids, skip_special_tokens=True)
    return latex.strip(), reached_eos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, help="Training tokenizer for a weights-only checkpoint")
    parser.add_argument("--temperature", type=float, default=0.2, help="Use 0 for greedy decoding")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and nonnegative")
    try:
        model, tokenizer, _ = load_checkpoint(args.checkpoint, args.tokenizer)
        model.to(args.device).eval()
        for path in args.images:
            latex, reached_eos = predict(model, tokenizer, path, args.temperature)
            print(latex if len(args.images) == 1 else f"{path}\t{latex}")
            if not reached_eos:
                print(f"{path}: token limit reached before EOS", file=sys.stderr)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
