"""Recognize LaTeX from images using Image2Tex."""

import argparse
import math
import sys
from dataclasses import dataclass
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


@dataclass(frozen=True)
class Prediction:
    """Decoded LaTeX and whether the decoder emitted an end-of-sequence token."""

    latex: str
    reached_eos: bool


class Predictor:
    """Load an Image2Tex checkpoint once and reuse it across images."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: str | torch.device | None = None,
        tokenizer: str | Path | None = None,
    ):
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        model, self.tokenizer, _ = load_checkpoint(checkpoint, tokenizer)
        self.model = model.to(self.device).eval()

    def predict(
        self, image: str | Path | bytes, *, temperature: float = 0
    ) -> Prediction:
        """Read an image path or encoded image bytes. Zero selects greedy decoding."""
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        latex, reached_eos = predict(self.model, self.tokenizer, image, temperature)
        return Prediction(latex=latex, reached_eos=reached_eos)


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, help="Training tokenizer for a weights-only checkpoint")
    parser.add_argument("--temperature", type=float, default=0.2, help="Use 0 for greedy decoding")
    parser.add_argument("--device", help="Device such as cpu or cuda:0 (default: auto)")
    args = parser.parse_args(argv)
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and nonnegative")
    try:
        predictor = Predictor(args.checkpoint, device=args.device, tokenizer=args.tokenizer)
        for path in args.images:
            result = predictor.predict(path, temperature=args.temperature)
            print(result.latex if len(args.images) == 1 else f"{path}\t{result.latex}")
            if not result.reached_eos:
                print(f"{path}: token limit reached before EOS", file=sys.stderr)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
