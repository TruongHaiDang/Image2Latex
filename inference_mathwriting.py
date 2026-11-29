"""Run a pix2tex checkpoint on 10 random images from the MathWriting test split."""

import argparse
import csv
import random
import re
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch
import yaml
from munch import Munch

from latex_render import render_latex
from pix2tex.dataset.dataset import Im2LatexDataset
from pix2tex.models import get_model
from pix2tex.utils import parse_args, post_process, seed_everything, token2str


CHECKPOINT_DIR = Path("pix2tex_checkpoints/mathwriting")
CHECKPOINT_PATTERN = re.compile(r"mathwriting_e(\d+)_step(\d+)\.pth")


def latest_checkpoint(directory):
    candidates = []
    for path in directory.glob("mathwriting_e*_step*.pth"):
        match = CHECKPOINT_PATTERN.fullmatch(path.name)
        if match and path.is_file():
            epoch, step = map(int, match.groups())
            candidates.append((epoch, step, path))
    return max(candidates)[2] if candidates else None


def predict(model, dataset, config, truth, filename):
    _, image = dataset.prepare_data(np.array([(truth, filename)], dtype=object))
    if image is None:
        raise ValueError(f"Could not prepare test image: {filename}")
    tokens = model.generate(image.to(config.device), temperature=config.temperature)[0].cpu()
    token_count = tokens.numel()
    eos = (tokens == config.eos_token).nonzero(as_tuple=True)[0]
    reached_eos = eos.numel() > 0
    if reached_eos:
        tokens = tokens[:eos[0].item()]
    prediction = post_process(token2str(tokens, dataset.tokenizer)[0])
    return prediction, reached_eos, token_count


@torch.inference_mode()
def run(args, config, seed):
    seed_everything(seed)
    dataset = Im2LatexDataset().load(str(args.data))
    samples = [sample for bucket in dataset.data.values() for sample in bucket]
    chosen = random.Random(seed).sample(samples, min(10, len(samples)))
    if not chosen:
        raise ValueError(f"No test images in {args.data}")

    dataset.update(
        tokenizer=config.tokenizer, max_seq_len=config.max_seq_len,
        pad=config.pad, test=True, shuffle=False, batchsize=1,
    )
    model = get_model(config)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.eval()

    output_dir = args.output_dir / f"{args.checkpoint.stem}-seed-{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoint: {args.checkpoint}\nDevice: {config.device}\nSeed: {seed}")
    print(f"Selected {len(chosen)} of {len(samples)} test images from {args.data}")

    results = []
    report = []
    for index, (truth, filename) in enumerate(chosen, start=1):
        source = Path(filename)
        stem = f"{index:02d}-{source.stem}"
        original_path = output_dir / f"{stem}_original{source.suffix}"
        latex_path = output_dir / f"{stem}.tex"
        render_path = output_dir / f"{stem}_predicted.png"
        result = {
            "image": original_path.name, "expected_latex": truth, "latex": "",
            "generated_tokens": 0, "reached_eos": False, "exact_match": False,
            "inference_error": "", "render_error": "",
        }
        lines = [f"[{index:02d}] {original_path.name}", f"Expected:  {truth}"]
        try:
            copyfile(source, original_path)
            prediction, reached_eos, token_count = predict(model, dataset, config, truth, filename)
            result.update(
                latex=prediction, generated_tokens=token_count, reached_eos=reached_eos,
                exact_match=reached_eos and prediction == post_process(truth).strip(),
            )
            lines.append(f"Predicted: {prediction}")
            if not reached_eos:
                lines.append("Reached the token limit without EOS.")
            latex_path.write_text(prediction, encoding="utf-8")

            try:
                render_latex(prediction, render_path)
                lines.append(f"Rendered:  {render_path.name}")
            except Exception as error:
                render_path.unlink(missing_ok=True)
                result["render_error"] = str(error)
                lines.append(f"Render failed: {error}")
        except Exception as error:
            latex_path.unlink(missing_ok=True)
            render_path.unlink(missing_ok=True)
            result["inference_error"] = str(error)
            lines.append(f"Inference failed: {error}")
        results.append(result)
        report.append("\n".join(lines))
        print(f"\n{report[-1]}")

    matches = sum(result["exact_match"] for result in results)
    rendered = sum(not (result["inference_error"] or result["render_error"]) for result in results)
    summary = (f"Exact LaTeX matches (after whitespace normalization): {matches}/{len(results)}\n"
               f"Rendered predictions: {rendered}/{len(results)}")
    csv_path = output_dir / "results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    report_path = output_dir / "predictions.txt"
    report_path.write_text("\n\n".join([*report, summary]) + "\n", encoding="utf-8")
    print(f"\n{summary}\nResults: {csv_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Defaults to the latest MathWriting epoch and step")
    parser.add_argument("--config", type=Path, default=CHECKPOINT_DIR / "config.yaml")
    parser.add_argument("--data", type=Path, default=Path("data/pix2tex/mathwriting/test.pkl"))
    parser.add_argument("--output-dir", type=Path, default=Path("test-results/pix2tex-mathwriting"))
    parser.add_argument("--seed", type=int, help="Reuse a seed to select the same test images")
    parser.add_argument("--no-cuda", action="store_true", help="Run on CPU")
    args = parser.parse_args()

    if args.checkpoint is None:
        args.checkpoint = latest_checkpoint(CHECKPOINT_DIR)
        if args.checkpoint is None:
            parser.error(f"No MathWriting checkpoint found in {CHECKPOINT_DIR}")
    for path in (args.checkpoint, args.config, args.data):
        if not path.is_file():
            parser.error(f"File not found: {path}")
    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(2**32)
    if not 0 <= seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.no_cuda:
        config["gpu_devices"] = []
    run(args, parse_args(Munch(config), no_cuda=args.no_cuda, debug=True), seed)


if __name__ == "__main__":
    main()
