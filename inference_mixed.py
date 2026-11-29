"""Evaluate one Pix2Tex checkpoint on five random images from each dataset."""

import argparse
import csv
import random
from pathlib import Path


def im2latex_eval_samples(root):
    from prepare_pix2tex import im2latex_samples

    image_dir = next(
        (path for path in sorted(root.rglob("formula_images_processed"))
         if path.is_dir() and any(path.glob("*.png"))),
        None,
    )
    if image_dir is None:
        raise FileNotFoundError(f"Cannot find formula_images_processed under {root}")
    for split in ("test", "validate"):
        split_csv = next(iter(sorted(root.rglob(f"im2latex_{split}.csv"))), None)
        if split_csv is not None:
            print(f"IM2LaTeX-100K split: {split_csv}")
            return ((image, formula) for image, formula in im2latex_samples(split_csv, image_dir)
                    if image.is_file())
    raise FileNotFoundError(f"Cannot find im2latex_test.csv or im2latex_validate.csv under {root}")


def sample_five(samples, rng, name):
    chosen = []
    count = 0
    for image, formula in samples:
        if not formula or not formula.strip():
            continue
        count += 1
        if count <= 5:
            chosen.append((image, formula.strip()))
        else:
            index = rng.randrange(count)
            if index < 5:
                chosen[index] = (image, formula.strip())
    if len(chosen) < 5:
        raise ValueError(f"{name} has only {len(chosen)} labeled samples")
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Defaults to the latest MathWriting checkpoint")
    parser.add_argument("--config", type=Path, help="Defaults to config.yaml next to the checkpoint")
    parser.add_argument("--im2latex-dir", type=Path, default=Path("data/im2latex100k"))
    parser.add_argument("--mathwriting-dir", type=Path, default=Path("data/mathwriting-human"))
    parser.add_argument("--output-dir", type=Path, default=Path("test-results/pix2tex-mixed"))
    parser.add_argument("--seed", type=int, help="Reuse a seed to select the same images")
    parser.add_argument("--no-cuda", action="store_true", help="Run on CPU")
    args = parser.parse_args()
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")

    import torch
    import yaml
    from munch import Munch
    from transformers import PreTrainedTokenizerFast

    from inference_mathwriting import CHECKPOINT_DIR, latest_checkpoint, predict
    from latex_render import render_latex
    from pix2tex.dataset.dataset import Im2LatexDataset
    from pix2tex.dataset.handwriting import mathwriting_samples, save_handwriting_image
    from pix2tex.dataset.transforms import test_transform
    from pix2tex.models import get_model
    from pix2tex.utils import parse_args, post_process, seed_everything

    checkpoint = args.checkpoint or latest_checkpoint(CHECKPOINT_DIR)
    if checkpoint is None or not checkpoint.is_file():
        parser.error(f"Checkpoint not found: {checkpoint or CHECKPOINT_DIR}")
    config_path = args.config or checkpoint.with_name("config.yaml")
    if not config_path.is_file():
        parser.error(f"Config not found: {config_path}")

    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(2**32)
    rng = random.Random(seed)
    try:
        selections = {
            "im2latex100k": sample_five(im2latex_eval_samples(args.im2latex_dir), rng, "IM2LaTeX-100K"),
            "mathwriting-human": sample_five(
                mathwriting_samples(args.mathwriting_dir, "test"), rng, "MathWriting-human"
            ),
        }
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    seed_everything(seed)
    config = parse_args(Munch(yaml.safe_load(config_path.read_text(encoding="utf-8"))),
                        no_cuda=args.no_cuda, debug=True)
    dataset = Im2LatexDataset(test=True, batchsize=1, pad=config.pad, max_seq_len=config.max_seq_len,
                              min_dimensions=config.min_dimensions, max_dimensions=config.max_dimensions)
    dataset.patch_size = config.patch_size
    dataset.tokenizer = PreTrainedTokenizerFast(tokenizer_file=config.tokenizer)
    dataset.transform = test_transform
    model = get_model(config)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()

    output = args.output_dir / f"{checkpoint.stem}-seed-{seed}"
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "results.csv"
    print(f"Checkpoint: {checkpoint}\nSeed: {seed}")
    with torch.inference_mode(), csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "image", "expected_latex", "latex", "reached_eos", "exact_match", "render_error"])
        for name, samples in selections.items():
            matches = 0
            for index, (source, expected) in enumerate(samples, start=1):
                stem = output / f"{name}-{index:02d}"
                image = stem.with_name(f"{stem.name}_input.png")
                save_handwriting_image(source, image, config.max_dimensions)
                # The prediction only needs the image. Do not tokenize the ground truth as input.
                prediction, reached_eos, _ = predict(model, dataset, config, "", str(image))
                match = reached_eos and prediction == post_process(expected).strip()
                matches += match
                stem.with_suffix(".tex").write_text(prediction, encoding="utf-8")
                rendered = stem.with_name(f"{stem.name}_predicted.png")
                render_error = ""
                try:
                    render_latex(prediction, rendered)
                except Exception as error:
                    rendered.unlink(missing_ok=True)
                    render_error = str(error)
                writer.writerow([name, image.name, expected, prediction, reached_eos, match, render_error])
                print(f"\n{image.name}\nExpected:  {expected}\nPredicted: {prediction}")
            print(f"\n{name}: {matches}/5 exact matches")
    print(f"\nResults: {csv_path}")


if __name__ == "__main__":
    main()
