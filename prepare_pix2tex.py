"""Prepare IM2LaTeX-100K, MathWriting-human, or CROHME 2023 for pix2tex."""

import argparse
import csv
from collections import defaultdict
from itertools import islice
from pathlib import Path

import imagesize
import yaml
from tqdm import tqdm
from transformers import PreTrainedTokenizerFast

from pix2tex.dataset.dataset import Im2LatexDataset
from pix2tex.dataset.handwriting import (
    crohme_layout,
    crohme_samples,
    mathwriting_samples,
    save_handwriting_image,
)


def im2latex_samples(csv_path, image_dir):
    with csv_path.open(encoding="utf-8-sig", newline="") as split_file:
        for row in csv.DictReader(split_file):
            image = image_dir / row["image"].strip()
            if not image.is_file() and not image.suffix:
                image = image.with_suffix(".png")
            yield image, row["formula"]


def prepare_split(samples, config, tokenizer, output_path):
    patch = config["patch_size"]
    min_width, min_height = config["min_width"], config["min_height"]
    max_width, max_height = config["max_width"], config["max_height"]
    buckets = defaultdict(list)
    kept = skipped = 0

    for image, formula in tqdm(samples, desc=output_path.stem, unit="images"):
        width, height = imagesize.get(str(image))
        if width <= 0 or height <= 0:
            raise ValueError(f"Missing or unreadable image: {image}")
        padded_width = max(width, min_width)
        padded_height = max(height, min_height)
        padded_width += -padded_width % patch
        padded_height += -padded_height % patch
        formula = (formula or "").strip()
        if (not formula or padded_width > max_width or padded_height > max_height
                or len(tokenizer.encode(formula, verbose=False)) + 2 > config["max_seq_len"]):
            skipped += 1
            continue
        buckets[padded_width, padded_height].append((formula, str(image.resolve())))
        kept += 1

    if not kept:
        raise ValueError(f"No usable samples for {output_path}")

    dataset = Im2LatexDataset()
    dataset.data = dict(buckets)
    dataset.tokenizer = tokenizer
    dataset.patch_size = patch
    dataset.min_dimensions = (min_width, min_height)
    dataset.max_dimensions = (max_width, max_height)
    dataset.update(pad=False, test=False, max_seq_len=config["max_seq_len"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(".pkl.tmp")
    dataset.save(temporary_path)
    temporary_path.replace(output_path)
    print(f"{output_path}: {kept:,} samples, {skipped:,} skipped (image size or formula length)")


def prepare_im2latex(root, config, tokenizer):
    image_dir = next(
        (path for path in root.rglob("formula_images_processed")
         if path.is_dir() and any(path.glob("*.png"))),
        None,
    )
    if image_dir is None:
        raise FileNotFoundError(f"Cannot find formula_images_processed images under {root}")

    for filename, key in (("im2latex_train.csv", "data"), ("im2latex_validate.csv", "valdata")):
        csv_path = next(root.rglob(filename), None)
        if csv_path is None:
            raise FileNotFoundError(f"Cannot find {filename} under {root}")
        prepare_split(im2latex_samples(csv_path, image_dir), config, tokenizer, Path(config[key]))


def converted_images(samples, output_dir, max_size):
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, (source, formula) in enumerate(samples):
        path = output_dir / f"{index:07d}.png"
        save_handwriting_image(source, path, max_size)
        yield path, formula


def prepare_handwriting(args, config, tokenizer):
    root = args.data_dir.resolve()
    run_dir = args.run_dir or Path("data/pix2tex") / args.source
    if args.source == "crohme2023":
        root = crohme_layout(root)
        read_samples = crohme_samples
    else:
        read_samples = mathwriting_samples
    config.update(data=str(run_dir / "train.pkl"), valdata=str(run_dir / "val.pkl"), name=run_dir.name)
    max_size = (config["max_width"], config["max_height"])
    for split in ("train", "val", "test"):
        samples = islice(read_samples(root, split), args.limit_per_split)
        images = converted_images(samples, run_dir / "images" / split, max_size)
        prepare_split(images, config, tokenizer, run_dir / f"{split}.pkl")
    run_config = run_dir / "config.yaml"
    run_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(f"Training config: {run_config}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("im2latex100k", "mathwriting", "crohme2023"),
                        default="im2latex100k")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing source data")
    parser.add_argument("--config", type=Path, default=Path("pix2tex-finetune.yaml"))
    parser.add_argument("--run-dir", type=Path, help="Output directory for a handwriting dataset")
    parser.add_argument("--limit-per-split", type=int, help="Use the first N handwriting samples per split")
    args = parser.parse_args()
    if args.limit_per_split is not None and args.limit_per_split < 1:
        parser.error("--limit-per-split must be positive")
    if args.source == "im2latex100k" and (args.run_dir or args.limit_per_split):
        parser.error("--run-dir and --limit-per-split apply to handwriting datasets")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=config["tokenizer"])

    if args.source == "im2latex100k":
        prepare_im2latex(args.data_dir.resolve(), config, tokenizer)
    else:
        prepare_handwriting(args, config, tokenizer)


if __name__ == "__main__":
    main()
