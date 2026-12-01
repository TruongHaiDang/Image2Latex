"""Read formula datasets and batch images of matching sizes."""

import csv
import random
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, Sampler

from .model import BOS, EOS, PAD


def mathwriting(root, split):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ValueError("MathWriting requires PyArrow. Install image2tex with the [train] extra.") from exc

    files = sorted((root / "default" / split).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet shards for {split} in {root / 'default'}")
    for file in files:
        with pq.ParquetFile(file) as parquet:
            for batch in parquet.iter_batches(batch_size=256, columns=["image", "latex"]):
                for item in batch.to_pylist():
                    yield item["image"]["bytes"], item["latex"]


def im2latex(root, split):
    suffix = "validate" if split == "val" else split
    manifest = next(iter(sorted(root.rglob(f"im2latex_{suffix}.csv"))), None)
    image_dirs = [
        path for path in sorted(root.rglob("formula_images_processed")) if path.is_dir()
    ]
    if manifest is None or not image_dirs:
        raise FileNotFoundError(f"Missing {suffix} CSV or formula_images_processed in {root}")
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            name = row["image"].strip()
            filenames = (name,) if Path(name).suffix else (name, f"{name}.png")
            path = next(
                (directory / filename for directory in image_dirs for filename in filenames
                 if (directory / filename).is_file()),
                None,
            )
            if path is None:
                raise FileNotFoundError(f"{manifest}: image {name!r} missing in {root}")
            yield path, row["formula"]


def crohme(root, split):
    layouts = [p.parent for p in root.rglob("INKML") if (p.parent / "IMG").is_dir()]
    if len(layouts) != 1:
        raise ValueError(f"Expected one CROHME directory with INKML and IMG in {root}")
    ink = layouts[0] / "INKML" / split
    images = layouts[0] / "IMG" / split
    if not ink.is_dir() or not images.is_dir():
        raise FileNotFoundError(f"Missing INKML or IMG split {split}")
    by_stem = defaultdict(list)
    for path in ink.rglob("*.inkml"):
        by_stem[path.stem].append(path)
    for path in sorted(images.rglob("*.png")):
        stem = path.stem.removesuffix(".inkml")
        label = ink / path.relative_to(images).with_name(stem + ".inkml")
        if not label.is_file():
            candidates = by_stem[stem]
            if len(candidates) != 1:
                continue
            label = candidates[0]
        try:
            annotations = {
                node.get("type", "").casefold(): node.text.strip()
                for node in ElementTree.parse(label).getroot()
                if node.tag.endswith("annotation") and node.text and node.text.strip()
            }
        except ElementTree.ParseError:
            continue
        formula = next((annotations[key] for key in ("truth", "latex", "label")
                        if key in annotations), "")
        if formula:
            yield path, formula.removeprefix("$").removesuffix("$").strip()


def csv_formulas(root, split):
    """Read image paths and LaTeX strings from a split manifest."""
    manifest = root / f"{split}.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        if not {"image", "latex"}.issubset(rows.fieldnames or []):
            raise ValueError(f"{manifest}: expected columns image and latex")
        for row in rows:
            path = (row["image"] or "").strip()
            formula = row["latex"]
            if not path or not formula or not formula.strip():
                raise ValueError(f"{manifest}:{rows.line_num}: image and latex are required")
            yield root / path, formula


SOURCES = {
    "mathwriting": mathwriting,
    "im2latex100k": im2latex,
    "crohme2023": crohme,
    "csv": csv_formulas,
}


def load_image(source, config):
    stream = BytesIO(source) if isinstance(source, bytes) else source
    with Image.open(stream) as image:
        image.thumbnail((config.max_width, config.max_height), Image.Resampling.LANCZOS)
        canvas = Image.new("RGBA", image.size, "white")
        canvas.alpha_composite(image.convert("RGBA"))
        return canvas.convert("L")


def padded_size(size, config):
    return tuple(
        max(2 * config.patch_size, dimension + (-dimension % config.patch_size))
        for dimension in size
    )


def image_tensor(image, config):
    canvas = Image.new("L", padded_size(image.size, config), color=255)
    canvas.paste(image, (0, 0))
    pixels = np.array(canvas, dtype=np.float32)
    pixels -= np.float32(255 * 0.7931)
    pixels *= np.float32(1 / (255 * 0.1738))
    return torch.from_numpy(pixels).unsqueeze(0)


class FormulaDataset(Dataset):
    def __init__(self, samples, tokenizer, config, cache_dir):
        self.config = config
        self.items = []
        self.buckets = defaultdict(list)
        skipped = 0
        for source, formula in samples:
            if not formula or not formula.strip():
                skipped += 1
                continue
            ids = tokenizer.encode(formula.strip(), add_special_tokens=False).ids
            if len(ids) + 2 > config.max_seq_len:
                skipped += 1
                continue
            image = load_image(source, config)
            if isinstance(source, bytes):
                source = cache_dir / f"{len(self.items)}.png"
                image.save(source, compress_level=1)
            self.buckets[padded_size(image.size, config)].append(len(self.items))
            self.items.append((source, [BOS, *ids, EOS]))
        if not self.items:
            raise ValueError("Split has no usable formula images")
        print(f"{len(self.items):,} samples, {skipped:,} skipped", flush=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        source, ids = self.items[index]
        return image_tensor(load_image(source, self.config), self.config), torch.tensor(ids)


class BucketBatches(Sampler):
    def __init__(self, buckets, batch_size, shuffle):
        self.buckets = buckets
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __iter__(self):
        batches = []
        for bucket in self.buckets.values():
            indices = random.sample(bucket, len(bucket)) if self.shuffle else bucket
            batches.extend(indices[i:i + self.batch_size]
                           for i in range(0, len(indices), self.batch_size))
        if self.shuffle:
            random.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return sum((len(bucket) + self.batch_size - 1) // self.batch_size
                   for bucket in self.buckets.values())


def collate(items):
    images, tokens = zip(*items)
    return torch.stack(images), pad_sequence(tokens, batch_first=True, padding_value=PAD)
