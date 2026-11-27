"""Prepare IM2LaTeX-100K and train the Image-to-LaTeX model."""

import argparse
import hashlib
import json
import math
import random
import shutil
import subprocess
from collections import defaultdict
from functools import partial
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_DIR / "data" / "im2latex100k"
DATASET_ID = "shahrukhkhan/im2latex100k"
SPLITS = {
    "train": "im2latex_train.csv",
    "validate": "im2latex_validate.csv",
    "test": "im2latex_test.csv",
}
FORMULAS_FILE = "im2latex_formulas.norm.csv"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
WHITE_THRESHOLD = 245
SEED = 42
TOKENIZER_FILE = "tokenizer.json"
BPE_VOCAB_SIZE = 8000
MAX_GENERATED_TOKENS = 768


def save_plot(path):
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def find_dataset(root):
    csv_paths = {}
    for filename in (*SPLITS.values(), FORMULAS_FILE):
        path = next(root.rglob(filename), None)
        if path is None:
            raise FileNotFoundError(f"Missing {filename} under {root}")
        csv_paths[filename] = path

    for candidate in root.rglob("formula_images_processed"):
        if candidate.is_dir() and any(
            path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            for path in candidate.iterdir()
        ):
            return candidate, csv_paths
    raise FileNotFoundError(f"Missing formula_images_processed images under {root}")


def ensure_dataset(root, download_missing):
    try:
        return find_dataset(root)
    except FileNotFoundError:
        if not download_missing:
            raise

    kaggle = shutil.which("kaggle")
    if kaggle is None:
        raise RuntimeError("Install the Kaggle CLI with: python3 -m pip install kaggle")
    root.mkdir(parents=True, exist_ok=True)
    command = [kaggle, "datasets", "download", "-d", DATASET_ID, "-p", str(root), "--unzip", "--force"]
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "Kaggle download failed. Check the CLI output and Kaggle credentials."
        ) from exc
    return find_dataset(root)

def clean_dataset(image_dir, csv_paths, output, batch_size, diagnostics):
    downsample_h, downsample_w = 8, 16

    def export(name, data):
        data.to_csv(output / name, index=False)

    def to_gray(im):
        rgba = Image.new("RGBA", im.size, "white")
        rgba.alpha_composite(im.convert("RGBA"))
        return np.asarray(
            ImageOps.grayscale(rgba.convert("RGB"))
        ).copy()

    # ==================== 1. LOAD LABELS ====================
    splits = {}
    for split, filename in SPLITS.items():
        data = pd.read_csv(csv_paths[filename], dtype="string", keep_default_na=False)
        assert {"formula", "image"}.issubset(data.columns), filename
        data = data[["formula", "image"]].copy()
        data["split"] = split
        data["source_row"] = np.arange(2, len(data) + 2)
        splits[split] = data

    formulas_path = csv_paths[FORMULAS_FILE]
    formulas = pd.read_csv(formulas_path, dtype="string")

    df = pd.concat(splits.values(), ignore_index=True)
    df["image"] = df["image"].str.strip()

    print("========== DATASET ==========")
    print("Split rows:", {k: len(v) for k, v in splits.items()})
    print("Formula dictionary rows:", len(formulas))
    print("Total split rows:", len(df))

    # ==================== 2. IMAGE AUDIT ====================
    image_records = []
    image_errors = []
    hash_groups = defaultdict(list)

    paths = sorted(
        p for p in image_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )

    for path in paths:
        try:
            with Image.open(path) as im:
                im.load()
                mode = im.mode
                w, h = im.size
                gray = to_gray(im)

            ink = gray < WHITE_THRESHOLD
            ys, xs = np.where(ink)

            if len(xs):
                x0, x1 = int(xs.min()), int(xs.max()) + 1
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                bbox_w, bbox_h = x1-x0, y1-y0
            else:
                x0 = y0 = 0
                x1, y1 = w, h
                bbox_w = bbox_h = 0

            digest = hashlib.sha256(
                str(gray.shape).encode() + gray.tobytes()
            ).hexdigest()

            hash_groups[digest].append(path.name)

            image_records.append({
                "image": path.name,
                "path": str(path),
                "width": w,
                "height": h,
                "mode": mode,
                "blank": not ink.any(),
                "bbox_x0": x0,
                "bbox_y0": y0,
                "bbox_x1": x1,
                "bbox_y1": y1,
                "bbox_w": bbox_w,
                "bbox_h": bbox_h,
                "content_ratio": bbox_w*bbox_h/(w*h),
                "ink_ratio": float(ink.mean()),
                "margin_left": x0 if len(xs) else w,
                "margin_right": w-x1 if len(xs) else w,
                "margin_top": y0 if len(xs) else h,
                "margin_bottom": h-y1 if len(xs) else h,
                "pixel_hash": digest
            })
        except Exception as e:
            image_errors.append({
                "image": path.name,
                "error": str(e)
            })

    audit = pd.DataFrame(image_records)
    assert len(audit), "No valid images found"
    assert audit["image"].is_unique, (
        "Duplicate filenames in image directory; "
        "cannot safely map labels by basename."
    )

    export("image_audit.csv", audit)
    export("image_errors.csv", pd.DataFrame(
        image_errors, columns=["image", "error"]
    ))

    duplicate_groups = [
        names for names in hash_groups.values()
        if len(names) > 1
    ]

    print("\n========== IMAGE AUDIT ==========")
    print("Images:", len(paths))
    print("Readable:", len(audit))
    print("Errors:", len(image_errors))
    print("Blank:", int(audit.blank.sum()))
    print("Modes:", audit["mode"].value_counts().to_dict())
    print("Different sizes:",
          len(audit.groupby(["width", "height"])))
    print("Duplicate pixel groups:", len(duplicate_groups))
    print("Redundant images:",
          sum(len(g)-1 for g in duplicate_groups))

    print("\nImage sizes:")
    print(audit.groupby(["width", "height"]).size()
          .sort_values(ascending=False).to_string())

    print("\nPadding statistics:")
    print(audit[[
        "content_ratio", "ink_ratio",
        "margin_left", "margin_right",
        "margin_top", "margin_bottom"
    ]].describe().round(3).to_string())

    image_paths = audit.set_index("image")["path"].to_dict()

    # ==================== 3. IMAGE + LABEL VALIDATION ====================
    df["empty_label"] = (
        df["formula"].isna()
        | df["formula"].fillna("").str.strip().eq("")
    )
    df["empty_image_name"] = (
        df["image"].isna()
        | df["image"].fillna("").eq("")
    )

    df = df.merge(
        audit.drop(columns=["path", "mode"]),
        on="image",
        how="left",
        validate="many_to_one"
    )

    df["missing_image"] = df["width"].isna()
    df["blank"] = df["blank"].astype("boolean").fillna(False).astype(bool)

    df["invalid"] = (
        df["empty_label"]
        | df["empty_image_name"]
        | df["missing_image"]
        | df["blank"]
    )

    invalid = df[df.invalid].copy()
    valid = df[~df.invalid].copy()

    export("invalid_rows.csv", invalid)

    print("\n========== INVALID DATA ==========")
    for split, group in df.groupby("split"):
        print(
            split,
            "rows:", len(group),
            "empty labels:", int(group.empty_label.sum()),
            "missing images:", int(group.missing_image.sum()),
            "blank images:", int(group.blank.sum()),
            "invalid:", int(group.invalid.sum())
        )

    # ==================== 4. LABEL CONFLICTS ====================
    # Same filename with different labels
    name_counts = valid.groupby("image")["formula"].nunique()
    conflict_names = set(name_counts[name_counts > 1].index)

    name_conflicts = valid[
        valid.image.isin(conflict_names)
    ].copy()
    export("label_conflicts.csv", name_conflicts)

    valid = valid[
        ~valid.image.isin(conflict_names)
    ].copy()

    # Same pixel content with different labels
    hash_counts = valid.groupby("pixel_hash")["formula"].nunique()
    conflict_hashes = set(
        hash_counts[hash_counts > 1].index
    )

    pixel_conflicts = valid[
        valid.pixel_hash.isin(conflict_hashes)
    ].copy()
    export("pixel_label_conflicts.csv", pixel_conflicts)

    valid = valid[
        ~valid.pixel_hash.isin(conflict_hashes)
    ].copy()

    print("\n========== LABEL CONFLICTS ==========")
    print("Conflicting filenames:", len(conflict_names))
    print("Conflicting pixel groups:", len(conflict_hashes))

    # ==================== 5. CROSS-SPLIT LEAKAGE ====================
    priority = {"test": 0, "validate": 1, "train": 2}
    valid["priority"] = valid["split"].map(priority)

    valid = valid.sort_values(
        ["priority", "source_row"]
    ).copy()

    duplicate_rows = valid[
        valid.duplicated("pixel_hash", keep="first")
    ].copy()
    export("removed_duplicate_images.csv", duplicate_rows)

    clean = valid.drop_duplicates(
        "pixel_hash", keep="first"
    ).copy()

    formula_counts = clean.groupby("formula")["split"].nunique()
    shared_formulas = set(
        formula_counts[formula_counts > 1].index
    )

    formula_overlap = clean[
        clean.formula.isin(shared_formulas)
    ].copy()
    export("cross_split_formula_overlap.csv", formula_overlap)

    print("\n========== LEAKAGE ==========")
    print("Removed duplicate rows:", len(duplicate_rows))
    print("Shared LaTeX strings across splits:",
          len(shared_formulas))

    # ==================== 6. TOKEN ANALYSIS ====================
    invalid_images = {
        "4e07c591d6.png",
        "53820de48c.png",
        "396d177a9b.png",
        "744cac2f1c.png"
    }

    clean = clean[~(clean.split.eq("train") & clean.image.isin(invalid_images))].copy()
    for split in SPLITS:
        if not clean.split.eq(split).any():
            raise ValueError(f"No usable samples in the {split} split")
    train = clean[clean.split == "train"]

    tokenizer = LatexTokenizer.train(train["formula"], output / TOKENIZER_FILE)
    clean["token_count"] = clean.formula.map(lambda latex: len(tokenizer.encode(latex)) - 2)

    def brace_check(s):
        depth = 0
        escaped = False
        for c in s:
            if escaped:
                escaped = False
                continue
            if c == "\\":
                escaped = True
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth < 0:
                    return False
        return depth == 0

    clean["balanced_braces"] = clean.formula.map(brace_check)
    syntax_suspects = clean[~clean.balanced_braces].copy()
    export("syntax_suspects.csv", syntax_suspects)

    print("\n========== TOKENIZER ==========")
    print("Byte-Level BPE vocabulary size:", tokenizer.vocab_size)
    print(clean.groupby("split")["token_count"]
          .describe(percentiles=[0.5, 0.9, 0.99])
          .round(2).to_string())

    for split in SPLITS:
        group = clean[clean.split == split]
        over_limit = (group["token_count"] + 1 > MAX_GENERATED_TOKENS).sum()
        print(
            f"{split}: {over_limit}/{len(group)} labels exceed the "
            f"{MAX_GENERATED_TOKENS}-token generation limit (including EOS)"
        )

    print("Unbalanced braces:", len(syntax_suspects))

    # ==================== 7. EXPORT CLEAN SPLITS ====================
    for split in SPLITS:
        subset = clean.loc[
            clean.split == split, ["formula", "image"]
        ]
        export(f"im2latex_{split}_clean.csv", subset)

    eff = []
    if diagnostics:
        # ==================== 8. BUCKETING ====================
        # Bucketing uses ORIGINAL dimensions.
        # No image resizing or cropping is applied here.
        def bucket_key(row):
            h = int(row.height)
            w = int(row.width)
            return (
                math.ceil(h/32)*32,
                math.ceil(w/64)*64
            )

        buckets = defaultdict(list)
        for idx, row in clean.iterrows():
            buckets[bucket_key(row)].append(idx)

        batches = []
        for indices in buckets.values():
            random.shuffle(indices)
            for start in range(0, len(indices), batch_size):
                batches.append(indices[start:start+batch_size])

        random.shuffle(batches)

        def efficiency(indices):
            group = clean.loc[indices]
            H, W = int(group.height.max()), int(group.width.max())
            actual = (group.height * group.width).sum()
            return float(actual / (len(indices)*H*W))

        eff = [efficiency(batch) for batch in batches]

        print("\n========== BUCKETING ==========")
        print("Buckets:", len(buckets))
        print("Batches:", len(batches))
        print("Average efficiency:", f"{np.mean(eff):.2%}")
        print("Minimum efficiency:", f"{np.min(eff):.2%}")

        # ==================== 9. DYNAMIC PADDING ====================
        batch_ids = max(batches, key=len)
        group = clean.loc[batch_ids]

        H = int(group.height.max())
        W = int(group.width.max())

        H_pad = math.ceil(H/downsample_h)*downsample_h
        W_pad = math.ceil(W/downsample_w)*downsample_w

        images = torch.ones(
            len(batch_ids), 1, H_pad, W_pad,
            dtype=torch.float32
        )
        valid_mask = torch.zeros(
            len(batch_ids), 1, H_pad, W_pad,
            dtype=torch.bool
        )

        for j, (_, row) in enumerate(group.iterrows()):
            with Image.open(image_paths[row.image]) as im:
                gray = to_gray(im)

            h, w = gray.shape
            images[j, 0, :h, :w] = (
                torch.from_numpy(gray).float()/255
            )
            valid_mask[j, 0, :h, :w] = True

        # ==================== 10. CNN ENCODER ====================
        class TestEncoder(nn.Module):
            def __init__(self, d_model=512):
                super().__init__()
                self.cnn = nn.Sequential(
                    nn.Conv2d(1, 32, 3, stride=(2,2), padding=1),
                    nn.ReLU(),
                    nn.Conv2d(32, 64, 3, stride=(2,2), padding=1),
                    nn.ReLU(),
                    nn.Conv2d(64, 128, 3, stride=(2,2), padding=1),
                    nn.ReLU(),
                    nn.Conv2d(128, 256, 3, stride=(1,2), padding=1),
                    nn.ReLU()
                )
                self.projection = nn.Linear(256, d_model)

            def forward(self, x):
                fmap = self.cnn(x)
                tokens = fmap.flatten(2).transpose(1, 2)
                return fmap, self.projection(tokens)

        encoder = TestEncoder().eval()

        with torch.no_grad():
            feature_map, visual_tokens = encoder(images)

        # ==================== 11. ATTENTION MASK ====================
        # Mark feature positions that intersect the real image.
        # This is a conservative geometric mask, not a
        # guarantee of padding-independent CNN features.
        mask = valid_mask.float()

        with torch.no_grad():
            for layer in encoder.cnn:
                if isinstance(layer, nn.Conv2d):
                    mask = F.max_pool2d(
                        mask,
                        kernel_size=layer.kernel_size,
                        stride=layer.stride,
                        padding=layer.padding
                    )

        feature_mask = mask[:, 0].bool()
        token_mask = feature_mask.flatten(1)

        assert feature_mask.shape[-2:] == feature_map.shape[-2:]
        assert token_mask.shape == visual_tokens.shape[:2]
        assert token_mask.any(dim=1).all()

        print("\n========== CNN SMOKE TEST ==========")
        print("Input:", tuple(images.shape))
        print("Feature map:", tuple(feature_map.shape))
        print("Visual tokens:", tuple(visual_tokens.shape))
        print("Attention mask:", tuple(token_mask.shape))
        print("Valid tokens:", token_mask.sum(1).tolist())
        print("Shape checks: PASS")

        # ==================== 12. VISUAL INSPECTION ====================
        # Show problematic images at readable sizes.
        blank_samples = audit[audit.blank].head(4)
        large_samples = audit[
            (audit.width == 800) & (audit.height == 800)
        ].sample(
            min(4, int(((audit.width == 800) &
                        (audit.height == 800)).sum())),
            random_state=SEED
        )
        normal = audit[(~audit.blank) & (audit.height < 800)]
        normal_samples = normal.sample(min(4, len(normal)), random_state=SEED)

        samples = pd.concat([
            blank_samples, large_samples, normal_samples
        ])

        fig, axes = plt.subplots(
            len(samples), 1,
            figsize=(14, len(samples)*2)
        )
        axes = np.atleast_1d(axes)

        for ax, (_, row) in zip(axes, samples.iterrows()):
            with Image.open(row.path) as im:
                gray = to_gray(im)

            # Crop only for visualization, not dataset mutation.
            if not row.blank:
                margin = 5
                x0 = max(0, int(row.bbox_x0)-margin)
                y0 = max(0, int(row.bbox_y0)-margin)
                x1 = min(gray.shape[1], int(row.bbox_x1)+margin)
                y1 = min(gray.shape[0], int(row.bbox_y1)+margin)
                shown = gray[y0:y1, x0:x1]
            else:
                shown = gray

            ax.imshow(shown, cmap="gray", vmin=0, vmax=255)
            ax.set_title(
                f"{row.image} | {row.width}x{row.height} "
                f"| content={row.content_ratio:.3f}",
                fontsize=9
            )
            ax.axis("off")

        plt.tight_layout()
        plt.savefig(
            output / "visual_inspection.png",
            dpi=150, bbox_inches="tight"
        )
        plt.close()


    # ==================== 13. FINAL SUMMARY ====================
    summary = {
        "images_total": len(paths),
        "images_readable": len(audit),
        "images_corrupt": len(image_errors),
        "images_blank": int(audit.blank.sum()),
        "different_image_sizes": int(
            len(audit.groupby(["width", "height"]))
        ),
        "duplicate_pixel_groups": len(duplicate_groups),
        "original_split_rows": len(df),
        "invalid_rows": len(invalid),
        "filename_conflicts": len(conflict_names),
        "pixel_conflicts": len(conflict_hashes),
        "duplicate_rows_removed": len(duplicate_rows),
        "cross_split_shared_formulas": len(shared_formulas),
        "vocabulary_size": tokenizer.vocab_size,
        "syntax_suspects": len(syntax_suspects),
        "average_padding_efficiency": float(np.mean(eff)) if eff else None,
        "clean_split_rows": {
            split: int((clean.split == split).sum())
            for split in SPLITS
        }
    }

    with open(
        output / "summary.json", "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n========== FINAL SUMMARY ==========")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\nOutput:", output)
    print("Original images and CSV files were not modified.")
    print("LaTeX rendering was not validated.")

    return image_paths


def crop_images(image_paths, output):
    image_output = output / "images"
    image_output.mkdir(parents=True, exist_ok=True)

    splits = ["train", "validate", "test"]
    files = {
        s: pd.read_csv(output / f"im2latex_{s}_clean.csv", keep_default_na=False)
        for s in splits
    }
    names = set(
        pd.concat(files.values(), ignore_index=True)["image"].dropna()
    )
    def preprocess_image(path, margin=5, threshold=245):
        with Image.open(path) as im:
            rgba = Image.new("RGBA", im.size, "white")
            rgba.alpha_composite(im.convert("RGBA"))
            gray = ImageOps.grayscale(rgba.convert("RGB"))

        arr = np.asarray(gray)
        ys, xs = np.where(arr < threshold)

        if len(xs) == 0:
            raise ValueError(f"Blank image: {path.name}")

        x0 = max(0, int(xs.min()) - margin)
        y0 = max(0, int(ys.min()) - margin)
        x1 = min(gray.width, int(xs.max()) + margin + 1)
        y1 = min(gray.height, int(ys.max()) + margin + 1)

        return gray.crop((x0, y0, x1, y1))

    errors = []
    for name in tqdm(sorted(names), desc="Preprocessing"):
        try:
            destination = image_output / name
            preprocess_image(image_paths[name]).save(destination)
        except Exception as e:
            errors.append((name, str(e)))

    print("Images:", len(names))
    print("Errors:", len(errors))
    print("Output:", image_output)
    if errors:
        raise RuntimeError(f"Image preprocessing failed: {errors[:10]}")


class LatexTokenizer:
    special_tokens = ("<pad>", "<bos>", "<eos>", "<unk>")
    max_generated_tokens = MAX_GENERATED_TOKENS

    def __init__(self, path):
        serialized = path.read_bytes()
        self.backend = Tokenizer.from_str(serialized.decode("utf-8"))
        self.backend.encode_special_tokens = True
        self.sha256 = hashlib.sha256(serialized).hexdigest()
        self.vocab_size = self.backend.get_vocab_size()
        self.pad, self.bos, self.eos, self.unk = (
            self.backend.token_to_id(token) for token in self.special_tokens
        )
        self.blocked_tokens = (self.pad, self.bos, self.unk)

    def __setstate__(self, state):
        self.__dict__.update(state)
        # The tokenizer's serialized state omits this flag when workers are spawned.
        self.backend.encode_special_tokens = True

    @classmethod
    def train(cls, formulas, path):
        backend = Tokenizer(models.BPE(unk_token="<unk>"))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=BPE_VOCAB_SIZE,
            special_tokens=list(cls.special_tokens),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        backend.train_from_iterator((formula.strip() for formula in formulas), trainer)
        temp = path.with_suffix(".tmp")
        backend.save(str(temp))
        temp.replace(path)
        return cls(path)

    def encode(self, latex):
        tokens = self.backend.encode(latex.strip(), add_special_tokens=False).ids
        return [self.bos, *tokens, self.eos]

    def decode(self, ids):
        return self.backend.decode(ids, skip_special_tokens=True)


class LegacyLatexTokenizer:
    max_generated_tokens = 512

    def __init__(self, token_to_id):
        self.vocab_size = len(token_to_id)
        self.pad = token_to_id["<pad>"]
        self.bos = token_to_id["<bos>"]
        self.eos = token_to_id["<eos>"]
        self.blocked_tokens = (self.pad, self.bos)
        self.id_to_token = {v: k for k, v in token_to_id.items()}

    def decode(self, ids):
        return " ".join(
            self.id_to_token[token] for token in ids
            if token not in {self.pad, self.bos, self.eos}
        )

class MathDataset(Dataset):
    def __init__(self, split, output, tokenizer, sample_limit=0):
        self.image_dir = output / "images"
        self.tokenizer = tokenizer
        self.df = pd.read_csv(
            output / f"im2latex_{split}_clean.csv", keep_default_na=False
        )
        if 0 < sample_limit < len(self.df):
            self.df = self.df.sample(n=sample_limit, random_state=SEED).reset_index(drop=True)
        self.sizes = []
        for name in self.df["image"]:
            with Image.open(self.image_dir / name) as im:
                self.sizes.append((im.height, im.width))

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        with Image.open(self.image_dir / row["image"]) as im:
            arr = np.array(im.convert("L"), copy=True)

        image = torch.from_numpy(arr).float().unsqueeze(0) / 255
        label = torch.tensor(
            self.tokenizer.encode(row["formula"]), dtype=torch.long
        )
        return image, label

class BucketBatchSampler(Sampler):
    def __init__(self, dataset, batch_size=8, shuffle=True):
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.buckets = {}

        for idx, (h, w) in enumerate(dataset.sizes):
            key = (math.ceil(h / 32), math.ceil(w / 64))
            self.buckets.setdefault(key, []).append(idx)

    def __iter__(self):
        batches = []
        for indices in self.buckets.values():
            indices = indices.copy()
            if self.shuffle:
                random.shuffle(indices)
            for i in range(0, len(indices), self.batch_size):
                batches.append(indices[i:i+self.batch_size])
        if self.shuffle:
            random.shuffle(batches)
        yield from batches

    def __len__(self):
        return sum(
            math.ceil(len(v) / self.batch_size)
            for v in self.buckets.values()
        )

def collate_fn(batch, pad):
    imgs, labels = zip(*batch)

    H = math.ceil(max(x.shape[1] for x in imgs) / 8) * 8
    W = math.ceil(max(x.shape[2] for x in imgs) / 16) * 16
    B = len(imgs)

    images = torch.ones(B, 1, H, W)
    image_mask = torch.zeros(B, H, W, dtype=torch.bool)

    for i, img in enumerate(imgs):
        h, w = img.shape[-2:]
        images[i, :, :h, :w] = img
        image_mask[i, :h, :w] = True

    padded = pad_sequence(
        labels, batch_first=True, padding_value=pad
    )

    decoder_input = padded[:, :-1]
    decoder_target = padded[:, 1:]
    target_mask = decoder_target != pad

    return {
        "images": images,
        "image_mask": image_mask,
        "decoder_input": decoder_input,
        "decoder_target": decoder_target,
        "target_mask": target_mask
    }

D_MODEL = 512
NHEAD = 8
NUM_DECODER_LAYERS = 4
DIM_FEEDFORWARD = 2048
DROPOUT = 0.1
# ==================== 1. 2D POSITIONAL ENCODING ====================
class PositionalEncoding2D(nn.Module):
    def __init__(self, d_model=512):
        super().__init__()
        assert d_model % 4 == 0
        self.d_model = d_model

    def forward(self, x):
        # x: [B, C, H, W]
        B, C, H, W = x.shape
        device = x.device

        quarter = C // 4
        freq = torch.exp(
            torch.arange(quarter, device=device, dtype=torch.float32)
            * (-math.log(10000.0) / max(quarter - 1, 1))
        )

        y = torch.arange(H, device=device).float()
        x_pos = torch.arange(W, device=device).float()

        y_angles = y[:, None] * freq[None, :]
        x_angles = x_pos[:, None] * freq[None, :]

        pe_y = torch.cat(
            [torch.sin(y_angles), torch.cos(y_angles)], dim=-1
        )  # [H, C/2]

        pe_x = torch.cat(
            [torch.sin(x_angles), torch.cos(x_angles)], dim=-1
        )  # [W, C/2]

        pe = torch.cat([
            pe_y[:, None, :].expand(H, W, C // 2),
            pe_x[None, :, :].expand(H, W, C // 2)
        ], dim=-1)  # [H, W, C]

        pe = pe.permute(2, 0, 1).unsqueeze(0)
        return x + pe.to(dtype=x.dtype)


# ==================== 2. TOKEN POSITIONAL ENCODING ====================
class PositionalEncoding1D(nn.Module):
    def __init__(self, d_model=512, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [B, T, D]
        T = x.size(1)
        D = x.size(2)

        position = torch.arange(
            T, device=x.device, dtype=torch.float32
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(
                0, D, 2, device=x.device, dtype=torch.float32
            ) * (-math.log(10000.0) / D)
        )

        pe = torch.zeros(T, D, device=x.device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        return self.dropout(
            x + pe.unsqueeze(0).to(dtype=x.dtype)
        )


# ==================== 3. CNN VISION ENCODER ====================
class CNNEncoder(nn.Module):
    def __init__(self, d_model=512):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=(2, 2), padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 64, 3, stride=(2, 2), padding=1),
            nn.ReLU(),

            nn.Conv2d(64, 128, 3, stride=(2, 2), padding=1),
            nn.ReLU(),

            nn.Conv2d(128, 256, 3, stride=(1, 2), padding=1),
            nn.ReLU()
        )

        self.projection = nn.Conv2d(256, d_model, 1)
        self.position = PositionalEncoding2D(d_model)

    def forward(self, images, image_mask):
        # images: [B, 1, H, W]
        features = self.cnn(images)
        features = self.projection(features)
        features = self.position(features)

        # [B, D, H', W'] -> [B, N, D]
        memory = features.flatten(2).transpose(1, 2)

        # Downsample image mask following CNN geometry.
        mask = image_mask.unsqueeze(1).float()

        for layer in self.cnn:
            if isinstance(layer, nn.Conv2d):
                mask = F.max_pool2d(
                    mask,
                    kernel_size=layer.kernel_size,
                    stride=layer.stride,
                    padding=layer.padding
                )

        # True = padding (PyTorch Transformer convention)
        memory_padding_mask = ~mask[:, 0].flatten(1).bool()

        assert memory.shape[:2] == memory_padding_mask.shape

        return memory, memory_padding_mask


# ==================== 4. TRANSFORMER DECODER ====================
class LatexDecoder(nn.Module):
    def __init__(
        self,
        vocab_size,
        pad,
        d_model=512,
        nhead=8,
        num_layers=4,
        dim_feedforward=2048,
        dropout=0.1
    ):
        super().__init__()

        self.pad = pad
        self.embedding = nn.Embedding(
            vocab_size, d_model, padding_idx=pad
        )

        self.position = PositionalEncoding1D(
            d_model, dropout
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model)
        )

        self.output = nn.Linear(d_model, vocab_size)

    def forward(self, tokens, memory, memory_padding_mask, *, last_token_only=False):
        # tokens: [B, T]
        B, T = tokens.shape

        x = self.embedding(tokens) * math.sqrt(D_MODEL)
        x = self.position(x)

        # Prevent attention to future tokens.
        causal_mask = torch.triu(
            torch.ones(
                T, T,
                device=tokens.device,
                dtype=torch.bool
            ),
            diagonal=1
        )

        target_padding_mask = tokens.eq(self.pad)

        hidden = self.transformer(
            tgt=x,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=target_padding_mask,
            memory_key_padding_mask=memory_padding_mask
        )

        if last_token_only:
            return self.output(hidden[:, -1, :])
        return self.output(hidden)


# ==================== 5. COMPLETE MODEL ====================
class ImageToLatex(nn.Module):
    def __init__(self, vocab_size, pad):
        super().__init__()

        self.encoder = CNNEncoder(D_MODEL)

        self.decoder = LatexDecoder(
            vocab_size=vocab_size,
            pad=pad,
            d_model=D_MODEL,
            nhead=NHEAD,
            num_layers=NUM_DECODER_LAYERS,
            dim_feedforward=DIM_FEEDFORWARD,
            dropout=DROPOUT
        )

    def forward(self, images, image_mask, decoder_input):
        memory, memory_padding_mask = self.encoder(
            images, image_mask
        )

        logits = self.decoder(
            decoder_input,
            memory,
            memory_padding_mask
        )

        return logits


@torch.inference_mode()
def generate_tokens(model, images, image_mask, tokenizer):
    memory, memory_padding_mask = model.encoder(images, image_mask)
    tokens = torch.full(
        (images.size(0), 1), tokenizer.bos, dtype=torch.long, device=images.device
    )
    finished = torch.zeros(images.size(0), dtype=torch.bool, device=images.device)

    for _ in range(tokenizer.max_generated_tokens):
        logits = model.decoder(tokens, memory, memory_padding_mask, last_token_only=True)
        logits[:, tokenizer.blocked_tokens] = float("-inf")
        next_tokens = logits.argmax(dim=-1).masked_fill(finished, tokenizer.pad)
        tokens = torch.cat((tokens, next_tokens[:, None]), dim=1)
        finished |= next_tokens.eq(tokenizer.eos)
        if finished.all():
            break

    return tokens[:, 1:].tolist()


def token_edit_distance(predicted, expected):
    if len(predicted) > len(expected):
        predicted, expected = expected, predicted
    previous = list(range(len(predicted) + 1))
    for row, expected_token in enumerate(expected, start=1):
        current = [row]
        for column, predicted_token in enumerate(predicted, start=1):
            current.append(min(
                current[-1] + 1,
                previous[column] + 1,
                previous[column - 1] + (predicted_token != expected_token),
            ))
        previous = current
    return previous[-1]


@torch.inference_mode()
def validate(model, loader, tokenizer, device):
    model.eval()
    exact_matches = 0
    eos_count = 0
    edits = 0
    reference_tokens = 0
    samples = 0

    for batch in tqdm(loader, desc="Validation (generation)", leave=False):
        predictions = generate_tokens(
            model, batch["images"].to(device), batch["image_mask"].to(device), tokenizer
        )
        for prediction, target in zip(predictions, batch["decoder_target"].tolist()):
            expected = target[:target.index(tokenizer.eos)]
            reached_eos = tokenizer.eos in prediction
            latex = tokenizer.decode(prediction).strip()
            exact = latex == tokenizer.decode(expected)
            if not exact:
                predicted = tokenizer.encode(latex)[1:-1]
                edits += token_edit_distance(predicted, expected)
            exact_matches += reached_eos and exact
            eos_count += reached_eos
            reference_tokens += len(expected)
            samples += 1

    return {
        "val_exact_match": exact_matches / samples,
        "val_token_error_rate": edits / reference_tokens,
        "val_eos_rate": eos_count / samples,
    }


def overfit_batch(loaders, tokenizer, device, steps, output):
    vocab_size = tokenizer.vocab_size
    pad = tokenizer.pad
    log_interval = 25
    learning_rate = 3e-4

    torch.manual_seed(42)

    # Lấy cố định một batch
    batch = next(iter(loaders["train"]))

    images = batch["images"].to(device)
    image_mask = batch["image_mask"].to(device)
    decoder_input = batch["decoder_input"].to(device)
    decoder_target = batch["decoder_target"].to(device)

    # Reset model để kiểm tra khả năng học từ đầu
    model = ImageToLatex(vocab_size, pad).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.0
    )

    criterion = nn.CrossEntropyLoss(ignore_index=pad)

    loss_history = []
    accuracy_history = []

    # ==================== TRAIN ====================
    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        logits = model(images, image_mask, decoder_input)

        loss = criterion(
            logits.reshape(-1, vocab_size),
            decoder_target.reshape(-1)
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        with torch.no_grad():
            predictions = logits.argmax(dim=-1)
            valid = decoder_target.ne(pad)

            correct = ((predictions == decoder_target) & valid).sum()
            total = valid.sum()
            token_accuracy = (correct / total).item()

        loss_history.append(loss.item())
        accuracy_history.append(token_accuracy)

        if step == 1 or step % log_interval == 0:
            print(
                f"Step {step:4d}/{steps} | "
                f"Loss: {loss.item():.4f} | "
                f"Token Accuracy: {token_accuracy:.2%}"
            )

    # ==================== FINAL EVALUATION ====================
    model.eval()

    with torch.no_grad():
        logits = model(images, image_mask, decoder_input)
        predictions = logits.argmax(dim=-1)

        valid = decoder_target.ne(pad)
        token_accuracy = (
            ((predictions == decoder_target) & valid).sum()
            / valid.sum()
        ).item()

        # Một công thức đúng khi tất cả token hợp lệ đều đúng
        sequence_correct = (
            (predictions.eq(decoder_target) | ~valid).all(dim=1)
        )
        sequence_accuracy = sequence_correct.float().mean().item()

    print("\n========== FINAL RESULTS ==========")
    print(f"Final Loss: {loss_history[-1]:.6f}")
    print(f"Token Accuracy: {token_accuracy:.2%}")
    print(f"Teacher-forced Sequence Accuracy: {sequence_accuracy:.2%}")
    print(f"Exact Matches: {sequence_correct.sum().item()}/{images.size(0)}")

    # ==================== VISUALIZATION ====================
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(loss_history)
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Cross Entropy")
    axes[0].grid(True)

    axes[1].plot(accuracy_history)
    axes[1].set_title("Token Accuracy")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(True)

    plt.tight_layout()
    save_plot(output / "overfit.png")

    # ==================== COMPARE PREDICTIONS ====================
    print("\n========== SAMPLE PREDICTIONS ==========")

    for i in range(min(3, images.size(0))):
        target_ids = decoder_target[i][valid[i]].tolist()
        pred_ids = predictions[i][valid[i]].tolist()

        print(f"\nSample {i + 1}")
        print("Target:   ", tokenizer.decode(target_ids))
        print("Predicted:", tokenizer.decode(pred_ids))
        print("Exact:    ", bool(sequence_correct[i].item()))


def train_model(loaders, datasets, tokenizer, device, epochs, checkpoint_dir):
    vocab_size = tokenizer.vocab_size
    pad = tokenizer.pad
    learning_rate = 1e-4
    weight_decay = 1e-4
    grad_clip = 1.0
    patience = 7

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_path = checkpoint_dir / "best_model.pt"
    latest_path = checkpoint_dir / "latest_model.pt"
    history_path = checkpoint_dir / "history.csv"
    validation_samples = len(datasets["validate"])

    use_amp = device.type == "cuda"

    model = ImageToLatex(vocab_size, pad).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=pad)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # ==================== CHECKPOINT ====================
    start_epoch = 1
    best_score = (-1.0, float("-inf"))
    bad_epochs = 0
    history = []

    if latest_path.exists():
        checkpoint = torch.load(
            latest_path,
            map_location=device,
            weights_only=True
        )
        if checkpoint.get("tokenizer_sha256") != tokenizer.sha256:
            raise ValueError(
                f"{latest_path} was saved with a different tokenizer. "
                "Use a new --output-dir to start a Byte-Level BPE run."
            )
        if checkpoint["validation_samples"] != validation_samples:
            raise ValueError("Use the same --val-samples setting when resuming training.")

        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        if use_amp and checkpoint["scaler"]:
            scaler.load_state_dict(checkpoint["scaler"])

        start_epoch = checkpoint["epoch"] + 1
        best_score = tuple(checkpoint["best_score"])
        bad_epochs = checkpoint["bad_epochs"]
        history = checkpoint["history"]

        print(f"Resuming from epoch {start_epoch}")
    else:
        if best_path.exists():
            raise ValueError(
                f"{best_path} already exists without a resumable checkpoint. "
                "Use a new --output-dir to preserve it."
            )
        print("Starting training from scratch")

    # ==================== TRAIN ====================
    def train_epoch(loader):
        model.train()

        total_loss = 0.0
        total_tokens = 0
        correct_tokens = 0

        progress = tqdm(loader, desc="Train", leave=False)

        for batch in progress:
            images = batch["images"].to(
                device, non_blocking=True
            )
            image_mask = batch["image_mask"].to(
                device, non_blocking=True
            )
            decoder_input = batch["decoder_input"].to(
                device, non_blocking=True
            )
            decoder_target = batch["decoder_target"].to(
                device, non_blocking=True
            )

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16 if use_amp else torch.bfloat16,
                enabled=use_amp
            ):
                logits = model(images, image_mask, decoder_input)
                loss = criterion(
                    logits.reshape(-1, vocab_size), decoder_target.reshape(-1)
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            with torch.no_grad():
                valid = decoder_target.ne(pad)
                n_tokens = valid.sum().item()

                predictions = logits.argmax(dim=-1)
                correct = (
                    (predictions == decoder_target) & valid
                ).sum().item()

                total_loss += loss.item() * n_tokens
                total_tokens += n_tokens
                correct_tokens += correct

            progress.set_postfix(
                loss=f"{total_loss / max(total_tokens, 1):.4f}",
                acc=f"{correct_tokens / max(total_tokens, 1):.2%}"
            )

        return (
            total_loss / max(total_tokens, 1),
            correct_tokens / max(total_tokens, 1)
        )


    # ==================== TRAINING LOOP ====================
    print(f"Device: {device}")
    print(f"Train samples: {len(datasets['train']):,}")
    print(f"Validation samples: {validation_samples:,}")
    print(f"Epochs: {epochs}")
    print(f"Checkpoints: {checkpoint_dir}")

    if bad_epochs >= patience:
        print("Early stopping already reached in the saved run.")

    for epoch in range(start_epoch, epochs + 1):
        if bad_epochs >= patience:
            break

        train_loss, train_acc = train_epoch(loaders["train"])
        metrics = validate(model, loaders["validate"], tokenizer, device)
        scheduler.step(metrics["val_token_error_rate"])

        lr = optimizer.param_groups[0]["lr"]

        score = (metrics["val_exact_match"], -metrics["val_token_error_rate"])
        improved = score > best_score

        if improved:
            best_score = score
            bad_epochs = 0
        else:
            bad_epochs += 1

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            **metrics,
            "lr": lr
        }
        history.append(record)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.2%} | "
            f"Val Exact Match: {metrics['val_exact_match']:.2%} | "
            f"Val Token Error Rate: {metrics['val_token_error_rate']:.2%} | "
            f"Val EOS: {metrics['val_eos_rate']:.2%} | "
            f"LR: {lr:.2e}"
            + (" | BEST" if improved else "")
        )

        if improved:
            save_checkpoint({
                "epoch": epoch,
                "model": model.state_dict(),
                **metrics,
                "tokenizer_sha256": tokenizer.sha256,
                "config": {
                    "vocab_size": vocab_size,
                    "d_model": D_MODEL,
                    "nhead": NHEAD,
                    "num_decoder_layers": NUM_DECODER_LAYERS,
                    "dim_feedforward": DIM_FEEDFORWARD,
                    "dropout": DROPOUT
                }
            }, best_path)

        save_checkpoint({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_score": best_score,
            "tokenizer_sha256": tokenizer.sha256,
            "validation_samples": validation_samples,
            "bad_epochs": bad_epochs,
            "history": history
        }, latest_path)

        pd.DataFrame(history).to_csv(
            history_path, index=False
        )

        if bad_epochs >= patience:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    # ==================== RESULTS ====================
    df = pd.DataFrame(history)

    if not df.empty:
        best_row = df.sort_values(
            ["val_exact_match", "val_token_error_rate", "epoch"],
            ascending=[False, True, True]
        ).iloc[0]

        print("\n========== TRAINING RESULTS ==========")
        print(f"Best epoch: {int(best_row['epoch'])}")
        print(f"Best Val Exact Match: {best_row['val_exact_match']:.2%}")
        print(f"Best Val Token Error Rate: {best_row['val_token_error_rate']:.2%}")
        print(f"Best checkpoint: {best_path}")

        fig, axes = plt.subplots(1, 2, figsize=(13, 4))

        axes[0].plot(
            df["epoch"], df["train_loss"], label="Train"
        )
        axes[0].set_title("Training Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].legend()
        axes[0].grid(True)

        axes[1].plot(
            df["epoch"], df["val_exact_match"], label="Exact match"
        )
        axes[1].plot(
            df["epoch"], df["val_token_error_rate"], label="Token error rate"
        )
        axes[1].set_title("Validation (Autoregressive)")
        axes[1].set_xlabel("Epoch")
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()
        save_plot(checkpoint_dir / "training_curves.png")


def save_checkpoint(state, path):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def prepare_data(root, output, batch_size, diagnostics, download_missing):
    marker = output / "prepared.json"
    prepared_files = [
        output / f"im2latex_{split}_clean.csv" for split in SPLITS
    ]
    if marker.is_file():
        prepared_root = json.loads(marker.read_text(encoding="utf-8"))["source"]
        if prepared_root != str(root):
            raise ValueError(f"{output} was prepared from {prepared_root}. Use a different --output-dir.")
        if all(path.is_file() for path in prepared_files) and (output / "images").is_dir() and not diagnostics:
            tokenizer_path = output / TOKENIZER_FILE
            if not tokenizer_path.is_file():
                train = pd.read_csv(output / "im2latex_train_clean.csv", keep_default_na=False)
                tokenizer = LatexTokenizer.train(train["formula"], tokenizer_path)
                print(f"Trained Byte-Level BPE tokenizer with {tokenizer.vocab_size:,} tokens.")
            print(f"Reusing prepared dataset: {output}")
            return

    image_dir, csv_paths = ensure_dataset(root, download_missing)
    output.mkdir(parents=True, exist_ok=True)
    marker.unlink(missing_ok=True)
    image_paths = clean_dataset(image_dir, csv_paths, output, batch_size, diagnostics)
    crop_images(image_paths, output)
    temp = marker.with_suffix(".tmp")
    temp.write_text(json.dumps({"source": str(root)}), encoding="utf-8")
    temp.replace(marker)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Path to an existing extracted IM2LaTeX-100K dataset")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR, help="Parent directory for prepared data and checkpoints")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--val-samples", type=int, default=256, help="Fixed autoregressive validation sample count per epoch. Use 0 for the full split.")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--diagnostics", action="store_true", help="Run the extra data inspection and save the PNG")
    parser.add_argument("--overfit-steps", type=int, default=0, help="Run an isolated single-batch overfit test instead of full training")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or min(args.num_workers, args.overfit_steps, args.val_samples) < 0:
        parser.error("Use positive epochs and batch size, and nonnegative worker, overfit and validation counts")

    root = args.data_dir.expanduser().resolve() if args.data_dir else DEFAULT_DATA_DIR
    output_root = args.output_dir.expanduser().resolve()
    output = output_root / "im2latex_cleaned"
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    try:
        prepare_data(root, output, args.batch_size, args.diagnostics, args.data_dir is None)
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        parser.exit(1, f"{exc}\n")
    if args.prepare_only:
        return

    tokenizer = LatexTokenizer(output / TOKENIZER_FILE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {torch.cuda.get_device_name(device) if device.type == 'cuda' else device}")
    datasets = {
        "train": MathDataset("train", output, tokenizer),
        "validate": MathDataset("validate", output, tokenizer, sample_limit=args.val_samples),
    }
    loaders = {
        split: DataLoader(
            dataset,
            batch_sampler=BucketBatchSampler(dataset, args.batch_size, shuffle=(split == "train")),
            collate_fn=partial(collate_fn, pad=tokenizer.pad),
            num_workers=args.num_workers,
            persistent_workers=args.num_workers > 0,
            pin_memory=device.type == "cuda",
        )
        for split, dataset in datasets.items()
    }

    if args.overfit_steps:
        overfit_batch(loaders, tokenizer, device, args.overfit_steps, output)
        return

    train_model(loaders, datasets, tokenizer, device, args.epochs, output_root / "im2latex_checkpoints")


if __name__ == "__main__":
    main()
