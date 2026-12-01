"""Train or fine-tune Image2Tex on paired formula images and LaTeX."""

import argparse
import math
import random
from dataclasses import replace
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import SOURCES, BucketBatches, FormulaDataset, collate
from .model import PAD, Image2Tex, ModelConfig, load_checkpoint, save_checkpoint, validate_tokenizer


CHECKPOINT_DIR = Path("checkpoints")


def train_tokenizer(samples):
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        (formula.strip() for _, formula in samples if formula and formula.strip()),
        trainer=trainers.BpeTrainer(
            vocab_size=8000, special_tokens=["[PAD]", "[BOS]", "[EOS]", "[UNK]"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    return tokenizer


def run_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    loss_sum = token_count = correct = 0
    with torch.set_grad_enabled(optimizer is not None):
        for images, tokens in loader:
            images, tokens = images.to(device), tokens.to(device)
            targets = tokens[:, 1:]
            logits = model(images, tokens[:, :-1])
            count = targets.ne(PAD).sum()
            loss = F.cross_entropy(
                logits.transpose(1, 2), targets, ignore_index=PAD, reduction="sum",
            )
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                (loss / count).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            loss_sum += loss.detach().item()
            token_count += count.item()
            correct += (logits.detach().argmax(dim=-1).eq(targets) & targets.ne(PAD)).sum().item()
    return loss_sum / token_count, correct / token_count


def train(args):
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = args.resume.parent if args.resume else CHECKPOINT_DIR

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def samples(split):
        return islice(SOURCES[args.source](args.data_dir, split), args.limit_per_split)

    if args.resume or args.weights:
        model, tokenizer, state = load_checkpoint(args.resume or args.weights, args.tokenizer)
    else:
        tokenizer = (Tokenizer.from_file(str(args.tokenizer)) if args.tokenizer
                     else train_tokenizer(samples("train")))
        config = replace(ModelConfig(), num_tokens=tokenizer.get_vocab_size())
        validate_tokenizer(tokenizer, config)
        model = Image2Tex(config)
        state = {}

    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    first_epoch, best_loss = 1, float("inf")
    if args.resume:
        if "optimizer" not in state:
            raise ValueError("--resume requires an Image2Tex training checkpoint with optimizer state")
        optimizer.load_state_dict(state["optimizer"])
        first_epoch = state["epoch"] + 1
        best_loss = state["best_loss"]
    if first_epoch > args.epochs:
        raise ValueError(f"Set --epochs to at least {first_epoch} to continue training")

    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / "best.pt"
    latest_path = output_dir / "latest.pt"
    if latest_path.exists() and (args.resume is None or args.resume.resolve() != latest_path.resolve()):
        raise ValueError(f"{latest_path} already exists. Resume it or choose another output directory")
    if args.resume and not best_path.exists():
        best_loss = float("inf")

    with TemporaryDirectory(prefix="images-", dir=output_dir) as cache:
        loaders = {}
        for split in ("train", "val"):
            print(f"Indexing {split}", flush=True)
            cache_dir = Path(cache) / split
            cache_dir.mkdir()
            dataset = FormulaDataset(samples(split), tokenizer, model.config, cache_dir)
            loaders[split] = DataLoader(
                dataset,
                batch_sampler=BucketBatches(dataset.buckets, args.batch_size, split == "train"),
                collate_fn=collate, num_workers=args.workers, pin_memory=device.type == "cuda",
            )

        for epoch in range(first_epoch, args.epochs + 1):
            random.seed(args.seed + epoch)
            torch.manual_seed(args.seed + epoch)
            train_loss, _ = run_epoch(model, loaders["train"], device, optimizer)
            val_loss, val_accuracy = run_epoch(model, loaders["val"], device)
            improved = val_loss < best_loss
            if improved:
                best_loss = val_loss
            training_state = {
                "epoch": epoch, "optimizer": optimizer.state_dict(),
                "best_loss": best_loss, "val_loss": val_loss, "val_accuracy": val_accuracy,
            }
            if improved:
                save_checkpoint(best_path, model, tokenizer, **training_state)
            save_checkpoint(latest_path, model, tokenizer, **training_state)
            print(f"Epoch {epoch} | train loss {train_loss:.4f} | "
                  f"val loss {val_loss:.4f} | val token accuracy {val_accuracy:.2%}", flush=True)


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--source", choices=SOURCES, default="mathwriting")
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument(
        "--output-dir", type=Path,
        help="Directory for checkpoints (default: ./checkpoints, or the --resume file's directory)",
    )
    parser.add_argument("--tokenizer", type=Path)
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--weights", type=Path, help="Initialize model weights with a fresh optimizer")
    checkpoint.add_argument("--resume", type=Path, help="Continue from an Image2Tex training checkpoint")
    parser.add_argument("--epochs", type=int, default=5, help="Total epochs including completed epochs")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Maximum samples per batch (default: %(default)s)")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-per-split", type=int)
    parser.add_argument("--device", help="Device such as cpu or cuda:0 (default: auto)")
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size) < 1 or args.workers < 0 or not 0 < args.lr < math.inf:
        parser.error("Use positive epochs, batch size and learning rate, and nonnegative workers")
    if args.limit_per_split is not None and args.limit_per_split < 1:
        parser.error("--limit-per-split must be positive")
    try:
        train(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
