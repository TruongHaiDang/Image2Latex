"""Read paired handwriting images and LaTeX from MathWriting and CROHME 2023."""

from collections import defaultdict
from contextlib import closing
from io import BytesIO
from xml.etree import ElementTree

from PIL import Image


def mathwriting_samples(root, split):
    import pyarrow.parquet as parquet

    shards = sorted((root / "default" / split).glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No MathWriting Parquet shards for {split} under {root}/default")
    for shard in shards:
        with closing(parquet.ParquetFile(shard)) as source:
            for batch in source.iter_batches(batch_size=256, columns=["image", "latex"]):
                for row in batch.to_pylist():
                    yield BytesIO(row["image"]["bytes"]), row["latex"]


def crohme_layout(root):
    layouts = [path for path in root.rglob("INKML") if (path.parent / "IMG").is_dir()]
    if len(layouts) != 1:
        raise ValueError(f"Expected one CROHME 2023 directory containing INKML and IMG under {root}")
    return layouts[0].parent


def inkml_latex(path):
    try:
        root = ElementTree.parse(path).getroot()
    except ElementTree.ParseError:
        print(f"Skipping malformed InkML: {path}")
        return None

    labels = {
        node.get("type", "").casefold(): node.text.strip()
        for node in root
        if node.tag.rsplit("}", 1)[-1] == "annotation" and node.text and node.text.strip()
    }
    formula = labels.get("truth") or labels.get("latex") or labels.get("label")
    if formula and formula.startswith("$") and formula.endswith("$"):
        formula = formula.strip("$").strip()
    return formula


def crohme_samples(root, split):
    ink_dir = root / "INKML" / split
    image_dir = root / "IMG" / split
    if not ink_dir.is_dir() or not image_dir.is_dir():
        raise FileNotFoundError(f"Missing CROHME 2023 INKML/IMG directories for {split} under {root}")

    labels_by_path = {}
    labels_by_stem = defaultdict(list)
    for path in ink_dir.rglob("*.inkml"):
        labels_by_path[path.relative_to(ink_dir).with_suffix("")] = path
        labels_by_stem[path.stem].append(path)

    unpaired = 0
    for image in sorted(image_dir.rglob("*.png")):
        stem = image.stem.removesuffix(".inkml")
        label = labels_by_path.get(image.relative_to(image_dir).with_name(stem))
        if label is None:
            candidates = labels_by_stem[stem]
            if len(candidates) == 1:
                label = candidates[0]
        formula = inkml_latex(label) if label else None
        if formula:
            yield image, formula
        else:
            unpaired += 1
    if unpaired:
        print(f"CROHME {split}: {unpaired:,} PNG files without an unambiguous InkML LaTeX label")


def save_handwriting_image(source, path, max_size):
    with Image.open(source) as image:
        image.thumbnail(max_size, Image.Resampling.LANCZOS)
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, "white")
        background.alpha_composite(rgba)
        background.convert("L").save(path, compress_level=1)
