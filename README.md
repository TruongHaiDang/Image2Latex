# Image2Tex

Train a model to recognize LaTeX from images of individual math formulas. Image2Tex uses a ResNetV2 and Vision Transformer encoder with an autoregressive decoder.

![Image2Tex architecture showing the visual encoder, decoder cross-attention, and autoregressive token generation](docs/architecture.svg)

[Architecture and methods](docs/architecture.md) · [Cite Image2Tex](CITATION.cff)

## Install

Run the commands in a POSIX shell with Python 3.10 or later and Git. On a CUDA machine, use a PyTorch and torchvision build compatible with your driver. The command selects CUDA when available and otherwise runs on CPU.

```sh
git clone https://github.com/TruongHaiDang/Image2Latex.git &&
cd Image2Latex &&
python -m pip install '.[mathwriting]'
```

Run the remaining commands from the `Image2Latex` directory.

## Download MathWriting and train

This downloads the full train and validation splits (about 1.2 GB) and trains for five epochs. Use a CUDA GPU for full-dataset training. Keep disk space available for the downloaded files, the image cache, and the checkpoints.

```sh
hf download deepcopy/MathWriting-human \
  default/train/0000.parquet default/train/0001.parquet default/train/0002.parquet default/val/0000.parquet \
  --repo-type dataset --revision refs/convert/parquet --local-dir data/mathwriting-human &&
image2tex train --source mathwriting --data-dir data/mathwriting-human \
  --output-dir checkpoints/mathwriting --epochs 5
```

The first completed epoch writes `checkpoints/mathwriting/best.pt` and `checkpoints/mathwriting/latest.pt`. Subsequent epochs update `latest.pt` and replace `best.pt` when validation loss improves. Both checkpoints contain the weights, model config, and tokenizer. [MathWriting-human](https://huggingface.co/datasets/deepcopy/MathWriting-human)

## Download a checkpoint

You can download a pretrained model checkpoint from [Kaggle Models](https://www.kaggle.com/models/ngtrnghi/image2latex).

## Demo

[Download the Image2Tex demo app](https://1drv.ms/u/c/6241281cf752d04c/IQDYpAzunskhTZRy0vNAqw2LAeeE_Yjry9eLIXGFZ1jm1xE?e=rveCgg).

Apple silicon only.

## Predict

Paste this block and enter the path to your formula image when prompted. The command loads the checkpoint produced above and prints the recognized LaTeX to standard output.

```sh
printf 'Formula image path: '
IFS= read -r image_path &&
image2tex predict --checkpoint checkpoints/mathwriting/best.pt --temperature 0 -- "$image_path"
```

## Python API

Install the Image2Tex package in your application's Python environment. Import `Predictor` from `image2tex` and construct it with the path to your trained checkpoint. Reuse the instance across images. Its `predict(image)` method accepts a path or encoded image bytes and returns a `Prediction` with `latex` and `reached_eos` fields. Greedy decoding is the default.

The public API and prediction flow are in [inference.py](image2tex/inference.py). See [data.py](image2tex/data.py) for preprocessing and dataset readers, [model.py](image2tex/model.py) for architecture and checkpoint loading, and [train.py](image2tex/train.py) for training.

## Train on another dataset

### IM2LaTeX-100K

Configure Kaggle CLI credentials before running this block. It downloads and extracts the dataset, then writes the best model to `checkpoints/im2latex100k/best.pt`. [IM2LaTeX-100K](https://www.kaggle.com/datasets/shahrukhkhan/im2latex100k)

```sh
python -m pip install kaggle &&
kaggle datasets download shahrukhkhan/im2latex100k -p data/im2latex100k --unzip &&
image2tex train --source im2latex100k --data-dir data/im2latex100k \
  --output-dir checkpoints/im2latex100k
```

### CROHME 2023

Install `curl` and `unzip` before running this block. It downloads and extracts the dataset, then writes the best model to `checkpoints/crohme2023/best.pt`. [CROHME 2023](https://zenodo.org/records/8428035)

```sh
mkdir -p data/crohme2023 &&
curl -fL --retry 3 'https://zenodo.org/records/8428035/files/CROHME23.zip?download=1' \
  -o data/crohme2023/CROHME23.zip.part &&
mv data/crohme2023/CROHME23.zip.part data/crohme2023/CROHME23.zip &&
unzip -oq data/crohme2023/CROHME23.zip -d data/crohme2023 &&
image2tex train --source crohme2023 --data-dir data/crohme2023 \
  --output-dir checkpoints/crohme2023
```

### Your own dataset

Put images and UTF-8 manifests named `train.csv` and `val.csv` under `data/my-formulas/`. Each manifest needs `image` and `latex` columns. Image paths are relative to `data/my-formulas/`. Use CSV quoting for labels containing commas or double quotes.

```sh
image2tex train --source csv --data-dir data/my-formulas --output-dir checkpoints/my-formulas
```

## Resume training

This continues the MathWriting run from `latest.pt` until it reaches eight total epochs.

```sh
image2tex train --source mathwriting --data-dir data/mathwriting-human \
  --resume checkpoints/mathwriting/latest.pt --epochs 8
```

Use `--weights` instead of `--resume` when starting a new run with existing weights and a fresh optimizer. Use a fresh output directory for each new run. Run `image2tex train --help` or `image2tex predict --help` for all options.

The ResNetV2 and Vision Transformer encoder derives from pix2tex. See the [pix2tex MIT notice](LICENSE-pix2tex).
