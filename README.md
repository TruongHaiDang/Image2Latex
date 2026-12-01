# Image2Tex

Nhận dạng công thức LaTeX từ ảnh. [Model](image2tex/model.py) dùng ResNetV2, Vision Transformer và decoder tự hồi quy. [Train](image2tex/train.py) và [inference](image2tex/inference.py) chạy trực tiếp bằng Python.

Chạy các khối lệnh `sh` trực tiếp trong terminal từ thư mục gốc của repo. Khi sao chép, bắt đầu từ lệnh đầu tiên trong khối, ví dụ `mkdir` hoặc `python -m`.

## Cài đặt

Trong Lightning AI Studio, dùng cặp PyTorch và torchvision tương thích với CUDA của Studio.

```sh
python -m pip install -r requirements.txt
```

## Inference

Checkpoint Image2Tex chứa trọng số, cấu hình model và tokenizer. Checkpoint nằm ngoài Git. Sau khi huấn luyện, dùng `checkpoints/best.pt` và thay `formula.png` bằng đường dẫn ảnh cần nhận dạng.

```sh
python -m image2tex.inference formula.png --checkpoint checkpoints/best.pt
```

Có thể truyền nhiều ảnh. Nếu dùng file trọng số `.pth` cũ, thêm `--tokenizer /duong/dan/tokenizer.json` trỏ tới tokenizer đã dùng khi huấn luyện. Dùng `--temperature 0` để giải mã greedy.

## Tải dữ liệu MathWriting-human

Nếu terminal chưa có lệnh `hf`, cài Hugging Face CLI vào môi trường Python đang dùng.

```sh
python -m pip install -U huggingface_hub
```

Chạy từ thư mục gốc của repo để tải 4 file Parquet (khoảng 1,2 GB).

```sh
hf download deepcopy/MathWriting-human \
  default/train/0000.parquet default/train/0001.parquet default/train/0002.parquet default/val/0000.parquet \
  --repo-type dataset --revision refs/convert/parquet --local-dir data/mathwriting-human
```

Dữ liệu train nằm trong `data/mathwriting-human/default/train/` và dữ liệu validation nằm trong `data/mathwriting-human/default/val/`. Lệnh train bên dưới dùng `--data-dir data/mathwriting-human`.

## Tải dữ liệu IM2LaTeX-100K

Tải bộ `shahrukhkhan/im2latex100k` bằng Kaggle CLI hoặc tải ZIP trên trang [IM2LaTeX-100K](https://www.kaggle.com/datasets/shahrukhkhan/im2latex100k) và giải nén vào `data/im2latex100k/`.

```sh
python -m pip install -U kaggle
kaggle datasets download shahrukhkhan/im2latex100k -p data/im2latex100k --unzip
```

Thư mục giải nén cần có `im2latex_train.csv`, `im2latex_validate.csv` và `formula_images_processed/`. Chạy train từ đầu với bộ này bằng lệnh sau.

```sh
python -m image2tex.train --source im2latex100k --data-dir data/im2latex100k --output-dir checkpoints/image2tex-im2latex100k
```

## Tải dữ liệu CROHME 2023

Tải và giải nén `CROHME23.zip` (khoảng 1,8 GB) từ [Zenodo](https://zenodo.org/records/8428035).

```sh
mkdir -p data/crohme2023 &&
  curl -fL --retry 3 'https://zenodo.org/records/8428035/files/CROHME23.zip?download=1' \
    -o data/crohme2023/CROHME23.zip.part &&
  mv data/crohme2023/CROHME23.zip.part data/crohme2023/CROHME23.zip &&
  unzip -oq data/crohme2023/CROHME23.zip -d data/crohme2023
```

Image2Tex tự tìm thư mục chứa `IMG/` và `INKML/` bên dưới `data/crohme2023/`. Chạy train từ đầu với bộ này bằng lệnh sau.

```sh
python -m image2tex.train --source crohme2023 --data-dir data/crohme2023 --output-dir checkpoints/image2tex-crohme2023
```

## Train

Mọi lệnh huấn luyện dùng batch size mặc định là 16. Dùng `--batch-size` để thay đổi.

`--source mathwriting` đọc các shard Parquet tại `default/train/` và `default/val/` bên trong thư mục dữ liệu [MathWriting-human](https://huggingface.co/datasets/deepcopy/MathWriting-human). Có thể dùng `--source im2latex100k` với CSV và thư mục `formula_images_processed`, hoặc `--source crohme2023` với các cặp ảnh PNG và nhãn InkML trong `IMG/{train,val}` và `INKML/{train,val}`.

Huấn luyện MathWriting từ đầu để tạo `checkpoints/best.pt` và `checkpoints/latest.pt`. Image2Tex tạo tokenizer từ tập train nếu không có `--tokenizer`.

```sh
python -m image2tex.train --data-dir data/mathwriting-human
```

Sau đó có thể fine-tune từ checkpoint tốt nhất của lần huấn luyện MathWriting với optimizer mới.

```sh
python -m image2tex.train --data-dir data/mathwriting-human --weights checkpoints/best.pt --output-dir checkpoints/image2tex-finetune
```

Mặc định, checkpoint được lưu trong `checkpoints/` ở thư mục gốc của repo. Dùng `--output-dir` để lưu từng lần huấn luyện vào thư mục riêng. Mỗi epoch lưu `latest.pt`. Checkpoint có validation loss thấp nhất được lưu vào `best.pt`. Dùng `--resume` với `latest.pt` để tiếp tục cùng optimizer, và đặt `--epochs` bằng tổng số epoch mong muốn. Khi resume, mặc định checkpoint được lưu cùng thư mục với file đã đọc.

```sh
python -m image2tex.train --data-dir data/mathwriting-human --resume checkpoints/image2tex-finetune/latest.pt --epochs 8
```
