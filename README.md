# Fine-tune pix2tex trên Lightning AI

Mã huấn luyện, tokenizer và kiến trúc ResNet → ViT → Transformer decoder lấy từ [pix2tex, commit `5c1ac92`](https://github.com/lukas-blecher/LaTeX-OCR/tree/5c1ac929bd19a7ecf86d5fb8d94771c8969fcb80), theo [giấy phép MIT](pix2tex/LICENSE). `pix2tex-finetune.yaml` nạp toàn bộ trọng số nhận dạng từ release chính thức và khởi tạo optimizer mới.

## Chạy từ terminal của Studio

Mở repo trong Lightning AI Studio với Python 3.12 và bộ PyTorch/torchvision tương thích CUDA của Studio. Cài các gói phụ thuộc từ thư mục gốc của repo.

```sh
python -m pip install -r requirements-pix2tex.txt
```

Tải checkpoint gốc vào Studio. Checkpoint khoảng 102 MB và được lưu ngoài Git.

```sh
mkdir -p pix2tex/model/checkpoints && curl -fsSL --retry 3 https://github.com/lukas-blecher/LaTeX-OCR/releases/download/v0.0.1/weights.pth -o pix2tex/model/checkpoints/weights.pth.part && echo 'a63d9141c53d266cb682fb5a8bd83bd5cbe283145e0e78ebdc0f895195a1dfaa  pix2tex/model/checkpoints/weights.pth.part' | sha256sum -c && mv pix2tex/model/checkpoints/weights.pth.part pix2tex/model/checkpoints/weights.pth
```

Chạy các lệnh tải và chuẩn bị dữ liệu trên CPU. Khi đến lệnh `pix2tex.train`, chuyển Studio sang máy có GPU.

### MathWriting-human

Tải bản [MathWriting-human trên Hugging Face](https://huggingface.co/datasets/deepcopy/MathWriting-human), có sẵn ảnh và nhãn LaTeX. Chạy từ thư mục gốc của repo.

```sh
python -m pip install 'pyarrow>=18,<25' 'huggingface-hub>=0.34,<1'
hf download deepcopy/MathWriting-human --repo-type dataset --revision refs/convert/parquet --include 'default/*/*.parquet' --local-dir data/mathwriting-human
python prepare_pix2tex.py --source mathwriting --data-dir data/mathwriting-human
python -m pix2tex.train --config data/pix2tex/mathwriting/config.yaml
```

Checkpoint mới nằm tại `pix2tex_checkpoints/mathwriting/`. Tập test giữ riêng tại `data/pix2tex/mathwriting/test.pkl`.

Test ngẫu nhiên 10 ảnh từ tập test. Script tự chọn checkpoint có epoch và step cao nhất, rồi lưu ảnh gốc, LaTeX `.tex`, ảnh render `*_predicted.png` và `results.csv` trong `test-results/pix2tex-mathwriting/`. Nếu MathText gặp cú pháp chưa hỗ trợ, lỗi được ghi vào CSV và các ảnh còn lại vẫn được xử lý.

```sh
python -m pip install -r requirements-pix2tex.txt
python inference_mathwriting.py
```

Thêm `--seed 42` để dùng lại cùng 10 ảnh khi so sánh checkpoint. Thêm `--checkpoint` và đường dẫn file `.pth` để chọn checkpoint khác.

### CROHME 2023

Tải [bộ chính thức từ Zenodo](https://zenodo.org/records/8428035). Script ghép mỗi PNG offline với nhãn LaTeX trong InkML tương ứng trên cùng split. Ảnh chỉ có nhãn SymLG và mẫu chỉ có nét bút InkML nằm ngoài tập đã chuẩn bị.

```sh
mkdir -p data/crohme2023 && curl -fL --retry 3 'https://zenodo.org/records/8428035/files/CROHME23.zip?download=1' -o data/crohme2023/CROHME23.zip.part && mv data/crohme2023/CROHME23.zip.part data/crohme2023/CROHME23.zip
unzip -oq data/crohme2023/CROHME23.zip -d data/crohme2023
python prepare_pix2tex.py --source crohme2023 --data-dir data/crohme2023
python -m pix2tex.train --config data/pix2tex/crohme2023/config.yaml
```

Checkpoint mới nằm tại `pix2tex_checkpoints/crohme2023/`. Tập test giữ riêng tại `data/pix2tex/crohme2023/test.pkl`.

### Chạy thử với một tập nhỏ

Ví dụ dùng 128 mẫu mỗi split của MathWriting với thư mục và checkpoint riêng. Có thể thay `mathwriting` và đường dẫn dữ liệu bằng CROHME 2023.

```sh
python prepare_pix2tex.py --source mathwriting --data-dir data/mathwriting-human --limit-per-split 128 --run-dir data/pix2tex/mathwriting-smoke
python -m pix2tex.train --config data/pix2tex/mathwriting-smoke/config.yaml
```

### IM2LaTeX-100K

Dùng dữ liệu Kaggle đã giải nén với `im2latex_train.csv`, `im2latex_validate.csv` và thư mục `formula_images_processed`.

```sh
python prepare_pix2tex.py --data-dir data/im2latex100k
python -m pix2tex.train --config pix2tex-finetune.yaml
```

Checkpoint mới nằm tại `pix2tex_checkpoints/finetune/`.

Các lượt chạy mặc định đều nạp `weights.pth` gốc, giữ tokenizer pix2tex và dùng 5 epoch, batch size 8, learning rate `1e-4`. Ví dụ chỉnh `micro_batchsize` cho MathWriting nếu GPU thiếu VRAM bằng `vim data/pix2tex/mathwriting/config.yaml`.
