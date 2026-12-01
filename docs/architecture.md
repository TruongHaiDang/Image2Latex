# Image2Tex architecture and methods

Image2Tex estimates a LaTeX token sequence conditioned on a grayscale image of one mathematical expression. The image encoder retains a spatial sequence so that each decoder position can attend to different parts of the expression.

![Image2Tex architecture, from image preprocessing and visual encoding to autoregressive LaTeX generation](architecture.svg)

## Image preprocessing

Images are resized with Lanczos interpolation to fit within 192 × 672 pixels (height × width), preserving aspect ratio. Transparent pixels are composited on white before grayscale conversion. The image is placed at the top left of a white canvas whose height and width are rounded up to a multiple of 16, with a minimum of 32 pixels per axis. For an 8-bit pixel value $I$, the normalized input is $(I/255 - 0.7931)/0.1738$.

During training, images with the same padded shape are grouped into batches. This keeps spatial dimensions uniform within each batch and lets different batches use different spatial grids. Training and prediction share these transformations. [Preprocessing and batching](../image2tex/data.py)

## Encoder and decoder

Let $B$ be the batch size, $H$ and $W$ the padded image dimensions, $N = 1 + (H/16)(W/16)$ the number of visual tokens, $T$ the prefix length, and $V$ the output vocabulary dimension. The following shapes use the default model width of 256.

| Stage | Output shape | Operation |
| --- | --- | --- |
| Preprocessing | $B \times 1 \times H \times W$ | Normalize the padded grayscale image |
| ResNetV2 backbone | $B \times 1024 \times (H/16) \times (W/16)$ | Run three residual stages with 2, 3, and 7 blocks and an overall stride of 16 |
| Hybrid embedding | $B \times (N-1) \times 256$ | Project each feature-map cell through a 1 × 1 convolution, then flatten the spatial grid in row-major order |
| Visual positions | $B \times N \times 256$ | Add learned positions from the top-left slice of a 12 × 42 grid and prepend a learned class token with its own position |
| Vision Transformer | $B \times N \times 256$ | Apply four 8-head self-attention blocks and final layer normalization |
| Text decoder | $B \times T \times V$ | Embed the prefix, apply four 8-head decoder layers, and project to vocabulary logits |

The decoder uses causally masked self-attention followed by cross-attention over all visual tokens, including the class token. The feed-forward layers use gated linear units. At the maximum image size, the encoder passes 505 visual tokens to the decoder. [Architecture implementation](../image2tex/model.py)

## Training objective

For training from scratch, Image2Tex learns a byte-level BPE tokenizer from the training split, with a target vocabulary size of 8,000. The model uses the resulting vocabulary size. Token IDs 0, 1, and 2 represent `[PAD]`, `[BOS]`, and `[EOS]`, respectively. The default maximum labeled sequence length is 512 tokens including the two boundary tokens. Longer labels and empty formulas are skipped.

Training uses teacher forcing. Given formula tokens $y_1,\ldots,y_L$, the decoder receives `[BOS]` followed by $y_1,\ldots,y_L$. The targets are $y_1,\ldots,y_L$ followed by `[EOS]`. The objective is next-token cross-entropy averaged over non-padding targets:

$$
\mathcal{L} =
-\frac{1}{M}
\sum_{(b,t)\in\mathcal{I}}
\log p_\theta(y_{b,t}\mid y_{b,<t},x_b),
\qquad
M = |\mathcal{I}|.
$$

Here $\mathcal{I}$ is the set of non-padding target positions and $x_b$ is the input image. The trainer uses Adam with a default learning rate of $10^{-4}$, gradient-norm clipping at 1.0, and a default maximum batch size of 16. Validation loss selects `best.pt`. Reported validation token accuracy is computed under teacher forcing over the same non-padding positions. [Training implementation](../image2tex/train.py)

## Autoregressive inference

The encoder runs once per image. Starting at `[BOS]`, the decoder scores the next token from the current prefix and the encoded image. Temperature zero selects the highest-scoring token. Positive temperatures sample from roughly the top 10% of vocabulary logits. The selected token is appended until `[EOS]` or the configured token cap is reached. The checkpoint tokenizer decodes the result. The API exposes the termination status as `Prediction.reached_eos`. [Prediction implementation](../image2tex/inference.py)

## Checkpoints and evaluation

The bundled tokenizer and configuration belong to their checkpoint. The default-width model with an 8,000-dimensional output head has **25,498,880 parameters**, with 12,855,232 in the image encoder and 12,643,648 in the decoder. These counts were measured on the converted MathWriting checkpoint. Its legacy tokenizer contains 1,175 entries while its output head retains 8,000 logits. Newly trained checkpoints size the head from their own tokenizer.

The intended inputs are cropped expressions. Full-page recognition would require a separate step to find and crop each formula. Generated text may contain repeated tokens, malformed markup, or an incomplete formula. The pipeline returns raw LaTeX text.

For a reproducible benchmark, record the dataset revision and evaluation split, checkpoint hash, decoder settings, and normalization applied to references and predictions. Evaluate free-running predictions on a held-out test split with exact match and normalized edit distance. Keep the normalization policy explicit because different LaTeX strings can render the same formula. Benchmark scores for Image2Tex are pending.

## References

- Deng, Kanervisto, Ling, and Rush. 2017. [Image-to-Markup Generation with Coarse-to-Fine Attention](https://arxiv.org/abs/1609.04938).
- Dosovitskiy et al. 2021. [An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929).
- Gervais, Fadeeva, and Maksai. [MathWriting: A Dataset for Handwritten Mathematical Expression Recognition](https://arxiv.org/abs/2404.10690).
- He, Zhang, Ren, and Sun. 2016. [Identity Mappings in Deep Residual Networks](https://arxiv.org/abs/1603.05027).
- Sennrich, Haddow, and Birch. 2016. [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909).
- Vaswani et al. 2017. [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- The hybrid encoder derives from Lukas Blecher’s [pix2tex / LaTeX-OCR](https://github.com/lukas-blecher/LaTeX-OCR). [Upstream MIT notice](../LICENSE-pix2tex).
