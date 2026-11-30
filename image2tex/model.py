"""ResNetV2 and vision transformer encoder with an autoregressive decoder."""

from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from timm.models.layers import StdConv2dSame
from timm.models.resnetv2 import ResNetV2
from timm.models.vision_transformer import VisionTransformer
from timm.models.vision_transformer_hybrid import HybridEmbed
from tokenizers import Tokenizer
from torch import nn
from x_transformers import Decoder, TransformerWrapper


@dataclass(frozen=True)
class ModelConfig:
    max_height: int = 192
    max_width: int = 672
    max_seq_len: int = 512
    num_tokens: int = 8000
    patch_size: int = 16
    dim: int = 256
    heads: int = 8
    encoder_depth: int = 4
    num_layers: int = 4
    backbone_layers: tuple = (2, 3, 7)


PAD, BOS, EOS = 0, 1, 2


class ImageEncoder(VisionTransformer):
    def __init__(self, config):
        backbone = ResNetV2(
            layers=config.backbone_layers, num_classes=0, global_pool="",
            in_chans=1, preact=False, stem_type="same", conv_layer=StdConv2dSame,
        )
        stride = 2 ** (len(config.backbone_layers) + 1)
        if config.patch_size % stride:
            raise ValueError("Patch size must be a multiple of the backbone stride")

        def embed(**options):
            options["patch_size"] = config.patch_size // stride
            return HybridEmbed(backbone=backbone, **options)

        super().__init__(
            img_size=(config.max_height, config.max_width), patch_size=config.patch_size,
            in_chans=1, num_classes=0, embed_dim=config.dim, depth=config.encoder_depth,
            num_heads=config.heads, embed_layer=embed,
        )
        self.patch_size = config.patch_size
        self.position_columns = config.max_width // config.patch_size
        self.position_rows = config.max_height // config.patch_size

    def forward(self, images):
        height, width = images.shape[-2:]
        rows, columns = height // self.patch_size, width // self.patch_size
        patches = self.patch_embed(images)
        positions = self.pos_embed[:, 1:].reshape(
            1, self.position_rows, self.position_columns, -1
        )
        positions = positions[:, :rows, :columns].flatten(1, 2)
        patches = patches + positions
        summary = (self.cls_token + self.pos_embed[:, :1]).expand(images.size(0), -1, -1)
        sequence = self.pos_drop(torch.cat((summary, patches), dim=1))
        return self.norm(self.blocks(sequence))


class FormulaDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.net = TransformerWrapper(
            num_tokens=config.num_tokens,
            max_seq_len=config.max_seq_len,
            attn_layers=Decoder(
                dim=config.dim, depth=config.num_layers, heads=config.heads,
                cross_attend=True, attn_on_attn=True, ff_glu=True,
            ),
        )

    def forward(self, tokens, context):
        return self.net(tokens, mask=tokens.ne(PAD), context=context)


class Image2Tex(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.encoder = ImageEncoder(config)
        self.decoder = FormulaDecoder(config)

    def forward(self, images, tokens):
        return self.decoder(tokens, self.encoder(images))

    @torch.inference_mode()
    def generate(self, image, temperature=0.2):
        if image.size(0) != 1:
            raise ValueError("Generation expects a single image")
        context = self.encoder(image)
        tokens = torch.full((1, 1), BOS, dtype=torch.long, device=image.device)
        for _ in range(self.config.max_seq_len):
            logits = self.decoder.net(tokens, context=context)[0, -1]
            if temperature > 0:
                scores, indices = logits.topk(max(1, int((1 - 0.9) * logits.numel())))
                filtered = torch.full_like(logits, -torch.inf).scatter_(0, indices, scores)
                next_token = torch.multinomial((filtered / temperature).softmax(dim=0), 1)
            else:
                next_token = logits.argmax().reshape(1)
            tokens = torch.cat((tokens, next_token.reshape(1, 1)), dim=1)
            if next_token.item() == EOS:
                break
        return tokens[0, 1:].tolist()


def validate_tokenizer(tokenizer, config):
    ids = tuple(tokenizer.token_to_id(token) for token in ("[PAD]", "[BOS]", "[EOS]"))
    if ids != (PAD, BOS, EOS) or max(tokenizer.get_vocab().values()) >= config.num_tokens:
        raise ValueError("Tokenizer vocabulary or special token IDs do not match the model")


def load_checkpoint(path, tokenizer_path=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "model" in state and "config" in state and "tokenizer" in state:
        config = ModelConfig(**state["config"])
        tokenizer = Tokenizer.from_str(state["tokenizer"])
        if tokenizer_path is not None:
            supplied = Tokenizer.from_file(str(tokenizer_path))
            if tokenizer.to_str() != supplied.to_str():
                raise ValueError("Provided tokenizer differs from the checkpoint tokenizer")
    else:
        if tokenizer_path is None:
            raise ValueError("A weights-only file requires the tokenizer used during training")
        config = ModelConfig()
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        state = {"model": state}
    validate_tokenizer(tokenizer, config)
    model = Image2Tex(config)
    model.load_state_dict(state["model"], strict=True)
    return model, tokenizer, state


def save_checkpoint(path, model, tokenizer, **training_state):
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, prefix=path.stem, suffix=".tmp",
                            delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save({
            "model": model.state_dict(),
            "config": asdict(model.config),
            "tokenizer": tokenizer.to_str(),
            **training_state,
        }, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
