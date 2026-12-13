"""Single-file training and inference program for a compact StyTR2 model.

Commands:
    python TRNST.py train [options]
    python TRNST.py infer --content photo.jpg --style painting.jpg [options]
    python TRNST.py test
    python TRNST.py info

The compact defaults use about half the trainable generator parameters of the
previous 512/2048 configuration. Checkpoints keep their architecture settings,
so inference also supports checkpoints made with the previous defaults.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
import csv
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.utils import save_image
from tqdm import tqdm


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

# Previous and compact generator configurations. 360 is divisible by eight
# attention heads and lets every decoder stage scale with the transformer.
LEGACY_MODEL_CONFIG = {"d_model": 512, "nhead": 8, "num_layers": 3, "ff_dim": 2048}
COMPACT_MODEL_CONFIG = {"d_model": 360, "nhead": 8, "num_layers": 3, "ff_dim": 1440}


class RecursiveImageDataset(Dataset):
    """Load images recursively and return random square training crops."""

    def __init__(self, root: str, image_size: int = 256, resize_size: int = 512, *, paths=None, validation=False):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset folder does not exist: {self.root}")
        self.paths = ([self.root / path for path in paths] if paths is not None else sorted(
            path for path in self.root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ))
        if not self.paths:
            raise RuntimeError(f"No supported image files found under {self.root}")
        if resize_size < image_size:
            raise ValueError("resize_size must be >= image_size")
        self.transform = transforms.Compose([
            transforms.Resize(
                (resize_size, resize_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.CenterCrop(image_size) if validation else transforms.RandomCrop(image_size),
            transforms.ToTensor(),
        ])

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        filename = self.paths[index]
        try:
            with Image.open(filename) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                return self.transform(image)
        except Exception as error:
            raise RuntimeError(f"Could not open image {filename}: {error}") from error


def split_datasets(args, output_root):
    """Persist disjoint image-level holdouts; never move or duplicate image files."""
    if not 0 < args.val_fraction < 1:
        raise ValueError("val_fraction must be between zero and one")
    manifest_path = output_root / "splits.json"
    roots = {"content": Path(args.content_dir).resolve(), "style": Path(args.style_dir).resolve()}
    # Keep official COCO val/test splits out of training when given their parent.
    if roots["content"].name != "train2014":
        candidates = [p for p in roots["content"].rglob("train2014") if p.is_dir() and "labels" not in p.parts]
        if len(candidates) == 1:
            roots["content"] = candidates[0]
        elif len(candidates) > 1:
            raise ValueError("Multiple train2014 folders found; specify --content_dir explicitly")
    existing = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if existing and (existing["seed"] != args.seed or existing["val_fraction"] != args.val_fraction):
        raise ValueError("Existing split seed/fraction differs; reuse original settings or choose a new output_dir")
    manifest = {"version": 1, "seed": args.seed, "val_fraction": args.val_fraction, "datasets": {}}
    datasets = {}
    for index, (kind, folder) in enumerate(roots.items()):
        source = RecursiveImageDataset(str(folder), args.image_size, args.resize_size)
        names = sorted(str(p.relative_to(folder)) for p in source.paths)
        if len(names) < 2:
            raise ValueError(f"Need at least two extracted images for {kind}")
        if existing:
            entry = existing["datasets"][kind]
            train, val = entry["train"], entry["validation"]
            if set(train) & set(val) or len(train) + len(val) != len(set(train + val)):
                raise ValueError("Invalid split manifest: overlap or duplicate paths")
            if set(names) != set(train + val):
                raise ValueError(f"{kind} images changed since split creation; finish downloads before creating splits")
        else:
            random.Random(args.seed + index).shuffle(names)
            count = max(1, min(len(names)-1, round(len(names)*args.val_fraction)))
            val, train = names[:count], names[count:]
        manifest["datasets"][kind] = {"root": str(folder), "train": train, "validation": val}
        datasets[kind] = (
            RecursiveImageDataset(str(folder), args.image_size, args.resize_size, paths=train),
            RecursiveImageDataset(str(folder), args.image_size, args.resize_size, paths=val, validation=True),
        )
        print(f"{kind}: {len(train):,} training / {len(val):,} held-out images ({folder})", flush=True)
    output_root.mkdir(parents=True, exist_ok=True)
    if not existing:
        temporary = manifest_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(manifest, indent=2))
        temporary.replace(manifest_path)
    return datasets


def weighted_loss(losses, args):
    return (args.content_weight * losses["content"] + args.style_weight * losses["style"]
            + args.identity_pixel_weight * losses["identity_pixel"]
            + args.identity_feature_weight * losses["identity_feature"])


@torch.inference_mode()
def validate(model, criterion, datasets, args, device, root, step):
    """Evaluate the same held-out pairs and deterministic crops at every checkpoint."""
    content, style = datasets["content"][1], datasets["style"][1]
    count = min(args.val_samples, len(content), len(style))
    was_training = model.training
    model.eval()
    totals = dict.fromkeys(["total", "content", "style", "identity_pixel", "identity_feature"], 0.0)
    previews = []
    try:
        for index in range(count):
            c, st = content[index].unsqueeze(0).to(device), style[index].unsqueeze(0).to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda" and not args.no_amp):
                out, ic, ist = model(c, st), model(c, c), model(st, st)
            losses = criterion(c, st, out, ic, ist)
            values = {"total": weighted_loss(losses, args), **losses}
            for key, value in values.items():
                number = float(value.item())
                if not np.isfinite(number):
                    raise FloatingPointError(f"Non-finite validation {key} at step {step}")
                totals[key] += number
            if index < 4:
                previews.extend([c[0].cpu(), st[0].cpu(), out[0].float().clamp(0, 1).cpu()])
        means = {key: value / count for key, value in totals.items()}
        log = root / "validation.csv"
        if not log.exists():
            log.write_text("step,pairs," + ",".join(means) + "\n")
        with log.open("a") as stream:
            stream.write(f"{step},{count}," + ",".join(str(v) for v in means.values()) + "\n")
        save_image(torch.stack(previews), root / "samples" / f"validation_{step:07d}.png", nrow=3)
        print(f"Validation step {step}: loss={means['total']:.6f}, fixed pairs={count}", flush=True)
        return means["total"]
    finally:
        model.train(was_training)


class PatchEmbed(nn.Module):
    def __init__(self, d_model: int = 360, patch_size: int = 8):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(3, d_model, kernel_size=patch_size, stride=patch_size)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.proj(images)


class EncoderLayer(nn.Module):
    """Post-norm encoder; positional features are added to Q/K, not V."""

    def __init__(self, d_model: int, nhead: int, ff_dim: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.linear1 = nn.Linear(d_model, ff_dim)
        self.linear2 = nn.Linear(ff_dim, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self, src: torch.Tensor, pos: torch.Tensor | None = None
    ) -> torch.Tensor:
        query_key = src if pos is None else src + pos
        attention, _ = self.self_attn(query_key, query_key, src, need_weights=False)
        src = self.norm1(src + self.dropout1(attention))
        feed_forward = self.linear2(self.dropout(F.relu(self.linear1(src))))
        return self.norm2(src + self.dropout2(feed_forward))


class DecoderLayer(nn.Module):
    """Two content-to-style attention blocks followed by a feed-forward block."""

    def __init__(self, d_model: int, nhead: int, ff_dim: int, dropout: float):
        super().__init__()
        self.attn1 = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.attn2 = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.linear1 = nn.Linear(d_model, ff_dim)
        self.linear2 = nn.Linear(ff_dim, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        target: torch.Tensor,
        memory: torch.Tensor,
        query_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        query = target if query_pos is None else target + query_pos
        attention1, _ = self.attn1(query, memory, memory, need_weights=False)
        target = self.norm1(target + self.dropout1(attention1))
        query = target if query_pos is None else target + query_pos
        attention2, _ = self.attn2(query, memory, memory, need_weights=False)
        target = self.norm2(target + self.dropout2(attention2))
        feed_forward = self.linear2(self.dropout(F.relu(self.linear1(target))))
        return self.norm3(target + self.dropout3(feed_forward))


class StyleTransformer(nn.Module):
    def __init__(
        self,
        d_model: int = 360,
        nhead: int = 8,
        num_layers: int = 3,
        ff_dim: int = 1440,
        dropout: float = 0.1,
    ):
        super().__init__()
        content_layer = EncoderLayer(d_model, nhead, ff_dim, dropout)
        style_layer = EncoderLayer(d_model, nhead, ff_dim, dropout)
        decoder_layer = DecoderLayer(d_model, nhead, ff_dim, dropout)
        self.encoder_c = nn.ModuleList(
            copy.deepcopy(content_layer) for _ in range(num_layers)
        )
        self.encoder_s = nn.ModuleList(
            copy.deepcopy(style_layer) for _ in range(num_layers)
        )
        self.decoder = nn.ModuleList(
            copy.deepcopy(decoder_layer) for _ in range(num_layers)
        )
        self.decoder_norm = nn.LayerNorm(d_model)
        self.averagepooling = nn.AdaptiveAvgPool2d(18)
        self.new_ps = nn.Conv2d(d_model, d_model, kernel_size=1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)

    def forward(self, content: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = content.shape
        position = F.interpolate(
            self.new_ps(self.averagepooling(content)),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        position = position.flatten(2).transpose(1, 2)
        target = content.flatten(2).transpose(1, 2)
        memory = style.flatten(2).transpose(1, 2)

        for layer in self.encoder_s:
            memory = layer(memory, pos=None)
        for layer in self.encoder_c:
            target = layer(target, pos=position)
        for layer in self.decoder:
            target = layer(target, memory, query_pos=position)
        target = self.decoder_norm(target)
        return target.transpose(1, 2).reshape(
            batch_size, channels, height, width
        )


def image_decoder(d_model: int = 360) -> nn.Sequential:
    """CNN decoder whose widths scale with the transformer channel count."""
    if d_model < 8:
        raise ValueError("d_model must be at least 8")
    half = max(1, d_model // 2)
    quarter = max(1, d_model // 4)
    eighth = max(1, d_model // 8)
    layers: list[nn.Module] = []

    def conv(in_channels: int, out_channels: int, relu: bool = True) -> None:
        layers.extend([
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channels, out_channels, 3),
        ])
        if relu:
            layers.append(nn.ReLU(inplace=True))

    conv(d_model, half)
    layers.append(nn.Upsample(scale_factor=2, mode="nearest"))
    conv(half, half)
    conv(half, half)
    conv(half, half)
    conv(half, quarter)
    layers.append(nn.Upsample(scale_factor=2, mode="nearest"))
    conv(quarter, quarter)
    conv(quarter, eighth)
    layers.append(nn.Upsample(scale_factor=2, mode="nearest"))
    conv(eighth, eighth)
    conv(eighth, 3, relu=False)
    return nn.Sequential(*layers)


class StyTR2(nn.Module):
    def __init__(
        self,
        d_model: int = 360,
        nhead: int = 8,
        num_layers: int = 3,
        ff_dim: int = 1440,
        patch_size: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        if patch_size != 8:
            raise ValueError("The reconstruction decoder assumes patch_size=8")
        if d_model % nhead:
            raise ValueError("d_model must be divisible by nhead")
        self.patch_size = patch_size
        self.embedding = PatchEmbed(d_model, patch_size)
        self.transformer = StyleTransformer(
            d_model, nhead, num_layers, ff_dim, dropout
        )
        self.decode = image_decoder(d_model)

    def forward(self, content: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        if content.shape[0] != style.shape[0]:
            raise ValueError("Content and style batch sizes must match")
        height, width = content.shape[-2:]
        if height % self.patch_size or width % self.patch_size:
            raise ValueError(
                f"Content H and W must be divisible by {self.patch_size}"
            )
        embedded_content = self.embedding(content)
        embedded_style = self.embedding(style)
        features = self.transformer(embedded_content, embedded_style)
        return self.decode(features)


def make_normalized_vgg() -> nn.Sequential:
    """Build the normalized VGG layout used by the original StyTR2 losses."""
    layers: list[nn.Module] = [nn.Conv2d(3, 3, 1)]
    groups = [
        (64, 64),
        (128, 128),
        (256, 256, 256, 256),
        (512, 512, 512, 512),
        (512, 512, 512, 512),
    ]
    current = 3
    for group_index, group in enumerate(groups):
        if group_index:
            layers.append(nn.MaxPool2d(2, 2, ceil_mode=True))
        for width in group:
            layers.append(nn.ReflectionPad2d(1))
            layers.append(nn.Conv2d(current, width, 3))
            layers.append(nn.ReLU(inplace=False))
            current = width
    return nn.Sequential(*layers)


class VGGFeatures(nn.Module):
    def __init__(self, checkpoint_path: str):
        super().__init__()
        checkpoint = Path(checkpoint_path)
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Missing pretrained normalized VGG at: {checkpoint}.\n"
                "Download vgg_normalised.pth from the official StyTR-2 README."
            )
        vgg = make_normalized_vgg()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        vgg.load_state_dict(state, strict=True)
        layers = list(vgg.children())
        if len(layers) != 53:
            raise RuntimeError(f"Unexpected normalized VGG layout: {len(layers)} layers")
        self.stages = nn.ModuleList([
            nn.Sequential(*layers[:4]),
            nn.Sequential(*layers[4:11]),
            nn.Sequential(*layers[11:18]),
            nn.Sequential(*layers[18:31]),
            nn.Sequential(*layers[31:44]),
        ])
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> VGGFeatures:
        return super().train(False)

    def forward(self, image: torch.Tensor) -> list[torch.Tensor]:
        result = []
        for stage in self.stages:
            image = stage(image)
            result.append(image)
        return result


def channel_statistics(feature: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    batch, channels, _, _ = feature.shape
    flat = feature.reshape(batch, channels, -1)
    mean = flat.mean(dim=-1).reshape(batch, channels, 1, 1)
    std = (flat.var(dim=-1, unbiased=True) + 1e-5).sqrt().reshape(
        batch, channels, 1, 1
    )
    return mean, std


def channel_normalize(feature: torch.Tensor) -> torch.Tensor:
    mean, std = channel_statistics(feature)
    return (feature - mean) / std


class StyTR2Loss(nn.Module):
    def __init__(self, checkpoint_path: str):
        super().__init__()
        self.vgg = VGGFeatures(checkpoint_path)

    def forward(
        self,
        content: torch.Tensor,
        style: torch.Tensor,
        stylized: torch.Tensor,
        identity_content: torch.Tensor,
        identity_style: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            content_features = self.vgg(content.float())
            style_features = self.vgg(style.float())

        output_features = self.vgg(stylized.float())
        content_loss = (
            F.mse_loss(
                channel_normalize(output_features[3]),
                channel_normalize(content_features[3]),
            )
            + F.mse_loss(
                channel_normalize(output_features[4]),
                channel_normalize(content_features[4]),
            )
        )

        style_loss = stylized.new_zeros((), dtype=torch.float32)
        for output_feature, style_feature in zip(output_features, style_features):
            output_mean, output_std = channel_statistics(output_feature)
            style_mean, style_std = channel_statistics(style_feature)
            style_loss = (
                style_loss
                + F.mse_loss(output_mean, style_mean)
                + F.mse_loss(output_std, style_std)
            )

        identity_pixel = (
            F.mse_loss(identity_content.float(), content.float())
            + F.mse_loss(identity_style.float(), style.float())
        )
        identity_content_features = self.vgg(identity_content.float())
        identity_style_features = self.vgg(identity_style.float())
        identity_feature = stylized.new_zeros((), dtype=torch.float32)
        for generated_content, original_content, generated_style, original_style in zip(
            identity_content_features,
            content_features,
            identity_style_features,
            style_features,
        ):
            identity_feature = (
                identity_feature
                + F.mse_loss(generated_content, original_content)
                + F.mse_loss(generated_style, original_style)
            )

        return {
            "content": content_loss,
            "style": style_loss,
            "identity_pixel": identity_pixel,
            "identity_feature": identity_feature,
        }


def choose_device(name: str = "auto") -> torch.device:
    if name != "auto":
        device = torch.device(name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but no CUDA-capable PyTorch GPU is available")
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available")
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def forever(dataloader: DataLoader):
    while True:
        yield from dataloader


def lr_at(step: int, base_lr: float, decay: float) -> float:
    index = step - 1
    if index < 10000:
        return base_lr * 0.1 * (1 + 3e-4 * index)
    return 2e-4 / (1 + decay * (index - 10000))


def save_checkpoint(
    target: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    step: int,
    args: argparse.Namespace,
    best_validation: float = float("inf"),
    elapsed_training_seconds: float = 0.0,
) -> None:
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "best_validation": best_validation,
        "elapsed_training_seconds": elapsed_training_seconds,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "config": vars(args),
    }
    temporary = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(target)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def run_train(args: argparse.Namespace) -> None:
    resume_checkpoint = None
    if args.resume:
        resume_checkpoint = torch.load(
            args.resume, map_location="cpu", weights_only=True
        )
        resume_config = resume_checkpoint.get("config", {})
        for argument, config_key in (
            ("d_model", "d_model"),
            ("heads", "heads"),
            ("layers", "layers"),
            ("ff_dim", "ff_dim"),
            ("dropout", "dropout"),
        ):
            if config_key in resume_config:
                setattr(args, argument, resume_config[config_key])

    if args.image_size % 8:
        raise ValueError("image_size must be divisible by 8")
    if args.d_model % args.heads:
        raise ValueError("d_model must be divisible by heads")
    if min(args.save_every, args.sample_every, args.log_every, args.val_every, args.val_samples, args.keep_checkpoints) <= 0:
        raise ValueError("save_every, sample_every, and log_every must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    print(f"Device: {device} | torch: {torch.__version__}", flush=True)
    if device.type == "cpu":
        print("WARNING: 256x256 transformer training is very slow on CPU.", flush=True)

    root = Path(args.output_dir)
    if not args.resume and (root / "checkpoints" / "latest.pt").exists():
        raise ValueError("Output already contains training checkpoints; choose a new --output_dir for training from scratch")
    if args.resume and not (root / "splits.json").exists():
        raise ValueError("Resume requires the original output_dir with splits.json")
    (root / "samples").mkdir(parents=True, exist_ok=True)
    (root / "checkpoints").mkdir(parents=True, exist_ok=True)
    (root / "settings.json").write_text(json.dumps(vars(args), indent=2))

    datasets = split_datasets(args, root)
    content_dataset, style_dataset = datasets["content"][0], datasets["style"][0]
    print(
        f"Images: COCO={len(content_dataset):,}; WikiArt={len(style_dataset):,}",
        flush=True,
    )
    pin_memory = device.type == "cuda"
    loader_options = dict(
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    content_iterator = forever(DataLoader(content_dataset, **loader_options))
    style_iterator = forever(DataLoader(style_dataset, **loader_options))

    model = StyTR2(
        args.d_model,
        args.heads,
        args.layers,
        args.ff_dim,
        patch_size=8,
        dropout=args.dropout,
    ).to(device)
    print(f"Generator parameters: {parameter_count(model):,}", flush=True)
    criterion = StyTR2Loss(args.vgg).to(device).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_step = 0
    best_validation = float("inf")
    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model"])
        optimizer.load_state_dict(resume_checkpoint["optimizer"])
        scaler.load_state_dict(resume_checkpoint.get("scaler", {}))
        start_step = int(resume_checkpoint["step"])
        best_validation = float(resume_checkpoint.get("best_validation", float("inf")))
        print(
            f"Resumed from step {start_step} using the checkpoint architecture.",
            flush=True,
        )

    if args.max_hours < 0:
        raise ValueError("max_hours cannot be negative")
    prior_seconds = 0.0
    if resume_checkpoint is not None:
        prior_seconds = resume_checkpoint.get("elapsed_training_seconds")
        if prior_seconds is None:
            legacy = root / "legacy_timing.json"
            metadata = json.loads(legacy.read_text()) if legacy.exists() else {}
            if metadata.get("step") != start_step:
                raise ValueError("Resuming an older checkpoint requires a matching legacy_timing.json for accurate reporting")
            prior_seconds = float(metadata["elapsed_training_seconds"])
    session_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    timing_file = root / "timing.csv"
    timing_fields = ["step", "session_id", "session_elapsed_seconds", "cumulative_elapsed_seconds", "validation_total", "elapsed_source"]
    if not timing_file.exists():
        with timing_file.open("w", newline="") as stream:
            csv.writer(stream).writerow(timing_fields)
    model.train()
    log_file = root / "losses.csv"
    if start_step == 0 or not log_file.exists():
        log_file.write_text(
            "step,lr,total,content,style,identity_pixel,identity_feature\n"
        )

    steps = range(start_step + 1, args.max_steps + 1)
    progress = tqdm(
        (step for step in steps) if args.max_hours else steps,
        desc=f"Train ({args.max_hours:g}h budget)" if args.max_hours else "Train",
        dynamic_ncols=True,
    )
    session_started = time.monotonic()
    for step in progress:
        content = next(content_iterator).to(device, non_blocking=pin_memory)
        style = next(style_iterator).to(device, non_blocking=pin_memory)
        if content.size(0) != style.size(0):
            batch_size = min(content.size(0), style.size(0))
            content, style = content[:batch_size], style[:batch_size]

        learning_rate = lr_at(step, args.lr, args.lr_decay)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            stylized = model(content, style)
            identical_content = model(content, content)
            identical_style = model(style, style)

        losses = criterion(
            content, style, stylized, identical_content, identical_style
        )
        total = (
            args.content_weight * losses["content"]
            + args.style_weight * losses["style"]
            + args.identity_pixel_weight * losses["identity_pixel"]
            + args.identity_feature_weight * losses["identity_feature"]
        )
        if not torch.isfinite(total):
            raise FloatingPointError(f"Non-finite loss at step {step}: {losses}")
        scaler.scale(total).backward()
        if args.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        if step == 1 or step % args.log_every == 0:
            numbers = {
                name: float(value.detach().item()) for name, value in losses.items()
            }
            progress.set_postfix(
                loss=f"{total.detach().item():.4f}",
                content=f"{numbers['content']:.3f}",
                style=f"{numbers['style']:.3f}",
                hours_left=f"{max(0, args.max_hours - (time.monotonic()-session_started)/3600):.2f}" if args.max_hours else "unlimited",
            )
            with log_file.open("a") as stream:
                stream.write(
                    f"{step},{learning_rate:.8g},{total.detach().item():.6f},"
                    f"{numbers['content']:.6f},{numbers['style']:.6f},"
                    f"{numbers['identity_pixel']:.6f},"
                    f"{numbers['identity_feature']:.6f}\n"
                )
        if step == 1 or step % args.sample_every == 0:
            with torch.no_grad():
                sample_count = min(content.size(0), 4)
                grid = torch.cat([
                    content[:sample_count],
                    style[:sample_count],
                    stylized[:sample_count].clamp(0, 1),
                ])
                save_image(
                    grid.float(),
                    root / "samples" / f"step_{step:07d}.png",
                    nrow=sample_count,
                )
        improved = False
        time_limit = args.max_hours > 0 and time.monotonic() - session_started >= args.max_hours * 3600
        final_step = step == args.max_steps or time_limit
        if step % args.val_every == 0 or final_step:
            score = validate(model, criterion, datasets, args, device, root, step)
            elapsed = time.monotonic() - session_started
            with timing_file.open("a", newline="") as stream:
                csv.writer(stream).writerow([step, session_id, elapsed, prior_seconds + elapsed, score, "measured_monotonic"])
            if score < best_validation:
                best_validation = score
                improved = True
                save_checkpoint(root / "checkpoints" / "best.pt", model, optimizer, scaler, step, args, best_validation, prior_seconds + time.monotonic() - session_started)
        if step % args.save_every == 0 or final_step or improved:
            save_checkpoint(root / "checkpoints" / "latest.pt", model, optimizer, scaler, step, args, best_validation, prior_seconds + time.monotonic() - session_started)
        if step % args.save_every == 0 or final_step:
            save_checkpoint(root / "checkpoints" / f"step_{step:07d}.pt", model, optimizer, scaler, step, args, best_validation, prior_seconds + time.monotonic() - session_started)
            numbered = sorted((root / "checkpoints").glob("step_[0-9][0-9][0-9][0-9][0-9][0-9][0-9].pt"))
            for expired in numbered[:-args.keep_checkpoints]:
                expired.unlink()
            print(f"Saved latest and numbered checkpoint at step {step}", flush=True)
        if time_limit:
            print("Training time budget reached; final validation and checkpoint saved.", flush=True)
            break

    print(f"Finished. Checkpoints and samples in {root.resolve()}")


def image_tensor(filename: str, size: int, device: torch.device) -> torch.Tensor:
    transform = transforms.Compose([
        transforms.Resize(
            (size, size), interpolation=transforms.InterpolationMode.BICUBIC
        ),
        transforms.ToTensor(),
    ])
    with Image.open(filename) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        return transform(image).unsqueeze(0).to(device)


def checkpoint_model(checkpoint: dict, device: torch.device) -> StyTR2:
    config = checkpoint.get("config", {})
    # Old checkpoints without a config used the legacy architecture.
    model = StyTR2(
        d_model=config.get("d_model", LEGACY_MODEL_CONFIG["d_model"]),
        nhead=config.get("heads", LEGACY_MODEL_CONFIG["nhead"]),
        num_layers=config.get("layers", LEGACY_MODEL_CONFIG["num_layers"]),
        ff_dim=config.get("ff_dim", LEGACY_MODEL_CONFIG["ff_dim"]),
        dropout=config.get("dropout", 0.1),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    return model


def run_infer(args: argparse.Namespace) -> None:
    if args.size % 8:
        raise ValueError("size must be divisible by 8")
    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = checkpoint_model(checkpoint, device).eval()
    content = image_tensor(args.content, args.size, device)
    style = image_tensor(args.style, args.size, device)
    with torch.inference_mode():
        generated = model(content, style).clamp(0, 1)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_image(generated, output)
    print(f"Saved: {output}")


def model_counts() -> tuple[int, int]:
    legacy = StyTR2(
        LEGACY_MODEL_CONFIG["d_model"],
        LEGACY_MODEL_CONFIG["nhead"],
        LEGACY_MODEL_CONFIG["num_layers"],
        LEGACY_MODEL_CONFIG["ff_dim"],
    )
    legacy_count = parameter_count(legacy)
    del legacy
    compact = StyTR2(
        COMPACT_MODEL_CONFIG["d_model"],
        COMPACT_MODEL_CONFIG["nhead"],
        COMPACT_MODEL_CONFIG["num_layers"],
        COMPACT_MODEL_CONFIG["ff_dim"],
    )
    compact_count = parameter_count(compact)
    return legacy_count, compact_count


def run_info() -> None:
    legacy_count, compact_count = model_counts()
    ratio = compact_count / legacy_count
    print(f"Legacy generator:  {legacy_count:,} parameters")
    print(f"Compact generator: {compact_count:,} parameters")
    print(f"Compact/legacy:     {ratio:.1%} ({1.0 - ratio:.1%} smaller)")


def run_tests() -> None:
    torch.set_num_threads(2)
    model = StyTR2(
        d_model=120,
        nhead=8,
        num_layers=1,
        ff_dim=240,
        dropout=0.0,
    ).eval()
    content = torch.rand(1, 3, 32, 32)
    style = torch.rand(1, 3, 32, 32)
    output = model(content, style)
    if output.shape != content.shape:
        raise AssertionError((output.shape, content.shape))
    output.square().mean().backward()
    if model.embedding.proj.weight.grad is None:
        raise AssertionError("Patch embedding has no gradient")
    if model.transformer.new_ps.weight.grad is None:
        raise AssertionError("Positional projection has no gradient")
    if model.decode[1].weight.grad is None:
        raise AssertionError("Image decoder has no gradient")
    print("Generator output dimensions and gradients: OK")

    vgg = make_normalized_vgg()
    if len(list(vgg.children())) != 53:
        raise AssertionError("Unexpected VGG layer count")
    image = torch.rand(1, 3, 32, 32)
    sizes = []
    for index, layer in enumerate(vgg.children()):
        image = layer(image)
        if index in {3, 10, 17, 30, 43}:
            sizes.append(tuple(image.shape))
        if index == 43:
            break
    if len(sizes) != 5:
        raise AssertionError(sizes)
    mean, std = channel_statistics(image)
    if mean.shape != (1, 512, 1, 1) or std.shape != mean.shape:
        raise AssertionError((mean.shape, std.shape))
    print(f"VGG feature stages: {sizes}")

    legacy_count, compact_count = model_counts()
    ratio = compact_count / legacy_count
    if not 0.45 <= ratio <= 0.55:
        raise AssertionError(f"Compact parameter ratio is {ratio:.1%}, not about half")
    print(
        f"Parameter reduction: {legacy_count:,} -> {compact_count:,} "
        f"({ratio:.1%} retained)"
    )
    print("All tests passed")


def add_device_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--device", choices=["auto", "cpu", "cuda", "mps"], default="auto"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train or run the compact, single-file StyTR2 model"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="train from scratch or resume")
    train.add_argument("--content_dir", default="data/coco2014")
    train.add_argument("--style_dir", default="data/wikiart")
    train.add_argument("--vgg", default="weights/vgg_normalised.pth")
    train.add_argument("--output_dir", default="runs/stytr2")
    train.add_argument("--resume", default="", help="checkpoint produced by this script")
    train.add_argument("--batch_size", type=int, default=1)
    train.add_argument("--workers", type=int, default=4)
    train.add_argument("--image_size", type=int, default=256)
    train.add_argument("--resize_size", type=int, default=512)
    train.add_argument("--max_steps", type=int, default=160000)
    train.add_argument("--max_hours", type=float, default=0, help="training-loop wall-clock budget for this invocation; 0 means unlimited")
    train.add_argument("--lr", type=float, default=5e-4)
    train.add_argument("--lr_decay", type=float, default=1e-5)
    train.add_argument("--content_weight", type=float, default=7.0)
    train.add_argument("--style_weight", type=float, default=10.0)
    train.add_argument("--identity_pixel_weight", type=float, default=70.0)
    train.add_argument("--identity_feature_weight", type=float, default=1.0)
    train.add_argument("--save_every", type=int, default=1000)
    train.add_argument("--sample_every", type=int, default=200)
    train.add_argument("--log_every", type=int, default=20)
    train.add_argument("--keep_checkpoints", type=int, default=5, help="retain this many numbered checkpoints, plus latest and best")
    train.add_argument("--val_fraction", type=float, default=0.05, help="held-out fraction of each dataset")
    train.add_argument("--val_every", type=int, default=1000)
    train.add_argument("--val_samples", type=int, default=32, help="fixed held-out pairs scored per validation")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--no_amp", action="store_true")
    train.add_argument("--d_model", type=int, default=COMPACT_MODEL_CONFIG["d_model"])
    train.add_argument("--heads", type=int, default=COMPACT_MODEL_CONFIG["nhead"])
    train.add_argument("--layers", type=int, default=COMPACT_MODEL_CONFIG["num_layers"])
    train.add_argument("--ff_dim", type=int, default=COMPACT_MODEL_CONFIG["ff_dim"])
    train.add_argument("--dropout", type=float, default=0.1)
    train.add_argument("--grad_clip", type=float, default=0.0, help="0 disables clipping")
    add_device_argument(train)

    infer = commands.add_parser("infer", help="stylize one content image")
    infer.add_argument(
        "--checkpoint", default="runs/stytr2/checkpoints/latest.pt"
    )
    infer.add_argument("--content", required=True)
    infer.add_argument("--style", required=True)
    infer.add_argument("--output", default="stylized.png")
    infer.add_argument("--size", type=int, default=256)
    add_device_argument(infer)

    commands.add_parser("test", help="run self-contained shape and gradient tests")
    commands.add_parser("info", help="show compact and legacy parameter counts")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "train":
        run_train(args)
    elif args.command == "infer":
        run_infer(args)
    elif args.command == "test":
        run_tests()
    elif args.command == "info":
        run_info()


if __name__ == "__main__":
    main()
