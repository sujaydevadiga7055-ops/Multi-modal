"""Fine-tune media classifiers against source-disjoint manifests."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from backend.main import MODELS, artifact, probe
from image_predictor import build_model, transform
from ml.forensics import AUDIO_CLASSES, AUDIO_WINDOW, audio_model, decode_audio
from ml import temporal
from ml.manifest import LABELS, manifest_labels, read_manifest
from ml.video import FRAME_COUNT, VideoClassifier, decode


class MediaDataset(Dataset):
    def __init__(self, rows, modality, training, architecture):
        self.rows, self.modality, self.training = rows, modality, training
        self.architecture = architecture
        self.augment = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.ColorJitter(brightness=.1, contrast=.1)])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = row["resolved"]
        if self.modality == "image":
            with Image.open(path) as image:
                image = image.convert("RGB")
                value = transform(self.augment(image) if self.training else image)
        elif self.modality == "audio":
            waveform = decode_audio(path)
            offset = random.randint(0, max(0, len(waveform) - AUDIO_WINDOW)) if self.training else 0
            value = torch.from_numpy(np.resize(waveform[offset:offset + AUDIO_WINDOW], AUDIO_WINDOW))
        elif self.architecture == "r3d":
            duration = probe(path, "video")
            if self.training:
                value = temporal.clip(path, random.uniform(0, max(0, duration - 1.125)))
            else:
                offsets = np.linspace(0, max(0, duration - 1.125), temporal.CLIPS)
                value = torch.stack([temporal.clip(path, start) for start in offsets])
        else:
            value = decode(path, probe(path, "video"))
            indices = torch.linspace(0, len(value) - 1, FRAME_COUNT).round().long()
            value = value[indices]
        labels = AUDIO_CLASSES if self.modality == "audio" else LABELS[self.modality]
        label = "manipulated" if self.modality == "video" and row["label"] == "fake" else row["label"]
        return value, labels.index(label)


def network(args):
    backbone = None if args.resume else args.backbone
    if args.architecture == "xlsr":
        from ml.xlsr import XLSRClassifier
        model = XLSRClassifier(backbone)
        model.encoder.requires_grad_(False)
        model.encoder.encoder.transformer.layers[-2:].requires_grad_(True)
        return model
    if args.architecture == "r3d":
        return temporal.network(backbone)
    if args.modality == "image":
        model = build_model()
        if not args.resume:
            base = models.resnet18(weights=None if backbone else models.ResNet18_Weights.DEFAULT)
            if backbone:
                base.load_state_dict(torch.load(backbone, map_location="cpu", weights_only=True))
            base.fc = model.fc
            return base
        return model
    if args.modality == "audio":
        return audio_model(args.backbone or artifact(MODELS["audio"]))
    return VideoClassifier(pretrained=not args.resume)


def logits_for(model, data, args):
    if args.architecture == "r3d" and data.ndim == 6:
        batch, clips = data.shape[:2]
        return model(data.flatten(0, 1)).reshape(batch, clips, -1).mean(dim=1)
    logits = model(data)
    if args.architecture in {"xlsr", "r3d"}:
        return logits
    if args.modality == "audio":
        return logits[1]
    if args.modality == "video":
        return logits.mean(dim=1)
    return logits


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    partitions = read_manifest(args.manifest, args.root, args.modality)
    classes = manifest_labels(partitions, args.modality)
    args.output.mkdir(parents=True, exist_ok=True)
    groups = {}
    for split in ("train", "validation"):
        rows = [row for row in partitions if row["split"] == split]
        if args.subset:
            buckets = [[row for row in rows if row["label"] == label] for label in classes]
            rows = [row for bucket in buckets for row in random.sample(bucket, min(len(bucket), args.subset))]
        if {row["label"] for row in rows} != set(classes):
            raise ValueError(f"{split} requires examples of every class.")
        groups[split] = MediaDataset(rows, args.modality, split == "train", args.architecture)
    model = network(args).to(device)
    frozen = []
    if args.freeze_early and args.architecture == "r3d":
        frozen = [model.stem, model.layer1, model.layer2]
    elif args.freeze_early and args.modality == "image":
        frozen = [model.conv1, model.bn1, model.layer1, model.layer2]
    for layer in frozen:
        layer.requires_grad_(False)
    optimizer = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=1)
    mixed_precision = device.type == "cuda" and not args.fp32
    scaler = torch.amp.GradScaler("cuda", enabled=mixed_precision)
    labels = AUDIO_CLASSES if args.modality == "audio" else classes
    counts = [sum(row["label"] == label for row in groups["train"].rows) for label in labels]
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor([1 / count for count in counts], device=device))
    loader_args = dict(num_workers=args.workers, pin_memory=device.type == "cuda")
    loader = DataLoader(groups["train"], batch_size=args.batch_size, shuffle=True, **loader_args)
    validation = DataLoader(groups["validation"], batch_size=args.batch_size, **loader_args)
    resume_settings = {
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "seed": args.seed, "subset": args.subset, "batch_size": args.batch_size,
        "accumulate": args.accumulate, "freeze_early": args.freeze_early, "fp32": args.fp32,
    }
    first_epoch, best, stale = 0, -1.0, 0
    state_path = args.output / "resume.pth"
    if args.resume:
        saved = torch.load(state_path, map_location=device, weights_only=True)
        if saved.get("architecture", "default") != args.architecture or saved.get("modality", args.modality) != args.modality:
            raise ValueError("Resume checkpoint belongs to a different model.")
        if saved.get("settings", resume_settings) != resume_settings:
            raise ValueError("Resume requires the original data manifest and training settings.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        first_epoch, best, stale = saved["epoch"] + 1, saved["best"], saved["stale"]
    for epoch in range(first_epoch, args.epochs):
        # Epoch-derived seeds make interrupted data ordering reproducible.
        random.seed(args.seed + epoch)
        torch.manual_seed(args.seed + epoch)
        model.train()
        for layer in frozen:
            layer.eval()
        optimizer.zero_grad()
        for step, (inputs, target) in enumerate(loader):
            group_size = min(args.accumulate, len(loader) - (step // args.accumulate) * args.accumulate)
            with torch.autocast(device.type, enabled=mixed_precision):
                loss = loss_fn(logits_for(model, inputs.to(device), args), target.to(device))
            scaler.scale(loss / group_size).backward()
            if (step + 1) % args.accumulate == 0 or step + 1 == len(loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
        model.eval()
        correct, totals = np.zeros(len(labels)), np.zeros(len(labels))
        with torch.inference_mode():
            for inputs, target in validation:
                predicted = logits_for(model, inputs.to(device), args).argmax(1).cpu()
                for index in range(len(labels)):
                    mask = target == index
                    totals[index] += mask.sum().item()
                    correct[index] += (predicted[mask] == index).sum().item()
        score = float(np.mean(correct / totals))
        scheduler.step(score)
        record = {"epoch": epoch + 1, "validation_balanced_accuracy": score}
        print(json.dumps(record), flush=True)
        with (args.output / "validation.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        if score > best:
            best, stale = score, 0
            default_name = "video_resnet_gru.pth" if args.modality == "video" else MODELS[args.modality].file
            name = {"xlsr": "audio_xlsr.pth", "r3d": "video_r3d18.pth"}.get(args.architecture, default_name)
            pending = args.output / f"{name}.tmp"
            torch.save(model.state_dict(), pending)
            pending.replace(args.output / name)
        else:
            stale += 1
        pending = args.output / "resume.tmp"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "settings": resume_settings, "architecture": args.architecture, "modality": args.modality, "epoch": epoch, "best": best, "stale": stale}, pending)
        pending.replace(state_path)
        if stale >= args.patience:
            break


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("modality", choices=LABELS)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("--root", type=Path, default=Path("datasets"))
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--architecture", choices=("default", "xlsr", "r3d"), default="default")
    cli.add_argument("--backbone", type=Path, help="Verified pretrained state dictionary.")
    cli.add_argument("--epochs", type=int, default=15)
    cli.add_argument("--batch-size", type=int, default=4)
    cli.add_argument("--accumulate", type=int, default=4)
    cli.add_argument("--learning-rate", type=float, default=3e-5)
    cli.add_argument("--patience", type=int, default=4)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--subset", type=int, help="Maximum examples per class and split for a pilot run.")
    cli.add_argument("--workers", type=int, default=0)
    cli.add_argument("--freeze-early", action="store_true")
    cli.add_argument("--fp32", action="store_true", help="Disable mixed precision for numerical troubleshooting.")
    cli.add_argument("--resume", action="store_true")
    options = cli.parse_args()
    if min(options.epochs, options.batch_size, options.accumulate, options.patience, options.subset or 1) < 1:
        cli.error("Training counts must be positive.")
    if options.workers < 0:
        cli.error("--workers must be nonnegative.")
    if options.architecture != "default":
        required_modality = {"xlsr": "audio", "r3d": "video"}[options.architecture]
        if options.modality != required_modality or not (options.backbone or options.resume):
            cli.error(f"{options.architecture} requires {required_modality} and a verified --backbone or --resume.")
    train(options)
