"""Fine-tune media classifiers against source-disjoint manifests."""
import argparse
import json
from pathlib import Path
import random

import librosa
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from backend.main import MODELS, artifact, probe
from image_predictor import build_model, transform
from ml.forensics import AUDIO_RATE, AUDIO_WINDOW, audio_model
from ml.manifest import LABELS, read_manifest
from ml.video import FRAME_COUNT, VideoClassifier, decode


class MediaDataset(Dataset):
    def __init__(self, rows, modality, training):
        self.rows, self.modality, self.training = rows, modality, training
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
            waveform, _ = librosa.load(path, sr=AUDIO_RATE, mono=True, duration=180)
            if not len(waveform):
                raise ValueError(f"Empty waveform: {path}")
            offset = random.randint(0, max(0, len(waveform) - AUDIO_WINDOW)) if self.training else 0
            value = torch.from_numpy(np.resize(waveform[offset:offset + AUDIO_WINDOW], AUDIO_WINDOW))
        else:
            value = decode(path, probe(path, "video"))
            indices = torch.linspace(0, len(value) - 1, FRAME_COUNT).round().long()
            value = value[indices]
        labels = ("manipulated", "real") if self.modality == "audio" else LABELS[self.modality]
        return value, labels.index(row["label"])


def network(modality, resume):
    if modality == "image":
        model = build_model()
        if not resume:
            base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            base.fc = model.fc
            return base
        return model
    if modality == "audio":
        return audio_model(artifact(MODELS["audio"]))
    return VideoClassifier(pretrained=not resume)


def logits_for(model, data, modality):
    logits = model(data)
    if modality == "audio":
        return logits[1]
    if modality == "video":
        return logits.mean(dim=1)
    return logits


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    partitions = read_manifest(args.manifest, args.root, args.modality)
    args.output.mkdir(parents=True, exist_ok=True)
    groups = {}
    for split in ("train", "validation"):
        rows = [row for row in partitions if row["split"] == split]
        if args.subset:
            buckets = [[row for row in rows if row["label"] == label] for label in LABELS[args.modality]]
            rows = [row for bucket in buckets for row in random.sample(bucket, min(len(bucket), args.subset))]
        if {row["label"] for row in rows} != set(LABELS[args.modality]):
            raise ValueError(f"{split} requires examples of every class.")
        groups[split] = MediaDataset(rows, args.modality, split == "train")
    model = network(args.modality, args.resume).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=1)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    labels = ("manipulated", "real") if args.modality == "audio" else LABELS[args.modality]
    counts = [sum(row["label"] == label for row in groups["train"].rows) for label in labels]
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor([1 / count for count in counts], device=device))
    loader = DataLoader(groups["train"], batch_size=args.batch_size, shuffle=True)
    validation = DataLoader(groups["validation"], batch_size=args.batch_size)
    first_epoch, best, stale = 0, -1.0, 0
    state_path = args.output / "resume.pth"
    if args.resume:
        saved = torch.load(state_path, map_location=device, weights_only=True)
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
        optimizer.zero_grad()
        for step, (inputs, target) in enumerate(loader):
            group_size = min(args.accumulate, len(loader) - (step // args.accumulate) * args.accumulate)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = loss_fn(logits_for(model, inputs.to(device), args.modality), target.to(device))
            scaler.scale(loss / group_size).backward()
            if (step + 1) % args.accumulate == 0 or step + 1 == len(loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
        model.eval()
        correct, totals = np.zeros(len(labels)), np.zeros(len(labels))
        with torch.inference_mode():
            for inputs, target in validation:
                predicted = logits_for(model, inputs.to(device), args.modality).argmax(1).cpu()
                for index in range(len(labels)):
                    mask = target == index
                    totals[index] += mask.sum().item()
                    correct[index] += (predicted[mask] == index).sum().item()
        score = float(np.mean(correct / totals))
        scheduler.step(score)
        print(json.dumps({"epoch": epoch + 1, "validation_balanced_accuracy": score}), flush=True)
        if score > best:
            best, stale = score, 0
            name = "video_resnet_gru.pth" if args.modality == "video" else MODELS[args.modality].file
            pending = args.output / f"{name}.tmp"
            torch.save(model.state_dict(), pending)
            pending.replace(args.output / name)
        else:
            stale += 1
        pending = args.output / "resume.tmp"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "stale": stale}, pending)
        pending.replace(state_path)
        if stale >= args.patience:
            break


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("modality", choices=LABELS)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("--root", type=Path, default=Path("datasets"))
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--epochs", type=int, default=15)
    cli.add_argument("--batch-size", type=int, default=4)
    cli.add_argument("--accumulate", type=int, default=4)
    cli.add_argument("--learning-rate", type=float, default=3e-5)
    cli.add_argument("--patience", type=int, default=4)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--subset", type=int, help="Maximum examples per class and split for a pilot run.")
    cli.add_argument("--resume", action="store_true")
    options = cli.parse_args()
    if min(options.epochs, options.batch_size, options.accumulate, options.patience, options.subset or 1) < 1:
        cli.error("Training counts must be positive.")
    train(options)
