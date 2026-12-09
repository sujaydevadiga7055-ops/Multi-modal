"""Cache frozen image features, train resumable probes/fusion, and report validation."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml.image_foundation import CLASSES, COMBINATIONS, DIMENSIONS, PROTOCOL, Classifier, asset_directory, encode, hashes
from ml.manifest import read_manifest


def save(payload, path):
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        pending = Path(stream.name)
    try:
        torch.save(payload, pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def feature_rows(rows, directory, kind, artifacts, cache, device):
    revision = hashlib.sha256(json.dumps([PROTOCOL, kind, artifacts], sort_keys=True).encode()).hexdigest()
    path = cache / revision
    path.mkdir(parents=True, exist_ok=True)
    features = []
    for item in rows:
        with item["resolved"].open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        target = path / f"{digest}.pt"
        if target.is_file():
            vector = torch.load(target, map_location="cpu", weights_only=True)
        else:
            with Image.open(item["resolved"]) as image:
                vector = encode(image, directory, kind, device)
            if vector.shape != (DIMENSIONS[kind],) or not torch.isfinite(vector).all():
                raise ValueError(f"Invalid {kind} features for {item['path']}")
            save(vector, target)
        features.append(vector)
    return torch.stack(features)


def fit(args):
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.require_gpu and device != "cuda":
        raise RuntimeError("Select the Kaggle T4 GPU accelerator.")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = [row for row in read_manifest(args.manifest, args.root, "image") if row["split"] != "test"]
    train = torch.tensor([index for index, row in enumerate(rows) if row["split"] == "train"])
    validation = torch.tensor([index for index, row in enumerate(rows) if row["split"] == "validation"])
    actual = torch.tensor([CLASSES.index(row["label"]) for row in rows])
    for indices in (train, validation):
        if set(actual[indices].tolist()) != set(range(len(CLASSES))):
            raise ValueError("Train and validation both need all image classes.")
    requested = list(dict.fromkeys(args.candidate or list(COMBINATIONS)))
    kinds = tuple(dict.fromkeys(kind for name in requested for kind in COMBINATIONS[name]))
    artifacts = {kind: hashes(asset_directory(args.assets, kind)) for kind in kinds}
    if any(not files for files in artifacts.values()):
        raise FileNotFoundError("A requested feature encoder has no local artifacts. Run the notebook download cell.")
    features = {kind: feature_rows(rows, args.assets, kind, artifacts[kind], args.cache, device) for kind in kinds}
    fingerprint = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    for name in requested:
        configuration = COMBINATIONS[name]
        values = torch.cat([features[kind] for kind in configuration], dim=1)
        config = {
            "protocol": PROTOCOL, "candidate": name, "kinds": list(configuration), "labels": list(CLASSES),
            "artifacts": {kind: artifacts[kind] for kind in configuration}, "manifest_sha256": fingerprint,
            "seed": args.seed, "batch_size": args.batch_size,
        }
        output = args.output / name
        output.mkdir(exist_ok=True)
        model = Classifier(configuration).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
        scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
        loader = DataLoader(TensorDataset(values[train], actual[train]), batch_size=args.batch_size, shuffle=True)
        counts = torch.bincount(actual[train], minlength=len(CLASSES))
        loss = nn.CrossEntropyLoss(weight=(counts.max() / counts).to(device))
        resume = output / "resume.pth"
        best_path = output / "image_foundation.pth"
        first, best = 0, -1.
        if resume.is_file():
            state = torch.load(resume, map_location="cpu", weights_only=True)
            if state["config"] != config or not best_path.is_file():
                raise ValueError("Resume requires the same manifest, encoder artifacts, settings and best weights.")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scaler.load_state_dict(state["scaler"])
            first, best = state["epoch"] + 1, state["best"]
        else:
            model.center.copy_(values[train].mean(0))
            model.scale.copy_(values[train].std(0, correction=0).clamp_min(.01))
        for epoch in range(first, first + args.epochs):
            torch.manual_seed(args.seed + epoch)
            model.train()
            for inputs, labels in loader:
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device, enabled=device == "cuda"):
                    error = loss(model(inputs.to(device)), labels.to(device))
                scaler.scale(error).backward()
                scaler.step(optimizer)
                scaler.update()
            model.eval()
            with torch.inference_mode():
                decisions = model(values[validation].to(device)).argmax(1).cpu().tolist()
            truth = actual[validation].tolist()
            score = float(balanced_accuracy_score(truth, decisions))
            metrics = {
                "candidate": name, "epoch": epoch + 1, "validation_balanced_accuracy": score,
                "validation_per_class_recall": dict(zip(CLASSES, recall_score(truth, decisions, labels=list(range(len(CLASSES))),
                                                                             average=None, zero_division=0).tolist())),
                "manifest_sha256": fingerprint,
            }
            if score > best:
                best = score
                save(dict(config, model=model.state_dict(), validation=metrics), best_path)
            save({"config": config, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                  "scaler": scaler.state_dict(), "epoch": epoch, "best": best}, resume)
            print(json.dumps(metrics), flush=True)
        if not best_path.is_file():
            raise ValueError("No fitted weights. Start training or attach the saved output.")
        winner = torch.load(best_path, map_location="cpu", weights_only=True)["validation"]
        (output / "validation.json").write_text(json.dumps(winner, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate", choices=COMBINATIONS, action="append")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    if args.epochs < 0 or args.batch_size < 1:
        parser.error("Use nonnegative epochs and positive batch size.")
    fit(args)
