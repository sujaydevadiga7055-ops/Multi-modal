"""Train resumable video-level heads over cached frozen forensic and temporal features."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

import torch
from sklearn.metrics import balanced_accuracy_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from backend.main import probe
from ml.manifest import manifest_labels, read_manifest
from ml.video_assets import asset_hashes, file_sha
from ml.video_foundation import (Head, LABELS, PROTOCOL, Sampling, WIDTHS, aggregate, clip_starts,
                                 encode, normalization, temporal_frames)

CANDIDATES = (*WIDTHS, "fusion", "videomae-tuned")


def save(state, path):
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        pending = Path(stream.name)
    try:
        torch.save(state, pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def metrics(name, epoch, actual, predicted, manifest):
    return {"candidate": name, "epoch": epoch, "manifest_sha256": manifest,
            "validation_balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
            "validation_per_class_recall": dict(zip(
                LABELS, recall_score(actual, predicted, labels=[0, 1], average=None, zero_division=0).tolist()))}


def video_vectors(rows, directory, kind, artifacts, cache, spec, device, batch):
    key = hashlib.sha256(json.dumps([PROTOCOL, kind, artifacts, asdict(spec), device], sort_keys=True).encode()).hexdigest()
    folder = cache / key
    folder.mkdir(parents=True, exist_ok=True)
    vectors = []
    with torch.inference_mode():
        for item in rows:
            path = item["resolved"]
            target = folder / f"{item.get('sha256') or file_sha(path)}.pt"
            if target.is_file():
                vector = torch.load(target, map_location="cpu", weights_only=True)
            else:
                duration = float(item.get("duration") or probe(path, "video"))
                vector = encode(path, duration, directory, kind, spec, device, batch).cpu()
                save(vector, target)
            if vector.shape != (WIDTHS[kind],) or not torch.isfinite(vector).all():
                raise ValueError(f"Invalid {kind} features for {item['path']}")
            vectors.append(vector)
    return torch.stack(vectors)


def config_for(args, name, kinds, fingerprints, spec):
    return {"protocol": PROTOCOL, "candidate": name, "kinds": list(kinds), "labels": list(LABELS),
            "manifest_sha256": file_sha(args.manifest), "artifacts": {kind: fingerprints[kind] for kind in kinds},
            "sampling": asdict(spec), "seed": args.seed, "feature_batch_size": args.feature_batch,
            "batch_size": args.batch_size}


def resume(path, config, model, optimizer, scaler):
    if not path.is_file():
        return 0, -1., None
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["config"] != config or not (path.parent / "video_foundation.pth").is_file():
        raise ValueError("Resume requires the same dataset, model revisions, training settings and selected checkpoint.")
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    scaler.load_state_dict(saved["scaler"])
    return saved["epoch"], saved["best"], saved


def publish_report(folder):
    selected = torch.load(folder / "video_foundation.pth", map_location="cpu", weights_only=True)
    (folder / "validation.json").write_text(json.dumps(selected["validation"], indent=2) + "\n")


def fit_head(args, name, kinds, features, fingerprints, spec, device, train, validation, labels):
    folder = args.output / name
    folder.mkdir(parents=True, exist_ok=True)
    config = config_for(args, name, kinds, fingerprints, spec)
    values = torch.cat([features[kind] for kind in kinds], dim=1)
    head = Head(kinds).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    first, best, _ = resume(folder / "resume.pth", config, head, optimizer, scaler)
    if first == 0:
        head.center.copy_(values[train].mean(0))
        head.scale.copy_(values[train].std(0, correction=0).clamp_min(.01))
    counts = torch.bincount(labels[train], minlength=2)
    sampling = WeightedRandomSampler((1. / counts[labels[train]]).tolist(), len(train))
    loader = DataLoader(TensorDataset(values[train], labels[train]), batch_size=args.batch_size, sampler=sampling)
    for epoch in range(first + 1, first + args.epochs + 1):
        torch.manual_seed(args.seed + epoch)
        head.train()
        for inputs, actual in loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device, enabled=device == "cuda"):
                loss = nn.functional.cross_entropy(head(inputs.to(device)), actual.to(device))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        head.eval()
        with torch.inference_mode():
            predicted = head(values[validation].to(device)).argmax(1).cpu().tolist()
        report = metrics(name, epoch, labels[validation].tolist(), predicted, config["manifest_sha256"])
        score = report["validation_balanced_accuracy"]
        if score > best:
            best = score
            save({"config": config, "model": head.state_dict(), "validation": report}, folder / "video_foundation.pth")
        save({"config": config, "model": head.state_dict(), "optimizer": optimizer.state_dict(),
              "scaler": scaler.state_dict(), "epoch": epoch, "best": best}, folder / "resume.pth")
        print(json.dumps(report), flush=True)
    publish_report(folder)


def tune_videomae(args, rows, fingerprints, spec, device, train, validation, labels):
    from transformers import VideoMAEModel

    source = args.assets / "videomae"
    folder = args.output / "videomae-tuned"
    folder.mkdir(parents=True, exist_ok=True)
    probe_checkpoint = args.output / "videomae" / "video_foundation.pth"
    initial = torch.load(probe_checkpoint, map_location="cpu", weights_only=True)
    expected = config_for(args, "videomae", ("videomae",), fingerprints, spec)
    if initial["config"] != expected:
        raise ValueError("Run the frozen VideoMAE probe on the same manifest and settings first.")

    config = dict(expected, candidate="videomae-tuned", initial_probe_sha256=file_sha(probe_checkpoint),
                  tune_cap=args.tune_cap, learning_rate=1e-5)
    model = VideoMAEModel.from_pretrained(source, local_files_only=True).requires_grad_(False).to(device).eval()
    layer = model.encoder.layer[-1].requires_grad_(True)
    head = Head(("videomae",)).to(device)
    head.load_state_dict(initial["model"])
    optimizer = torch.optim.AdamW([*layer.parameters(), *head.parameters()], lr=config["learning_rate"])
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    first, best, saved = resume(folder / "resume.pth", config, head, optimizer, scaler)
    if saved is not None:
        layer.load_state_dict(saved["layer"])
    classes = [[index for index in train.tolist() if labels[index] == label] for label in range(2)]

    for epoch in range(first + 1, first + args.epochs + 1):
        rng = random.Random(args.seed + epoch)
        torch.manual_seed(args.seed + epoch)
        count = min(args.tune_cap, *map(len, classes))
        selected = [index for indices in classes for index in rng.sample(indices, count)]
        rng.shuffle(selected)
        layer.train()
        head.train()
        for index in selected:
            item = rows[index]
            path = item["resolved"]
            duration = float(item.get("duration") or probe(path, "video"))
            start = rng.choice(clip_starts(duration, spec))
            clip = normalization(temporal_frames(path, start, spec), "videomae", source, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device, enabled=device == "cuda"):
                pooled = model(pixel_values=clip[None]).last_hidden_state.mean(1)
                loss = nn.functional.cross_entropy(head(aggregate(pooled)[None]), labels[index:index + 1].to(device))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        model.eval()
        head.eval()
        predicted = []
        with torch.inference_mode():
            for index in validation.tolist():
                item = rows[index]
                path = item["resolved"]
                duration = float(item.get("duration") or probe(path, "video"))
                features = encode(path, duration, args.assets, "videomae", spec, device, tuned=model)
                predicted.append(int(head(features[None]).argmax(1).item()))
        report = metrics("videomae-tuned", epoch, labels[validation].tolist(), predicted, config["manifest_sha256"])
        score = report["validation_balanced_accuracy"]
        if score > best:
            best = score
            save({"config": config, "model": head.state_dict(), "validation": report,
                  "videomae_last_layer": layer.state_dict()}, folder / "video_foundation.pth")
        save({"config": config, "model": head.state_dict(), "layer": layer.state_dict(),
              "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch, "best": best},
             folder / "resume.pth")
        print(json.dumps(report), flush=True)
    publish_report(folder)


def fit(args):
    spec = Sampling(frames=args.frames)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.require_gpu and device != "cuda":
        raise RuntimeError("Select a Kaggle GPU before training.")
    args.output.mkdir(parents=True, exist_ok=True)
    all_rows = read_manifest(args.manifest, args.root, "video")
    if manifest_labels(all_rows, "video") != LABELS:
        raise ValueError("Use the binary manifest produced by ml.video_data.")
    rows = [row for row in all_rows if row["split"] != "test"]
    train = torch.tensor([i for i, row in enumerate(rows) if row["split"] == "train"])
    validation = torch.tensor([i for i, row in enumerate(rows) if row["split"] == "validation"])
    labels = torch.tensor([LABELS.index(row["label"]) for row in rows])
    if any(set(labels[indices].tolist()) != {0, 1} for indices in (train, validation)):
        raise ValueError("Train and validation both require real and fake videos.")
    specifications = {name: (name,) for name in WIDTHS}
    specifications.update(fusion=tuple(args.fusion_encoders), **{"videomae-tuned": ("videomae",)})
    requested = list(dict.fromkeys(args.candidate))
    required = tuple(dict.fromkeys(kind for name in requested for kind in specifications[name]))
    fingerprints = {kind: asset_hashes(args.assets / kind) for kind in required}
    if any(not value for value in fingerprints.values()):
        raise FileNotFoundError("Install the requested encoder assets before training.")
    frozen = {kind for name in requested if name != "videomae-tuned" for kind in specifications[name]}
    features = {kind: video_vectors(rows, args.assets, kind, fingerprints[kind], args.cache,
                                   spec, device, args.feature_batch) for kind in required if kind in frozen}
    for name in requested:
        if name != "videomae-tuned":
            fit_head(args, name, specifications[name], features, fingerprints, spec, device, train, validation, labels)
    if "videomae-tuned" in requested:
        tune_videomae(args, rows, fingerprints, spec, device, train, validation, labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    for name in ("root", "assets", "cache", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--candidate", choices=CANDIDATES, action="append", required=True)
    parser.add_argument("--fusion-encoders", choices=WIDTHS, nargs="+", default=list(WIDTHS))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--feature-batch", type=int, default=4)
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tune-cap", type=int, default=96)
    parser.add_argument("--require-gpu", action="store_true")
    options = parser.parse_args()
    if options.epochs < 1 or min(options.batch_size, options.feature_batch, options.tune_cap) < 1:
        parser.error("Training counts must be positive.")
    if ("fusion" in options.candidate and (len(set(options.fusion_encoders)) != len(options.fusion_encoders)
            or len(options.fusion_encoders) < 2 or "videomae" not in options.fusion_encoders)):
        parser.error("Fusion requires VideoMAE and at least one distinct spatial candidate.")
    fit(options)
