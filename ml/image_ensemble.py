"""Fit an exportable three-class head over frozen, task-specific forensic detectors."""
import argparse
from functools import lru_cache
import hashlib
from importlib import import_module, util
import json
from pathlib import Path
import sys
from threading import Lock
from types import ModuleType

import numpy as np
from PIL import Image
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
import torch
from torch.nn.functional import pad

from ml.manifest import LABELS, read_manifest

CLASSES = LABELS["image"]
FSD_LOCK = Lock()
PROTOCOL = "fsd384-pscc640-v1"


def load_package(directory, name):
    if name in sys.modules:
        loaded_paths = list(sys.modules[name].__path__)
        if loaded_paths != [str(directory)]:
            raise ValueError(f"Conflicting local image detector source for {name}.")
        return sys.modules[name]
    init = directory / "__init__.py"
    if not init.is_file():
        package = ModuleType(name)
        package.__path__ = [str(directory)]
        sys.modules[name] = package
        return package
    spec = util.spec_from_file_location(name, init, submodule_search_locations=[str(directory)])
    package = util.module_from_spec(spec)
    sys.modules[name] = package
    try:
        spec.loader.exec_module(package)
    except Exception:
        del sys.modules[name]
        raise
    return package


@lru_cache(maxsize=2)
def pscc_models(directory, device="cpu"):
    load_package(directory / "pscc", "_deepshield_pscc")
    config = import_module("_deepshield_pscc.seg_hrnet_config").get_hrnet_cfg()
    backbone = import_module("_deepshield_pscc.seg_hrnet").HighResolutionNet(config)
    head = import_module("_deepshield_pscc.detection_head").DetectionHead({"crop_size": [256, 256]})
    for model, filename in ((backbone, "HRNet.pth"), (head, "DetectionHead.pth")):
        state = torch.load(directory / "weights" / filename, map_location="cpu", weights_only=True)
        model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
        model.to(device).eval()
    return backbone, head


@lru_cache(maxsize=1)
def detectors(directory):
    fsd = load_package(directory / "fsd", "_deepshield_fsd").FSDDetector.load(directory / "weights", device="cpu")
    fsd.config["fsd"]["max_size"] = 384
    return fsd, *pscc_models(directory)


def pscc_log_odds(image, directory, device="cpu"):
    backbone, head = pscc_models(directory.resolve(), device)
    rgb = image.convert("RGB")
    rgb.thumbnail((640, 640), Image.Resampling.LANCZOS)
    values = torch.from_numpy(np.asarray(rgb).copy()).permute(2, 0, 1).float().div_(255).unsqueeze(0)
    values = pad(values, (0, (-rgb.width) % 32, 0, (-rgb.height) % 32), mode="replicate")
    with torch.inference_mode():
        logits = head(backbone(values.to(device)))[0].double()
    return float(logits[1] - logits[0])


def features(image, directory):
    if min(image.size) < 32 or max(image.size) > 10 * min(image.size):
        raise ValueError("Image forensic evidence requires both dimensions >= 32 and an aspect ratio <= 10:1.")
    fsd, _, _ = detectors(directory.resolve())
    rgb = image.convert("RGB")
    rgb.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    with torch.inference_mode(), FSD_LOCK:
        generated = fsd.score(rgb)
    evidence = np.array([-float(generated.z_score), pscc_log_odds(rgb, directory)])
    if not np.isfinite(evidence).all():
        raise ValueError("Forensic detector produced invalid image evidence.")
    return evidence


def file_fingerprints(directory):
    files = [path for folder in ("fsd", "pscc", "weights")
             for path in sorted((directory / folder).glob("*")) if path.is_file()]
    fingerprints = {}
    for path in files:
        with path.open("rb") as stream:
            fingerprints[str(path.relative_to(directory))] = hashlib.file_digest(stream, "sha256").hexdigest()
    return fingerprints


@lru_cache(maxsize=2)
def read_head(checkpoint):
    with checkpoint.open() as stream:
        head = json.load(stream)
    directory = checkpoint.parent / "image_forensics"
    if (head["labels"] != list(CLASSES) or head["protocol"] != PROTOCOL
            or head["artifact_sha256"] != file_fingerprints(directory)):
        raise ValueError("Image ensemble artifacts differ from the fitted head.")
    mean, scale, weight, bias = (np.asarray(head[field], dtype=float) for field in ("mean", "scale", "weight", "bias"))
    if (mean.shape, scale.shape, weight.shape, bias.shape) != ((2,), (2,), (3, 2), (3,)):
        raise ValueError("Image ensemble parameter shapes are invalid.")
    if not all(np.isfinite(array).all() for array in (mean, scale, weight, bias)) or np.any(scale <= 0):
        raise ValueError("Image ensemble parameters are invalid.")
    return directory, mean, scale, weight, bias


def predict(image, checkpoint):
    directory, mean, scale, weight, bias = read_head(checkpoint.resolve())
    evidence = features(image, directory)
    probabilities = softmax(weight @ ((evidence - mean) / scale) + bias)
    return dict(zip(CLASSES, map(float, probabilities)))


def fit(args):
    train, validation = [], []
    directory = args.output.parent / "image_forensics"
    for row in read_manifest(args.manifest, args.root, "image"):
        if row["split"] not in {"train", "validation"}:
            continue
        with Image.open(row["resolved"]) as image:
            evidence = features(image, directory)
        partition = train if row["split"] == "train" else validation
        partition.append((evidence, row["label"]))
    for partition in (train, validation):
        counts = [sum(label == target for _, label in partition) for target in CLASSES]
        if min(counts) < 5:
            raise ValueError("Fit requires at least five labeled examples per class in both train and validation.")
    x, y = zip(*train)
    xv, yv = zip(*validation)
    scaler = StandardScaler().fit(x)
    inputs = scaler.transform(x)
    validation_inputs = scaler.transform(xv)
    candidates = [LogisticRegression(C=c, class_weight="balanced").fit(inputs, y) for c in (.01, .1, 1, 10)]
    best = max(candidates, key=lambda model: balanced_accuracy_score(yv, model.predict(validation_inputs)))
    order = [list(best.classes_).index(label) for label in CLASSES]
    payload = {
        "labels": list(CLASSES), "protocol": PROTOCOL, "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
        "weight": best.coef_[order].tolist(), "bias": best.intercept_[order].tolist(),
        "artifact_sha256": file_fingerprints(directory),
        "train_samples": len(train), "validation_samples": len(validation),
        "validation_balanced_accuracy": balanced_accuracy_score(yv, best.predict(validation_inputs)),
    }
    pending = args.output.with_suffix(".pending.json")
    try:
        pending.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        pending.replace(args.output)
    finally:
        pending.unlink(missing_ok=True)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("models/image_fsd_pscc.json"))
    fit(parser.parse_args())
