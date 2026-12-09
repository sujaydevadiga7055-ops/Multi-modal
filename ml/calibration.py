"""Calibrate class scores on a held-out validation partition."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from ml.manifest import LABELS, read_manifest


def checkpoint_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def apply_temperature(scores, temperature):
    if not scores:
        return scores
    values = np.clip([scores[label] for label in scores], 1e-12, 1)
    values = softmax(np.log(values) / temperature)
    return dict(zip(scores, map(float, values)))


def from_file(path, checkpoint):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload["checkpoint_sha256"] != checkpoint_digest(checkpoint):
        raise ValueError("Calibration file checkpoint digest does not match.")
    temperature, threshold = float(payload["temperature"]), float(payload["threshold"])
    if not 0.05 <= temperature <= 20 or not 0 <= threshold <= 1:
        raise ValueError("Calibration file contains invalid parameters.")
    return temperature, threshold


def fit(args):
    from backend.main import score_file
    labels = LABELS[args.modality]
    rows = [row for row in read_manifest(args.manifest, args.root, args.modality)
            if row["split"] == "validation"]
    probabilities, actual = [], []
    for row in rows:
        scores, _, _ = score_file(row["resolved"], args.modality, args.checkpoint)
        if scores:
            probabilities.append([scores[label] for label in labels])
            actual.append(labels.index(row["label"]))
    if len(actual) < 20 or set(actual) != set(range(len(labels))):
        raise ValueError("Calibration requires at least 20 scored validation examples spanning all classes.")
    values = np.log(np.clip(probabilities, 1e-12, 1))
    indices = np.arange(len(actual))

    def objective(temperature):
        probabilities = softmax(values / temperature, axis=1)
        return -float(np.log(probabilities[indices, actual]).mean())

    result = minimize_scalar(objective, bounds=(0.05, 20), method="bounded")
    if not result.success:
        raise RuntimeError("Validation temperature optimization failed.")
    probabilities = softmax(values / result.x, axis=1)
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == actual
    candidates = [(np.mean(correct[mask]), float(threshold)) for threshold in np.linspace(0, .99, 100)
                  if np.mean(mask := confidence >= threshold) >= args.min_coverage]
    _, threshold = max(candidates, key=lambda entry: (entry[0], -entry[1]))
    payload = {"checkpoint_sha256": checkpoint_digest(args.checkpoint), "modality": args.modality,
               "temperature": float(result.x), "threshold": threshold, "validation_count": len(actual),
               "validation_coverage": float(np.mean(confidence >= threshold)),
               "validation_nll_before": objective(1), "validation_nll_after": objective(result.x)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality", choices=LABELS)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--root", type=Path, default=Path("datasets"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-coverage", type=float, default=.8)
    options = parser.parse_args()
    if not 0 < options.min_coverage <= 1:
        parser.error("--min-coverage must be between zero and one.")
    fit(options)
