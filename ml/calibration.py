"""Calibrate class scores on a held-out validation partition."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from ml.manifest import LABELS, align_scores, manifest_labels, read_manifest


def checkpoint_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class Calibration:
    temperature: float = 1.0
    threshold: float = .65
    binary_boundary: float = 0.0


def shifted_logits(values, labels, boundary):
    if boundary:
        values = values.copy()
        values[..., labels.index("fake" if "fake" in labels else "manipulated")] -= boundary
    return values


def apply_calibration(scores, calibration):
    if not scores:
        return scores
    labels = list(scores)
    values = np.log(np.clip([scores[label] for label in labels], np.finfo(float).tiny, 1))
    values = softmax(shifted_logits(values, labels, calibration.binary_boundary) / calibration.temperature)
    return dict(zip(scores, map(float, values)))


def from_file(path, checkpoint):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload["checkpoint_sha256"] != checkpoint_digest(checkpoint):
        raise ValueError("Calibration file checkpoint digest does not match.")
    temperature, threshold = float(payload["temperature"]), float(payload["threshold"])
    if not 0.05 <= temperature <= 20 or not 0 <= threshold <= 1:
        raise ValueError("Calibration file contains invalid parameters.")
    boundary = float(payload.get("binary_boundary", 0))
    if not np.isfinite(boundary):
        raise ValueError("Invalid binary decision boundary.")
    return Calibration(temperature, threshold, boundary)


def binary_operating_point(values, actual):
    """Choose a validation boundary with maximum balanced accuracy in O(n log n)."""
    odds = values[:, 1] - values[:, 0]
    order = np.argsort(odds, kind="stable")
    sorted_odds = odds[order]
    positives = (np.asarray(actual)[order] == 1).astype(int)
    ends = np.flatnonzero(np.diff(sorted_odds)) + 1
    if not len(ends):
        return 0.0
    true_negatives = np.cumsum(1 - positives)[ends - 1]
    false_negatives = np.cumsum(positives)[ends - 1]
    balanced = (true_negatives / (len(actual) - positives.sum()) + 1 - false_negatives / positives.sum()) / 2
    thresholds = (sorted_odds[ends - 1] + sorted_odds[ends]) / 2
    best = np.flatnonzero(np.isclose(balanced, max(balanced), rtol=0, atol=1e-12))
    if balanced[best[0]] <= .5:
        return 0.0
    return float(thresholds[best[np.argmin(np.abs(thresholds[best]))]])


def fit(args):
    from backend.main import score_file
    rows = [row for row in read_manifest(args.manifest, args.root, args.modality)
            if row["split"] == "validation"]
    labels = manifest_labels(rows, args.modality)
    probabilities, actual, identities = [], [], set()
    for row in rows:
        scores, _, _ = score_file(row["resolved"], args.modality, args.checkpoint)
        if args.modality == "video":
            scores = align_scores(scores, labels)
        if scores:
            probabilities.append([scores[label] for label in labels])
            actual.append(labels.index(row["label"]))
            identities.add(row["group"].strip().casefold())
    if len(actual) < 20 or set(actual) != set(range(len(labels))):
        raise ValueError("Calibration requires at least 20 scored validation examples spanning all classes.")
    if args.modality == "audio" and (len(identities) < 3 or min(np.bincount(actual)) < 5):
        raise ValueError("Audio calibration requires at least three speaker groups and five scored examples per class.")
    raw_values = np.log(np.clip(probabilities, np.finfo(float).tiny, 1))
    boundary = binary_operating_point(raw_values, actual) if len(labels) == 2 else 0.0
    values = shifted_logits(raw_values, labels, boundary)
    indices = np.arange(len(actual))

    def objective(temperature):
        probabilities = softmax(values / temperature, axis=1)
        return -float(np.log(np.maximum(probabilities[indices, actual], np.finfo(float).tiny)).mean())

    result = minimize_scalar(objective, bounds=(0.05, 20), method="bounded")
    if not result.success:
        raise RuntimeError("Validation temperature optimization failed.")
    probabilities = softmax(values / result.x, axis=1)
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == actual
    def selective_balanced_accuracy(mask):
        return np.mean([np.mean(correct[mask & (actual_labels == label)])
                        for label in range(len(labels))])

    actual_labels = np.asarray(actual)
    if len(actual) / len(rows) < args.min_coverage:
        raise ValueError("Scored validation coverage is below the requested minimum.")
    candidates = [(selective_balanced_accuracy(mask), float(threshold)) for threshold in np.linspace(.5, .99, 50)
                  if np.count_nonzero(mask := confidence >= threshold) / len(rows) >= args.min_coverage
                  and len(set(actual_labels[mask])) == len(labels)]
    if not candidates:
        candidates = [(selective_balanced_accuracy(confidence >= 0), 0.0)]
    best = max(score for score, _ in candidates)
    # Preserve coverage on ties.
    threshold = min(value for score, value in candidates if np.isclose(score, best))
    raw_nll = -float(np.log(softmax(raw_values, axis=1)[indices, actual].clip(min=np.finfo(float).tiny)).mean())
    payload = {"checkpoint_sha256": checkpoint_digest(args.checkpoint), "modality": args.modality,
               "temperature": float(result.x), "threshold": threshold, "binary_boundary": boundary,
               "validation_count": len(rows), "validation_scored": len(actual), "validation_groups": len(identities),
               "validation_coverage": float(np.count_nonzero(confidence >= threshold) / len(rows)),
               "validation_nll_before": raw_nll, "validation_nll_after": objective(result.x)}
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
