"""Measure a checkpoint on curated independent media and export auditable results."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)

from backend.main import MODELS, artifact, score_file
from ml.manifest import LABELS, read_manifest
from ml.calibration import Calibration, apply_calibration, from_file
from ml.robustness import stress_file


def evaluate(args):
    checkpoint = args.checkpoint or artifact(MODELS[args.modality])
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    rows = [row for row in read_manifest(args.manifest, args.root, args.modality)
            if row["split"] == "test" and (not args.dataset or row["dataset"] == args.dataset)]
    calibration = from_file(args.calibration, checkpoint) if args.calibration else Calibration(threshold=args.threshold)
    threshold = calibration.threshold
    labels = LABELS[args.modality]
    if {row["label"] for row in rows} != set(labels):
        raise ValueError("Independent evaluation requires ground-truth examples of every class.")
    records = []
    for row in rows:
        start = perf_counter()
        status = "scored"
        try:
            with stress_file(row["resolved"], args.modality, args.stress) as sample:
                scores, _, _ = score_file(sample, args.modality, checkpoint)
        except Exception as exc:
            scores, status = {}, f"error: {type(exc).__name__}"
        if scores and (set(scores) != set(labels) or not np.isfinite(list(scores.values())).all()):
            raise ValueError("Unexpected model classes or scores.")
        if args.calibration:
            scores = apply_calibration(scores, calibration)
        winner = max(scores, key=scores.__getitem__) if scores else "inconclusive"
        if scores and scores[winner] < threshold:
            winner = "inconclusive"
        records.append({"path": row["path"], "ground_truth": row["label"], "prediction": winner,
                        "dataset": row["dataset"], "generator": row["generator"], "status": status,
                        "latency_ms": (perf_counter() - start) * 1000,
                        **{f"score_{label}": scores.get(label) for label in labels}})
    if not any(record["status"] == "scored" and record[f"score_{labels[0]}"] is not None for record in records):
        raise RuntimeError("No test samples produced usable scores.")
    actual = [record["ground_truth"] for record in records]
    predicted = [record["prediction"] for record in records]
    extended = [*labels, "inconclusive"]
    matrix = confusion_matrix(actual, predicted, labels=extended)
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=labels, zero_division=0,
    )
    per_class = {}
    for i, label in enumerate(labels):
        true_positive = matrix[i, i]
        false_positive = matrix[:, i].sum() - true_positive
        negatives = len(rows) - matrix[i].sum()
        per_class[label] = {"precision": float(precision[i]), "recall": float(recall[i]),
                            "f1": float(f1[i]), "support": int(support[i]),
                            "false_positive_rate": float(false_positive / negatives),
                            "false_negative_rate": float(1 - recall[i])}
    scored = [row for row in records if row[f"score_{labels[0]}"] is not None]
    auc = {}
    eer = None
    for label in labels:
        binary = [row["ground_truth"] == label for row in scored]
        values = [row[f"score_{label}"] for row in scored]
        auc[label] = float(roc_auc_score(binary, values)) if len(set(binary)) == 2 else None
        if args.modality == "audio" and label == "manipulated" and auc[label] is not None:
            fpr, tpr, _ = roc_curve(binary, values)
            i = int(np.argmin(np.abs(fpr - (1 - tpr))))
            eer = float((fpr[i] + 1 - tpr[i]) / 2)
    with checkpoint.open("rb") as stream:
        checkpoint_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {
        "status": "measured", "scope": args.scope, "modality": args.modality, "dataset": args.dataset or "all manifest test datasets",
        "split_protocol": rows[0].get("protocol") or "generator-disjoint",
        "samples": len(rows), "stress": args.stress, "checkpoint": checkpoint.name, "checkpoint_sha256": checkpoint_sha,
        "threshold": threshold, "temperature": calibration.temperature, "binary_boundary": calibration.binary_boundary, "accuracy": float(accuracy_score(actual, predicted)),
        "balanced_accuracy": float(np.mean(recall)),
        "macro_f1": float(f1_score(actual, predicted, labels=labels, average="macro", zero_division=0)),
        "coverage": sum(pred != "inconclusive" for pred in predicted) / len(rows),
        "scored_samples": len(scored), "errors": sum(record["status"] != "scored" for record in records),
        "per_class": per_class, "roc_auc_by_class_on_scored": auc, "audio_eer_on_scored": eer,
        "latency_ms_median": float(np.median([row["latency_ms"] for row in records])),
        "confusion_labels": extended, "confusion_matrix": matrix.tolist(),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    with (args.output / "predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    view = ConfusionMatrixDisplay(matrix, display_labels=extended)
    view.plot(xticks_rotation=30)
    view.figure_.tight_layout()
    view.figure_.savefig(args.output / "confusion.png", dpi=150)
    plt.close(view.figure_)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality", choices=LABELS)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--root", type=Path, default=Path("datasets"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dataset")
    parser.add_argument("--stress", choices=("none", "compression", "noise"), default="none")
    parser.add_argument("--scope", choices=("benchmark", "pilot"), default="benchmark")
    parser.add_argument("--threshold", type=float, default=0.65, choices=None)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/local"))
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between zero and one")
    if args.stress == "noise" and args.modality != "audio":
        parser.error("--stress noise applies only to audio")
    evaluate(args)
