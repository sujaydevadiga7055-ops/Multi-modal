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
from ml.manifest import LABELS, align_scores, manifest_labels, read_manifest
from ml.calibration import Calibration, apply_calibration, from_file
from ml.robustness import stress_file


def video_breakdown(records, development_methods=()):
    def summarized(rows):
        if not rows:
            return None
        decided = [row for row in rows if row["prediction"] != "inconclusive"]
        scored = [row for row in rows if row["forced_prediction"] != "inconclusive"]
        correct = sum(row["prediction"] == row["ground_truth"] for row in rows)
        return {"samples": len(rows), "real": sum(row["ground_truth"] == "real" for row in rows),
                "fake": sum(row["ground_truth"] != "real" for row in rows),
                "accuracy_with_abstentions_counted_as_errors": correct / len(rows),
                "accuracy_when_decided": correct / len(decided) if decided else None,
                "forced_choice_accuracy": sum(row["forced_prediction"] == row["ground_truth"] for row in rows) / len(rows),
                "coverage": len(decided) / len(rows), "unscored": len(rows) - len(scored)}

    subtypes = {}
    for name in ("face-deepfake", "fully-synthetic"):
        positive = [row for row in records if row["subtype"] == name]
        corpora = {row["dataset"] for row in positive}
        genuine = [row for row in records if row["ground_truth"] == "real" and row["dataset"] in corpora]
        if positive:
            subtypes[name] = {
                "fake_only": summarized(positive),
                "with_genuine_from_same_corpora": summarized([*positive, *genuine]) if genuine else None,
            }
    fake_records = [row for row in records if row["ground_truth"] != "real"]
    known = {method.strip().casefold() for method in development_methods}
    unseen = [row for row in fake_records if row["generator"].strip().casefold() not in known]
    return {
        "overall": summarized(records), "by_fake_subtype": subtypes,
        "unseen_generator_fakes": summarized(unseen),
        "by_dataset": {value: summarized([r for r in records if r["dataset"] == value])
                       for value in sorted({r["dataset"] for r in records})},
        "by_fake_generator": {value: dict(summarized([r for r in fake_records if r["generator"] == value]),
                                         seen_in_local_development=value.strip().casefold() in known)
                              for value in sorted({r["generator"] for r in fake_records})},
    }


def evaluate(args):
    checkpoint = args.checkpoint or artifact(MODELS[args.modality])
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    all_rows = read_manifest(args.manifest, args.root, args.modality)
    rows = [row for row in all_rows if row["split"] == "test" and (not args.dataset or row["dataset"] == args.dataset)]
    calibration = from_file(args.calibration, checkpoint) if args.calibration else Calibration(threshold=args.threshold)
    threshold = calibration.threshold
    labels = manifest_labels(rows, args.modality)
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
        if args.modality == "video":
            scores = align_scores(scores, labels)
        if scores and (set(scores) != set(labels) or not np.isfinite(list(scores.values())).all()):
            raise ValueError("Unexpected model classes or scores.")
        if args.calibration:
            scores = apply_calibration(scores, calibration)
        forced = max(scores, key=scores.__getitem__) if scores else "inconclusive"
        winner = forced
        if scores and scores[winner] < threshold:
            winner = "inconclusive"
        records.append({"path": row["path"], "ground_truth": row["label"], "prediction": winner,
                        "dataset": row["dataset"], "generator": row["generator"], "status": status,
                        **({"subtype": row.get("subtype", ""), "forced_prediction": forced}
                           if args.modality == "video" else {}),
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
    if args.modality == "video":
        development_methods = {row["generator"] for row in all_rows
                               if row["split"] != "test" and row["label"] != "real"}
        report.update(macro_precision=float(np.mean(precision)), macro_recall=float(np.mean(recall)),
                      unit="video", roc_auc=auc.get(labels[1]),
                      video_breakdown=video_breakdown(records, development_methods))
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
    parser.add_argument("--stress", choices=("none", "compression", "resize", "noise"), default="none")
    parser.add_argument("--scope", choices=("benchmark", "pilot"), default="benchmark")
    parser.add_argument("--threshold", type=float, default=0.65, choices=None)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/local"))
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between zero and one")
    if args.stress == "noise" and args.modality != "audio":
        parser.error("--stress noise applies only to audio")
    if args.stress == "resize" and args.modality != "video":
        parser.error("--stress resize applies only to video")
    evaluate(args)
