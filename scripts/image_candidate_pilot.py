"""Benchmark the frozen detectors and a conflict-abstaining three-class rule."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix

from ml.image_ensemble import CLASSES, PROTOCOL, features
from ml.manifest import read_manifest


def evaluate(args):
    records = []
    rows = read_manifest(args.root / "manifest.csv", args.root, "image")
    for row in rows:
        with Image.open(row["resolved"]) as image:
            generated, edited = features(image, args.assets)
        fsd = generated > 2  # upstream reports z < -2
        pscc = edited > 0  # upstream class argmax
        label = "inconclusive" if fsd and pscc else "AI-generated" if fsd else "edited" if pscc else "real"
        records.append({"path": row["path"], "source_url": row["url"], "sha256": row["sha256"],
                        "upstream_sha256": row["upstream_sha256"], "transform": row["transform"],
                        "ground_truth": row["label"], "prediction": label,
                        "fsd_z": -generated, "pscc_edit_log_odds": edited})
        print(row["path"], row["label"], label, flush=True)
    actual = [row["ground_truth"] for row in records]
    predicted = [row["prediction"] for row in records]
    labels = [*CLASSES, "inconclusive"]
    matrix = confusion_matrix(actual, predicted, labels=labels)
    report = {
        "scope": "small public demo image pilot; upstream training overlap is unverified",
        "protocol": PROTOCOL, "samples": len(records), "accuracy": accuracy_score(actual, predicted),
        "coverage": sum(label != "inconclusive" for label in predicted) / len(predicted),
        "per_class_recall": {label: matrix[i, i] / matrix[i].sum() for i, label in enumerate(CLASSES)},
        "fsd_binary_accuracy": accuracy_score([label == "AI-generated" for label in actual],
                                              [row["fsd_z"] < -2 for row in records]),
        "pscc_binary_accuracy": accuracy_score([label == "edited" for label in actual],
                                               [row["pscc_edit_log_odds"] > 0 for row in records]),
        "confusion_labels": labels, "confusion_matrix": matrix.tolist(),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    with (args.output / "predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    view = ConfusionMatrixDisplay(matrix, display_labels=labels)
    view.plot(xticks_rotation=30)
    view.figure_.tight_layout()
    view.figure_.savefig(args.output / "confusion.png", dpi=150)
    plt.close(view.figure_)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=Path("models/image_forensics"))
    parser.add_argument("--output", type=Path, required=True)
    evaluate(parser.parse_args())
