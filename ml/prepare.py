"""Prepare grouped manifests from authorized dataset inventories or ASVspoof 2019 LA."""
import argparse
import csv
from collections import Counter
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

from ml.manifest import LABELS, REQUIRED, read_manifest

FIELDS = ("path", "modality", "label", "split", "group", "source", "generator", "dataset", "sha256")


def audio_inventory(root):
    partitions = {"train": ("train", "trn"), "dev": ("validation", "trl"), "eval": ("test", "trl")}
    for part, (split, suffix) in partitions.items():
        protocol = root / "ASVspoof2019_LA_cm_protocols" / f"ASVspoof2019.LA.cm.{part}.{suffix}.txt"
        for line in protocol.read_text().splitlines():
            speaker, utterance, _, attack, label = line.split()
            if label not in {"bonafide", "spoof"}:
                raise ValueError(f"Unknown LA protocol label: {label}")
            yield dict(path=f"ASVspoof2019_LA_{part}/flac/{utterance}.flac", modality="audio",
                       split=split, label="real" if label == "bonafide" else "manipulated",
                       group=speaker, source=utterance, generator="" if label == "bonafide" else attack,
                       dataset="ASVspoof2019-LA")


def grouped_splits(rows, holdouts, seed):
    """Reserve complete datasets and split the remaining linked identities and sources."""
    linked = {}

    def representative(key):
        while key in linked:
            key = linked[key]
        return key

    for row in rows:
        group = representative(("group", row["group"].strip().casefold()))
        source = representative(("source", row["source"].strip().casefold()))
        if group != source:
            linked[source] = group
    training_pool = [row for row in rows if row["dataset"] not in holdouts]
    test = [row for row in rows if row["dataset"] in holdouts]
    if not test or not training_pool:
        raise ValueError("Choose a complete, distinct test dataset with --test-dataset.")
    all_labels = {row["label"] for row in rows}
    groups = [representative(("group", row["group"].strip().casefold())) for row in training_pool]
    group_ids = {group: index for index, group in enumerate(dict.fromkeys(groups))}
    labels = [row["label"] for row in training_pool]
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for train, validation in folds.split(labels, labels, [group_ids[group] for group in groups]):
        if {labels[i] for i in train} == all_labels == {labels[i] for i in validation}:
            for indices, split in ((train, "train"), (validation, "validation")):
                for index in indices:
                    training_pool[index]["split"] = split
            break
    else:
        raise ValueError("Training and validation could not both cover every class without group overlap.")
    for row in test:
        row["split"] = "test"


def prepare(options):
    if options.asvspoof2019:
        if options.modality != "audio" or options.inventory or options.test_dataset:
            raise ValueError("--asvspoof2019 uses the supplied official audio protocols.")
        rows = list(audio_inventory(options.root))
    else:
        if options.inventory is None:
            raise ValueError("Supply --inventory or --asvspoof2019.")
        with options.inventory.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if not (REQUIRED - {"split"}).issubset(reader.fieldnames or []):
                raise ValueError("Inventory requires path, modality, label, group, source, generator, and dataset.")
            rows = [row for row in reader if row["modality"] == options.modality]
        if options.test_dataset:
            grouped_splits(rows, set(options.test_dataset), options.seed)
        elif any(not row.get("split") for row in rows):
            raise ValueError("Supply explicit split assignments or reserve a dataset with --test-dataset.")
    counts = Counter((row["split"], row["label"]) for row in rows)
    for split in ("train", "validation", "test"):
        if any(not counts[split, label] for label in LABELS[options.modality]):
            raise ValueError(f"{split} must cover every {options.modality} class.")
    options.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = options.output.with_suffix(".pending.csv")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        read_manifest(temporary, options.root, options.modality)
        temporary.replace(options.output)
    finally:
        temporary.unlink(missing_ok=True)
    for (split, label), count in sorted(counts.items()):
        print(f"{split:12s} {label:14s} {count:6d}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality", choices=LABELS)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--test-dataset", action="append")
    parser.add_argument("--asvspoof2019", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    prepare(parser.parse_args())
