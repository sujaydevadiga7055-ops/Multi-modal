"""Validate curated media manifests before training or independent evaluation."""
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

from PIL import Image

REQUIRED = {"path", "modality", "label", "split", "group", "source", "generator", "dataset"}
LABELS = {"image": ("AI-generated", "edited", "real"),
          "audio": ("real", "manipulated"), "video": ("real", "manipulated")}


def manifest_labels(rows, modality):
    if modality == "video" and rows and rows[0].get("protocol") == "external-video-v1":
        return ("real", "fake")
    return LABELS[modality]


def align_scores(scores, labels):
    if "fake" in labels and "manipulated" in scores:
        return {"real": scores["real"], "fake": scores["manipulated"]}
    if "manipulated" in labels and "fake" in scores:
        return {"real": scores["real"], "manipulated": scores["fake"]}
    return scores


def image_fingerprint(image):
    pixels = list(image.convert("L").resize((9, 8)).getdata())
    bits = sum((pixels[y * 9 + x] > pixels[y * 9 + x + 1]) << (y * 8 + x)
               for y in range(8) for x in range(8))
    return bits, [(index, (bits >> (13 * index)) & 8191) for index in range(5)]


def read_manifest(path, root, modality):
    root = Path(root).resolve()
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not REQUIRED.issubset(reader.fieldnames or ()):
            raise ValueError(f"Manifest columns required: {', '.join(sorted(REQUIRED))}")
        rows = [row for row in reader if row["modality"] == modality]
    if not rows:
        raise ValueError(f"No {modality} rows.")
    protocols = {row.get("protocol", "") for row in rows}
    if len(protocols) != 1 or not protocols.issubset({"", "within-corpus-v1", "external-image-v1", "external-video-v1"}):
        raise ValueError("Manifest uses inconsistent or unsupported evaluation protocols.")
    external_video = protocols == {"external-video-v1"}
    if external_video and modality != "video":
        raise ValueError("External video protocol applies to video only.")
    if external_video:
        development = [row for row in rows if row["split"] != "test"]
        methods = {row["generator"].strip().casefold() for row in development}
        corpora = {row["dataset"] for row in development}
        for row in rows:
            if row["dataset"] == "GenVideo-Val" and row["split"] != "test":
                raise ValueError("GenVideo-Val is holdout-only.")
            if (row["split"] == "test" and row["label"] == "fake"
                    and row["dataset"] in corpora and row["generator"].strip().casefold() in methods):
                raise ValueError("Each fake holdout needs an external corpus or an unseen generator/method.")
    within_corpus = protocols == {"within-corpus-v1"}
    if "external-image-v1" in protocols:
        development = {row["dataset"] for row in rows if row["split"] != "test"}
        evaluation = {row["dataset"] for row in rows if row["split"] == "test"}
        if modality != "image" or not development or not evaluation or development & evaluation:
            raise ValueError("External image evaluation requires separate development and test datasets.")
    occurrences = {}
    hashes = {}
    fingerprints = defaultdict(list)
    for row in rows:
        if row["split"] not in {"train", "validation", "test"} or row["label"] not in manifest_labels(rows, modality):
            raise ValueError(f"Invalid split or label for {row['path']}")
        if not all(row[column].strip() for column in ("group", "source", "dataset")):
            raise ValueError("Every row requires a group, source, and dataset identifier.")
        if row["label"] != "real" and not row["generator"].strip():
            raise ValueError("Synthetic or manipulated rows require a generator or method identifier.")
        target = (root / row["path"]).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            raise ValueError(f"Invalid media path: {row['path']}")
        row["resolved"] = target
        with target.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if row.get("sha256") and row["sha256"].lower() != digest:
            raise ValueError(f"File digest differs from manifest: {row['path']}")
        if digest in hashes:
            raise ValueError(f"Duplicate file content: {row['path']} and {hashes[digest]}")
        hashes[digest] = row["path"]
        if modality == "image":
            with Image.open(target) as image:
                bits, block_keys = image_fingerprint(image)
            for key in block_keys:
                for previous_bits, split, name in fingerprints.get(key, []):
                    if row["split"] != split and (previous_bits ^ bits).bit_count() <= 4:
                        raise ValueError(f"Review possible cross-split near duplicate: {row['path']} and {name}")
                fingerprints[key].append((bits, row["split"], row["path"]))
        for column in ("group", "source", "generator"):
            value = row[column].strip().casefold()
            if not value:
                continue
            splits = occurrences.setdefault((column, value), set())
            splits.add(row["split"])
            if len(splits) > 1 and (column != "generator" or ("test" in splits and not within_corpus and not external_video)):
                raise ValueError(f"{column} {value!r} leaks across splits: {sorted(splits)}")
    return rows
