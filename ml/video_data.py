"""Build a provenance-checked, video-level manifest from authorized attachments."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import random
import subprocess

from PIL import Image
from backend.main import probe
from ml.manifest import REQUIRED, image_fingerprint, read_manifest
from ml.video_foundation import frames

PROTOCOL = "external-video-v1"
DATASETS = {"DFDC", "FaceForensics++", "Celeb-DF-v2", "GenVideo-100K"}
KINDS = {"real", "face-deepfake", "fully-synthetic"}
FIELDS = ("path", "modality", "label", "split", "group", "source", "generator", "dataset",
          "subtype", "sha256", "protocol", "duration")


def validate_coverage(rows):
    missing = DATASETS - {row["dataset"] for row in rows}
    if missing:
        raise ValueError(f"Inventory is missing authorized sources: {', '.join(sorted(missing))}")
    for split in ("train", "validation", "test"):
        kinds = {row["subtype"] for row in rows if row["split"] == split}
        if kinds != KINDS:
            raise ValueError(f"{split} needs genuine, facial-deepfake and fully synthetic videos.")


def verify_provenance(rows):
    placements = {}
    for row in rows:
        for key in ("group", "source"):
            identifier = (key, row[key].strip().casefold())
            previous = placements.setdefault(identifier, row["split"])
            if previous != row["split"]:
                raise ValueError(f"Related video crosses splits: {key}={row[key]}")
    development_methods = {row["generator"].strip().casefold() for row in rows if row["split"] != "test"}
    development_corpora = {row["dataset"] for row in rows if row["split"] != "test"}
    for row in rows:
        if (row["split"] == "test" and row["label"] == "fake"
                and row["dataset"] in development_corpora and row["generator"].strip().casefold() in development_methods):
            raise ValueError("Each fake holdout needs an external corpus or an unseen generator/method.")
    if not any(row["split"] == "test" and row["label"] == "fake"
               and row["generator"].strip().casefold() not in development_methods for row in rows):
        raise ValueError("The video holdout also needs at least one unseen fake generator/method.")
    if any(row["dataset"] == "GenVideo-Val" and row["split"] != "test" for row in rows):
        raise ValueError("GenVideo-Val is holdout-only.")


def screen_frames(path, duration):
    thumbnails = frames(path, 5 / max(duration, .125), 5, 64)
    signals = set()
    for thumbnail in thumbnails:
        image = Image.fromarray(thumbnail.permute(1, 2, 0).numpy())
        gray = image.convert("L")
        if gray.entropy() < 3:
            continue  # Blank slates and solid-color titles carry little duplicate evidence.
        signals.add(image_fingerprint(gray)[0])
    return signals


def check_cross_split_frames(current, by_band, item):
    matches = defaultdict(set)
    for bits in current:
        bands = [(index, (bits >> (13 * index)) & 8191) for index in range(5)]
        for band in bands:
            for other, previous in by_band[band]:
                if previous["split"] == item["split"]:
                    continue
                distance = (other ^ bits).bit_count()
                if distance == 0:
                    raise ValueError(f"Matching sampled frame across splits: {previous['path']} and {item['path']}")
                if distance <= 4:
                    matches[previous["path"]].add(bits)
                    if len(matches[previous["path"]]) >= 2:
                        raise ValueError(f"Review similar sampled frames: {previous['path']} and {item['path']}")
            by_band[band].append((bits, item))


def prepare(args):
    root = args.root.resolve()
    with args.inventory.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        needed = (REQUIRED - {"modality"}) | {"subtype"}
        if not needed.issubset(reader.fieldnames or []):
            raise ValueError(f"Inventory requires: {', '.join(sorted(needed))}")
        inventory = [{key: item[key].strip() for key in needed} for item in reader]
    paths, strata = set(), defaultdict(list)
    for item in inventory:
        split, label, subtype = item["split"], item["label"].casefold(), item["subtype"]
        if (split not in {"train", "validation", "test"} or subtype not in KINDS
                or label != ("real" if subtype == "real" else "fake")):
            raise ValueError(f"Invalid split or binary label/subtype: {item['path']}")
        if not all(item[key] for key in ("group", "source", "dataset")) or (label == "fake" and not item["generator"]):
            raise ValueError("Explicit source, identity group, corpus and fake method are required.")
        if item["dataset"] not in DATASETS | {"GenVideo-Val"}:
            raise ValueError(f"Unknown or misspelled video dataset: {item['dataset']}")
        path = (root / item["path"]).resolve()
        if not path.is_relative_to(root) or path.suffix.lower() not in {".mp4", ".mov", ".avi", ".webm"} or not path.is_file():
            raise ValueError(f"Inventory must reference existing full videos under the root: {item['path']}")
        if path in paths:
            raise ValueError(f"Repeated video path: {item['path']}")
        paths.add(path)
        item.update(path=path.relative_to(root).as_posix(), modality="video", label=label, protocol=PROTOCOL)
        strata[split, item["dataset"], subtype].append(item)
    validate_coverage(inventory)
    verify_provenance(inventory)

    rng, rows = random.Random(args.seed), []
    for (split, _, _), items in sorted(strata.items()):
        items.sort(key=lambda item: item["path"])
        rng.shuffle(items)
        rows.extend(items[:getattr(args, f"{split}_cap") or None])
    validate_coverage(rows)
    verify_provenance(rows)
    fingerprints, digests = defaultdict(list), {}
    for item in rows:
        path = root / item["path"]
        duration = probe(path, "video")
        if args.full_decode:
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "1",
                            "-protocol_whitelist", "file", "-i", str(path), "-map", "0:v:0",
                            "-an", "-f", "null", "-"], check=True, capture_output=True, timeout=120)
        item["duration"] = round(duration, 6)
        with path.open("rb") as stream:
            item["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        if item["sha256"] in digests:
            raise ValueError(f"Duplicate video content: {digests[item['sha256']]} and {item['path']}")
        digests[item["sha256"]] = item["path"]
        check_cross_split_frames(screen_frames(path, duration), fingerprints, item)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = args.output.with_suffix(".pending.csv")
    try:
        with pending.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        read_manifest(pending, root, "video")
        pending.replace(args.output)
    finally:
        pending.unlink(missing_ok=True)
    counts = Counter((row["split"], row["dataset"], row["subtype"]) for row in rows)
    print(json.dumps({"/".join(key): value for key, value in sorted(counts.items())}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--full-decode", action="store_true")
    for name, default in (("train", 180), ("validation", 60), ("test", 100)):
        parser.add_argument(f"--{name}-cap", type=int, default=default)
    args = parser.parse_args()
    if min(args.train_cap, args.validation_cap, args.test_cap) < 0:
        parser.error("Caps must be nonnegative. Zero includes all rows in the stratum.")
    prepare(args)
