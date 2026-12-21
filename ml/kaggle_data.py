"""Prepare reproducible partitions from named Kaggle inputs."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import re
from shutil import copyfileobj
from zipfile import ZipFile

from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import StratifiedGroupKFold

from ml.manifest import LABELS, image_fingerprint, read_manifest
from ml.prepare import FIELDS, audio_inventory

SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
PROTOCOL = "within-corpus-v1"


def row(path, modality, label, group, method, dataset, split=""):
    return dict(path=path, modality=modality, label=label, group=group, source=group,
                generator=method, dataset=dataset, split=split, protocol=PROTOCOL)


def fold(rows, seed, partitions):
    """Use grouped folds; each requested partition must contain every available class."""
    labels = [item["label"] for item in rows]
    groups = [item["group"] for item in rows]
    if len(set(groups)) < 5:
        raise ValueError("At least five separate media groups are needed to create held-out folds.")
    folds = [indices for _, indices in StratifiedGroupKFold(5, shuffle=True, random_state=seed)
             .split(rows, labels, groups)]
    suitable = [i for i, indices in enumerate(folds)
                if {labels[index] for index in indices} == set(labels)]
    if len(suitable) < len(partitions):
        raise ValueError("Cannot create class-complete grouped partitions. Check the input data.")
    assigned = {suitable[i]: name for i, name in enumerate(partitions)}
    for fold_id, indices in enumerate(folds):
        for index in indices:
            rows[index]["split"] = assigned.get(fold_id, "train")
    if {r["label"] for r in rows if r["split"] == "train"} != set(labels):
        raise ValueError("Training partition is missing a class.")


def select_casia2(directory):
    version_two = {"casia2", "casia20", "casiav2", "casiav20"}
    candidates = []
    for path in (directory, *directory.rglob("*")):
        if not path.is_dir() or re.sub(r"[^a-z0-9]", "", path.name.casefold()) not in version_two:
            continue
        children = {child.name.casefold() for child in path.iterdir() if child.is_dir()}
        if {"au", "tp"}.issubset(children):
            candidates.append(path)
    if len(candidates) != 1:
        raise ValueError(f"Select exactly one explicit CASIA2 directory containing Au and Tp under {directory}.")
    return candidates[0]


def image_rows(cifake, casia, seed):
    # The official CIFAKE partition reserves its published test set.
    items = []
    for split in ("train", "test"):
        for category, label, method in (("REAL", "real", ""), ("FAKE", "AI-generated", "CIFAKE-SD1.4")):
            matches = [p for p in cifake.rglob(category) if p.is_dir() and p.parent.name.casefold() == split]
            if len(matches) != 1:
                raise ValueError(f"Expected one CIFAKE {split}/{category} directory under {cifake}")
            items.extend(row(p, "image", label, f"cifake:{split}/{category}/{p.name}", method, "CIFAKE", split)
                         for p in sorted(matches[0].iterdir()) if p.suffix.lower() in SUFFIXES)
    fold([item for item in items if item["split"] == "train"], seed, ("validation",))

    # Connect every named parent in a CASIA splice to its derived image before splitting.
    groups = {}

    def root(key):
        if key not in groups:
            return key
        groups[key] = root(groups[key])
        return groups[key]

    casia2 = select_casia2(casia)
    records = []
    for path in sorted(casia2.rglob("*")):
        if path.suffix.lower() not in SUFFIXES or path.parent.name.casefold() not in {"au", "tp"}:
            continue
        label = "real" if path.parent.name.casefold() == "au" else "edited"
        keys = re.findall(r"[a-z]{3}_?\d{5}", path.stem.casefold())
        keys = [key.replace("_", "") for key in keys]
        if not keys:
            # Unknown parent IDs cannot safely participate in a lineage split.
            continue
        for key in keys[1:]:
            left, right = root(keys[0]), root(key)
            if left != right:
                groups[right] = left
        records.append((path, label, keys[0]))
    if {label for _, label, _ in records} != {"real", "edited"}:
        raise ValueError("Expected CASIA v2 Au/Tp folders with original CASIA image filenames.")
    manipulation = [row(p, "image", label, f"casia:{root(key)}",
                        "CASIA-edit" if label == "edited" else "", "CASIA-v2")
                    for p, label, key in records]
    fold(manipulation, seed, ("validation", "test"))
    return items + manipulation


def face_image_rows(root):
    for folder, split in (("train", "train"), ("valid", "validation"), ("test", "test")):
        for category, label in (("fake", "AI-generated"), ("real", "real")):
            directory = root / folder / category
            paths = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES)
            if not paths:
                raise ValueError(f"No supported face images in {directory}")
            for path in paths:
                yield row(path, "image", label, f"faces140k:{path.relative_to(root)}",
                          "StyleGAN" if category == "fake" else "", "140k-faces", split)


def external_image_rows(genimage, coverage):
    """Read GenImage generator validation folders and authentic/tampered COVERAGE pairs."""
    output = []
    # Published GenImage layout uses val/ai and val/nature. Some mirrors rename these folders.
    aliases = (("nature", "ai"), ("0_real", "1_fake"))
    for folder in sorted(genimage.rglob("val")):
        generator = folder.parent.name.casefold()
        # Admit documented non-Stable-Diffusion families only. Folder names must identify the source.
        family = next((name for name in ("biggan", "glide", "adm", "vqdm", "midjourney") if name in generator), None)
        if family is None:
            continue
        pair = next(((real, fake) for real, fake in aliases
                     if (folder / real).is_dir() and (folder / fake).is_dir()), None)
        if pair is None:
            continue
        for subdirectory, label in zip(pair, ("real", "AI-generated")):
            for item in sorted((folder / subdirectory).rglob("*")):
                if item.is_file() and item.suffix.lower() in SUFFIXES:
                    group = f"genimage:{item.relative_to(genimage)}"
                    output.append(row(item, "image", label, group,
                                      f"genimage:{family}" if label != "real" else "", "GenImage-external", "test"))
    if not output:
        raise ValueError("Attach GenImage with a named ADM, BigGAN, GLIDE, Midjourney, or VQDM val split.")
    matches = defaultdict(dict)
    for item in sorted(coverage.rglob("*")):
        match = re.fullmatch(r"(\d+)(t?)", item.stem.casefold())
        if item.suffix.lower() in {".tif", ".tiff"} and match and item.is_file() and item.parent.name.casefold() == "image":
            key, tampered = match.groups()
            matches[(item.parent, key)][bool(tampered)] = item
    pairs = [(key, pair) for (_, key), pair in matches.items() if len(pair) == 2]
    if not pairs or len(pairs) != len({key for key, _ in pairs}):
        raise ValueError("COVERAGE requires one unambiguous image/ directory with paired N.tif and Nt.tif images.")
    for key, pair in pairs:
        for tampered, item in pair.items():
            output.append(row(item, "image", "edited" if tampered else "real", f"coverage:{key}",
                              "COVERAGE-copy-move" if tampered else "", "COVERAGE-external", "test"))
    if {item["label"] for item in output} != set(LABELS["image"]):
        raise ValueError("The external holdout must include all three image labels.")
    return output


def audio_rows(directory):
    marker = "ASVspoof2019_LA_cm_protocols"
    roots = {path.parent for path in directory.rglob(marker) if path.is_dir()}
    if (directory / marker).is_dir():
        roots.add(directory)
    if len(roots) != 1:
        raise ValueError(f"Expected a single ASVspoof 2019 LA release with official protocols under {directory}")
    base = roots.pop()
    return [dict(item, path=base / item["path"], protocol=PROTOCOL) for item in audio_inventory(base)]


def video_rows(directory, work, seed):
    candidates = sorted(p for p in directory.rglob("metadata.json") if p.parent.name == "train_sample_videos")
    if not candidates:
        archives = sorted(directory.rglob("train_sample_videos.zip"))
        if len(archives) != 1:
            raise ValueError("Attach the DFDC competition input containing train_sample_videos.zip or its extracted directory.")
        sample = work / "train_sample_videos"
        sample.mkdir(parents=True, exist_ok=True)
        with ZipFile(archives[0]) as archive:
            for item in archive.infolist():
                filename = Path(item.filename).name
                if item.is_dir() or Path(filename).suffix.lower() not in {".mp4", ".json"}:
                    continue
                output = sample / filename
                pending = output.with_suffix(".partial")
                with archive.open(item) as source, pending.open("wb") as target:
                    copyfileobj(source, target)
                pending.replace(output)
        candidates = [sample / "metadata.json"]
    if len(candidates) != 1:
        raise ValueError("Expected exactly one DFDC train_sample_videos/metadata.json.")
    metadata = json.loads(candidates[0].read_text())
    items = []
    for filename, record in sorted(metadata.items()):
        if Path(filename).name != filename:
            raise ValueError("DFDC metadata contains an unexpected path.")
        label = record["label"]
        original = record.get("original") if label == "FAKE" else filename
        if label not in {"REAL", "FAKE"} or not original:
            raise ValueError("DFDC metadata requires known labels and original IDs.")
        items.append(row(candidates[0].parent / filename, "video",
                         "real" if label == "REAL" else "manipulated",
                         f"dfdc:{original}", "DFDC-edit" if label == "FAKE" else "", "DFDC-labelled-sample"))
    fold(items, seed, ("validation", "test"))
    return items


def selected(rows, args):
    buckets = defaultdict(list)
    for item in rows:
        buckets[item["split"], item["dataset"], item["label"]].append(item)
    rng = random.Random(args.seed)
    limits = {"train": args.train_cap, "validation": args.validation_cap, "test": args.test_cap}
    for (split, _, _), items in sorted(buckets.items()):
        rng.shuffle(items)
        yield from items[:limits[split] or None]


def normalize_images(rows, work, image_size=224):
    """Keep the predetermined test fold and drop near duplicates from development folds."""
    fingerprints = defaultdict(list)
    seen = set()
    root = work / "normalized"
    root.mkdir(parents=True, exist_ok=True)
    for item in sorted(rows, key=lambda value: ("test", "validation", "train").index(value["split"])):
        path = item["path"]
        try:
            with Image.open(path) as source:
                image = source.convert("RGB")
                if image_size == 224:
                    image = image.resize((224, 224), Image.Resampling.BILINEAR)
                else:
                    image.thumbnail((image_size, image_size), Image.Resampling.LANCZOS)
        except (UnidentifiedImageError, OSError):
            print(f"Dropped unreadable image {path.name}")
            continue
        digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        bits, keys = image_fingerprint(image)
        if digest in seen or any(other_split != item["split"] and (bits ^ other).bit_count() <= 4
                                 for key in keys for other, other_split in fingerprints[key]):
            continue
        seen.add(digest)
        for key in keys:
            fingerprints[key].append((bits, item["split"]))
        output = root / f"{digest}.png"
        if not output.is_file():
            image.save(output)
        yield dict(item, path=output, native_path=str(path))


def prepare(args):
    args.output.mkdir(parents=True, exist_ok=True)
    if args.modality == "image":
        items = image_rows(args.input, args.casia, args.seed)
        if getattr(args, "faces", None):
            items.extend(face_image_rows(args.faces))
        if args.genimage and args.coverage:
            items = [item for item in items if item["split"] != "test"]
            items.extend(external_image_rows(args.genimage, args.coverage))
            for item in items:
                item["protocol"] = "external-image-v1"
    elif args.modality == "audio":
        items = audio_rows(args.input)
    else:
        items = video_rows(args.input, args.output, args.seed)
    rows = list(selected(items, args))
    if args.modality == "image":
        rows = list(normalize_images(rows, args.output, args.image_size))
    root = args.root.resolve()
    for item in rows:
        item["path"] = str(item["path"].resolve().relative_to(root))
    counts = Counter((item["split"], item["label"]) for item in rows)
    for split in ("train", "validation", "test"):
        if any(not counts[split, label] for label in LABELS[args.modality]):
            raise ValueError(f"{split} has no examples for at least one label.")
    temporary = args.output / "manifest.pending.csv"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=(*FIELDS, "protocol", "native_path"), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    read_manifest(temporary, root, args.modality)
    temporary.replace(args.output / "manifest.csv")
    print(json.dumps({f"{split}/{label}": count for (split, label), count in sorted(counts.items())}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality", choices=LABELS)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--casia", type=Path)
    parser.add_argument("--faces", type=Path, help="140k face directory containing train, valid and test")
    parser.add_argument("--genimage", type=Path)
    parser.add_argument("--coverage", type=Path)
    parser.add_argument("--image-size", type=int, choices=(224, 640), default=224)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-cap", type=int, default=0)
    parser.add_argument("--validation-cap", type=int, default=0)
    parser.add_argument("--test-cap", type=int, default=0)
    options = parser.parse_args()
    if bool(options.genimage) != bool(options.coverage) or ((options.genimage or options.coverage) and options.modality != "image"):
        parser.error("An external three-class image holdout requires both --genimage and --coverage.")
    if options.modality == "image" and options.casia is None:
        parser.error("Image requires --casia in addition to the CIFAKE --input.")
    if min(options.train_cap, options.validation_cap, options.test_cap) < 0:
        parser.error("Caps must be nonnegative.")
    prepare(options)
