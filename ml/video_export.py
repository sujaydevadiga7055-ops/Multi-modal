"""Package a locked video run with the exact assets and reports FastAPI consumes."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_STORED, ZipFile

import torch

from ml.calibration import from_file
from ml.temporal import CLIPS, FRAMES, SIZE
from ml.video_assets import asset_hashes, file_sha
from ml.video_foundation import Sampling, preprocessing

STRESS = ("none", "compression", "resize")


def export_bundle(archive, checkpoint, calibration, manifest, comparison, evaluation, assets):
    decision = json.loads(comparison.read_text())
    winner = decision["winner"]
    checksum = file_sha(checkpoint)
    if decision["manifest_sha256"] != file_sha(manifest):
        raise ValueError("Comparison manifest does not match the export.")
    from_file(calibration, checkpoint)
    if checkpoint.name == "video_foundation.pth":
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        config = state["config"]
        if (config["candidate"] != winner or config["manifest_sha256"] != decision["manifest_sha256"]):
            raise ValueError("Export checkpoint differs from the locked candidate.")
        protocol = preprocessing(Sampling(**config["sampling"]))
        hashes = config["artifacts"]
        if any(asset_hashes(assets / name) != expected for name, expected in hashes.items()):
            raise ValueError("Encoder files differ from the training run.")
    elif checkpoint.name == "video_r3d18.pth" and winner == "r3d":
        protocol = {"protocol": "r3d18-full-frame", "clip_frames": FRAMES, "clip_fps": 8, "clips": CLIPS, "size": SIZE,
                    "normalization": {"mean": [.43216, .394666, .37645], "std": [.22803, .22145, .216989]},
                    "aggregation": "mean clip logits"}
        hashes = {}
    else:
        raise ValueError("Unexpected video checkpoint or validation winner.")

    reports = []
    for stress in STRESS:
        directory = evaluation / "winner" / stress
        result = json.loads((directory / "metrics.json").read_text())
        if result["checkpoint_sha256"] != checksum or result["stress"] != stress:
            raise ValueError("Evaluation report does not match the selected model and stress test.")
        reports.append(directory)
    if winner != "r3d":
        reports.append(evaluation / "r3d" / "none")

    with NamedTemporaryFile(dir=archive.parent, suffix=".tmp", delete=False) as stream:
        pending = Path(stream.name)
    try:
        with ZipFile(pending, "w", compression=ZIP_STORED) as bundle:
            for file in (checkpoint, calibration, manifest, comparison):
                bundle.write(file, file.name)
            bundle.writestr("preprocessing.json", json.dumps(protocol, indent=2) + "\n")
            bundle.writestr("model-hashes.json",
                            json.dumps({"checkpoint_sha256": checksum, "encoder_assets": hashes}, indent=2) + "\n")
            for directory in reports:
                for name in ("metrics.json", "predictions.csv", "confusion.png"):
                    file = directory / name
                    bundle.write(file, f"evaluation/{file.relative_to(evaluation).as_posix()}")
            for kind, entries in hashes.items():
                for name in entries:
                    bundle.write(assets / kind / name, f"video_foundation_assets/{kind}/{name}")
        pending.replace(archive)
    finally:
        pending.unlink(missing_ok=True)
