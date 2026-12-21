"""Run the exported Kaggle DINOv2 video classifier."""

from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

ENCODER = "facebook/dinov2-base"
AI_LABEL = "AI-generated"


@lru_cache(maxsize=1)
@torch.inference_mode(False)
def load(checkpoint, mtime):
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoImageProcessor, Dinov2Config, Dinov2Model

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cutoff = float(state["cutoff"])
    if (
        state["encoder"] != ENCODER or state["labels"] != ["Real", AI_LABEL]
        or state["sampling"] != "sequential-first-90-percent-v1"
        or state["frames_per_video"] != 8 or state.get("epochs_this_run") != 10
        or not 0 < cutoff < 1
    ):
        raise RuntimeError("Unsupported DINOv2 video checkpoint.")

    processor = AutoImageProcessor.from_pretrained(checkpoint.parent / "preprocessor", local_files_only=True)
    source = checkpoint.parent / "encoder"
    revision = state.get("encoder_revision")
    shared = checkpoint.parent.parent / "image_fusion_assets" / "dino"
    if not source.is_dir() and (shared / "provenance.json").is_file():
        provenance = json.loads((shared / "provenance.json").read_text())
        if (
            provenance.get("repository") == ENCODER
            and (revision is None or provenance.get("revision") == revision)
            and (shared / "config.json").is_file()
            and (shared / "model.safetensors").is_file()
        ):
            source = shared
    if not source.is_dir():
        source = Path(snapshot_download(
            ENCODER, revision=revision,
            allow_patterns=["config.json", "model.safetensors"],
        ))
    config = Dinov2Config.from_pretrained(source, local_files_only=True)
    # Assign every tensor explicitly instead of relying on the lazy device loader.
    with torch.device("meta"):
        encoder = Dinov2Model(config)
    encoder.load_state_dict(load_file(source / "model.safetensors"), assign=True)
    layers = getattr(encoder.encoder, "layer", None)
    if layers is None:
        layers = encoder.encoder.layers
    block = layers[-1]
    weights = state["last_block"]
    # Kaggle exported the newer projection names. Older Transformers uses
    # the same linear projections under nested attention modules.
    if "attention.attention.query.weight" in block.state_dict() and "attention.q_proj.weight" in weights:
        prefixes = {
            "attention.q_proj": "attention.attention.query",
            "attention.k_proj": "attention.attention.key",
            "attention.v_proj": "attention.attention.value",
            "attention.o_proj": "attention.output.dense",
        }
        weights = {
            f"{prefixes.get(prefix, prefix)}.{parameter}": tensor
            for key, tensor in weights.items()
            for prefix, parameter in [key.rsplit(".", 1)]
        }
    block.load_state_dict(weights)
    head = nn.Linear(encoder.config.hidden_size * 3, 1)
    head.load_state_dict(state["head"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return processor, encoder.to(device).eval(), head.to(device).eval(), device, cutoff


def read_frames(path, frame_count=8):
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < 4:
            raise ValueError("The decoder reported fewer than four frames.")
        end = int((count - 1) * 0.90)
        targets = set(np.linspace(0, end, frame_count).round().astype(int))
        for index in range(end + 1):
            if index in targets:
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            elif not capture.grab():
                break
    finally:
        capture.release()
    if len(frames) < 4:
        raise ValueError("Fewer than four sampled frames decoded.")
    indices = np.linspace(0, len(frames) - 1, frame_count).round().astype(int)
    return [frames[index] for index in indices]


@torch.inference_mode()
def predict(path, checkpoint):
    checkpoint = Path(checkpoint).resolve()
    processor, encoder, head, device, _ = load(checkpoint, checkpoint.stat().st_mtime_ns)
    pixels = processor(images=read_frames(path), return_tensors="pt")["pixel_values"].to(device)
    with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        tokens = encoder(pixel_values=pixels).last_hidden_state
    cls = F.normalize(tokens[:, 0].float(), dim=1)
    patches = F.normalize(tokens[:, 1:].float().mean(dim=1), dim=1)
    feature = torch.cat((cls.mean(dim=0), cls.std(dim=0), patches.mean(dim=0)))
    score = head(feature).sigmoid().item()
    return {"real": 1.0 - score, AI_LABEL: score}, [], ["Scored eight sampled video frames."]


def decision(scores, checkpoint):
    checkpoint = checkpoint.resolve()
    *_, cutoff = load(checkpoint, checkpoint.stat().st_mtime_ns)
    label = AI_LABEL if scores[AI_LABEL] >= cutoff else "real"
    return label, cutoff
