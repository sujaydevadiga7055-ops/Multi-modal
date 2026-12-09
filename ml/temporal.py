"""Full-frame R3D-18 forensic transfer model using multiple contiguous clips."""
from functools import lru_cache
import subprocess

import numpy as np
import torch
from torch import nn
from torchvision.models.video import r3d_18

FRAMES = 8
CLIPS = 3
SIZE = 112
LABELS = ("real", "manipulated")


def network(backbone=None):
    model = r3d_18(weights=None)
    if backbone:
        model.load_state_dict(torch.load(backbone, map_location="cpu", weights_only=True))
    model.fc = nn.Linear(model.fc.in_features, len(LABELS))
    return model


def clip(path, start):
    filters = f"fps=8,scale={SIZE}:{SIZE}:force_original_aspect_ratio=decrease,pad={SIZE}:{SIZE}:(ow-iw)/2:(oh-ih)/2"
    process = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-filter_threads", "1",
         "-protocol_whitelist", "file", "-ss", f"{start:.4f}", "-i", str(path),
         "-map", "0:v:0", "-an", "-vf", filters, "-frames:v", str(FRAMES),
         "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"],
        capture_output=True, timeout=30,
    )
    if process.returncode or not process.stdout:
        raise ValueError("Could not decode a contiguous video clip.")
    frames = np.frombuffer(process.stdout, dtype=np.uint8).reshape(-1, SIZE, SIZE, 3).copy()
    data = torch.from_numpy(frames).permute(3, 0, 1, 2).float().div_(255)
    if data.size(1) < FRAMES:
        data = torch.cat((data, data[:, -1:].expand(-1, FRAMES - data.size(1), -1, -1)), dim=1)
    mean = torch.tensor([.43216, .394666, .37645])[:, None, None, None]
    std = torch.tensor([.22803, .22145, .216989])[:, None, None, None]
    return (data - mean) / std


def starts(duration):
    return np.unique(np.linspace(0, max(0, duration - 1.125), CLIPS)).tolist()


@lru_cache(maxsize=2)
def load_model(checkpoint):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = network()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.to(device).eval(), device


def predict(path, duration, checkpoint):
    model, device = load_model(checkpoint)
    offsets = starts(duration)
    with torch.inference_mode():
        logits = torch.cat([model(clip(path, start)[None].to(device)) for start in offsets])
        probabilities = logits.mean(dim=0).double().softmax(dim=0).tolist()
        timeline = logits.double().softmax(dim=1)[:, 1].tolist()
    return dict(zip(LABELS, probabilities)), [
        {"time": round(start, 3), "score": score} for start, score in zip(offsets, timeline)
    ]
