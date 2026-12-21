"""Trainable general-video baseline using sampled frames and a temporal GRU."""
from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

SIZE = 112
FRAME_COUNT = 16
LABELS = ("real", "manipulated")


class VideoClassifier(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        encoder = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        encoder.fc = nn.Identity()
        self.encoder = encoder
        self.temporal = nn.GRU(512, 128, batch_first=True)
        self.classifier = nn.Linear(128, len(LABELS))

    def forward(self, video):
        batch, frames = video.shape[:2]
        values = self.encoder(video.flatten(0, 1)).reshape(batch, frames, -1)
        timeline, _ = self.temporal(values)
        return self.classifier(timeline)


def decode(path, duration):
    fps = FRAME_COUNT / max(duration, 0.1)
    filters = f"fps={fps},scale={SIZE}:{SIZE}:force_original_aspect_ratio=decrease,pad={SIZE}:{SIZE}:(ow-iw)/2:(oh-ih)/2"
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-threads", "2", "-filter_threads", "2",
         "-protocol_whitelist", "file", "-i", str(path), "-map", "0:v:0", "-an",
         "-vf", filters, "-frames:v", str(FRAME_COUNT), "-pix_fmt", "rgb24",
         "-f", "rawvideo", "pipe:1"],
        capture_output=True, timeout=45,
    )
    if proc.returncode or not proc.stdout:
        raise ValueError("The video stream could not be decoded.")
    rgb = np.frombuffer(proc.stdout, dtype=np.uint8).reshape(-1, SIZE, SIZE, 3).copy()
    data = torch.from_numpy(rgb).permute(0, 3, 1, 2).float().div_(255)
    mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return (data - mean) / std


@lru_cache(maxsize=2)
def load_model(path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VideoClassifier()
    model.load_state_dict(torch.load(Path(path), map_location="cpu", weights_only=True))
    return model.to(device).eval(), device


def predict_video(path, duration, checkpoint):
    frames = decode(path, duration)
    model, device = load_model(checkpoint)
    with torch.inference_mode():
        logits = model(frames.unsqueeze(0).to(device))[0]
        scores = logits.mean(dim=0).softmax(dim=0).tolist()
        timeline = logits.softmax(dim=1)[:, 1].tolist()
    return dict(zip(LABELS, scores)), [
        {"time": round((index + 0.5) * duration / FRAME_COUNT, 2), "score": score}
        for index, score in enumerate(timeline)
    ]
