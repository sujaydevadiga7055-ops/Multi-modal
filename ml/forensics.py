"""Pretrained speech and face forensics with explicit model scope."""
from functools import lru_cache
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import torch

from ml.third_party.aasist.architecture import Model as AASIST
from ml.third_party.mesonet.architecture import MesoInception4
from ml.third_party.mesonet.xception import Xception

AUDIO_WINDOW = 64600
AUDIO_RATE = 16000
AUDIO_CLASSES = ("manipulated", "real")
VIDEO_FRAMES = 32
VIDEO_SIZE = 384


@lru_cache(maxsize=2)
def audio_model(checkpoint):
    config = Path(__file__).parent / "third_party/aasist/config.json"
    model = AASIST(json.loads(config.read_text())["model_config"])
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.eval()


def decode_audio(path):
    decoded = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-threads", "2", "-protocol_whitelist", "file",
         "-i", str(path), "-map", "0:a:0", "-t", "180", "-ac", "1", "-ar", str(AUDIO_RATE),
         "-f", "f32le", "pipe:1"], capture_output=True, timeout=45,
    )
    waveform = np.frombuffer(decoded.stdout, dtype="<f4")
    if decoded.returncode or not len(waveform):
        raise ValueError("Audio stream could not be decoded.")
    return waveform


def audio_windows(waveform):
    last = max(0, len(waveform) - AUDIO_WINDOW)
    offsets = list(range(0, last + 1, AUDIO_WINDOW // 2))
    if offsets[-1] != last:
        offsets.append(last)
    for offset in offsets:
        chunk = waveform[offset:offset + AUDIO_WINDOW]
        if len(chunk) >= AUDIO_RATE // 2 and np.sqrt(np.mean(chunk ** 2)) >= 0.001:
            yield offset / AUDIO_RATE, np.resize(chunk, AUDIO_WINDOW)


def score_audio_windows(windows, predict_logits, name):
    timeline, genuine = [], []
    with torch.inference_mode():
        for time, sample in windows:
            manipulated, real = predict_logits(torch.from_numpy(sample)[None]).double().softmax(dim=1)[0].tolist()
            timeline.append({"time": round(time, 3), "score": manipulated})
            genuine.append(real)
    if not timeline:
        return {}, [], ["No window met the minimum duration and signal energy checks."]
    return {"real": float(np.median(genuine)),
            "manipulated": float(np.median([item["score"] for item in timeline]))}, timeline, [
        f"Scored {len(timeline)} overlapping {name} windows.",
    ]


def predict_speech(path, checkpoint):
    waveform = decode_audio(path)
    model = audio_model(checkpoint)
    return score_audio_windows(audio_windows(waveform), lambda samples: model(samples)[1], "AASIST")


@lru_cache(maxsize=2)
def face_model(checkpoint):
    config = {"inc": 3, "num_classes": 2, "mode": "original", "dropout": False}
    model = Xception(config) if Path(checkpoint).name == "xception_best.pth" else MesoInception4(config)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    prefix = "backbone."
    model.load_state_dict({k.removeprefix(prefix): value for k, value in state.items()})
    return model.eval()


def predict_faces(path, duration, checkpoint):
    fps = VIDEO_FRAMES / max(duration, 0.1)
    scale = f"fps={fps},scale={VIDEO_SIZE}:{VIDEO_SIZE}:force_original_aspect_ratio=decrease,pad={VIDEO_SIZE}:{VIDEO_SIZE}:(ow-iw)/2:(oh-ih)/2"
    decoded = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-threads", "2", "-filter_threads", "2",
         "-protocol_whitelist", "file", "-i", str(path), "-map", "0:v:0", "-an",
         "-vf", scale, "-frames:v", str(VIDEO_FRAMES), "-pix_fmt", "rgb24",
         "-f", "rawvideo", "pipe:1"], capture_output=True, timeout=45,
    )
    if decoded.returncode or not decoded.stdout:
        raise ValueError("Video stream could not be decoded.")
    frames = np.frombuffer(decoded.stdout, np.uint8).reshape(-1, VIDEO_SIZE, VIDEO_SIZE, 3)
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    crops, times = [], []
    for index, frame in enumerate(frames):
        faces = detector.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY),
                                          scaleFactor=1.15, minNeighbors=5, minSize=(32, 32))
        if len(faces) == 0:
            continue
        x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
        margin = int(max(w, h) * 0.15)
        crop = frame[max(0, y - margin):y + h + margin, max(0, x - margin):x + w + margin]
        crops.append(cv2.resize(crop, (256, 256)))
        times.append(round((index + 0.5) / fps, 3))
    if len(crops) < 3:
        return {}, [], [f"Detected a usable frontal face in {len(crops)} of {len(frames)} frames. At least three face crops are required."]
    model = face_model(checkpoint)
    data = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).contiguous().float().div_(127.5).sub_(1)
    with torch.inference_mode():
        scores = torch.cat([model(batch)[0].softmax(dim=1)[:, 1] for batch in data.split(8)]).tolist()
    aggregate = float(np.mean(scores))
    return {"real": 1 - aggregate, "manipulated": aggregate}, [
        {"time": time, "score": score} for time, score in zip(times, scores)
    ], [f"Scored a frontal face in {len(crops)} of {len(frames)} sampled frames."]
