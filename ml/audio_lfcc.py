"""Inference for the tuned LFCC linear SVM exported from Kaggle."""

from functools import lru_cache
from pathlib import Path
import subprocess
from zipfile import ZipFile

import numpy as np
from scipy.fft import dct
from scipy.special import expit

CHECKPOINT_NAME = "deepshield-audio-lfcc-tuned.npz"
RATE, FFT, HOP, BANDS = 16000, 512, 160, 40
WINDOW = 4 * RATE
FREQUENCIES = np.fft.rfftfreq(FFT, d=1 / RATE)
EDGES = np.linspace(0, RATE / 2, BANDS + 2)
FILTERS = np.stack([
    np.maximum(0, np.minimum(
        (FREQUENCIES - left) / (center - left),
        (right - FREQUENCIES) / (right - center),
    ))
    for left, center, right in zip(EDGES, EDGES[1:], EDGES[2:])
])
HANN = np.hanning(FFT)


def load_weights(path):
    shapes = {"mean": (60,), "scale": (60,), "weight": (1, 60), "bias": (1,), "cutoff": ()}
    with ZipFile(path) as archive:
        if (
            sorted(archive.namelist()) != sorted(f"{name}.npy" for name in shapes)
            or sum(entry.file_size for entry in archive.infolist()) > 16_384
        ):
            raise ValueError("Invalid tuned audio checkpoint contents.")
    with np.load(path, allow_pickle=False) as saved:
        weights = {}
        for name, shape in shapes.items():
            value = saved[name]
            if value.shape != shape or value.dtype.kind not in "fiu" or not np.isfinite(value).all():
                raise ValueError(f"Invalid tuned audio checkpoint field: {name}")
            weights[name] = value
    if (weights["scale"] <= 0).any():
        raise ValueError("The tuned audio checkpoint contains an invalid feature scale.")
    return weights


@lru_cache(maxsize=1)
def cached_weights(path, mtime):
    try:
        return load_weights(path)
    except Exception as exc:
        raise RuntimeError("The tuned LFCC audio checkpoint is invalid.") from exc


def features(samples):
    views = []
    room = max(0, len(samples) - WINDOW)
    for position in (0.25, 0.75):
        offset = round(room * position)
        waveform = samples[offset:offset + WINDOW]
        if waveform.size < FFT:
            waveform = np.pad(waveform, (0, FFT - waveform.size))
        frames = np.lib.stride_tricks.sliding_window_view(waveform, FFT)[::HOP]
        power = np.abs(np.fft.rfft(frames * HANN, axis=-1)) ** 2
        bands = np.log(np.maximum(power @ FILTERS.T, 1e-8))
        lfcc = dct(bands, type=2, norm="ortho", axis=1)[:, 1:21]
        delta = np.diff(lfcc, axis=0, prepend=lfcc[:1])
        views.append(np.concatenate((lfcc.mean(axis=0), lfcc.std(axis=0), delta.std(axis=0))))
    return np.mean(views, axis=0)


def predict(path, checkpoint):
    checkpoint = Path(checkpoint).resolve()
    weights = cached_weights(checkpoint, checkpoint.stat().st_mtime_ns)
    decoded = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe",
         "-i", str(path), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(RATE),
         "-t", "181", "-f", "s16le", "pipe:1"],
        capture_output=True, timeout=30,
    )
    if decoded.returncode or not decoded.stdout:
        raise ValueError("Could not decode the audio stream.")
    samples = np.frombuffer(decoded.stdout, dtype="<i2").astype(np.float32) / 32768.0
    vector = (features(samples) - weights["mean"]) / weights["scale"]
    margin = (weights["weight"] @ vector + weights["bias"]).item()
    cutoff = weights["cutoff"].item()
    score = float(expit(margin - cutoff))
    return {"real": 1.0 - score, "fake": score}, [], []
