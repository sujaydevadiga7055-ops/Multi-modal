"""Speech scoring using the repository's ONNX waveform model contract."""
from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np
import onnxruntime as ort

SAMPLE_RATE = 16000
WINDOW_SIZE = 48000
DEFAULT_MODEL = Path("models/best_model.onnx")


def normalize_waveform(waveform):
    return ((waveform - waveform.mean()) / np.sqrt(waveform.var() + 1e-5)).astype(np.float32)


@lru_cache(maxsize=2)
def load_session(path):
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def predict_audio(audio_path, model_path=DEFAULT_MODEL):
    waveform, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True, duration=180)
    if not len(waveform):
        raise ValueError("Audio contains no samples.")
    session = load_session(Path(model_path))
    input_name = session.get_inputs()[0].name
    last = max(0, len(waveform) - WINDOW_SIZE)
    starts = list(range(0, last + 1, WINDOW_SIZE // 2))
    if starts[-1] != last:
        starts.append(last)
    windows = []
    for start in starts:
        chunk = waveform[start:start + WINDOW_SIZE]
        if np.sqrt(np.mean(np.square(chunk))) < 0.001:
            continue
        padded = np.pad(chunk, (0, WINDOW_SIZE - len(chunk)))
        logits = session.run(None, {input_name: normalize_waveform(padded)[None]})[0]
        if logits.shape != (1, 2):
            raise ValueError("Audio model must return two logits per window.")
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        score = float((exp / exp.sum(axis=1, keepdims=True))[0, 1])
        windows.append({"time": start / SAMPLE_RATE, "score": score})
    return {
        "synthetic_score": float(np.median([item["score"] for item in windows])) if windows else None,
        "segments": len(windows),
        "duration": len(waveform) / SAMPLE_RATE,
        "timeline": windows,
    }
