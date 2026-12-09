import numpy as np
import librosa
import onnxruntime as ort

SAMPLE_RATE = 16000
WINDOW_SIZE = 48000
MODEL_PATH = "models/best_model.onnx"

session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

def predict_audio(audio_path):

    waveform, _ = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    if len(waveform) == 0:
        raise ValueError("Empty audio file.")

    scores = []

    for start in range(0, len(waveform), WINDOW_SIZE):

        chunk = waveform[start:start + WINDOW_SIZE]

        padded = np.pad(
            chunk,
            (0, WINDOW_SIZE - len(chunk))
        )

        normalized = (
            (padded - padded.mean()) /
            np.sqrt(padded.var() + 1e-5)
        ).astype(np.float32)[None]

        input_name = session.get_inputs()[0].name

        logits = session.run(
            None,
            {input_name: normalized}
        )[0]

        exp = np.exp(
            logits - logits.max(axis=1, keepdims=True)
        )

        probabilities = exp / exp.sum(
            axis=1,
            keepdims=True
        )

        scores.append(float(probabilities[0, 1]))

    return {
        "synthetic_score": float(np.median(scores)),
        "segments": len(scores),
        "duration": len(waveform) / SAMPLE_RATE
    }