"""XLS-R transfer adapter. The pretrained speech encoder requires a fitted forensic head."""
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from ml.forensics import audio_windows, decode_audio

CLASSES = ("manipulated", "real")


class XLSRClassifier(nn.Module):
    def __init__(self, backbone=None):
        super().__init__()
        from torchaudio.models import wav2vec2_xlsr_300m

        self.encoder = wav2vec2_xlsr_300m()
        if backbone is not None:
            self.encoder.load_state_dict(torch.load(backbone, map_location="cpu", weights_only=True))
        self.head = nn.Sequential(nn.LayerNorm(2048), nn.Dropout(.2), nn.Linear(2048, len(CLASSES)))

    def forward(self, samples):
        normalized = F.layer_norm(samples.float(), (samples.shape[-1],))
        frames, _ = self.encoder(normalized)
        frames = frames.float()
        return self.head(torch.cat((frames.mean(dim=1), frames.std(dim=1, correction=0)), dim=1))


@lru_cache(maxsize=1)
def load_model(checkpoint):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = XLSRClassifier()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.to(device).eval(), device


def predict(path, checkpoint):
    from ml.forensics import score_audio_windows

    windows = list(audio_windows(decode_audio(path)))
    if not windows:
        return {}, [], ["No window met the minimum speech duration and signal energy checks."]
    model, device = load_model(checkpoint)
    return score_audio_windows(windows, lambda samples: model(samples.to(device)), "XLS-R")
