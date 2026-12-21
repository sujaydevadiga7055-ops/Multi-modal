"""Full-frame video features and the deployable binary forensic classifier."""
from copy import deepcopy
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ml.video_assets import DFDC_SHA, asset_hashes, file_sha

LABELS = ("real", "fake")
WIDTHS = {"gend": 2052, "videomae": 1536, "efficientnet": 5122}
PROTOCOL = "video-foundation-v1"
RGB_STATS = {
    "gend": ((.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711)),
    "efficientnet": ((.485, .456, .406), (.229, .224, .225)),
    "videomae": ((.485, .456, .406), (.229, .224, .225)),
}


@dataclass(frozen=True)
class Sampling:
    frames: int = 24
    clip_frames: int = 16
    clip_fps: int = 8
    clips: int = 2
    size: int = 224

    def __post_init__(self):
        if not 16 <= self.frames <= 32 or (self.clip_frames, self.clip_fps, self.clips, self.size) != (16, 8, 2, 224):
            raise ValueError("Unsupported video sampling parameters.")


def frames(path, fps, count, size, start=0):
    filters = (f"fps={fps:.8f},scale={size}:{size}:force_original_aspect_ratio=decrease,"
               f"pad={size}:{size}:(ow-iw)/2:(oh-ih)/2")
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "1", "-filter_threads", "1",
         "-protocol_whitelist", "file", "-ss", f"{start:.6f}", "-i", str(path), "-map", "0:v:0",
         "-an", "-vf", filters, "-frames:v", str(count), "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"],
        capture_output=True, timeout=45,
    )
    if result.returncode or not result.stdout or len(result.stdout) % (size * size * 3):
        raise ValueError("Video frames could not be decoded.")
    array = np.frombuffer(result.stdout, dtype=np.uint8).reshape(-1, size, size, 3).copy()
    return torch.from_numpy(array).permute(0, 3, 1, 2)


def clip_starts(duration, spec):
    end = max(0, duration - (spec.clip_frames + 1) / spec.clip_fps)
    return np.unique(np.linspace(0, end, spec.clips)).tolist()


def temporal_frames(path, start, spec):
    clip = frames(path, spec.clip_fps, spec.clip_frames, spec.size, start)
    if len(clip) < spec.clip_frames:
        clip = torch.cat((clip, clip[-1:].expand(spec.clip_frames - len(clip), -1, -1, -1)))
    return clip


def normalization(tensor, kind, directory, device):
    mean, std = RGB_STATS[kind]
    if kind == "videomae":
        config = json.loads((directory / "preprocessor_config.json").read_text())
        if config.get("do_normalize", True):
            mean, std = config["image_mean"], config["image_std"]
        else:
            mean, std = (0, 0, 0), (1, 1, 1)
    values = tensor.to(device=device, dtype=torch.float32).div_(255)
    return (values - values.new_tensor(mean)[None, :, None, None]) / values.new_tensor(std)[None, :, None, None]


def snapshot_weights(directory, prefixes):
    safe = directory / "model.safetensors"
    if safe.is_file():
        from safetensors import safe_open

        with safe_open(safe, framework="pt", device="cpu") as source:
            return {key: source.get_tensor(key) for key in source.keys() if key.startswith(prefixes)}
    state = torch.load(directory / "pytorch_model.bin", map_location="cpu", weights_only=True)
    return {key: value for key, value in state.items() if key.startswith(prefixes)}


class GenD(nn.Module):
    """Offline reconstruction of the pinned upstream GenD CLIP encoder and linear probe."""
    def __init__(self, directory):
        super().__init__()
        from transformers import CLIPVisionConfig, CLIPVisionModel

        config = json.loads((directory / "config.json").read_text())
        if config["backbone"] != "openai/clip-vit-large-patch14" or config["head"] not in {"linear", "LinearNorm"}:
            raise ValueError("Unsupported GenD configuration.")
        vision = CLIPVisionConfig(hidden_size=1024, intermediate_size=4096, num_hidden_layers=24,
                                  num_attention_heads=16, image_size=224, patch_size=14, hidden_act="quick_gelu")
        self.encoder = CLIPVisionModel(vision)
        self.probe = nn.Linear(1024, 2)
        state = snapshot_weights(directory, ("feature_extractor.vision_model.", "model.linear."))
        self.encoder.load_state_dict({key.removeprefix("feature_extractor."): value for key, value in state.items()
                                      if key.startswith("feature_extractor.") and not key.endswith(".position_ids")})
        self.probe.load_state_dict({key.removeprefix("model.linear."): value for key, value in state.items()
                                    if key.startswith("model.linear.")})
        self.normalized_probe = config["head"] == "LinearNorm"

    def forward(self, values):
        pooled = self.encoder(pixel_values=values).pooler_output
        normalized = F.normalize(pooled, dim=1)
        return torch.cat((normalized, self.probe(normalized if self.normalized_probe else pooled)), dim=1)


class DFDCB7(nn.Module):
    """The winning submission's classifier layout, adapted to full frames."""
    def __init__(self, checkpoint):
        super().__init__()
        import timm

        if file_sha(checkpoint) != DFDC_SHA:
            raise ValueError("Unexpected DFDC EfficientNet checkpoint digest.")
        self.encoder = timm.create_model("tf_efficientnet_b7.ns_jft_in1k", pretrained=False)
        self.fc = nn.Linear(2560, 1)
        # The original released archive also stores scalar training metadata.
        allowed = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype,
                   np.dtypes.Float64DType, np.dtypes.Float32DType, np.dtypes.Int64DType]
        with torch.serialization.safe_globals(allowed):
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.load_state_dict({k.removeprefix("module."): v for k, v in state["state_dict"].items()})

    def forward(self, values):
        pooled = self.encoder.forward_features(values).mean(dim=(2, 3))
        return torch.cat((F.normalize(pooled, dim=1), self.fc(pooled)), dim=1)


@lru_cache(maxsize=5)
def encoder(directory, kind, device):
    if kind == "gend":
        model = GenD(directory)
    elif kind == "efficientnet":
        model = DFDCB7(directory / "dfdc-b7.pth")
    elif kind == "videomae":
        from transformers import VideoMAEModel

        model = VideoMAEModel.from_pretrained(directory, local_files_only=True)
        if model.config.num_frames != 16 or model.config.image_size != 224 or model.config.hidden_size != 768:
            raise ValueError("Unexpected VideoMAE input or feature dimensions.")
    else:
        raise ValueError(f"Unknown video encoder: {kind}")
    return model.requires_grad_(False).to(device).eval()


def aggregate(vectors):
    vectors = vectors.float()
    return torch.cat((vectors.mean(0), vectors.std(0, correction=0)))


def encode(path, duration, directory, kind, spec, device, batch_size=4, tuned=None):
    asset = directory / kind
    model = tuned if tuned is not None else encoder(asset.resolve(), kind, device)
    with torch.autocast(device, enabled=device == "cuda"):
        if kind == "videomae":
            outputs = []
            for start in clip_starts(duration, spec):
                clip = normalization(temporal_frames(path, start, spec), kind, asset, device)
                outputs.append(model(pixel_values=clip[None]).last_hidden_state.mean(1)[0])
            return aggregate(torch.stack(outputs))
        skipped = frames(path, spec.frames / max(duration, .125), spec.frames, spec.size)
        values = normalization(skipped, kind, asset, device)
        return aggregate(torch.cat([model(batch) for batch in values.split(batch_size)]))


class Head(nn.Module):
    def __init__(self, kinds):
        super().__init__()
        width = sum(WIDTHS[kind] for kind in kinds)
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.layers = (nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Dropout(.2), nn.Linear(128, 2))
                       if len(kinds) > 1 else nn.Linear(width, 2))

    def forward(self, x):
        return self.layers(((x - self.center) / self.scale).clamp(-10, 10))


@lru_cache(maxsize=2)
def load(checkpoint):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = payload["config"]
    kinds = tuple(config["kinds"])
    if (config["protocol"] != PROTOCOL or config["labels"] != list(LABELS)
            or not kinds or len(set(kinds)) != len(kinds) or not set(kinds).issubset(WIDTHS)):
        raise ValueError("Unsupported video foundation checkpoint.")
    assets = checkpoint.parent / "video_foundation_assets"
    if any(not config["artifacts"].get(kind) or asset_hashes(assets / kind) != config["artifacts"][kind] for kind in kinds):
        raise ValueError("Encoder assets differ from the video training run.")
    head = Head(kinds)
    head.load_state_dict(payload["model"])
    delta = payload.get("videomae_last_layer")
    if delta is not None and kinds != ("videomae",):
        raise ValueError("An encoder delta is supported for VideoMAE-only checkpoints.")
    return head.eval(), assets, kinds, Sampling(**config["sampling"]), delta


@lru_cache(maxsize=2)
def tuned_encoder(checkpoint, device):
    _, assets, _, _, delta = load(checkpoint)
    model = deepcopy(encoder((assets / "videomae").resolve(), "videomae", device))
    model.encoder.layer[-1].load_state_dict(delta)
    return model.eval()


def predict(path, duration, checkpoint):
    checkpoint = Path(checkpoint).resolve()
    head, assets, kinds, spec, delta = load(checkpoint)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.inference_mode():
        tuned = tuned_encoder(checkpoint, device) if delta is not None else None
        features = [encode(path, duration, assets, kind, spec, device, tuned=tuned).cpu() for kind in kinds]
        scores = head(torch.cat(features)[None]).softmax(1)[0].tolist()
    return dict(zip(LABELS, scores)), [], ["Aggregated full-frame features into one video-level score."]


def preprocessing(spec):
    return {"protocol": PROTOCOL, "sampling": asdict(spec), "frame_strategy": "letterbox-full-frame",
            "normalization": RGB_STATS, "aggregation": "mean-and-standard-deviation",
            "videomae_normalization": "verified processor config in encoder assets"}
