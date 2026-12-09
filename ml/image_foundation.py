"""Frozen vision encoders and the trainable three-class DeepShield fusion adapter."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import transforms

from ml.image_ensemble import CLASSES, pscc_log_odds

PROTOCOL = "vision-pscc-v1"
MODELS = {
    "clip": ("openai/clip-vit-large-patch14", 1024),
    "dino": ("facebook/dinov2-base", 768),
}
DIMENSIONS = {key: width for key, (_, width) in MODELS.items()} | {"pscc": 1}
COMBINATIONS = {key: (key,) for key in DIMENSIONS} | {"fusion": tuple(DIMENSIONS)}
TRANSFORMS = {
    "clip": transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize((.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711)),
    ]),
    "dino": transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
    ]),
}


def hashes(directory):
    result = {}
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory)
        if not path.is_file() or any(part.startswith(".") or part == "__pycache__" for part in relative.parts):
            continue
        with path.open("rb") as stream:
            result[relative.as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def asset_directory(directory, kind):
    return directory / ("image_forensics" if kind == "pscc" else kind)


@lru_cache(maxsize=4)
def encoder(directory, kind, device):
    from transformers import CLIPVisionModel, Dinov2Model

    model_class = CLIPVisionModel if kind == "clip" else Dinov2Model
    dtype = torch.float16 if device == "cuda" else torch.float32
    return model_class.from_pretrained(directory, local_files_only=True, torch_dtype=dtype).to(device).eval()


def encode(image, directory, kind, device):
    asset = asset_directory(directory, kind)
    if kind == "pscc":
        return torch.tensor([pscc_log_odds(image, asset, device)], dtype=torch.float32)
    model = encoder(asset, kind, device)
    tensor = TRANSFORMS[kind](image.convert("RGB"))[None].to(device, dtype=next(model.parameters()).dtype)
    with torch.inference_mode():
        output = model(pixel_values=tensor)
        vector = output.pooler_output if kind == "clip" else output.last_hidden_state[:, 0]
        return F.normalize(vector.float(), dim=1)[0].cpu()


class Classifier(nn.Module):
    def __init__(self, kinds):
        super().__init__()
        width = sum(DIMENSIONS[kind] for kind in kinds)
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        if len(kinds) > 1:
            self.layers = nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Dropout(.2), nn.Linear(128, len(CLASSES)))
        else:
            self.layers = nn.Linear(width, len(CLASSES))

    def forward(self, values):
        return self.layers(((values - self.center) / self.scale).clamp(-10, 10))


@lru_cache(maxsize=2)
def load_fitted(checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    kinds = tuple(state["kinds"])
    if state["protocol"] != PROTOCOL or state["labels"] != list(CLASSES) or kinds not in COMBINATIONS.values():
        raise ValueError("Unsupported image fusion checkpoint.")
    directory = checkpoint.parent / "image_fusion_assets"
    for kind in kinds:
        actual = hashes(asset_directory(directory, kind))
        if not actual or actual != state["artifacts"][kind]:
            raise ValueError(f"{kind} artifacts differ from the trained image checkpoint.")
    model = Classifier(kinds)
    model.load_state_dict(state["model"])
    return model.eval(), directory, kinds


def predict(image, checkpoint):
    model, directory, kinds = load_fitted(Path(checkpoint).resolve())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vectors = [encode(image, directory, kind, device) for kind in kinds]
    with torch.inference_mode():
        values = model(torch.cat(vectors)[None]).softmax(dim=1)[0].tolist()
    return dict(zip(CLASSES, values))


def download(directory, kinds):
    from huggingface_hub import HfApi, snapshot_download

    directory.mkdir(parents=True, exist_ok=True)
    for kind in kinds:
        name, _ = MODELS[kind]
        target = asset_directory(directory, kind)
        provenance = target / "provenance.json"
        revision = json.loads(provenance.read_text())["revision"] if provenance.is_file() else None
        repository = HfApi().model_info(name, revision=revision)
        files = {s.rfilename for s in repository.siblings}
        # Prefer safetensors. The pinned official PyTorch fallback requires torch >=2.6 and uses weights-only loading.
        weights = "model.safetensors" if "model.safetensors" in files else "pytorch_model.bin"
        if weights not in files:
            raise ValueError(f"{name} did not publish a supported weight file.")
        snapshot_download(name, revision=repository.sha, allow_patterns=["config.json", weights], local_dir=target)
        provenance.write_text(json.dumps({"repository": name, "revision": repository.sha, "weights": weights}, indent=2) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download frozen vision checkpoints at resolved revisions.")
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    download(args.directory, MODELS)
