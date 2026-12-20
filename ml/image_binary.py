"""Run the exported binary CLIP image classifier with a local vision encoder."""

from functools import lru_cache
from pathlib import Path

import torch
from PIL import ImageOps
from torch import nn
from torch.nn import functional as F


ENCODER = "openai/clip-vit-large-patch14"
LABELS = ("Real", "AI-generated")


@lru_cache(maxsize=1)
def load(checkpoint):
    from transformers import CLIPImageProcessor, CLIPVisionModel

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["encoder"] != ENCODER or tuple(state["labels"]) != LABELS:
        raise ValueError("Unsupported binary image checkpoint.")

    directory = checkpoint.parent
    encoder_path = directory / "clip"
    if not encoder_path.is_dir():
        encoder_path = directory.parent / "image_fusion_assets" / "clip"
    if not (encoder_path / "model.safetensors").is_file():
        raise ValueError("Install the CLIP ViT-L/14 snapshot for the binary image model.")

    processor = CLIPImageProcessor.from_pretrained(
        directory / "preprocessor", local_files_only=True,
    )
    encoder = CLIPVisionModel.from_pretrained(
        encoder_path, local_files_only=True, use_safetensors=True,
    )
    vision = getattr(encoder, "vision_model", encoder)
    vision.encoder.layers[-1].load_state_dict(state["last_vision_block"])
    head = nn.Linear(encoder.config.hidden_size, 1)
    head.load_state_dict(state["head"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return processor, encoder.to(device).eval(), head.to(device).eval(), device


@torch.inference_mode()
def predict(image, checkpoint):
    processor, encoder, head, device = load(Path(checkpoint).resolve())
    image = ImageOps.exif_transpose(image).convert("RGB")
    pixels = processor(images=image, return_tensors="pt")["pixel_values"].to(device)
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        pooled = encoder(pixel_values=pixels).pooler_output.float()
        logit = head(F.normalize(pooled, dim=1))
    score = logit.float().sigmoid().item()
    return {"AI-generated": score, "real": 1 - score}
