"""Run the exported binary CLIP image classifier with a local vision encoder."""

from base64 import b64encode
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import Lock

import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F


ENCODER = "openai/clip-vit-large-patch14"
LABELS = ("Real", "AI-generated")
LOAD_LOCK = Lock()


@lru_cache(maxsize=1)
@torch.inference_mode(False)
def load(checkpoint):
    from safetensors import safe_open
    from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModel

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
    config = CLIPVisionConfig.from_pretrained(encoder_path, local_files_only=True)
    with torch.device("meta"):
        encoder = CLIPVisionModel(config)
    # The upstream archive also contains a text encoder. Only read vision tensors.
    with safe_open(encoder_path / "model.safetensors", framework="pt", device="cpu") as archive:
        weights = {name: archive.get_tensor(name) for name in encoder.state_dict()}
        encoder.load_state_dict(weights, assign=True)
    vision = encoder.vision_model
    positions = vision.embeddings.position_ids
    vision.embeddings.position_ids = torch.arange(positions.shape[-1], device="cpu").expand_as(positions)
    vision.encoder.layers[-1].load_state_dict(state["last_vision_block"])
    head = nn.Linear(encoder.config.hidden_size, 1)
    head.load_state_dict(state["head"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return (
        processor, encoder.to(device).eval().requires_grad_(False),
        head.to(device).eval().requires_grad_(False), device,
    )


def prepare(image, checkpoint):
    with LOAD_LOCK:
        processor, encoder, head, device = load(Path(checkpoint).resolve())
    image = ImageOps.exif_transpose(image).convert("RGB")
    pixels = processor(images=image, return_tensors="pt")["pixel_values"].to(device)
    return processor, encoder, head, pixels


def class_scores(logit):
    score = logit.detach().float().sigmoid().item()
    return {"AI-generated": score, "real": 1 - score}


@torch.inference_mode()
def predict(image, checkpoint):
    _, encoder, head, pixels = prepare(image, checkpoint)
    with torch.autocast(pixels.device.type, enabled=pixels.is_cuda):
        pooled = encoder(pixel_values=pixels).pooler_output.float()
        logit = head(F.normalize(pooled, dim=1))
    return class_scores(logit)


def predict_with_grad_cam(image, checkpoint):
    processor, encoder, head, pixels = prepare(image, checkpoint)
    vision = getattr(encoder, "vision_model", encoder)
    layers = vision.encoder.layers
    with torch.autocast(pixels.device.type, enabled=pixels.is_cuda):
        # Grad-CAM targets the final block's input. Earlier blocks only
        # supply those activations and do not need autograd bookkeeping.
        with torch.no_grad():
            tokens = vision.pre_layrnorm(vision.embeddings(pixels))
            for layer in layers[:-1]:
                tokens = layer(tokens, attention_mask=None, causal_attention_mask=None)[0]
        tokens.requires_grad_(True)
        final = layers[-1](tokens, attention_mask=None, causal_attention_mask=None)[0]
        pooled = vision.post_layernorm(final[:, 0]).float()
        logit = head(F.normalize(pooled, dim=1))
    scores = class_scores(logit)

    target = logit if scores["AI-generated"] >= scores["real"] else -logit
    gradients, = torch.autograd.grad(target, tokens)
    weights = gradients[0, 1:].float().mean(dim=0)
    heat = (tokens.detach()[0, 1:].float() * weights).sum(dim=-1).relu()
    peak = heat.max().item()
    if not 0 < peak < float("inf"):
        return scores, None

    height, width = pixels.shape[-2:]
    patch = encoder.config.patch_size
    heat = (heat / peak).reshape(height // patch, width // patch)
    mask = Image.fromarray((heat.cpu().numpy() * 180).round().astype("uint8"))
    mask = mask.resize((width, height), Image.Resampling.BILINEAR)

    rgb = pixels.detach()[0].float().cpu()
    rgb = rgb * torch.tensor(processor.image_std)[:, None, None]
    rgb = rgb + torch.tensor(processor.image_mean)[:, None, None]
    crop = Image.fromarray(rgb.mul(255).round().clamp(0, 255).byte().permute(1, 2, 0).numpy())
    overlay = Image.composite(Image.new("RGB", crop.size, "#ff5100"), crop, mask)
    buffer = BytesIO()
    overlay.save(buffer, format="PNG")
    return scores, "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")
