"""The original three-class ResNet18 and its training-time transforms."""
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from torchvision import models, transforms

CLASS_NAMES = ("AI-generated", "edited", "real")
DEFAULT_MODEL = Path("models/image_model_3class_v2.pth")
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def build_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    return model


@lru_cache(maxsize=2)
def load_model(path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval(), device


def predict_image(image, model_path=DEFAULT_MODEL):
    model, device = load_model(Path(model_path))
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = model(tensor).softmax(dim=1)[0].tolist()
    scores = dict(zip(CLASS_NAMES, probabilities))
    label = max(scores, key=scores.__getitem__)
    return {"label": label, "confidence": scores[label], "probabilities": scores}
