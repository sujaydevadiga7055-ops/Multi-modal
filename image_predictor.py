import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

CLASS_NAMES = ["AI-generated", "edited", "real"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "models/image_model_3class_v2.pth"

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 3)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.to(DEVICE)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

def predict_image(image):
    image = image.convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(tensor)
        probabilities = torch.softmax(output, dim=1)[0]

    index = torch.argmax(probabilities).item()

    return {
        "label": CLASS_NAMES[index],
        "confidence": float(probabilities[index]),
        "probabilities": {
            CLASS_NAMES[i]: float(probabilities[i])
            for i in range(3)
        }
    }