import sys
import torch
from torchvision import transforms


transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def get_model():
    return torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")


def get_features(model, data):
    assert data.max() <= 1 and data.min() >= 0
    model.eval()
    return model(transform(data))
