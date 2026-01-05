import torch
import torch.nn as nn
from torchvision import models

def get_model(model_name: str, num_classes: int, pretrained: bool = True):
    if model_name == "resnet50":
        model = models.resnet50(pretrained=pretrained)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    return model
