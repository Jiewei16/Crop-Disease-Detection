import json
import torch
from torchvision import models
from torch import nn

def load_model(model_path, class_map_path, device):
    with open(class_map_path, "r") as f:
        class_to_idx = json.load(f)

    idx_to_class = {v: k for k, v in class_to_idx.items()}
    num_classes = len(idx_to_class)

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    model.to(device)
    model.eval()

    return model, idx_to_class