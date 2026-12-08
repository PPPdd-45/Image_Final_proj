"""Load the pickled HSEmotion timm model and adapt its head."""
import torch
import torch.nn as nn

from .constants import FER_TO_HSE


def load_hsemotion(path, device="cpu"):
    """The .pt is a whole pickled timm model (needs timm 0.9.x importable)."""
    model = torch.load(path, map_location=device, weights_only=False)
    return model.to(device)


def make_7class_head(model):
    """Replace Linear(1280, 10) with Linear(1280, 7), initialised from the
    matching pretrained emotion rows (drops Contempt, valence and arousal)."""
    old = model.classifier
    new = nn.Linear(old.in_features, len(FER_TO_HSE))
    with torch.no_grad():
        idx = torch.tensor(FER_TO_HSE)
        new.weight.copy_(old.weight[idx])
        new.bias.copy_(old.bias[idx])
    model.classifier = new.to(old.weight.device)
    return model


def best_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
