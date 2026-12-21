"""Whole-frame visual emotion models built on a shared frozen ResNet-18."""
import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn


N_STATS = 2 * (128 + 256 + 512) + 16
SEEDS = (21, 57, 103)
MODEL_NAME = "Whole-frame ensemble"


def full_view(image):
    """Keep all scene content; resize to a common square for the frozen encoder."""
    image = ImageOps.exif_transpose(image).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    rgb = np.asarray(image, np.float32) / 255
    rgb = (rgb - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    return torch.from_numpy(rgb.transpose(2, 0, 1).copy())


def visual_descriptors(encoder, rgb, color):
    x = encoder.layer1(encoder.pool(encoder.bn1(encoder.conv1(rgb)).relu()))
    summaries = []
    for layer in (encoder.layer2, encoder.layer3, encoder.layer4):
        x = layer(x)
        summaries.extend([x.mean((2, 3)), x.std((2, 3), unbiased=False)])
    return torch.cat([*summaries, color], dim=1)



class SceneHead(nn.Sequential):
    def __init__(self, classes=7):
        super().__init__(
            nn.Dropout(.35), nn.Linear(N_STATS, 96), nn.LayerNorm(96),
            nn.GELU(), nn.Dropout(.35), nn.Linear(96, classes)
        )


class SceneEnsemble:
    def __init__(self, bundle):
        self.center, self.scale = bundle["center"], bundle["spread"]
        self.heads = []
        for state in bundle["states"][MODEL_NAME]:
            head = SceneHead()
            head.load_state_dict(state)
            self.heads.append(head.eval())

    def __call__(self, encoder, rgb, color):
        views = torch.cat([rgb, rgb.flip(3)])
        stats = visual_descriptors(encoder, views, color.repeat(2, 1))
        x = (stats - self.center) / self.scale
        return torch.stack([head(x).softmax(1) for head in self.heads]).mean(0).reshape(2, len(color), -1).mean(0)
