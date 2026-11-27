"""
Model architectures for the Ad Classifier benchmark:
1. ModifiedLeNet5: shallow classical CNN baseline adapted to 224x224 RGB crops.
2. build_resnet18: ImageNet-pretrained ResNet-18 with a binary dropout head.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class ModifiedLeNet5(nn.Module):
    """Three conv-pool blocks followed by 7x7 adaptive pooling and a 2-layer classifier."""

    def __init__(self, num_classes=2):
        super().__init__()
        # Extra conv block + BatchNorm compared to classic 1998 LeNet so 224x224 crops fit.
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(16, 32, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(32, 64, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.gap = nn.AdaptiveAvgPool2d((7, 7))
        self.classifier = nn.Sequential(
            nn.Linear(64 * 7 * 7, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def build_resnet18(num_classes=2, pretrained=True):
    """Build ResNet-18 with dropout before the final 2-class linear layer."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes),
    )
    return model
