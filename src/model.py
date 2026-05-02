import torch
import torch.nn as nn
from torchvision import models

torch.manual_seed(42)   # set BEFORE model creation

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

for param in model.parameters():
    param.requires_grad = False

# nn.Sequential bundles Dropout + Linear into one module
# needed because model.fc is a single slot
model.fc = nn.Sequential(
    nn.Dropout(p=0.4),
    nn.Linear(model.fc.in_features, 2)
)