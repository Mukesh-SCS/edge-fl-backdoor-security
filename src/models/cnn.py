import torch
import torch.nn as nn
import torch.nn.functional as F

class SmallCNN(nn.Module):
    """Lightweight CNN for MNIST (edge-friendly)."""
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 5)
        self.conv2 = nn.Conv2d(32, 64, 5)
        self.fc1 = nn.Linear(64 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))          # 24x24
        x = F.max_pool2d(x, 2)             # 12x12
        x = F.relu(self.conv2(x))          # 8x8
        x = F.max_pool2d(x, 2)             # 4x4
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)
