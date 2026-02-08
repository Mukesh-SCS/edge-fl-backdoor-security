import torch
import torch.nn as nn
import torch.nn.functional as F

class SmallCNN(nn.Module):
    """Lightweight CNN for MNIST (edge-friendly)."""
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))          # 28x28
        x = F.max_pool2d(x, 2)             # 14x14
        x = F.relu(self.conv2(x))          # 14x14
        x = F.max_pool2d(x, 2)             # 7x7
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)
