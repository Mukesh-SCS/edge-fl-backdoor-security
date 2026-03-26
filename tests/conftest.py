import torch
from torch.utils.data import TensorDataset


def make_tensor_dataset(num_samples: int = 12):
    x = torch.zeros(num_samples, 1, 28, 28)
    y = torch.arange(num_samples) % 10
    return TensorDataset(x, y)
