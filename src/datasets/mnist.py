from typing import List, Tuple
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

def load_mnist(data_dir: str = "data"):
    tfm = transforms.Compose([transforms.ToTensor()])
    train = datasets.MNIST(root=data_dir, train=True, download=True, transform=tfm)
    test = datasets.MNIST(root=data_dir, train=False, download=True, transform=tfm)
    return train, test

def split_clients_iid(train_ds, num_clients: int) -> List[List[int]]:
    n = len(train_ds)
    idx = np.random.permutation(n)
    splits = np.array_split(idx, num_clients)
    return [s.tolist() for s in splits]

def make_loader(ds, indices: List[int], batch_size: int, shuffle: bool = True) -> DataLoader:
    sub = Subset(ds, indices)
    return DataLoader(sub, batch_size=batch_size, shuffle=shuffle, drop_last=False)

def make_test_loader(test_ds, batch_size: int = 256) -> DataLoader:
    return DataLoader(test_ds, batch_size=batch_size, shuffle=False)
