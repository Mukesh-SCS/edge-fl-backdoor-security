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

def split_clients_iid(train_ds, num_clients: int, seed: int = 42) -> List[List[int]]:
    """Partition data randomly and equally across clients (IID)."""
    n = len(train_ds)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    splits = np.array_split(idx, num_clients)
    return [s.tolist() for s in splits]

def split_clients_noniid(
    train_ds,
    num_clients: int,
    shards_per_client: int = 2,
    seed: int = 42,
) -> List[List[int]]:
    """
    Non-IID partition (pathological): sort by label, split each class into
    shards, then assign each client shards_per_client random shards.
    Each client sees only a subset of classes (McMahan et al. FedAvg style).
    """
    n = len(train_ds)
    num_classes = 10  # MNIST
    targets = np.array([train_ds[i][1] for i in range(n)])
    by_class: List[np.ndarray] = []
    rng = np.random.default_rng(seed)
    for c in range(num_classes):
        idx = np.where(targets == c)[0]
        rng.shuffle(idx)
        by_class.append(idx)
    num_shards = num_clients * shards_per_client
    shards_per_class = max(1, num_shards // num_classes)
    shards: List[List[int]] = []
    for class_idx in range(num_classes):
        arr = by_class[class_idx]
        size = len(arr)
        if size == 0:
            continue
        step = max(1, size // shards_per_class)
        for start in range(0, size, step):
            if len(shards) >= num_shards:
                break
            end = min(start + step, size)
            shards.append(arr[start:end].tolist())
    while len(shards) < num_shards:
        shards.append([])
    rng.shuffle(shards)
    client_indices = []
    for i in range(num_clients):
        indices = []
        for j in range(shards_per_client):
            k = i * shards_per_client + j
            if k < len(shards):
                indices.extend(shards[k])
        client_indices.append(indices)
    return client_indices

def make_loader(ds, indices: List[int], batch_size: int, shuffle: bool = True) -> DataLoader:
    sub = Subset(ds, indices)
    return DataLoader(sub, batch_size=batch_size, shuffle=shuffle, drop_last=False)

def make_test_loader(test_ds, batch_size: int = 256) -> DataLoader:
    return DataLoader(test_ds, batch_size=batch_size, shuffle=False)
