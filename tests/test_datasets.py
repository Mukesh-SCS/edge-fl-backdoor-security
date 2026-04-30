from collections import Counter

import torch

from src.datasets.mnist import split_clients_iid, split_clients_noniid


class DummyDataset:
    def __init__(self, targets):
        self.targets = torch.tensor(targets)

    def __len__(self):
        return len(self.targets)


def test_split_clients_iid_partitions_all_indices_once():
    ds = DummyDataset(list(range(20)))

    splits = split_clients_iid(ds, num_clients=4, seed=123)

    flat = [idx for split in splits for idx in split]
    assert sorted(flat) == list(range(20))
    assert max(len(split) for split in splits) - min(len(split) for split in splits) <= 1


def test_split_clients_noniid_assigns_every_index_once():
    ds = DummyDataset([label for label in range(10) for _ in range(6)])

    splits = split_clients_noniid(ds, num_clients=5, shards_per_client=2, seed=123)

    flat = [idx for split in splits for idx in split]
    counts = Counter(flat)
    assert sorted(flat) == list(range(len(ds)))
    assert all(count == 1 for count in counts.values())


def test_split_clients_noniid_limits_label_diversity_per_client():
    ds = DummyDataset([label for label in range(10) for _ in range(20)])

    splits = split_clients_noniid(ds, num_clients=10, shards_per_client=2, seed=7)

    for indices in splits:
        labels = torch.unique(ds.targets[indices])
        assert len(labels) <= 3
