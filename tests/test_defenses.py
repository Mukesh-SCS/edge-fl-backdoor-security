import pytest
import torch

from src.defenses.fedavg import fedavg
from src.defenses.krum import krum_aggregate
from src.defenses.median import median_aggregate
from src.defenses.trimmed_mean import trimmed_mean_aggregate


def _update(value: float):
    return {"w": torch.tensor([value], dtype=torch.float32)}


def test_fedavg_weights_by_num_samples():
    out = fedavg([(_update(1.0), 1), (_update(3.0), 3)])

    assert torch.allclose(out["w"], torch.tensor([2.5]))


def test_median_aggregate_rejects_outlier():
    out = median_aggregate([(_update(1.0), 1), (_update(2.0), 1), (_update(100.0), 1)])

    assert torch.allclose(out["w"], torch.tensor([2.0]))


def test_trimmed_mean_removes_extremes():
    out = trimmed_mean_aggregate(
        [(_update(1.0), 1), (_update(2.0), 1), (_update(3.0), 1), (_update(100.0), 1)],
        trim_ratio=0.25,
    )

    assert torch.allclose(out["w"], torch.tensor([2.5]))


def test_trimmed_mean_rejects_invalid_trim_ratio():
    with pytest.raises(ValueError):
        trimmed_mean_aggregate([(_update(1.0), 1), (_update(2.0), 1)], trim_ratio=0.5)


def test_krum_selects_update_closest_to_majority():
    updates = [
        (_update(0.0), 1),
        (_update(0.1), 1),
        (_update(0.2), 1),
        (_update(10.0), 1),
    ]

    out = krum_aggregate(updates, f_byzantine=1)

    assert torch.allclose(out["w"], torch.tensor([0.1]))


def test_krum_requires_enough_clients():
    with pytest.raises(ValueError):
        krum_aggregate([(_update(0.0), 1), (_update(1.0), 1), (_update(2.0), 1)], f_byzantine=1)
