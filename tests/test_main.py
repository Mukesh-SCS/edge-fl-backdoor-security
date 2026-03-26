from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.config import Config
from src.main import run_one


def make_tensor_dataset(num_samples: int = 12):
    x = torch.zeros(num_samples, 1, 28, 28)
    y = torch.arange(num_samples) % 10
    return TensorDataset(x, y)


def test_run_one_smoke(monkeypatch, tmp_path):
    train_ds = make_tensor_dataset(16)
    test_ds = make_tensor_dataset(8)

    monkeypatch.setattr("src.main.load_mnist", lambda data_dir: (train_ds, test_ds))
    monkeypatch.setattr(
        "src.main.make_test_loader",
        lambda dataset, batch_size=256: DataLoader(dataset, batch_size=batch_size, shuffle=False),
    )
    monkeypatch.setattr("src.main.save_plot", lambda csv_path, fig_path: None)

    cfg = Config(
        rounds=2,
        num_clients=4,
        clients_per_round=2,
        local_epochs=1,
        batch_size=4,
        attack="backdoor",
        num_malicious=1,
        defense="median",
        out_dir=str(tmp_path),
    )

    history, run_name = run_one(cfg, save_csv_plot=True, quiet=True)

    assert len(history) == 2
    assert {"round", "clean_acc", "asr", "selected_clients", "num_selected_malicious"} <= set(history.columns)
    assert history["clean_acc"].between(0, 1).all()
    assert history["asr"].between(0, 1).all()
    csv_path = Path(tmp_path) / "tables" / f"{run_name}.csv"
    assert csv_path.exists()
    saved = pd.read_csv(csv_path)
    assert len(saved) == 2
