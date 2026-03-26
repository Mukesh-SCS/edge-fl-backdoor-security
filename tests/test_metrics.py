import torch
from torch.utils.data import DataLoader, TensorDataset

from src.utils.metrics import eval_asr, eval_clean


class IndexedPredictionModel(torch.nn.Module):
    def __init__(self, predictions):
        super().__init__()
        self.predictions = predictions

    def forward(self, x):
        idx = x[:, 0, 0, 0].long()
        logits = torch.full((x.size(0), 10), -1000.0)
        logits[torch.arange(x.size(0)), self.predictions[idx]] = 1000.0
        return logits


def test_eval_clean_computes_accuracy():
    x = torch.zeros(4, 1, 28, 28)
    x[:, 0, 0, 0] = torch.arange(4)
    y = torch.tensor([1, 2, 3, 4])
    loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)
    model = IndexedPredictionModel(torch.tensor([1, 0, 3, 0]))

    acc = eval_clean(model, loader)

    assert acc == 0.5


def test_eval_asr_excludes_original_target_class():
    x = torch.zeros(4, 1, 28, 28)
    x[:, 0, 0, 0] = torch.arange(4)
    y = torch.tensor([0, 1, 2, 3])
    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
    model = IndexedPredictionModel(torch.tensor([0, 0, 0, 1]))

    asr = eval_asr(
        model,
        loader,
        device="cpu",
        add_trigger_fn=lambda batch: batch,
        target_label=0,
    )

    assert asr == 2 / 3
