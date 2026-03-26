import torch
import torch.nn as nn

@torch.no_grad()
def eval_clean(model: nn.Module, loader, device: str = "cpu") -> float:
    model.eval()
    model.to(device)
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / max(1, total)

@torch.no_grad()
def eval_asr(model: nn.Module, loader, device: str, add_trigger_fn, target_label: int) -> float:
    """
    Attack Success Rate on non-target samples only.
    Excluding original target-class inputs avoids inflated success estimates.
    """
    model.eval()
    model.to(device)
    success, total = 0, 0
    for x, y in loader:
        mask = y != target_label
        if not mask.any():
            continue
        x = x[mask].to(device)
        x_trig = add_trigger_fn(x)
        pred = model(x_trig).argmax(dim=1)
        success += (pred == target_label).sum().item()
        total += pred.numel()
    return success / max(1, total)
