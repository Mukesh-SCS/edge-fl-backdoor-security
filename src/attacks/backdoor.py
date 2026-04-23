import torch

def add_trigger(x: torch.Tensor, trigger_size: int = 4, trigger_value: float = 1.0) -> torch.Tensor:
    """
    Add a square trigger to bottom-right corner.
    x: [B, C, H, W] tensor in [0,1]
    """
    x = x.clone()
    _, _, h, w = x.shape
    ts = trigger_size
    x[:, :, h-ts:h, w-ts:w] = trigger_value
    return x

def poison_batch(x, y, poison_frac: float, target_label: int, trigger_size: int, trigger_value: float):
    """
    Poisons a fraction of a batch: apply trigger and set label to target_label.
    """
    b = x.size(0)
    k = int(round(b * poison_frac))
    if k <= 0:
        return x, y

    # Prefer poisoning only non-target examples so the number of relabeled
    # samples matches the configured poison fraction.
    candidate_idx = torch.where(y != target_label)[0]
    if candidate_idx.numel() == 0:
        return x, y

    k = min(k, candidate_idx.numel())
    perm = torch.randperm(candidate_idx.numel(), device=candidate_idx.device)[:k]
    idx = candidate_idx[perm]

    x_poison = x.clone()
    y_poison = y.clone()
    x_poison[idx] = add_trigger(x_poison[idx], trigger_size, trigger_value)
    y_poison[idx] = target_label
    return x_poison, y_poison
