from typing import Dict, List, Tuple
import torch

def trimmed_mean_aggregate(
    updates: List[Tuple[Dict[str, torch.Tensor], int]],
    trim_ratio: float = 0.2
) -> Dict[str, torch.Tensor]:
    """
    Coordinate-wise trimmed mean.
    trim_ratio=0.2 removes top 20% and bottom 20% values per coordinate.
    """
    keys = updates[0][0].keys()
    m = len(updates)
    trim_k = int(m * trim_ratio)
    if trim_k * 2 >= m:
        raise ValueError(
            f"trim_ratio={trim_ratio} is too large for {m} client updates"
        )

    out = {}
    for k in keys:
        stack = torch.stack([sd[k] for sd, _ in updates], dim=0)  # [m, ...]
        flat = stack.view(m, -1)                                  # [m, d]
        sorted_vals, _ = torch.sort(flat, dim=0)
        kept = sorted_vals[trim_k:m-trim_k, :]
        mean = kept.mean(dim=0)
        out[k] = mean.view_as(updates[0][0][k])
    return out
