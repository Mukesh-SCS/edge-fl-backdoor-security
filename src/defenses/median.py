from typing import Dict, List, Tuple
import torch

def median_aggregate(updates: List[Tuple[Dict[str, torch.Tensor], int]]) -> Dict[str, torch.Tensor]:
    """
    Coordinate-wise median of client parameters (lightweight robust aggregation).
    Ignores sample counts (common for robust methods).
    """
    keys = updates[0][0].keys()
    out = {}
    for k in keys:
        stack = torch.stack([sd[k] for sd, _ in updates], dim=0)
        out[k] = torch.median(stack, dim=0).values
    return out
