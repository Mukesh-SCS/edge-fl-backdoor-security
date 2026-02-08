from typing import Dict, List, Tuple
import torch
from src.server.aggregator import state_dict_to_vec, vec_to_state_dict

def krum_aggregate(
    updates: List[Tuple[Dict[str, torch.Tensor], int]],
    f_byzantine: int = 1
) -> Dict[str, torch.Tensor]:
    """
    Krum selects the update whose distances to the closest (n-f-2) updates is minimal.
    Works on vectorized parameters.
    """
    sds = [sd for sd, _ in updates]
    vecs = torch.stack([state_dict_to_vec(sd) for sd in sds], dim=0)  # [n, d]
    n = vecs.size(0)
    if n <= 2 * f_byzantine + 2:
        raise ValueError(f"Krum needs n > 2f+2, got n={n}, f={f_byzantine}")

    # pairwise squared distances
    dists = torch.cdist(vecs, vecs, p=2.0) ** 2  # [n, n]

    scores = []
    m = n - f_byzantine - 2
    for i in range(n):
        vals = torch.sort(dists[i])[0]
        score = vals[1:1+m].sum()  # skip self at 0
        scores.append(score)

    idx = int(torch.argmin(torch.tensor(scores)))
    template = sds[0]
    return vec_to_state_dict(vecs[idx], template)
