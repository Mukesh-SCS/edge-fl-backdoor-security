from typing import Dict, List, Tuple
import torch
from ..server.aggregator import state_dict_to_vec, vec_to_state_dict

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
    if n <= 2 * f_byzantine + 1:
        raise ValueError(f"Krum needs n > 2f+1, got n={n}, f={f_byzantine}")

    # pairwise squared distances
    dists = torch.cdist(vecs, vecs, p=2.0) ** 2  # [n, n]

    scores = []
    m = n - f_byzantine - 2
    for i in range(n):
        vals = torch.sort(dists[i])[0]
        score = vals[1:1+m].sum()  # skip self at 0
        scores.append(score)

    score_tensor = torch.stack(scores)
    min_score = torch.min(score_tensor)
    candidate_idxs = torch.where(score_tensor == min_score)[0]

    if candidate_idxs.numel() == 1:
        idx = int(candidate_idxs[0].item())
    else:
        # Deterministic tie-break: choose the candidate closest to the
        # centroid of tied candidates (most central among equally good scores).
        candidate_vecs = vecs[candidate_idxs]
        centroid = candidate_vecs.mean(dim=0, keepdim=True)
        centroid_dists = torch.norm(candidate_vecs - centroid, p=2, dim=1)
        idx = int(candidate_idxs[torch.argmin(centroid_dists)].item())

    template = sds[0]
    return vec_to_state_dict(vecs[idx], template)
