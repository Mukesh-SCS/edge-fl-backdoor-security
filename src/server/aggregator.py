from typing import Dict, List
import torch

def state_dict_to_vec(sd: Dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([v.flatten() for v in sd.values()])

def vec_to_state_dict(vec: torch.Tensor, template: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}
    offset = 0
    for k, v in template.items():
        n = v.numel()
        out[k] = vec[offset:offset+n].view_as(v).clone()
        offset += n
    return out

def get_template(model) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
