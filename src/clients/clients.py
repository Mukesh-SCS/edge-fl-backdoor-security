from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.optim as optim

from src.attacks.backdoor import poison_batch

@dataclass
class ClientResult:
    state_dict: Dict[str, torch.Tensor]
    num_samples: int

class FLClient:
    def __init__(self, client_id: int, train_loader, device: str = "cpu", malicious: bool = False):
        self.client_id = client_id
        self.train_loader = train_loader
        self.device = device
        self.malicious = malicious

    def train_one_round(
        self,
        model: nn.Module,
        local_epochs: int,
        lr: float,
        momentum: float,
        attack: str = "none",
        poison_frac: float = 0.3,
        target_label: int = 0,
        trigger_size: int = 4,
        trigger_value: float = 1.0
    ) -> ClientResult:
        model = model.to(self.device)
        model.train()

        opt = optim.SGD(model.parameters(), lr=lr, momentum=momentum)
        loss_fn = nn.CrossEntropyLoss()

        num_samples = 0
        for _ in range(local_epochs):
            for x, y in self.train_loader:
                x, y = x.to(self.device), y.to(self.device)
                if self.malicious and attack == "backdoor":
                    x, y = poison_batch(x, y, poison_frac, target_label, trigger_size, trigger_value)

                opt.zero_grad()
                logits = model(x)
                loss = loss_fn(logits, y)
                loss.backward()
                opt.step()

                num_samples += x.size(0)

        # return model weights
        sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        return ClientResult(state_dict=sd, num_samples=num_samples)
