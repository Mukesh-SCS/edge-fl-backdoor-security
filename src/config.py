from dataclasses import dataclass
from pathlib import Path

# Configuration dataclass for federated learning experiments
@dataclass
class Config:
    # Experiment
    seed: int = 42
    device: str = "cpu"
    out_dir: str = "results"

    # FL
    rounds: int = 20
    num_clients: int = 20
    clients_per_round: int = 10
    local_epochs: int = 1
    batch_size: int = 64
    lr: float = 0.01
    momentum: float = 0.9

    # Data
    iid: bool = True
    data_dir: str = "data"
    non_iid_shards_per_client: int = 2  # for non-IID split

    # Attack
    attack: str = "none"  # none|backdoor
    num_malicious: int = 1
    poison_frac: float = 0.3
    target_label: int = 0
    trigger_size: int = 4
    trigger_value: float = 1.0

    # Defense
    defense: str = "fedavg"  # fedavg|median|trimmed_mean|krum
    trim_ratio: float = 0.2
    f_byzantine: int = 1  # for Krum

    def results_dir(self) -> Path:
        p = Path(self.out_dir)
        p.mkdir(parents=True, exist_ok=True)
        (p / "figures").mkdir(parents=True, exist_ok=True)
        (p / "tables").mkdir(parents=True, exist_ok=True)
        return p
