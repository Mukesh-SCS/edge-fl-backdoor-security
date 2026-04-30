import argparse
import random
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch

from .config import Config
from .datasets.mnist import (
    load_mnist,
    split_clients_iid,
    split_clients_noniid,
    make_loader,
    make_test_loader,
)
from .models.cnn import SmallCNN
from .clients.clients import FLClient
from .attacks.backdoor import add_trigger
from .defenses.fedavg import fedavg
from .defenses.median import median_aggregate
from .defenses.trimmed_mean import trimmed_mean_aggregate
from .defenses.krum import krum_aggregate
from .utils.metrics import eval_clean, eval_asr
from .utils.visualization import save_plot

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested_device: str) -> str:
    if requested_device != "auto":
        # Verify the requested device actually works
        if requested_device == "cuda":
            try:
                torch.tensor([1.0]).to("cuda")
                return "cuda"
            except (AssertionError, RuntimeError):
                print("⚠️  WARNING: CUDA requested but not available. Falling back to CPU.")
                return "cpu"
        return requested_device
    
    # Auto-detect device
    if torch.cuda.is_available():
        try:
            torch.tensor([1.0]).to("cuda")
            return "cuda"
        except (AssertionError, RuntimeError):
            return "cpu"
    return "cpu"

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--num_clients", type=int, default=20)
    p.add_argument("--clients_per_round", type=int, default=10)
    p.add_argument("--local_epochs", type=int, default=5, help="Paper uses 5; use 1 for quick runs")
    p.add_argument("--batch_size", type=int, default=32, help="Paper uses 32")
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--momentum", type=float, default=0.9)

    p.add_argument("--attack", choices=["none", "backdoor"], default="none")
    p.add_argument("--num_malicious", type=int, default=1)
    p.add_argument("--poison_frac", type=float, default=0.3)
    p.add_argument("--target_label", type=int, default=0)
    p.add_argument("--trigger_size", type=int, default=4)
    p.add_argument("--trigger_value", type=float, default=1.0)

    p.add_argument("--defense", choices=["fedavg", "median", "trimmed_mean", "krum"], default="fedavg")
    p.add_argument("--trim_ratio", type=float, default=0.2)
    p.add_argument("--f_byzantine", type=int, default=1)

    p.add_argument("--iid", action="store_true", default=True, help="IID data partition (default)")
    p.add_argument("--noniid", action="store_false", dest="iid", help="Non-IID (label-skew) partition")
    p.add_argument("--noniid_shards", type=int, default=2, help="Shards per client for non-IID")

    p.add_argument("--out_dir", default="results")
    return p.parse_args()

def pick_defense(cfg: Config):
    if cfg.defense == "fedavg":
        return lambda updates: fedavg(updates)
    if cfg.defense == "median":
        return lambda updates: median_aggregate(updates)
    if cfg.defense == "trimmed_mean":
        return lambda updates: trimmed_mean_aggregate(updates, trim_ratio=cfg.trim_ratio)
    if cfg.defense == "krum":
        return lambda updates: krum_aggregate(updates, f_byzantine=cfg.f_byzantine)
    raise ValueError("Unknown defense")


def run_one(
    cfg: Config,
    save_csv_plot: bool = True,
    quiet: bool = False,
) -> Tuple[pd.DataFrame, str]:
    """
    Run one FL experiment with the given config. Returns (history DataFrame, run_name).
    """
    cfg.device = resolve_device(cfg.device)
    set_seed(cfg.seed)
    cfg.results_dir()

    train_ds, test_ds = load_mnist(cfg.data_dir)
    test_loader = make_test_loader(test_ds, batch_size=256)

    if cfg.iid:
        client_indices = split_clients_iid(train_ds, cfg.num_clients, seed=cfg.seed)
    else:
        client_indices = split_clients_noniid(
            train_ds,
            cfg.num_clients,
            shards_per_client=cfg.non_iid_shards_per_client,
            seed=cfg.seed,
        )

    clients = []
    for i in range(cfg.num_clients):
        loader = make_loader(train_ds, client_indices[i], cfg.batch_size, shuffle=True)
        malicious = i < cfg.num_malicious
        clients.append(FLClient(i, loader, device=cfg.device, malicious=malicious))

    global_model = SmallCNN()
    agg_fn = pick_defense(cfg)

    dist_suffix = "iid" if cfg.iid else "noniid"
    run_name = (
        f"mnist_{cfg.attack}_mal{cfg.num_malicious}_{cfg.defense}_r{cfg.rounds}_c{cfg.num_clients}_k{cfg.clients_per_round}_{dist_suffix}"
    )
    if cfg.seed != 42:
        run_name += f"_s{cfg.seed}"
    if cfg.defense == "trimmed_mean" and cfg.trim_ratio != 0.2:
        run_name += f"_trim{cfg.trim_ratio}"
    if cfg.attack == "backdoor" and cfg.poison_frac != 0.3:
        run_name += f"_p{cfg.poison_frac}"

    rows = []
    for r in range(1, cfg.rounds + 1):
        selected = np.random.choice(
            cfg.num_clients, size=cfg.clients_per_round, replace=False
        ).tolist()

        updates = []
        for cid in selected:
            local_model = SmallCNN()
            local_model.load_state_dict(global_model.state_dict())
            res = clients[cid].train_one_round(
                model=local_model,
                local_epochs=cfg.local_epochs,
                lr=cfg.lr,
                momentum=cfg.momentum,
                attack=cfg.attack,
                poison_frac=cfg.poison_frac,
                target_label=cfg.target_label,
                trigger_size=cfg.trigger_size,
                trigger_value=cfg.trigger_value,
            )
            updates.append((res.state_dict, res.num_samples))

        new_sd = agg_fn(updates)
        global_model.load_state_dict(new_sd)

        clean_acc = eval_clean(global_model, test_loader, cfg.device)
        asr = 0.0
        if cfg.attack == "backdoor":
            asr = eval_asr(
                global_model,
                test_loader,
                cfg.device,
                add_trigger_fn=lambda x: add_trigger(
                    x, cfg.trigger_size, cfg.trigger_value
                ),
                target_label=cfg.target_label,
            )

        rows.append(
            {
                "round": r,
                "clean_acc": clean_acc,
                "asr": asr,
                "selected_clients": ",".join(str(cid) for cid in selected),
                "num_selected_malicious": sum(clients[cid].malicious for cid in selected),
            }
        )
        if not quiet:
            print(f"[Round {r:03d}] CleanAcc={clean_acc:.4f}  ASR={asr:.4f}")

    df = pd.DataFrame(rows)
    if save_csv_plot:
        csv_path = str(Path(cfg.out_dir) / "tables" / f"{run_name}.csv")
        fig_path = str(Path(cfg.out_dir) / "figures" / f"{run_name}.png")
        df.to_csv(csv_path, index=False)
        save_plot(csv_path, fig_path)
        if not quiet:
            print(f"\nSaved CSV: {csv_path}")
            print(f"Saved Plot: {fig_path}")
    return df, run_name


def main():
    args = parse_args()
    cfg = Config(
        seed=args.seed,
        device=args.device,
        rounds=args.rounds,
        num_clients=args.num_clients,
        clients_per_round=args.clients_per_round,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        momentum=args.momentum,
        attack=args.attack,
        num_malicious=args.num_malicious,
        poison_frac=args.poison_frac,
        target_label=args.target_label,
        trigger_size=args.trigger_size,
        trigger_value=args.trigger_value,
        defense=args.defense,
        trim_ratio=args.trim_ratio,
        f_byzantine=args.f_byzantine,
        out_dir=args.out_dir,
        iid=args.iid,
        non_iid_shards_per_client=args.noniid_shards,
    )
    run_one(cfg, save_csv_plot=True, quiet=False)


if __name__ == "__main__":
    main()
