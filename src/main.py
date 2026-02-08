import argparse
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from src.config import Config
from src.datasets.mnist import load_mnist, split_clients_iid, make_loader, make_test_loader
from src.models.cnn import SmallCNN
from src.clients.client import FLClient
from src.attacks.backdoor import add_trigger
from src.defenses.fedavg import fedavg
from src.defenses.median import median_aggregate
from src.defenses.trimmed_mean import trimmed_mean_aggregate
from src.defenses.krum import krum_aggregate
from src.utils.metrics import eval_clean, eval_asr
from src.utils.visualization import save_plot

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--num_clients", type=int, default=20)
    p.add_argument("--clients_per_round", type=int, default=10)
    p.add_argument("--local_epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=64)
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

def main():
    args = parse_args()
    cfg = Config(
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
    )

    set_seed(cfg.seed)
    cfg.results_dir()

    train_ds, test_ds = load_mnist("data")
    test_loader = make_test_loader(test_ds, batch_size=256)

    client_indices = split_clients_iid(train_ds, cfg.num_clients)

    # Create clients; first num_malicious are malicious for simplicity
    clients = []
    for i in range(cfg.num_clients):
        loader = make_loader(train_ds, client_indices[i], cfg.batch_size, shuffle=True)
        malicious = (i < cfg.num_malicious)
        clients.append(FLClient(i, loader, device=cfg.device, malicious=malicious))

    global_model = SmallCNN()

    agg_fn = pick_defense(cfg)

    run_name = f"mnist_{cfg.attack}_mal{cfg.num_malicious}_{cfg.defense}_r{cfg.rounds}_c{cfg.num_clients}_k{cfg.clients_per_round}"
    csv_path = str(Path(cfg.out_dir) / "tables" / f"{run_name}.csv")
    fig_path = str(Path(cfg.out_dir) / "figures" / f"{run_name}.png")

    rows = []
    for r in range(1, cfg.rounds + 1):
        selected = np.random.choice(cfg.num_clients, size=cfg.clients_per_round, replace=False).tolist()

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
                add_trigger_fn=lambda x: add_trigger(x, cfg.trigger_size, cfg.trigger_value),
                target_label=cfg.target_label,
            )

        rows.append({"round": r, "clean_acc": clean_acc, "asr": asr})
        print(f"[Round {r:03d}] CleanAcc={clean_acc:.4f}  ASR={asr:.4f}")

    pd.DataFrame(rows).to_csv(csv_path, index=False)
    save_plot(csv_path, fig_path)
    print(f"\nSaved CSV: {csv_path}")
    print(f"Saved Plot: {fig_path}")

if __name__ == "__main__":
    main()
