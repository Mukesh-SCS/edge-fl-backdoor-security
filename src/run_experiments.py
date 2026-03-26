"""
Batch experiment runner for sensitivity analysis and paper-table replication.

Run from project root:
  python -m src.run_experiments --sweep paper_table   # Replicate Table 1
  python -m src.run_experiments --sweep poison_ratio   # poison_frac in [0.1..0.5]
  python -m src.run_experiments --sweep num_malicious   # 1 vs 2 malicious clients
  python -m src.run_experiments --sweep trim_ratio     # trim_ratio 0.1, 0.2, 0.3
  python -m src.run_experiments --sweep defenses       # All defenses under backdoor
  python -m src.run_experiments --sweep iid_vs_noniid  # IID vs non-IID data
  python -m src.run_experiments --sweep full           # All of the above (large)
"""

import argparse
import sys
from pathlib import Path

# Ensure src is on path so "python -m src.run_experiments" and main.py's imports work
_srcdir = Path(__file__).resolve().parent
if str(_srcdir) not in sys.path:
    sys.path.insert(0, str(_srcdir))

import pandas as pd

from config import Config
from main import run_one


def get_base_cfg(
    rounds: int = 20,
    num_clients: int = 20,
    clients_per_round: int = 10,
    local_epochs: int = 5,
    batch_size: int = 32,
    seed: int = 42,
    out_dir: str = "results",
    data_dir: str = "data",
) -> dict:
    """Base FL config matching the paper (Table 1 / Section 5)."""
    return dict(
        seed=seed,
        device="cpu",
        rounds=rounds,
        num_clients=num_clients,
        clients_per_round=clients_per_round,
        local_epochs=local_epochs,
        batch_size=batch_size,
        lr=0.01,
        momentum=0.9,
        out_dir=out_dir,
        data_dir=data_dir,
        iid=True,
    )


def paper_table_sweep(out_dir: str, rounds: int, seed: int) -> list:
    """Replicate paper Table 1: (No attack + FedAvg), (Backdoor + FedAvg), (Backdoor + Median/Trimmed/Krum)."""
    base = get_base_cfg(rounds=rounds, seed=seed, out_dir=out_dir)
    configs = [
        Config(**base, attack="none", defense="fedavg", num_malicious=0),  # baseline: no malicious clients
        Config(**base, attack="backdoor", defense="fedavg", num_malicious=1),
        Config(**base, attack="backdoor", defense="median", num_malicious=1),
        Config(**base, attack="backdoor", defense="trimmed_mean", num_malicious=1, trim_ratio=0.2),
        Config(**base, attack="backdoor", defense="krum", num_malicious=1, f_byzantine=1),
    ]
    return configs


def poison_ratio_sweep(out_dir: str, rounds: int, seed: int) -> list:
    """Sensitivity: poison_frac in [0.1, 0.2, 0.3, 0.4, 0.5] with FedAvg and with Median."""
    base = get_base_cfg(rounds=rounds, seed=seed, out_dir=out_dir)
    configs = []
    for pf in [0.1, 0.2, 0.3, 0.4, 0.5]:
        configs.append(
            Config(**base, attack="backdoor", defense="fedavg", num_malicious=1, poison_frac=pf)
        )
        configs.append(
            Config(**base, attack="backdoor", defense="median", num_malicious=1, poison_frac=pf)
        )
    return configs


def num_malicious_sweep(out_dir: str, rounds: int, seed: int) -> list:
    """Sensitivity: num_malicious in [1, 2] with FedAvg and with Median."""
    base = get_base_cfg(rounds=rounds, seed=seed, out_dir=out_dir)
    configs = []
    for mal in [1, 2]:
        configs.append(
            Config(**base, attack="backdoor", defense="fedavg", num_malicious=mal)
        )
        configs.append(
            Config(**base, attack="backdoor", defense="median", num_malicious=mal)
        )
    return configs


def trim_ratio_sweep(out_dir: str, rounds: int, seed: int) -> list:
    """Sensitivity: trim_ratio in [0.1, 0.2, 0.3] for trimmed mean (paper Section 5)."""
    base = get_base_cfg(rounds=rounds, seed=seed, out_dir=out_dir)
    return [
        Config(**base, attack="backdoor", defense="trimmed_mean", num_malicious=1, trim_ratio=0.1),
        Config(**base, attack="backdoor", defense="trimmed_mean", num_malicious=1, trim_ratio=0.2),
        Config(**base, attack="backdoor", defense="trimmed_mean", num_malicious=1, trim_ratio=0.3),
    ]


def defenses_sweep(out_dir: str, rounds: int, seed: int) -> list:
    """All defenses under backdoor (single malicious client)."""
    base = get_base_cfg(rounds=rounds, seed=seed, out_dir=out_dir)
    return [
        Config(**base, attack="backdoor", defense="fedavg", num_malicious=1),
        Config(**base, attack="backdoor", defense="median", num_malicious=1),
        Config(**base, attack="backdoor", defense="trimmed_mean", num_malicious=1),
        Config(**base, attack="backdoor", defense="krum", num_malicious=1, f_byzantine=1),
    ]


def iid_vs_noniid_sweep(out_dir: str, rounds: int, seed: int) -> list:
    """Compare IID vs non-IID under backdoor + FedAvg and backdoor + Median."""
    base = get_base_cfg(rounds=rounds, seed=seed, out_dir=out_dir)
    configs = [
        Config(**base, attack="backdoor", defense="fedavg", num_malicious=1, iid=True),
        Config(**base, attack="backdoor", defense="fedavg", num_malicious=1, iid=False),
        Config(**base, attack="backdoor", defense="median", num_malicious=1, iid=True),
        Config(**base, attack="backdoor", defense="median", num_malicious=1, iid=False),
    ]
    return configs


def full_sensitivity_sweep(out_dir: str, rounds: int, seed: int) -> list:
    """Combined: paper_table + poison_ratio (subset) + num_malicious (1,2) + trim ratios."""
    configs = []
    configs.extend(paper_table_sweep(out_dir, rounds, seed))
    configs.extend(poison_ratio_sweep(out_dir, rounds, seed))
    configs.extend(num_malicious_sweep(out_dir, rounds, seed))
    configs.extend(trim_ratio_sweep(out_dir, rounds, seed))
    return configs


def run_sweep(configs: list, save_per_run: bool = False, quiet: bool = True) -> pd.DataFrame:
    """Run all configs and return a summary DataFrame (one row per config)."""
    rows = []
    for i, cfg in enumerate(configs):
        print(f"[{i+1}/{len(configs)}] attack={cfg.attack} defense={cfg.defense} "
              f"num_malicious={cfg.num_malicious} poison_frac={cfg.poison_frac} "
              f"trim_ratio={cfg.trim_ratio} ...")
        df, run_name = run_one(cfg, save_csv_plot=save_per_run, quiet=quiet)
        last = df.iloc[-1]
        rows.append({
            "run_name": run_name,
            "attack": cfg.attack,
            "defense": cfg.defense,
            "num_malicious": cfg.num_malicious,
            "poison_frac": cfg.poison_frac,
            "trim_ratio": cfg.trim_ratio if cfg.defense == "trimmed_mean" else None,
            "f_byzantine": cfg.f_byzantine if cfg.defense == "krum" else None,
            "iid": cfg.iid,
            "final_clean_acc": last["clean_acc"],
            "final_asr": last["asr"],
            "rounds": cfg.rounds,
            "seed": cfg.seed,
        })
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description="Run batch FL experiments (sweeps).")
    p.add_argument("--sweep",
                   choices=["paper_table", "poison_ratio", "num_malicious", "trim_ratio", "defenses", "iid_vs_noniid", "full"],
                   default="paper_table", help="Which set of experiments to run")
    p.add_argument("--out_dir", default="results", help="Output directory for summary and optional per-run files")
    p.add_argument("--rounds", type=int, default=20, help="Communication rounds per run")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--save_per_run", action="store_true", help="Save CSV and plot for each run (default: summary only)")
    p.add_argument("--verbose", action="store_true", help="Print per-round metrics for each run")
    args = p.parse_args()

    out_dir = args.out_dir
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "tables").mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "figures").mkdir(parents=True, exist_ok=True)

    sweep_builders = {
        "paper_table": paper_table_sweep,
        "poison_ratio": poison_ratio_sweep,
        "num_malicious": num_malicious_sweep,
        "trim_ratio": trim_ratio_sweep,
        "defenses": defenses_sweep,
        "iid_vs_noniid": iid_vs_noniid_sweep,
        "full": full_sensitivity_sweep,
    }
    configs = sweep_builders[args.sweep](out_dir, args.rounds, args.seed)
    print(f"Running {len(configs)} experiments (sweep={args.sweep}) ...")

    summary = run_sweep(configs, save_per_run=args.save_per_run, quiet=not args.verbose)
    summary_path = Path(out_dir) / "tables" / f"summary_{args.sweep}.csv"
    summary.to_csv(summary_path, index=False)
    print(f"\nSummary saved to {summary_path}")

    # Pretty-print key columns
    cols = ["attack", "defense", "num_malicious", "poison_frac", "final_clean_acc", "final_asr"]
    if "iid" in summary.columns and summary["iid"].nunique() > 1:
        cols.insert(cols.index("final_clean_acc"), "iid")
    if "trim_ratio" in summary.columns and summary["trim_ratio"].notna().any():
        cols.insert(cols.index("defense") + 1, "trim_ratio")
    disp = summary[[c for c in cols if c in summary.columns]].copy()
    if "final_clean_acc" in disp.columns:
        disp["final_clean_acc"] = disp["final_clean_acc"].map(lambda x: f"{x:.2%}")
    if "final_asr" in disp.columns:
        disp["final_asr"] = disp["final_asr"].map(lambda x: f"{x:.2%}")
    print("\n" + disp.to_string(index=False))


if __name__ == "__main__":
    main()
