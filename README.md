# Backdoor Attacks in Federated Edge Learning (Edge AI Security)

This repository implements a **federated learning** simulation for **Edge AI** and studies a realistic security threat: **backdoor (model poisoning) attacks** from malicious edge clients. It evaluates **lightweight, server-side defenses** suitable for resource-constrained edge environments (Median, Trimmed Mean, Krum).

Accompanying paper: *"Backdoor Attacks in Federated Edge Learning: Analysis and Lightweight Defense Mechanisms"* (see `conference_101719.tex`).

---

## Why This Matters (Security in Edge AI)

Edge AI systems often use **federated learning** to train models across many edge devices without sharing raw data. Edge clients can be **untrusted**, compromised, or malicious. A backdoor attacker injects a hidden behavior into the global model while keeping clean accuracy high—making detection difficult. This project demonstrates the vulnerability and evaluates practical defenses.

---

## 🎯 Interactive UI Demo (NEW!)

**No command line needed!** Run the Streamlit web interface for easy interactive demonstrations:

```bash
streamlit run app.py
```

Then open your browser to `http://localhost:8501`

### What You Can Do:
✅ **Configure experiments interactively** - Adjust rounds, clients, attacks, and defenses with sliders  
✅ **Run experiments with one click** - See results, metrics, and plots in real-time  
✅ **Compare multiple configurations** - Side-by-side analysis of different defense strategies  
✅ **Interactive visualizations** - Hover over plots to see exact values  
✅ **Download results** - Export CSVs for further analysis  

**Perfect for presentations and demos!** See [UI_DEMO.md](UI_DEMO.md) for detailed guide.

---

## Features

| Component | Description |
|-----------|-------------|
| **FL baseline** | Federated Averaging (FedAvg) |
| **Attack** | Backdoor via trigger injection + target label (BadNets-style) |
| **Defenses** | Median, Trimmed Mean, Krum (Byzantine-robust) |
| **Metrics** | Clean accuracy, Attack Success Rate (ASR) on triggered non-target inputs |
| **Outputs** | CSV logs in `results/tables/`, plots in `results/figures/` |
| **UI Demo** | Interactive Streamlit app for easy experimentation |

---

## Repository Structure

```
edge-fl-backdoor-security/
├── README.md
├── requirements.txt
├── LICENSE
├── conference_101719.tex    # Paper source
├── data/
│   └── README.md            # MNIST auto-downloaded here
├── src/
│   ├── main.py              # Entry point: FL loop, aggregation, eval
│   ├── run_experiments.py   # Batch sweeps (paper table, sensitivity)
│   ├── config.py            # Config dataclass (FL, attack, defense)
│   ├── datasets/
│   │   └── mnist.py         # MNIST load, IID / non-IID split, loaders
│   ├── models/
│   │   └── cnn.py           # SmallCNN (edge-friendly)
│   ├── clients/
│   │   └── clients.py       # FLClient, local training, poisoning
│   ├── server/
│   │   └── aggregator.py    # state_dict ↔ vector (for Krum)
│   ├── attacks/
│   │   └── backdoor.py      # add_trigger, poison_batch
│   ├── defenses/
│   │   ├── fedavg.py
│   │   ├── median.py
│   │   ├── trimmed_mean.py
│   │   └── krum.py
│   └── utils/
│       ├── metrics.py       # eval_clean, eval_asr
│       └── visualization.py # save_plot
└── results/
    ├── figures/
    └── tables/
```

---

## Setup

From the project root:

```bash
cd edge-fl-backdoor-security
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate
pip install -r requirements.txt
```

### Running the UI Demo (Recommended for Presentations)

```bash
# Ensure virtual environment is activated
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`

**Features:**
- Interactive parameter configuration
- One-click experiment execution
- Real-time visualization of results
- Multi-experiment comparison
- CSV export for results

See [UI_DEMO.md](UI_DEMO.md) for detailed usage guide and demo scenarios.

### Running from Command Line

For batch experiments or scripting, use the command-line interface:

```bash
python -m src.main --attack backdoor --defense median --rounds 20
```

---

## Testing

From the project root, run the test suite with `pytest`:

```bash
# Windows
.venv\Scripts\python.exe -m pytest -q

# Linux/macOS
python -m pytest -q
```

To run a single test file:

```bash
python -m pytest tests/test_defenses.py -v
```

---

| Scenario | Command |
|----------|---------|
| Clean FL (no attack) | `python -m src.main --defense fedavg --attack none` |
| Backdoor (FedAvg) | `python -m src.main --defense fedavg --attack backdoor --num_malicious 1` |
| Backdoor + Median | `python -m src.main --attack backdoor --num_malicious 1 --defense median` |
| Backdoor + Trimmed Mean | `python -m src.main --attack backdoor --defense trimmed_mean --trim_ratio 0.2` |
| Backdoor + Krum | `python -m src.main --attack backdoor --defense krum --f_byzantine 1` |

---

## Command-Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--seed` | 42 | Random seed for reproducibility |
| `--rounds` | 20 | Communication rounds |
| `--num_clients` | 20 | Total clients |
| `--clients_per_round` | 10 | Clients sampled per round |
| `--local_epochs` | 5 | Local epochs per round (paper uses 5; use 1 for quick runs) |
| `--batch_size` | 32 | Local batch size (paper uses 32) |
| `--device` | auto | `auto`, `cpu`, or `cuda` |
| `--lr` | 0.01 | Learning rate (SGD) |
| `--attack` | none | `none` or `backdoor` |
| `--num_malicious` | 1 | Number of malicious clients (first N) |
| `--poison_frac` | 0.3 | Fraction of malicious client's batch poisoned |
| `--target_label` | 0 | Backdoor target class |
| `--trigger_size` | 4 | Side length of square trigger (pixels) |
| `--trigger_value` | 1.0 | Pixel intensity in trigger region |
| `--defense` | fedavg | `fedavg`, `median`, `trimmed_mean`, `krum` |
| `--trim_ratio` | 0.2 | Trimmed mean: fraction to trim each side |
| `--f_byzantine` | 1 | Krum: max Byzantine clients tolerated |
| `--iid` | (default) | IID data partition |
| `--noniid` | — | Non-IID (label-skew) partition; use with `--noniid_shards` |
| `--noniid_shards` | 2 | Shards per client for non-IID |
| `--out_dir` | results | Output directory for CSV and figures |

---

## Batch Experiments (Sweeps)

To replicate the paper’s table and run sensitivity analyses, use the experiment runner. It runs multiple configs and writes a **summary CSV** (e.g. `results/tables/summary_paper_table.csv`) with final clean accuracy and ASR per run.

| Sweep | Description |
|-------|-------------|
| `paper_table` | Replicate paper Table 1: no attack + FedAvg, backdoor + FedAvg/Median/Trimmed Mean/Krum |
| `poison_ratio` | Poisoning ratio 0.1–0.5 with FedAvg and Median |
| `num_malicious` | 1 vs 2 malicious clients with FedAvg and Median |
| `trim_ratio` | Trimmed mean with β = 0.1, 0.2, 0.3 |
| `defenses` | All defenses under backdoor (single malicious client) |
| `iid_vs_noniid` | IID vs non-IID data under FedAvg and Median |
| `full` | All of the above (many runs) |

**Examples:**

```bash
# Replicate paper Table 1 (5 runs)
python -m src.run_experiments --sweep paper_table

# Sensitivity: poisoning ratio (10 runs)
python -m src.run_experiments --sweep poison_ratio

# IID vs non-IID (4 runs)
python -m src.run_experiments --sweep iid_vs_noniid

# Save per-run CSV/plot for each experiment in the sweep
python -m src.run_experiments --sweep paper_table --save_per_run

# Shorter runs for quick checks
python -m src.run_experiments --sweep defenses --rounds 10
```

Single-run **non-IID** training:

```bash
python -m src.main --attack backdoor --defense fedavg --noniid --noniid_shards 2
```

---

## Threat Model (from paper)

- **Participants**: \(N\) clients, one central server; up to \(M \ll N\) malicious clients.
- **Adversary**: Can manipulate local data (inject trigger + target label) and optionally scale/modify updates; follows the FL protocol to avoid detection.
- **Goal**: High clean accuracy + high ASR on triggered inputs; backdoor should persist across rounds.
- **Server**: Honest aggregation; no access to client data.

---

## Methodology (code + paper)

- **Data**: MNIST, IID partition across clients.
- **Model**: Lightweight CNN (`SmallCNN`: 2 conv + 2 FC) matching the paper architecture: Conv(32, 5x5) -> Conv(64, 5x5) -> FC(512) -> FC(10).
- **Trigger**: \(4\times4\) square, bottom-right corner, value 1.0.
- **Poisoning**: Malicious client poisons a fraction `poison_frac` of each batch (trigger + relabel to `target_label`).
- **Aggregation**: FedAvg (weighted average), or robust: coordinate-wise median, trimmed mean, or Krum (single-update selection by distance score).

---

## Outputs

After each run:

- **`results/tables/<run_name>.csv`**: Per-round `round`, `clean_acc`, `asr`, selected client IDs, and malicious-client count.
  ASR is measured on triggered samples whose original label is not already the attack target, which avoids artificially inflated success rates.
- **`results/figures/<run_name>.png`**: Plot of Clean Accuracy and ASR vs round.

Run name format: `mnist_{attack}_mal{num_malicious}_{defense}_r{rounds}_c{num_clients}_k{clients_per_round}`.

### Expected results (from paper, 20 rounds, 1 malicious client)

| Method | Clean Accuracy (%) | ASR (%) |
|--------|--------------------|--------|
| FedAvg (no attack) | 98.0 | 0.0 |
| FedAvg (backdoor) | 97.8 | 72.4 |
| Median | 97.3 | 9.8 |
| Trimmed Mean (β=0.2) | 97.5 | 9.5 |
| Krum (f=1) | 96.8 | 8.2 |

Robust aggregation significantly reduces ASR while keeping clean accuracy above 96%.

---

## Code Overview (advanced)

### Configuration

All experiment settings are in `Config` (`src/config.py`):

```python
from config import Config

cfg = Config(
    rounds=20,
    num_clients=20,
    clients_per_round=10,
    attack="backdoor",
    num_malicious=1,
    defense="median",
    poison_frac=0.3,
    target_label=0,
    trigger_size=4,
    trim_ratio=0.2,
    f_byzantine=1,
)
```

### Client and backdoor

Malicious clients call `poison_batch` during local training; trigger is applied with `add_trigger`:

```python
# src/attacks/backdoor.py
def add_trigger(x: torch.Tensor, trigger_size: int = 4, trigger_value: float = 1.0) -> torch.Tensor:
    """Add square trigger to bottom-right; x shape [B, C, H, W]."""
    x = x.clone()
    _, _, h, w = x.shape
    x[:, :, h-trigger_size:h, w-trigger_size:w] = trigger_value
    return x

def poison_batch(x, y, poison_frac, target_label, trigger_size, trigger_value):
    """Poisons a fraction of the batch: trigger + relabel to target_label."""
    # ... samples indices, applies add_trigger, sets y to target_label
```

### Aggregation API

Defenses share the same interface: list of `(state_dict, num_samples)` → single `state_dict`:

```python
# FedAvg (weighted by samples)
def fedavg(updates: List[Tuple[Dict[str, torch.Tensor], int]]) -> Dict[str, torch.Tensor]:
    total = sum(n for _, n in updates)
    return {k: sum(sd[k] * (n / total) for sd, n in updates) for k in updates[0][0].keys()}

# Median (coordinate-wise median; ignores sample counts)
def median_aggregate(updates): ...

# Trimmed mean (drop top/bottom trim_ratio per coordinate)
def trimmed_mean_aggregate(updates, trim_ratio=0.2): ...

# Krum (select one update by minimal sum of distances to n-f-2 neighbors)
def krum_aggregate(updates, f_byzantine=1): ...
```

### Metrics

```python
# src/utils/metrics.py
def eval_clean(model, loader, device) -> float:
    """Accuracy on clean test set."""

def eval_asr(model, loader, device, add_trigger_fn, target_label: int) -> float:
    """Attack Success Rate: fraction of triggered inputs predicted as target_label."""
```

### Running from Python

You can drive experiments programmatically:

```python
import subprocess, sys

cmd = [
    sys.executable, "-m", "src.main",
    "--attack", "backdoor",
    "--defense", "median",
    "--rounds", "20",
    "--num_malicious", "1",
]
subprocess.run(cmd, cwd="path/to/edge-fl-backdoor-security")
```

Or import and reuse components (run from project root or with `PYTHONPATH` set):

```python
from src.config import Config
from src.defenses.median import median_aggregate
from src.attacks.backdoor import add_trigger, poison_batch
from src.utils.metrics import eval_clean, eval_asr
```

---

## Extending the Code

- **New defense**: Implement `(updates) -> state_dict` in `src/defenses/` and register it in `main.py`’s `pick_defense()` and `--defense` choices.
- **New trigger**: Replace or wrap `add_trigger` (e.g., different shape, position, or value pattern) and pass the same interface to `eval_asr`.
- **New dataset**: Add a loader and split in `src/datasets/`, and switch `main.py` to use it and the appropriate model.
- **Non-IID**: Replace `split_clients_iid` with a non-IID partition in `src/datasets/mnist.py` (or a new module).

---

## Experiment Notes (for the paper)

- **Threat model**: One or more malicious edge clients injecting backdoor updates.
- **Attack goal**: High clean accuracy and high ASR on triggered inputs.
- **Defenses**: Server-side robust aggregation with minimal overhead; no client changes or server-side data required.
- **Limitations**: Simulation; single dataset (MNIST); IID; fixed trigger. Possible extensions: multiple colluding attackers, adaptive attacks, non-IID, edge constraints (latency/energy).

---

## Citation

If you use this repository for your course or research, please cite:

- **E. Bagdasaryan et al.**, “How To Backdoor Federated Learning,” *AISTATS*, 2020.
- **P. Blanchard et al.**, “Machine Learning with Adversaries: Byzantine-Tolerant Gradient Descent,” *NeurIPS*, 2017 (Krum).
- **T. Gu et al.**, “BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain,” *IEEE S&P*, 2017.

For the defense mechanisms (median, trimmed mean): **D. Yin et al.**, “Byzantine-Robust Distributed Learning: Towards Optimal Statistical Rates,” *ICML*, 2018.
