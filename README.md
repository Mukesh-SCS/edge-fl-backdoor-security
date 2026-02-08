# Backdoor Attacks in Federated Edge Learning (Edge AI Security)

This repository implements a **federated learning** simulation for **Edge AI** and studies a realistic security threat:
**backdoor (model poisoning) attacks** from malicious edge clients. It also evaluates **lightweight defenses**
that are suitable for **resource-constrained edge environments**.

## Why this matters (Security in Edge AI)
Edge AI systems often rely on **federated learning** to train models across many edge devices without sending raw data.
However, edge clients may be **untrusted**, compromised, or malicious. A backdoor attacker can inject a hidden behavior
into the global model while keeping clean accuracy high—making detection difficult.

---

## Features
- Federated Learning baseline: **FedAvg**
- Backdoor attack: **trigger injection + target label**
- Defenses (server-side aggregation):
  - **Median**
  - **Trimmed Mean**
  - **Krum** (Byzantine-robust)
- Metrics:
  - **Clean accuracy**
  - **Attack Success Rate (ASR)** on triggered test inputs
- Outputs:
  - CSV logs in `results/tables/`
  - Plots in `results/figures/`

---

## Repository Structure

```bash
edge-fl-backdoor-security/
│
├── README.md
├── requirements.txt
├── LICENSE
│
├── data/
│   └── README.md
│
├── src/
│   ├── main.py
│   ├── config.py
│   │
│   ├── datasets/
│   │   └── mnist.py
│   │
│   ├── models/
│   │   └── cnn.py
│   │
│   ├── clients/
│   │   └── client.py
│   │
│   ├── server/
│   │   └── aggregator.py
│   │
│   ├── attacks/
│   │   └── backdoor.py
│   │
│   ├── defenses/
│   │   ├── fedavg.py
│   │   ├── median.py
│   │   ├── trimmed_mean.py
│   │   └── krum.py
│   │
│   ├── utils/
│   │   ├── metrics.py
│   │   └── visualization.py
│
├── experiments/
│   ├── run_fedavg.sh
│   ├── run_backdoor.sh
│   └── run_defense.sh
│
├── results/
│   ├── figures/
│   └── tables/
│
└── paper/
    ├── ieee_project.tex
    └── references.bib
```

## Setup
```bash
cd edge-fl-backdoor-security
python -m venv .venv
source .venv/bin/activate   # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
```
--- 

## Running Experiments


**Important:** To avoid import errors, run the main script as a module from the project root:

```bash
python -m src.main --attack backdoor --defense median
```

For example:

```bash
python -m src.main --attack none --defense fedavg --rounds 20
```



## Quick Start

**Note:** Always run from the project root using the module syntax to avoid import errors:

```bash
python -m src.main --defense fedavg --attack none
```

1) Clean FL training (FedAvg, no attack)
```bash
python -m src.main --defense fedavg --attack none
```

2) Backdoor attack (FedAvg, with malicious client)
```bash
python -m src.main --defense fedavg --attack backdoor --num_malicious 1
```

3) Backdoor + defenses
```bash
python -m src.main --attack backdoor --num_malicious 1 --defense median
python -m src.main --attack backdoor --num_malicious 1 --defense trimmed_mean --trim_ratio 0.2
python -m src.main --attack backdoor --num_malicious 1 --defense krum --f_byzantine 1
```

Key Arguments

--rounds: communication rounds (default 20)

--num_clients: total clients (default 20)

--clients_per_round: sampled clients each round (default 10)

--num_malicious: number of malicious clients (default 1)

--attack: none or backdoor

--defense: fedavg, median, trimmed_mean, krum

--trigger_size: size of square trigger (default 4)

--trigger_value: pixel intensity for trigger (default 1.0)

--target_label: attacker’s target class (default 0)

--poison_frac: fraction of attacker’s local batch poisoned (default 0.3)

--trim_ratio: trimmed mean ratio (default 0.2)

--f_byzantine: Krum parameter (# Byzantines tolerated)

Outputs

After each run:

results/tables/<run_name>.csv includes per-round metrics

results/figures/<run_name>.png plots Clean Acc and ASR over rounds

Experiment Methodology (for your paper)

Threat model: one or more malicious edge clients injecting backdoor updates

Attack goal: high clean accuracy + high ASR on triggered inputs

Defenses: server-side robust aggregation with minimal added overhead

Notes / Limitations

This is a controlled simulation. You can extend it to:

multiple colluding attackers

adaptive attacks

non-IID client data

edge constraints (latency/energy proxies)

Citation

If you use this repo for your course project, cite:

Bagdasaryan et al., How To Backdoor Federated Learning, AISTATS 2020

Blanchard et al., Byzantine-Tolerant SGD, NeurIPS 2017 (Krum)

Gu et al., BadNets, IEEE S&P 2017