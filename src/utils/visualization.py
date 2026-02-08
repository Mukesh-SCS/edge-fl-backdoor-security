from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def save_plot(csv_path: str, fig_path: str):
    df = pd.read_csv(csv_path)
    plt.figure(figsize=(8,4))
    plt.plot(df["round"], df["clean_acc"], label="Clean Accuracy")
    plt.plot(df["round"], df["asr"], label="Attack Success Rate (ASR)")
    plt.xlabel("Round")
    plt.ylabel("Metric")
    plt.ylim(0, 1.0)
    plt.grid(True, alpha=0.3)
    plt.legend()
    Path(fig_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=200)
    plt.close()
