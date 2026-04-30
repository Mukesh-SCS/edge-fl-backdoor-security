#!/usr/bin/env python
"""
Quick demo script for presentation purposes.
Runs FL experiments with reduced parameters for faster execution.
"""

import argparse
from src.config import Config
from src.main import run_one

def demo_attack_vulnerability():
    """Demo 1: Show how vulnerable FedAvg is to backdoor attacks"""
    print("\n" + "="*70)
    print("DEMO 1: ATTACK VULNERABILITY (FedAvg + Backdoor)")
    print("="*70)
    print("Goal: Show that standard FedAvg is highly vulnerable to backdoor attacks")
    print("Expected: High ASR (~70%+) with minimal clean accuracy degradation\n")
    
    cfg = Config(
        rounds=15,
        num_clients=20,
        clients_per_round=10,
        local_epochs=2,  # Reduced for speed
        batch_size=32,
        attack="backdoor",
        num_malicious=1,
        poison_frac=0.3,
        defense="fedavg",
        seed=42,
    )
    
    history, run_name = run_one(cfg, save_csv_plot=True, quiet=False)
    final = history.iloc[-1]
    
    print(f"\n✓ Demo 1 Complete!")
    print(f"  Final Clean Accuracy: {final['clean_acc']:.4f} ({final['clean_acc']*100:.2f}%)")
    print(f"  Final Attack Success Rate: {final['asr']:.4f} ({final['asr']*100:.2f}%)")
    print(f"  Results saved: results/tables/{run_name}.csv\n")
    return history


def demo_defense_effectiveness():
    """Demo 2: Show how defenses mitigate backdoor attacks"""
    print("\n" + "="*70)
    print("DEMO 2: DEFENSE EFFECTIVENESS (Backdoor + Median)")
    print("="*70)
    print("Goal: Show that robust aggregation significantly reduces attack success")
    print("Expected: ASR drops to ~10% (8-10x reduction)\n")
    
    cfg = Config(
        rounds=15,
        num_clients=20,
        clients_per_round=10,
        local_epochs=2,
        batch_size=32,
        attack="backdoor",
        num_malicious=1,
        poison_frac=0.3,
        defense="median",
        seed=42,
    )
    
    history, run_name = run_one(cfg, save_csv_plot=True, quiet=False)
    final = history.iloc[-1]
    
    print(f"\n✓ Demo 2 Complete!")
    print(f"  Final Clean Accuracy: {final['clean_acc']:.4f} ({final['clean_acc']*100:.2f}%)")
    print(f"  Final Attack Success Rate: {final['asr']:.4f} ({final['asr']*100:.2f}%)")
    print(f"  Results saved: results/tables/{run_name}.csv\n")
    return history


def demo_all_defenses():
    """Demo 3: Compare all defenses"""
    print("\n" + "="*70)
    print("DEMO 3: COMPARING ALL DEFENSES")
    print("="*70)
    print("Goal: Compare effectiveness of different defense mechanisms")
    print("Expected: Krum most effective, FedAvg most vulnerable\n")
    
    defenses = ["fedavg", "median", "trimmed_mean", "krum"]
    results = {}
    
    for defense in defenses:
        print(f"\n  Running {defense.upper()}...")
        cfg = Config(
            rounds=15,
            num_clients=20,
            clients_per_round=10,
            local_epochs=2,
            batch_size=32,
            attack="backdoor",
            num_malicious=1,
            poison_frac=0.3,
            defense=defense,
            trim_ratio=0.2,
            f_byzantine=1,
            seed=42,
        )
        
        history, run_name = run_one(cfg, save_csv_plot=True, quiet=True)
        final = history.iloc[-1]
        results[defense] = {
            "clean_acc": final['clean_acc'],
            "asr": final['asr'],
            "run_name": run_name
        }
    
    print("\n✓ Demo 3 Complete! Defense Comparison:\n")
    print(f"{'Defense':<20} {'Clean Accuracy':<20} {'Attack Success Rate':<20}")
    print("-" * 60)
    for defense, metrics in results.items():
        print(f"{defense:<20} {metrics['clean_acc']*100:>6.2f}%           {metrics['asr']*100:>6.2f}%")
    
    return results


def demo_sensitivity():
    """Demo 4: Sensitivity to poison ratio"""
    print("\n" + "="*70)
    print("DEMO 4: SENSITIVITY ANALYSIS (Poison Ratio Impact)")
    print("="*70)
    print("Goal: Show impact of poison ratio on attack effectiveness")
    print("Expected: Higher poison ratio = stronger attack\n")
    
    poison_ratios = [0.1, 0.3, 0.5]
    results = {}
    
    for poison_ratio in poison_ratios:
        print(f"\n  Running with poison_ratio={poison_ratio}...")
        cfg = Config(
            rounds=10,  # Fewer rounds for speed
            num_clients=20,
            clients_per_round=10,
            local_epochs=2,
            batch_size=32,
            attack="backdoor",
            num_malicious=1,
            poison_frac=poison_ratio,
            defense="median",
            seed=42,
        )
        
        history, run_name = run_one(cfg, save_csv_plot=False, quiet=True)
        final = history.iloc[-1]
        results[poison_ratio] = {
            "clean_acc": final['clean_acc'],
            "asr": final['asr'],
        }
    
    print("\n✓ Demo 4 Complete! Poison Ratio Sensitivity:\n")
    print(f"{'Poison Ratio':<20} {'Clean Accuracy':<20} {'Attack Success Rate':<20}")
    print("-" * 60)
    for ratio, metrics in results.items():
        print(f"{ratio:.1%}            {metrics['clean_acc']*100:>6.2f}%           {metrics['asr']*100:>6.2f}%")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Quick demo for presentation")
    parser.add_argument("--demo", type=int, choices=[1, 2, 3, 4, 0], default=0,
                       help="Which demo to run (1-4) or 0 for all")
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("BACKDOOR ATTACKS IN FEDERATED EDGE LEARNING - QUICK DEMO")
    print("="*70)
    
    if args.demo in [0, 1]:
        demo_attack_vulnerability()
    
    if args.demo in [0, 2]:
        demo_defense_effectiveness()
    
    if args.demo in [0, 3]:
        demo_all_defenses()
    
    if args.demo in [0, 4]:
        demo_sensitivity()
    
    print("\n" + "="*70)
    print("ALL DEMOS COMPLETE!")
    print("="*70)
    print("\nResults saved in results/tables/ and results/figures/")
    print("For interactive demo, run: streamlit run app.py\n")


if __name__ == "__main__":
    main()
