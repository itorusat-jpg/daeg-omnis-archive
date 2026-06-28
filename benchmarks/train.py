"""
benchmarks/train.py
STAGE 1 — MNIST Benchmark
Compares: SGD | Adam | AdamW | DAEG OMNIS
Fixed: epochs=30, batch_size=128, seed=42

DAEG integration pattern (preserved from main.py):
  1. Standard backward pass populates param.grad
  2. daeg.modulate_gradient() pre-processes each grad
  3. param.grad.copy_(modulated) overwrites in-place
  4. optimizer.step() applies the modulated grad
"""
import sys
import os

# ── Path fix (as specified by Architect) ───────────────────────────────────────
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir    = os.path.dirname(current_dir)
if root_dir not in sys.path:
    sys.path.append(root_dir)
# ───────────────────────────────────────────────────────────────────────────────

import csv
import time
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from benchmarks.models   import MLP
from benchmarks.datasets import get_mnist_loaders
from benchmarks.metrics  import EpochMetrics, compute_grad_norm, evaluate
from daeg.core           import DAEGOptimizer


# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ── DAEG canonical config (mirrors default_config.yaml) ────────────────────────
DAEG_CONFIG = {
    'meta_regulator': {'phi': 1.61803398875, 'delta_max': 1.0, 'eta': 0.5},
    'model_params':   {'vanishing_threshold': 1e-6, 'mu': 0.9,
                       'lambda_conf': 0.7, 'base_lr': 0.001},
    'rubber_params':  {'beta': 0.95, 'lambda_rubber': 1.0},
    'phi_pi_params':  {'T_p': 100.0},
    'states':         {'theta_pride': 0.8, 'theta_fool': 0.3, 'epsilon_loss': 0.01},
    'memory_system':  {'m_0': 0.1, 'tau_m': 100, 'xi': 0.3, 't_0': 1.0},
}


# ── Training loop ──────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, device,
                    daeg=None, epoch_idx=0, total_epochs=30):
    """
    One full training epoch.
    If daeg is not None, applies DAEG gradient modulation after backward().
    Returns EpochMetrics summary dict.
    """
    model.train()
    em = EpochMetrics()
    n_batches = len(loader)

    for batch_idx, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()

        out  = model(x)
        loss = criterion(out, y)
        loss.backward()

        # ── DAEG gradient modulation (preserves original pipeline from core.py) ──
        if daeg is not None:
            with torch.no_grad():
                probs   = torch.softmax(out.detach(), dim=-1)
                mean_p  = torch.mean(probs, dim=0)
                # rhythm: global progress [0,1] over the full training run
                global_step = epoch_idx * n_batches + batch_idx
                total_steps = total_epochs * n_batches
                rhythm      = (global_step + 1) / total_steps

                for param in model.parameters():
                    if param.grad is not None:
                        mod_grad = daeg.modulate_gradient(
                            param.grad, mean_p, loss.item(), rhythm, id(param)
                        )
                        param.grad.copy_(mod_grad)
        # ─────────────────────────────────────────────────────────────────────────

        grad_norm = compute_grad_norm(model)
        optimizer.step()

        n_correct = out.detach().argmax(1).eq(y).sum().item()
        em.update(loss.item(), grad_norm, n_correct, y.size(0))

    return em.summary()


# ── Single optimizer experiment ────────────────────────────────────────────────
def run_experiment(optimizer_name, train_loader, test_loader,
                   epochs=30, device='cpu'):
    """
    Train MLP on MNIST with one optimizer.
    Returns list of per-epoch result dicts.
    """
    set_seed()                             # same init for every optimizer
    model     = MLP().to(device)
    criterion = nn.CrossEntropyLoss()
    daeg      = None

    if optimizer_name == 'SGD':
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    elif optimizer_name == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr=0.001)
    elif optimizer_name == 'AdamW':
        optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    elif optimizer_name == 'DAEG':
        # DAEG uses SGD as the underlying step rule; modulation is pre-applied
        optimizer = optim.SGD(model.parameters(), lr=DAEG_CONFIG['model_params']['base_lr'])
        daeg      = DAEGOptimizer(DAEG_CONFIG)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    results = []
    print(f"\n{'='*60}")
    print(f"  Optimizer: {optimizer_name}  |  Epochs: {epochs}  |  Device: {device}")
    print(f"{'='*60}")

    for epoch in range(epochs):
        train_stats = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
            daeg=daeg, epoch_idx=epoch, total_epochs=epochs
        )
        test_stats = evaluate(model, test_loader, criterion, device)

        # DAEG state tracking
        daeg_state = daeg.state_manager.current_state if daeg else 'N/A'

        row = {
            'optimizer':      optimizer_name,
            'epoch':          epoch + 1,
            'train_loss':     train_stats['train_loss'],
            'train_acc':      train_stats['train_acc'],
            'test_loss':      test_stats['test_loss'],
            'test_acc':       test_stats['test_acc'],
            'grad_norm_mean': train_stats['grad_norm_mean'],
            'grad_norm_std':  train_stats['grad_norm_std'],
            'loss_spikes':    train_stats['loss_spikes'],
            'epoch_time_s':   train_stats['epoch_time_s'],
            'daeg_state':     daeg_state,
        }
        results.append(row)

        print(
            f"  Epoch {epoch+1:02d}/{epochs} | "
            f"Train Loss: {row['train_loss']:.4f} | "
            f"Test Acc: {row['test_acc']:.4f} | "
            f"Grad‖: {row['grad_norm_mean']:.4f}±{row['grad_norm_std']:.4f} | "
            f"Spikes: {row['loss_spikes']:2d} | "
            f"State: {daeg_state}"
        )

    return results


# ── CSV writer ─────────────────────────────────────────────────────────────────
def save_results(all_results, path):
    if not all_results:
        return
    fieldnames = list(all_results[0].keys())
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\n✅ Results saved → {path}")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    EPOCHS     = 30
    BATCH_SIZE = 128
    DEVICE     = 'cuda' if torch.cuda.is_available() else 'cpu'
    OUT_PATH   = os.path.join(current_dir, 'results', 'mnist_results.csv')

    print("DAEG OMNIS — STAGE 1: MNIST Benchmark")
    print(f"Device: {DEVICE} | Epochs: {EPOCHS} | Batch: {BATCH_SIZE} | Seed: {SEED}")

    train_loader, test_loader = get_mnist_loaders(batch_size=BATCH_SIZE)

    all_results = []
    for opt_name in ['SGD', 'Adam', 'AdamW', 'DAEG']:
        results = run_experiment(opt_name, train_loader, test_loader,
                                 epochs=EPOCHS, device=DEVICE)
        all_results.extend(results)

    save_results(all_results, OUT_PATH)

    # ── Quick summary table ────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  FINAL RESULTS SUMMARY (Epoch 30)")
    print("="*60)
    print(f"  {'Optimizer':<10} {'Test Acc':>10} {'Test Loss':>10} {'Grad‖ Mean':>12} {'Spikes Total':>13}")
    print("-"*60)

    from collections import defaultdict
    grouped = defaultdict(list)
    for r in all_results:
        grouped[r['optimizer']].append(r)

    for opt in ['SGD', 'Adam', 'AdamW', 'DAEG']:
        rows = grouped[opt]
        last = rows[-1]
        total_spikes = sum(r['loss_spikes'] for r in rows)
        print(
            f"  {opt:<10} {last['test_acc']:>10.4f} {last['test_loss']:>10.4f} "
            f"{last['grad_norm_mean']:>12.4f} {total_spikes:>13d}"
        )
    print("="*60)


if __name__ == '__main__':
    main()
