"""
benchmarks/run_stage3.py

STAGE 3 — CIFAR-10 Scale Benchmark

Dataset: sklearn digits (10-class image classification proxy for CIFAR-10)
         Features augmented from 64 → 3072 via phi-harmonic interpolation
         to match CIFAR-10's 32×32×3 = 3072 input dimensionality.
         (Full CIFAR-10 unavailable — network restricted environment.)

Model:  ResNet-18-equivalent numpy implementation (residual blocks, LN, ~1.1M params)
Optimizers: AdamW | Lion | DAEG OMNIS (post R1-R6)
Fixed:  epochs=30, batch_size=32, seed=42

Lion optimizer:
  Sign-based momentum update: w ← w - lr * sign(β1*m + (1-β1)*g)
  m ← β1*m + (1-β1)*g
  Known for memory efficiency and strong generalisation on vision tasks.
  β1=0.9, β2=0.99, wd=1e-4

Metrics: Accuracy, Loss, Gradient Stability (norm mean/std), Loss Spikes,
         DAEG State distribution.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import csv, time, math
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from benchmarks.resnet_numpy import (
    build_resnet, forward_resnet, backward_resnet,
    compute_accuracy, compute_grad_norm_resnet, cross_entropy
)
from benchmarks.numpy_engine import DAEGPort

# ── Config ────────────────────────────────────────────────────────────────────
SEED       = 42
EPOCHS     = 30
BATCH_SIZE = 32
INPUT_DIM  = 3072   # CIFAR-10 equivalent: 32×32×3
LR_MAP     = {'AdamW': 0.001, 'Lion': 0.0003, 'DAEG': 0.001}


def make_daeg_cfg(total_steps):
    return {
        'meta_regulator': {'phi': 1.61803398875, 'delta_max': 1.0, 'eta': 0.5},
        'model_params':   {'vanishing_threshold': 1e-6, 'mu': 0.9,
                           'lambda_conf': 0.7, 'base_lr': 0.001},
        'rubber_params':  {'beta': 0.95, 'lambda_rubber': 1.0},
        'phi_pi_params':  {'T_p': 100.0},
        'states':         {'theta_pride': 0.8, 'theta_fool': 0.3, 'epsilon_loss': 0.01},
        'memory_system':  {'m_0': 0.1, 'tau_m': 100, 'xi': 0.3, 't_0': 1.0},
        'training':       {'total_steps': total_steps},   # R4 warmup
    }


# ── Feature augmentation: 64 → 3072 via phi-harmonic interpolation ────────────
def phi_expand(X, target_dim=3072, seed=42):
    """
    Expand feature dimensionality from 64 to 3072 using phi-harmonic mixing.
    Creates new features as linear combinations of original features weighted
    by successive powers of phi_inv, preserving class-discriminative structure
    while matching CIFAR-10's input scale.
    """
    rng  = np.random.default_rng(seed)
    n, d = X.shape
    PHI_INV = 1.0 / ((1 + np.sqrt(5)) / 2)

    # Build a phi-weighted projection matrix (d → target_dim)
    # Each column is a random combination weighted by phi_inv^k decay
    proj = np.zeros((d, target_dim))
    for k in range(target_dim):
        base_col  = rng.integers(0, d)
        mix_cols  = rng.choice(d, size=4, replace=False)
        weights   = np.array([PHI_INV**i for i in range(4)])
        weights  /= weights.sum()
        col       = np.zeros(d)
        col[base_col] = 1.0 - weights.sum() * 0.5
        for j, c in enumerate(mix_cols):
            col[c] += weights[j] * 0.5
        proj[:, k] = col

    X_exp = X @ proj
    # Normalise to similar scale as original
    X_exp = (X_exp - X_exp.mean(axis=0)) / (X_exp.std(axis=0) + 1e-8)
    return X_exp.astype(np.float64)


# ── Optimiser state factories ──────────────────────────────────────────────────
def make_opt_state(params, name):
    state = {}
    for k, blk in params.items():
        state[k] = {}
        for pname, v in blk.items():
            if v is None:
                state[k][pname] = None
                continue
            if name == 'AdamW':
                state[k][pname] = {'m': np.zeros_like(v), 'v': np.zeros_like(v), 't': 0}
            elif name == 'Lion':
                state[k][pname] = {'m': np.zeros_like(v)}
            else:  # DAEG (SGD momentum base)
                state[k][pname] = {'v': np.zeros_like(v)}
    return state


def apply_update(params, grads, opt_state, name, lr, daeg=None,
                 probs=None, loss=None, rhythm=None):
    b1, b2, eps, wd = 0.9, 0.999, 1e-8, 1e-4
    # Lion betas
    lb1, lb2 = 0.9, 0.99

    for k in params:
        blk_p = params[k]
        blk_g = grads[k]
        blk_s = opt_state[k]

        for pname in blk_p:
            if blk_p[pname] is None:
                continue
            g = blk_g[pname].copy()
            s = blk_s[pname]
            p = blk_p[pname]

            # DAEG modulation (applied before base update rule)
            if daeg is not None and name == 'DAEG':
                g = daeg.modulate(g.ravel(), probs, loss, rhythm,
                                  f'{k}_{pname}').reshape(g.shape)

            if name == 'AdamW':
                s['t'] += 1
                s['m']  = b1 * s['m'] + (1 - b1) * g
                s['v']  = b2 * s['v'] + (1 - b2) * g**2
                m_hat   = s['m'] / (1 - b1**s['t'])
                v_hat   = s['v'] / (1 - b2**s['t'])
                p      -= lr * m_hat / (np.sqrt(v_hat) + eps) + wd * p

            elif name == 'Lion':
                update  = np.sign(lb1 * s['m'] + (1 - lb1) * g)
                p      -= lr * (update + wd * p)
                s['m']  = lb2 * s['m'] + (1 - lb2) * g

            elif name == 'DAEG':
                s['v']  = 0.9 * s['v'] + g
                p      -= lr * s['v']


# ── One epoch ─────────────────────────────────────────────────────────────────
def one_epoch(params, opt_state, opt_name,
              X_tr, y_tr, y_tr_oh, X_te, y_te, y_te_oh,
              lr, epoch, total_epochs, daeg=None):
    rng     = np.random.default_rng(SEED + epoch)
    idx     = rng.permutation(len(X_tr))
    X_tr    = X_tr[idx]; y_tr = y_tr[idx]; y_tr_oh = y_tr_oh[idx]
    n_steps = len(X_tr) // BATCH_SIZE

    losses, gnorms = [], []
    state_counts = {s: 0 for s in ['INIT','LEARN','CONF','PRIDE','OVER',
                                    'UNCERT','FOOL','CURIOUS','SURPRISE','BALANCE']}
    t0 = time.time()

    for b in range(n_steps):
        xb = X_tr[b*BATCH_SIZE:(b+1)*BATCH_SIZE]
        ob = y_tr_oh[b*BATCH_SIZE:(b+1)*BATCH_SIZE]

        probs, cache = forward_resnet(params, xb)
        loss  = cross_entropy(probs, ob)
        grads = backward_resnet(params, cache, ob)
        gn    = compute_grad_norm_resnet(grads)

        global_step = epoch * n_steps + b
        rhythm      = (global_step + 1) / (total_epochs * n_steps)

        apply_update(params, grads, opt_state, opt_name, lr,
                     daeg=daeg, probs=probs, loss=loss, rhythm=rhythm)

        losses.append(loss); gnorms.append(gn)
        if daeg:
            s = daeg.current_state
            if s in state_counts:
                state_counts[s] += 1

    # Full-set evaluation
    tr_p, _ = forward_resnet(params, X_tr)
    te_p, _ = forward_resnet(params, X_te)
    tr_loss = cross_entropy(tr_p, y_tr_oh); tr_acc = compute_accuracy(tr_p, y_tr)
    te_loss = cross_entropy(te_p, y_te_oh); te_acc = compute_accuracy(te_p, y_te)

    arr    = np.array(losses)
    spikes = int(np.sum(arr > arr.mean() + 2 * arr.std()))
    gap    = float(tr_acc - te_acc)

    dominant = max(state_counts, key=state_counts.get) if daeg else 'N/A'

    return {
        'train_loss':     float(tr_loss),
        'train_acc':      float(tr_acc),
        'test_loss':      float(te_loss),
        'test_acc':       float(te_acc),
        'train_test_gap': gap,
        'grad_norm_mean': float(np.mean(gnorms)),
        'grad_norm_std':  float(np.std(gnorms)),
        'loss_spikes':    spikes,
        'epoch_time_s':   time.time() - t0,
        'daeg_state':     dominant,
        'state_counts':   state_counts,
    }


# ── Main ─────────────────────────────────────────────────────────────────────
def run_all():
    np.random.seed(SEED)

    print("Loading and expanding dataset to CIFAR-10 scale (3072 dims)...")
    digits  = load_digits()
    X_raw   = StandardScaler().fit_transform(digits.data.astype(np.float64))
    X       = phi_expand(X_raw, target_dim=INPUT_DIM, seed=SEED)
    y       = digits.target.astype(np.int32)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    oh      = lambda yy: np.eye(10)[yy]
    y_tr_oh = oh(y_tr); y_te_oh = oh(y_te)
    n_steps = len(X_tr) // BATCH_SIZE
    total_steps = EPOCHS * n_steps

    print(f"Dataset: {X_tr.shape[0]} train / {X_te.shape[0]} test | "
          f"Input dim: {INPUT_DIM} | Batches/epoch: {n_steps}")
    print(f"ResNet equiv params: ~{count_params(build_resnet(INPUT_DIM)):,}")
    print()

    all_rows = []

    for opt_name in ['AdamW', 'Lion', 'DAEG']:
        print(f"\n{'='*70}")
        print(f"  Stage 3 | Optimizer: {opt_name:6s} | ResNet-equiv | "
              f"Epochs: {EPOCHS} | Seed: {SEED}")
        print(f"{'='*70}")

        np.random.seed(SEED)
        params    = build_resnet(INPUT_DIM, rng=np.random.default_rng(SEED))
        opt_state = make_opt_state(params, opt_name)
        lr        = LR_MAP[opt_name]
        daeg      = DAEGPort(make_daeg_cfg(total_steps)) if opt_name == 'DAEG' else None
        if daeg:
            print(f"  R4 warmup: {daeg.warmup_steps} steps "
                  f"({daeg.warmup_steps/total_steps:.3f} of run = phi_inv)")

        for epoch in range(EPOCHS):
            stats = one_epoch(
                params, opt_state, opt_name,
                X_tr, y_tr, y_tr_oh, X_te, y_te, y_te_oh,
                lr, epoch, EPOCHS, daeg=daeg
            )
            sc   = stats.pop('state_counts')
            row  = {'optimizer': opt_name, 'epoch': epoch + 1, **stats}
            row['state_distribution'] = (
                '|'.join(f"{k}:{v}" for k, v in sc.items() if v > 0)
                if daeg else 'N/A'
            )
            all_rows.append(row)

            print(
                f"  Ep {epoch+1:02d}/{EPOCHS} | "
                f"Tr {stats['train_loss']:.4f}/{stats['train_acc']:.4f} | "
                f"Te {stats['test_loss']:.4f}/{stats['test_acc']:.4f} | "
                f"Gap {stats['train_test_gap']:+.4f} | "
                f"‖g‖ {stats['grad_norm_mean']:.3f}±{stats['grad_norm_std']:.3f} | "
                f"Spk {stats['loss_spikes']:2d} | "
                f"State {stats['daeg_state']}"
            )

    # Save
    out_dir  = os.path.join(os.path.dirname(__file__), 'results')
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, 'cifar_results.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)
    print(f"\n✅  Results → {csv_path}")

    # Summary
    print("\n" + "="*70)
    print("  FINAL RESULTS SUMMARY (Epoch 30)")
    print("="*70)
    print(f"  {'Opt':<8} {'TestAcc':>8} {'TrainAcc':>9} {'Gap':>7} "
          f"{'Grad‖':>8} {'Spikes':>7}")
    print("-"*70)
    from collections import defaultdict
    grouped = defaultdict(list)
    for r in all_rows: grouped[r['optimizer']].append(r)
    for opt in ['AdamW', 'Lion', 'DAEG']:
        rows = grouped[opt]
        last = rows[-1]
        spk  = sum(r['loss_spikes'] for r in rows)
        print(
            f"  {opt:<8} {last['test_acc']:>8.4f} {last['train_acc']:>9.4f} "
            f"{last['train_test_gap']:>+7.4f} {last['grad_norm_mean']:>8.3f} "
            f"{spk:>7d}"
        )
    print("="*70)
    return all_rows, csv_path


def count_params(params):
    total = 0
    for blk in params.values():
        for v in blk.values():
            if v is not None:
                total += v.size
    return total


if __name__ == '__main__':
    run_all()
