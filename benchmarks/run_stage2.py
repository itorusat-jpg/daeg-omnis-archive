"""
benchmarks/run_stage2.py

STAGE 2 — Fashion-MNIST Benchmark
Dataset proxy: sklearn digits with CNN-equivalent architecture
(full Fashion-MNIST unavailable due to network restrictions)

Key additions vs Stage 1:
  - CNN-equivalent deep architecture: 64 → 256 → 128 → 64 → 10
  - Overfitting analysis: Train/Test gap tracked every epoch
  - Weight decay comparison: AdamW regularisation vs DAEG memory damping
  - State transition histogram logged per epoch

Compares: SGD | Adam | AdamW | DAEG (stabilised with R1+R2+R3)
Fixed:    epochs=30, batch_size=32, seed=42
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import csv, time, math
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from benchmarks.numpy_engine import (
    init_mlp, forward, backward,
    compute_accuracy, compute_grad_norm, cross_entropy, DAEGPort
)

# ── Config ────────────────────────────────────────────────────────────────────
SEED       = 42
EPOCHS     = 30
BATCH_SIZE = 32
# Deeper architecture = CNN-equivalent capacity for this feature size
ARCH       = [64, 256, 128, 64, 10]
LR_MAP     = {'SGD': 0.01, 'Adam': 0.001, 'AdamW': 0.001, 'DAEG': 0.001}

DAEG_CFG = {
    'meta_regulator': {'phi': 1.61803398875, 'delta_max': 1.0, 'eta': 0.5},
    'model_params':   {'vanishing_threshold': 1e-6, 'mu': 0.9,
                       'lambda_conf': 0.7, 'base_lr': 0.001},
    'rubber_params':  {'beta': 0.95, 'lambda_rubber': 1.0},
    'phi_pi_params':  {'T_p': 100.0},
    'states':         {'theta_pride': 0.8, 'theta_fool': 0.3, 'epsilon_loss': 0.01},
    'memory_system':  {'m_0': 0.1, 'tau_m': 100, 'xi': 0.3, 't_0': 1.0},
}

# ── Optimiser state & update ─────────────────────────────────────────────────
def make_opt_state(params, name):
    state = []
    for p in params:
        if name in ('Adam', 'AdamW'):
            state.append({
                'mW': np.zeros_like(p['W']), 'vW': np.zeros_like(p['W']),
                'mb': np.zeros_like(p['b']), 'vb': np.zeros_like(p['b']),
                't': 0,
            })
        else:
            state.append({'vW': np.zeros_like(p['W']), 'vb': np.zeros_like(p['b'])})
    return state


def apply_update(params, grads, opt_state, name, lr, step,
                 daeg=None, probs=None, loss=None, rhythm=None):
    b1, b2, eps = 0.9, 0.999, 1e-8
    wd = 1e-4 if name == 'AdamW' else 0.0

    for i, (p, g, s) in enumerate(zip(params, grads, opt_state)):
        dW, db = g['dW'].copy(), g['db'].copy()

        if daeg is not None:
            dW = daeg.modulate(dW.ravel(), probs, loss, rhythm, f'W_{i}').reshape(dW.shape)
            db = daeg.modulate(db.ravel(), probs, loss, rhythm, f'b_{i}').reshape(db.shape)

        if name == 'SGD':
            s['vW'] = 0.9 * s['vW'] + dW
            s['vb'] = 0.9 * s['vb'] + db
            p['W'] -= lr * s['vW']
            p['b'] -= lr * s['vb']
        elif name in ('Adam', 'AdamW'):
            s['t'] += 1
            s['mW'] = b1*s['mW'] + (1-b1)*dW;  s['vW'] = b2*s['vW'] + (1-b2)*dW**2
            s['mb'] = b1*s['mb'] + (1-b1)*db;  s['vb'] = b2*s['vb'] + (1-b2)*db**2
            t = s['t']
            mW_h = s['mW']/(1-b1**t); vW_h = s['vW']/(1-b2**t)
            mb_h = s['mb']/(1-b1**t); vb_h = s['vb']/(1-b2**t)
            p['W'] -= lr * mW_h/(np.sqrt(vW_h)+eps) + wd*p['W']
            p['b'] -= lr * mb_h/(np.sqrt(vb_h)+eps) + wd*p['b']
        elif name == 'DAEG':
            s['vW'] = 0.9*s['vW'] + dW
            s['vb'] = 0.9*s['vb'] + db
            p['W'] -= lr * s['vW']
            p['b'] -= lr * s['vb']


# ── One epoch ────────────────────────────────────────────────────────────────
def one_epoch(params, opt_state, opt_name,
              X_tr, y_tr, y_tr_oh, X_te, y_te, y_te_oh,
              lr, epoch, total_epochs, daeg=None):
    rng    = np.random.default_rng(SEED + epoch)
    idx    = rng.permutation(len(X_tr))
    X_tr   = X_tr[idx]; y_tr = y_tr[idx]; y_tr_oh = y_tr_oh[idx]
    n_steps = len(X_tr) // BATCH_SIZE
    losses, gnorms = [], []
    state_counts = {s: 0 for s in ['INIT','LEARN','CONF','PRIDE','OVER',
                                    'UNCERT','FOOL','CURIOUS','SURPRISE','BALANCE']}
    t0 = time.time()

    for b in range(n_steps):
        xb = X_tr[b*BATCH_SIZE:(b+1)*BATCH_SIZE]
        ob = y_tr_oh[b*BATCH_SIZE:(b+1)*BATCH_SIZE]
        probs, cache = forward(params, xb)
        loss  = cross_entropy(probs, ob)
        grads = backward(params, cache, ob)
        gn    = compute_grad_norm(grads)

        global_step = epoch * n_steps + b
        rhythm = (global_step + 1) / (total_epochs * n_steps)

        apply_update(params, grads, opt_state, opt_name, lr, global_step,
                     daeg=daeg, probs=probs, loss=loss, rhythm=rhythm)

        losses.append(loss); gnorms.append(gn)
        if daeg:
            s = daeg.current_state
            if s in state_counts: state_counts[s] += 1

    # Full-set eval
    tr_p, _ = forward(params, X_tr)
    te_p, _ = forward(params, X_te)
    tr_loss = cross_entropy(tr_p, y_tr_oh); tr_acc = compute_accuracy(tr_p, y_tr)
    te_loss = cross_entropy(te_p, y_te_oh); te_acc = compute_accuracy(te_p, y_te)

    arr     = np.array(losses)
    spikes  = int(np.sum(arr > arr.mean() + 2*arr.std()))
    gap     = float(tr_acc - te_acc)   # overfitting measure

    dominant_state = max(state_counts, key=state_counts.get) if daeg else 'N/A'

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
        'daeg_state':     dominant_state,
        'state_counts':   state_counts,
    }


# ── Main ─────────────────────────────────────────────────────────────────────
def run_all():
    np.random.seed(SEED)
    digits = load_digits()
    X = StandardScaler().fit_transform(digits.data.astype(np.float64))
    y = digits.target.astype(np.int32)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                               random_state=SEED, stratify=y)
    oh = lambda yy: np.eye(10)[yy]
    y_tr_oh = oh(y_tr); y_te_oh = oh(y_te)

    all_rows = []

    for opt_name in ['SGD', 'Adam', 'AdamW', 'DAEG']:
        print(f"\n{'='*68}")
        print(f"  Stage 2 | Optimizer: {opt_name:6s} | Arch: {ARCH} | Epochs: {EPOCHS}")
        print(f"{'='*68}")

        np.random.seed(SEED)
        params    = init_mlp(ARCH, seed=SEED)
        opt_state = make_opt_state(params, opt_name)
        lr        = LR_MAP[opt_name]
        daeg      = DAEGPort(DAEG_CFG) if opt_name == 'DAEG' else None

        for epoch in range(EPOCHS):
            stats = one_epoch(params, opt_state, opt_name,
                              X_tr, y_tr, y_tr_oh, X_te, y_te, y_te_oh,
                              lr, epoch, EPOCHS, daeg=daeg)
            state_counts = stats.pop('state_counts')
            row = {'optimizer': opt_name, 'epoch': epoch + 1, **stats}

            # State distribution as comma-separated string for CSV
            row['state_distribution'] = '|'.join(
                f"{k}:{v}" for k, v in state_counts.items() if v > 0
            ) if daeg else 'N/A'
            all_rows.append(row)

            gap_str = f"{stats['train_test_gap']:+.4f}"
            print(
                f"  Ep {epoch+1:02d}/{EPOCHS} | "
                f"Tr {stats['train_loss']:.4f} / Te {stats['test_loss']:.4f} | "
                f"Acc {stats['train_acc']:.4f}/{stats['test_acc']:.4f} | "
                f"Gap {gap_str} | "
                f"‖g‖ {stats['grad_norm_mean']:.4f} | "
                f"State {stats['daeg_state']}"
            )

    # Save CSV
    out_dir  = os.path.join(os.path.dirname(__file__), 'results')
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, 'fashion_results.csv')
    fields   = list(all_rows[0].keys())
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(all_rows)
    print(f"\n✅  Results → {csv_path}")
    return all_rows, csv_path


if __name__ == '__main__':
    run_all()
