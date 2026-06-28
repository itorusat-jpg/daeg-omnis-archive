"""
benchmarks/run_benchmark.py

STAGE 1 — Digits Classification Benchmark
(Structurally equivalent to MNIST; uses sklearn.load_digits due to network constraints.)

Compares: SGD | Adam | AdamW | DAEG OMNIS
Fixed:    epochs=30, batch_size=32, seed=42
Dataset:  sklearn digits (1797 samples, 64 features, 10 classes)

Architecture: 64 → 128 → 64 → 10
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import csv
import time
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from benchmarks.numpy_engine import (
    init_mlp, forward, backward,
    compute_accuracy, compute_grad_norm,
    cross_entropy, DAEGPort
)

# ── Config ──────────────────────────────────────────────────────────────────────
SEED       = 42
EPOCHS     = 30
BATCH_SIZE = 32
LR_MAP     = {'SGD': 0.01, 'Adam': 0.001, 'AdamW': 0.001, 'DAEG': 0.001}
ARCH       = [64, 128, 64, 10]

DAEG_CFG = {
    'meta_regulator': {'phi': 1.61803398875, 'delta_max': 1.0, 'eta': 0.5},
    'model_params':   {'vanishing_threshold': 1e-6, 'mu': 0.9,
                       'lambda_conf': 0.7, 'base_lr': 0.001},
    'rubber_params':  {'beta': 0.95, 'lambda_rubber': 1.0},
    'phi_pi_params':  {'T_p': 100.0},
    'states':         {'theta_pride': 0.8, 'theta_fool': 0.3, 'epsilon_loss': 0.01},
    'memory_system':  {'m_0': 0.1, 'tau_m': 100, 'xi': 0.3, 't_0': 1.0},
}

# ── Optimiser state ──────────────────────────────────────────────────────────────

def make_opt_state(params, name):
    """Initialise per-layer optimiser state dicts."""
    state = []
    for p in params:
        if name in ('Adam', 'AdamW'):
            state.append({
                'mW': np.zeros_like(p['W']), 'vW': np.zeros_like(p['W']),
                'mb': np.zeros_like(p['b']), 'vb': np.zeros_like(p['b']),
                't':  0,
            })
        else:
            state.append({
                'vW': np.zeros_like(p['W']),   # SGD momentum buffer
                'vb': np.zeros_like(p['b']),
            })
    return state


def apply_update(params, grads, opt_state, name, lr, step,
                 daeg=None, probs=None, loss=None, rhythm=None):
    """Apply one parameter update for the chosen optimiser."""
    b1, b2, eps = 0.9, 0.999, 1e-8
    wd          = 1e-4 if name == 'AdamW' else 0.0

    for i, (p, g, s) in enumerate(zip(params, grads, opt_state)):
        dW, db = g['dW'].copy(), g['db'].copy()

        # ── DAEG modulation (applied before the base update rule) ────
        if daeg is not None:
            dW = daeg.modulate(dW.ravel(), probs, loss, rhythm,
                               f'W_{i}').reshape(dW.shape)
            db = daeg.modulate(db.ravel(), probs, loss, rhythm,
                               f'b_{i}').reshape(db.shape)

        if name == 'SGD':
            s['vW'] = 0.9 * s['vW'] + dW
            s['vb'] = 0.9 * s['vb'] + db
            p['W'] -= lr * s['vW']
            p['b'] -= lr * s['vb']

        elif name in ('Adam', 'AdamW'):
            s['t'] += 1
            s['mW']  = b1 * s['mW'] + (1 - b1) * dW
            s['vW']  = b2 * s['vW'] + (1 - b2) * dW**2
            s['mb']  = b1 * s['mb'] + (1 - b1) * db
            s['vb']  = b2 * s['vb'] + (1 - b2) * db**2
            t        = s['t']
            mW_hat   = s['mW'] / (1 - b1**t)
            vW_hat   = s['vW'] / (1 - b2**t)
            mb_hat   = s['mb'] / (1 - b1**t)
            vb_hat   = s['vb'] / (1 - b2**t)
            p['W']  -= lr * mW_hat / (np.sqrt(vW_hat) + eps) + wd * p['W']
            p['b']  -= lr * mb_hat / (np.sqrt(vb_hat) + eps) + wd * p['b']

        elif name == 'DAEG':
            # DAEG: SGD-style update (modulation already applied above)
            s['vW'] = 0.9 * s['vW'] + dW
            s['vb'] = 0.9 * s['vb'] + db
            p['W'] -= lr * s['vW']
            p['b'] -= lr * s['vb']


# ── One-epoch loop ───────────────────────────────────────────────────────────────

def one_epoch(params, opt_state, opt_name, X_tr, y_tr, y_tr_oh,
              X_te, y_te, y_te_oh, lr, epoch, total_epochs,
              daeg=None):
    rng     = np.random.default_rng(SEED + epoch)
    idx     = rng.permutation(len(X_tr))
    X_tr    = X_tr[idx];  y_tr    = y_tr[idx];  y_tr_oh = y_tr_oh[idx]
    n_batch = max(1, len(X_tr) // BATCH_SIZE)
    n_steps = len(X_tr) // BATCH_SIZE

    losses, gnorms = [], []
    t0 = time.time()
    step = epoch * n_steps   # global step counter

    for b in range(n_steps):
        xb = X_tr[b*BATCH_SIZE:(b+1)*BATCH_SIZE]
        yb = y_tr[b*BATCH_SIZE:(b+1)*BATCH_SIZE]
        ob = y_tr_oh[b*BATCH_SIZE:(b+1)*BATCH_SIZE]

        probs, cache = forward(params, xb)
        loss         = cross_entropy(probs, ob)
        grads        = backward(params, cache, ob)
        gn           = compute_grad_norm(grads)

        rhythm = (step + b + 1) / (total_epochs * n_steps)

        apply_update(params, grads, opt_state, opt_name, lr, step + b,
                     daeg=daeg, probs=probs, loss=loss, rhythm=rhythm)

        losses.append(loss)
        gnorms.append(gn)

    # train metrics on full training set
    tr_probs, _ = forward(params, X_tr)
    tr_loss     = cross_entropy(tr_probs, y_tr_oh)
    tr_acc      = compute_accuracy(tr_probs, y_tr)

    # test metrics
    te_probs, _ = forward(params, X_te)
    te_loss     = cross_entropy(te_probs, y_te_oh)
    te_acc      = compute_accuracy(te_probs, y_te)

    losses_arr = np.array(losses)
    spikes     = int(np.sum(losses_arr > losses_arr.mean() + 2 * losses_arr.std()))

    return {
        'train_loss':     float(tr_loss),
        'train_acc':      float(tr_acc),
        'test_loss':      float(te_loss),
        'test_acc':       float(te_acc),
        'grad_norm_mean': float(np.mean(gnorms)),
        'grad_norm_std':  float(np.std(gnorms)),
        'loss_spikes':    spikes,
        'epoch_time_s':   time.time() - t0,
        'daeg_state':     daeg.current_state if daeg else 'N/A',
    }


# ── Full experiment ──────────────────────────────────────────────────────────────

def run_all():
    np.random.seed(SEED)

    # Load + preprocess
    digits = load_digits()
    X_raw, y = digits.data.astype(np.float64), digits.target.astype(np.int32)

    scaler = StandardScaler()
    X      = scaler.fit_transform(X_raw)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    n_cls   = 10
    def oh(y_): return np.eye(n_cls)[y_]
    y_tr_oh = oh(y_tr);  y_te_oh = oh(y_te)

    all_rows = []

    for opt_name in ['SGD', 'Adam', 'AdamW', 'DAEG']:
        print(f"\n{'='*64}")
        print(f"  Optimizer: {opt_name:6s} | Arch: {ARCH} | "
              f"Epochs: {EPOCHS} | Seed: {SEED}")
        print(f"{'='*64}")

        np.random.seed(SEED)
        params    = init_mlp(ARCH, seed=SEED)
        opt_state = make_opt_state(params, opt_name)
        lr        = LR_MAP[opt_name]
        daeg      = DAEGPort(DAEG_CFG) if opt_name == 'DAEG' else None

        for epoch in range(EPOCHS):
            stats = one_epoch(
                params, opt_state, opt_name,
                X_tr, y_tr, y_tr_oh,
                X_te, y_te, y_te_oh,
                lr, epoch, EPOCHS, daeg=daeg
            )
            row = {'optimizer': opt_name, 'epoch': epoch + 1, **stats}
            all_rows.append(row)

            print(
                f"  Ep {epoch+1:02d}/{EPOCHS} | "
                f"Tr Loss {stats['train_loss']:.4f} | "
                f"Te Acc {stats['test_acc']:.4f} | "
                f"‖g‖ {stats['grad_norm_mean']:.4f}±{stats['grad_norm_std']:.4f} | "
                f"Spikes {stats['loss_spikes']:2d} | "
                f"State {stats['daeg_state']}"
            )

    # Save CSV
    out_dir = os.path.join(os.path.dirname(__file__), 'results')
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, 'mnist_results.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\n✅  Results → {csv_path}")
    return all_rows, csv_path


if __name__ == '__main__':
    run_all()
