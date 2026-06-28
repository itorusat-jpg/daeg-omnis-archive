"""
benchmarks/run_stage4.py

STAGE 4 — SYNTHETIC NOISE STRESS TEST

Hypothesis: "Rubber Adaptation significantly reduces instability and prevents
gradient explosion compared to standard optimizers under label and feature noise."

Design:
  - Dataset:  sklearn digits + phi-harmonic expansion (same as Stage 3)
  - Model:    MLP 64→256→128→64→10  (Stage 2 depth — keeps noise effect clean)
  - Noise:    combined label corruption + feature Gaussian noise
              at levels 20%, 40%, 60%
  - Optimizers: AdamW | Lion | DAEG OMNIS
  - Epochs:   30, seed=42

Noise injection:
  Label noise:   randomly flip y_train labels with probability p_noise
  Feature noise: add N(0, p_noise * std(X)) Gaussian to each training sample
                 (test set is always clean)

Logged per batch (not just per epoch):
  - grad_norm     : raw L2 norm of all parameter gradients
  - loss          : batch cross-entropy
  - gradient explosion events: norm > mean + 3*std across all batches
  - NaN/Inf count : hard failures
  - DAEG state transitions
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import csv, time
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from collections import defaultdict

from benchmarks.numpy_engine import (
    init_mlp, forward, backward,
    compute_accuracy, compute_grad_norm,
    cross_entropy, DAEGPort
)

# ── Config ────────────────────────────────────────────────────────────────────
SEED        = 42
EPOCHS      = 30
BATCH_SIZE  = 32
ARCH        = [64, 256, 128, 64, 10]
NOISE_LEVELS = [0.0, 0.20, 0.40, 0.60]
LR_MAP      = {'AdamW': 0.001, 'Lion': 0.0003, 'DAEG': 0.001}


def make_daeg_cfg(total_steps):
    return {
        'meta_regulator': {'phi': 1.61803398875, 'delta_max': 1.0, 'eta': 0.5},
        'model_params':   {'vanishing_threshold': 1e-6, 'mu': 0.9,
                           'lambda_conf': 0.7, 'base_lr': 0.001},
        'rubber_params':  {'beta': 0.95, 'lambda_rubber': 1.0},
        'phi_pi_params':  {'T_p': 100.0},
        'states':         {'theta_pride': 0.8, 'theta_fool': 0.3, 'epsilon_loss': 0.01},
        'memory_system':  {'m_0': 0.1, 'tau_m': 100, 'xi': 0.3, 't_0': 1.0},
        'training':       {'total_steps': total_steps},
    }


# ── Noise injection ───────────────────────────────────────────────────────────
def inject_noise(X, y, noise_level, rng):
    """
    Inject combined label + feature noise.
    Label noise:   flip labels randomly with P = noise_level
    Feature noise: add N(0, noise_level * per-feature std) independently per sample
    """
    X_noisy = X.copy()
    y_noisy = y.copy()
    n = len(y)

    # Feature noise
    feature_std = X.std(axis=0)
    X_noisy += rng.normal(0.0, noise_level * feature_std, size=X.shape)

    # Label noise
    flip_mask = rng.random(n) < noise_level
    n_classes = int(y.max()) + 1
    for i in np.where(flip_mask)[0]:
        choices = [c for c in range(n_classes) if c != y_noisy[i]]
        y_noisy[i] = rng.choice(choices)

    return X_noisy, y_noisy


# ── Optimiser state & update ──────────────────────────────────────────────────
def make_opt_state(params, name):
    state = []
    for p in params:
        if name in ('AdamW',):
            state.append({
                'mW': np.zeros_like(p['W']), 'vW': np.zeros_like(p['W']),
                'mb': np.zeros_like(p['b']), 'vb': np.zeros_like(p['b']),
                't':  0,
            })
        elif name == 'Lion':
            state.append({
                'mW': np.zeros_like(p['W']),
                'mb': np.zeros_like(p['b']),
            })
        else:
            state.append({'vW': np.zeros_like(p['W']), 'vb': np.zeros_like(p['b'])})
    return state


def apply_update(params, grads, opt_state, name, lr,
                 daeg=None, probs=None, loss=None, rhythm=None):
    b1, b2, eps, wd = 0.9, 0.999, 1e-8, 1e-4
    lb1, lb2 = 0.9, 0.99

    for i, (p, g, s) in enumerate(zip(params, grads, opt_state)):
        dW, db = g['dW'].copy(), g['db'].copy()

        if daeg is not None:
            dW = daeg.modulate(dW.ravel(), probs, loss, rhythm,
                               f'W_{i}').reshape(dW.shape)
            db = daeg.modulate(db.ravel(), probs, loss, rhythm,
                               f'b_{i}').reshape(db.shape)

        if name == 'AdamW':
            s['t'] += 1
            s['mW'] = b1*s['mW'] + (1-b1)*dW; s['vW'] = b2*s['vW'] + (1-b2)*dW**2
            s['mb'] = b1*s['mb'] + (1-b1)*db; s['vb'] = b2*s['vb'] + (1-b2)*db**2
            t = s['t']
            p['W'] -= lr * s['mW']/(1-b1**t) / (np.sqrt(s['vW']/(1-b2**t))+eps) + wd*p['W']
            p['b'] -= lr * s['mb']/(1-b1**t) / (np.sqrt(s['vb']/(1-b2**t))+eps) + wd*p['b']

        elif name == 'Lion':
            upW = np.sign(lb1*s['mW'] + (1-lb1)*dW)
            upb = np.sign(lb1*s['mb'] + (1-lb1)*db)
            p['W'] -= lr * (upW + wd*p['W'])
            p['b'] -= lr * (upb + wd*p['b'])
            s['mW'] = lb2*s['mW'] + (1-lb2)*dW
            s['mb'] = lb2*s['mb'] + (1-lb2)*db

        elif name == 'DAEG':
            s['vW'] = 0.9*s['vW'] + dW
            s['vb'] = 0.9*s['vb'] + db
            p['W'] -= lr * s['vW']
            p['b'] -= lr * s['vb']


# ── One full experiment ───────────────────────────────────────────────────────
def run_experiment(opt_name, X_tr_clean, y_tr_clean,
                   X_te, y_te, noise_level, total_steps):
    """
    Train with a fixed noise level.
    Returns per-epoch summary + per-batch detailed log.
    """
    rng_noise = np.random.default_rng(SEED + int(noise_level * 100))
    rng_epoch = np.random.default_rng(SEED)

    oh = lambda yy: np.eye(10)[yy]
    y_te_oh = oh(y_te)

    np.random.seed(SEED)
    params    = init_mlp(ARCH, seed=SEED)
    opt_state = make_opt_state(params, opt_name)
    lr        = LR_MAP[opt_name]
    daeg      = DAEGPort(make_daeg_cfg(total_steps)) if opt_name == 'DAEG' else None

    epoch_rows   = []
    batch_gnorms = []   # all batch grad norms across full run (for explosion stats)
    batch_losses = []

    state_transitions = []   # (epoch, from_state, to_state) log

    prev_state = daeg.current_state if daeg else None

    for epoch in range(EPOCHS):
        # Fresh noise injection each epoch (as if data arrives with corruption)
        X_noisy, y_noisy = inject_noise(X_tr_clean, y_tr_clean, noise_level,
                                        rng_noise)
        y_noisy_oh = oh(y_noisy)

        # Shuffle
        idx      = rng_epoch.permutation(len(X_noisy))
        X_e      = X_noisy[idx]; Y_e = y_noisy[idx]; YO_e = y_noisy_oh[idx]
        n_steps  = len(X_e) // BATCH_SIZE

        ep_losses, ep_gnorms = [], []
        ep_nan_count = 0
        ep_state_counts = defaultdict(int)

        for b in range(n_steps):
            xb = X_e[b*BATCH_SIZE:(b+1)*BATCH_SIZE]
            ob = YO_e[b*BATCH_SIZE:(b+1)*BATCH_SIZE]

            probs, cache = forward(params, xb)
            loss  = cross_entropy(probs, ob)
            grads = backward(params, cache, ob)
            gn    = compute_grad_norm(grads)

            # NaN / Inf detection
            if not np.isfinite(loss) or not np.isfinite(gn):
                ep_nan_count += 1
                continue   # skip this batch — don't update with broken grads

            rhythm = ((epoch * n_steps + b) + 1) / total_steps
            apply_update(params, grads, opt_state, opt_name, lr,
                         daeg=daeg, probs=probs, loss=loss, rhythm=rhythm)

            ep_losses.append(loss); ep_gnorms.append(gn)
            batch_gnorms.append(gn); batch_losses.append(loss)

            if daeg:
                s = daeg.current_state
                ep_state_counts[s] += 1
                if s != prev_state:
                    state_transitions.append((epoch+1, prev_state, s))
                    prev_state = s

        # Full clean-set evaluation
        te_p, _ = forward(params, X_te)
        te_loss  = cross_entropy(te_p, oh(y_te))
        te_acc   = compute_accuracy(te_p, y_te)
        tr_p, _  = forward(params, X_e)
        tr_loss  = cross_entropy(tr_p, YO_e)
        tr_acc   = compute_accuracy(tr_p, y_noisy)

        arr    = np.array(ep_losses) if ep_losses else np.array([0.0])
        spikes = int(np.sum(arr > arr.mean() + 2*arr.std()))

        dominant = max(ep_state_counts, key=ep_state_counts.get,
                       default='N/A') if daeg else 'N/A'

        epoch_rows.append({
            'optimizer':      opt_name,
            'noise_level':    noise_level,
            'epoch':          epoch + 1,
            'train_loss':     float(tr_loss),
            'train_acc':      float(tr_acc),
            'test_loss':      float(te_loss),
            'test_acc':       float(te_acc),
            'grad_norm_mean': float(np.mean(ep_gnorms)) if ep_gnorms else 0.0,
            'grad_norm_std':  float(np.std(ep_gnorms))  if ep_gnorms else 0.0,
            'loss_spikes':    spikes,
            'nan_inf_count':  ep_nan_count,
            'daeg_state':     dominant,
        })

    # Post-run explosion stats
    all_gn  = np.array(batch_gnorms) if batch_gnorms else np.array([0.0])
    all_los = np.array(batch_losses) if batch_losses else np.array([0.0])
    thresh_gn  = all_gn.mean() + 3 * all_gn.std()
    thresh_los = all_los.mean() + 2 * all_los.std()

    run_stats = {
        'grad_explosion_count': int(np.sum(all_gn > thresh_gn)),
        'grad_explosion_pct':   float(np.mean(all_gn > thresh_gn) * 100),
        'loss_spike_count':     int(np.sum(all_los > thresh_los)),
        'loss_spike_pct':       float(np.mean(all_los > thresh_los) * 100),
        'n_state_transitions':  len(state_transitions),
        'state_transitions':    state_transitions[:20],   # first 20
    }

    return epoch_rows, run_stats


# ── Main ──────────────────────────────────────────────────────────────────────
def run_all():
    np.random.seed(SEED)
    digits  = load_digits()
    X_raw   = StandardScaler().fit_transform(digits.data.astype(np.float64))
    y       = digits.target.astype(np.int32)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_raw, y, test_size=0.2, random_state=SEED, stratify=y
    )
    n_steps     = len(X_tr) // BATCH_SIZE
    total_steps = EPOCHS * n_steps

    print(f"DAEG OMNIS — STAGE 4: Synthetic Noise Test")
    print(f"Arch: {ARCH} | Epochs: {EPOCHS} | Noise: {NOISE_LEVELS} | Seed: {SEED}")
    print(f"Total steps/run: {total_steps}")
    print()

    all_epoch_rows  = []
    all_run_summary = []

    for noise in NOISE_LEVELS:
        for opt in ['AdamW', 'Lion', 'DAEG']:
            tag = f"{opt}@{int(noise*100)}%"
            print(f"\n{'─'*64}")
            print(f"  {tag}")
            print(f"{'─'*64}")

            epoch_rows, run_stats = run_experiment(
                opt, X_tr, y_tr, X_te, y_te, noise, total_steps
            )

            final = epoch_rows[-1]
            print(f"  Final | Te {final['test_acc']:.4f} | "
                  f"Tr {final['train_acc']:.4f} | "
                  f"Grad‖ {final['grad_norm_mean']:.4f}±{final['grad_norm_std']:.4f}")
            print(f"  Explosions: {run_stats['grad_explosion_count']} "
                  f"({run_stats['grad_explosion_pct']:.2f}%) | "
                  f"Loss spikes: {run_stats['loss_spike_count']} "
                  f"({run_stats['loss_spike_pct']:.2f}%) | "
                  f"State transitions: {run_stats['n_state_transitions']}")

            all_epoch_rows.extend(epoch_rows)
            all_run_summary.append({
                'optimizer':            opt,
                'noise_level':          noise,
                'final_test_acc':       final['test_acc'],
                'final_train_acc':      final['train_acc'],
                'final_grad_norm_mean': final['grad_norm_mean'],
                'final_grad_norm_std':  final['grad_norm_std'],
                **run_stats,
                'state_transitions':    str(run_stats['state_transitions']),
            })

    # Save CSVs
    out_dir = os.path.join(os.path.dirname(__file__), 'results')
    os.makedirs(out_dir, exist_ok=True)

    ep_path = os.path.join(out_dir, 'noise_epoch_results.csv')
    with open(ep_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(all_epoch_rows[0].keys()))
        w.writeheader(); w.writerows(all_epoch_rows)

    sm_path = os.path.join(out_dir, 'noise_summary_results.csv')
    with open(sm_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(all_run_summary[0].keys()))
        w.writeheader(); w.writerows(all_run_summary)

    print(f"\n✅  Epoch results   → {ep_path}")
    print(f"✅  Summary results → {sm_path}")

    # ── Comprehensive summary table ──────────────────────────────────────────
    print("\n" + "="*72)
    print("  NOISE TEST SUMMARY — FINAL EPOCH RESULTS")
    print("="*72)
    print(f"  {'Opt':<7} {'Noise':>6} {'TestAcc':>8} {'Grad‖':>8} "
          f"{'Explosions':>11} {'LossSpikes':>11} {'Transitions':>12}")
    print("-"*72)
    for r in all_run_summary:
        print(
            f"  {r['optimizer']:<7} {int(r['noise_level']*100):>5}% "
            f"{r['final_test_acc']:>8.4f} "
            f"{r['final_grad_norm_mean']:>8.4f} "
            f"{r['grad_explosion_count']:>10d} "
            f"{r['loss_spike_count']:>11d} "
            f"{r['n_state_transitions']:>12d}"
        )
        if r['optimizer'] == 'DAEG':
            print()   # blank line between noise levels
    print("="*72)

    return all_epoch_rows, all_run_summary


if __name__ == '__main__':
    run_all()
