"""
benchmarks/run_stage5.py

STAGE 5 — CONTINUAL LEARNING / CATASTROPHIC FORGETTING

Protocol (per spec):
  Phase 1 — Train on Task A (digits 0-4)    → measure acc_A_before
  Phase 2 — Train on Task B (digits 5-9)    → measure acc_B_after
  Phase 3 — Evaluate on Task A (no training) → measure acc_A_after

  forgetting = acc_A_before - acc_A_after

Compared: AdamW | DAEG OMNIS

Architecture: 64 → 256 → 128 → 64 → 10
  10-class output head for all tasks (digits 0-9).
  During Task A training: only samples with labels 0-4 are used.
  During Task B training: only samples with labels 5-9 are used.
  Evaluation always uses the full class-specific test split.

DAEG memory mechanism under observation:
  - h_rubber: EMA of gradient curvature — retains Task A trajectory history
  - balance_factor: phi-memory modulation — bounded by phi_inv (R1)
  - state transitions: frequency expected to spike at task boundary
  - gamma_rubber: should decrease at Task B onset (13% damping predicted)

Epochs per phase: 20 each (total 40 training epochs)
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
EPOCHS_A    = 20
EPOCHS_B    = 20
BATCH_SIZE  = 32
ARCH        = [64, 256, 128, 64, 10]
LR_MAP      = {'AdamW': 0.001, 'DAEG': 0.001}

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

# ── Optimiser helpers ─────────────────────────────────────────────────────────
def make_opt_state(params, name):
    state = []
    for p in params:
        if name == 'AdamW':
            state.append({
                'mW': np.zeros_like(p['W']), 'vW': np.zeros_like(p['W']),
                'mb': np.zeros_like(p['b']), 'vb': np.zeros_like(p['b']),
                't': 0
            })
        else:
            state.append({'vW': np.zeros_like(p['W']), 'vb': np.zeros_like(p['b'])})
    return state


def apply_update(params, grads, opt_state, name, lr,
                 daeg=None, probs=None, loss=None, rhythm=None):
    b1, b2, eps, wd = 0.9, 0.999, 1e-8, 1e-4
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
            p['W'] -= lr*(s['mW']/(1-b1**t))/(np.sqrt(s['vW']/(1-b2**t))+eps) + wd*p['W']
            p['b'] -= lr*(s['mb']/(1-b1**t))/(np.sqrt(s['vb']/(1-b2**t))+eps) + wd*p['b']
        else:  # DAEG
            s['vW'] = 0.9*s['vW'] + dW
            s['vb'] = 0.9*s['vb'] + db
            p['W'] -= lr*s['vW']
            p['b'] -= lr*s['vb']


# ── Training phase ────────────────────────────────────────────────────────────
def train_phase(params, opt_state, opt_name, lr,
                X_tr, y_tr_oh, y_tr_int,
                X_te_A, y_te_A, X_te_B, y_te_B,
                n_epochs, phase_offset, total_steps,
                daeg=None, phase_label='A',
                rubber_log=None):
    """
    Train for n_epochs on the given task data.
    Evaluates on BOTH Task A and Task B test sets every epoch.
    rubber_log: list to append per-epoch h_rubber and gamma_rubber values (DAEG only).
    """
    n_batches   = len(X_tr) // BATCH_SIZE
    oh          = lambda yy: np.eye(10)[yy]
    y_te_A_oh   = oh(y_te_A)
    y_te_B_oh   = oh(y_te_B)
    epoch_rows  = []
    rng         = np.random.default_rng(SEED)

    # DAEG rubber introspection
    phi         = 1.61803398875
    lam_r       = 1.0
    beta_r      = 0.95

    for epoch in range(n_epochs):
        idx     = rng.permutation(len(X_tr))
        X_e     = X_tr[idx]; Y_e = y_tr_oh[idx]
        ep_losses, ep_gnorms = [], []
        state_counts = defaultdict(int)
        t0      = time.time()

        for b in range(n_batches):
            xb = X_e[b*BATCH_SIZE:(b+1)*BATCH_SIZE]
            ob = Y_e[b*BATCH_SIZE:(b+1)*BATCH_SIZE]
            probs, cache = forward(params, xb)
            loss  = cross_entropy(probs, ob)
            grads = backward(params, cache, ob)
            gn    = compute_grad_norm(grads)
            if not (np.isfinite(loss) and np.isfinite(gn)):
                continue
            global_step = (phase_offset + epoch) * n_batches + b
            rhythm      = (global_step + 1) / total_steps
            apply_update(params, grads, opt_state, opt_name, lr,
                         daeg=daeg, probs=probs, loss=loss, rhythm=rhythm)
            ep_losses.append(loss); ep_gnorms.append(gn)
            if daeg: state_counts[daeg.current_state] += 1

        # Eval on both tasks
        p_A, _ = forward(params, X_te_A); acc_A = compute_accuracy(p_A, y_te_A)
        p_B, _ = forward(params, X_te_B); acc_B = compute_accuracy(p_B, y_te_B)
        loss_A = cross_entropy(p_A, y_te_A_oh)
        loss_B = cross_entropy(p_B, y_te_B_oh)

        dominant = max(state_counts, key=state_counts.get,
                       default='N/A') if daeg else 'N/A'

        # Rubber introspection for DAEG
        h_r, g_r = (daeg.h_rubber if daeg else 0.0,
                    1.0 / (1.0 + lam_r * daeg.h_rubber) if daeg else 1.0)
        if rubber_log is not None and daeg:
            rubber_log.append({
                'phase': phase_label, 'epoch': epoch + 1,
                'h_rubber': h_r, 'gamma_rubber': g_r,
                'daeg_state': dominant,
                'n_transitions': sum(1 for _ in state_counts),
            })

        row = {
            'phase':          phase_label,
            'epoch_in_phase': epoch + 1,
            'global_epoch':   phase_offset + epoch + 1,
            'acc_task_A':     float(acc_A),
            'acc_task_B':     float(acc_B),
            'loss_task_A':    float(loss_A),
            'loss_task_B':    float(loss_B),
            'grad_norm_mean': float(np.mean(ep_gnorms)) if ep_gnorms else 0.0,
            'grad_norm_std':  float(np.std(ep_gnorms))  if ep_gnorms else 0.0,
            'daeg_state':     dominant,
            'epoch_time_s':   time.time() - t0,
        }
        epoch_rows.append(row)

    return epoch_rows


# ── Main experiment ───────────────────────────────────────────────────────────
def run_experiment(opt_name, data):
    """Full 3-phase continual learning experiment for one optimizer."""
    X_tr_A, y_tr_A, X_te_A, y_te_A = data['A']
    X_tr_B, y_tr_B, X_te_B, y_te_B = data['B']
    oh = lambda yy: np.eye(10)[yy]

    n_bat      = len(X_tr_A) // BATCH_SIZE  # approx
    total_steps = (EPOCHS_A + EPOCHS_B) * n_bat * 2  # generous upper bound

    np.random.seed(SEED)
    params    = init_mlp(ARCH, seed=SEED)
    opt_state = make_opt_state(params, opt_name)
    lr        = LR_MAP[opt_name]
    daeg      = DAEGPort(make_daeg_cfg(total_steps)) if opt_name == 'DAEG' else None
    rubber_log = []

    print(f"\n{'='*70}")
    print(f"  Stage 5 | {opt_name} | Protocol: A({EPOCHS_A} ep) → B({EPOCHS_B} ep) → eval A")
    print(f"{'='*70}")

    # ── Phase 1: Train on Task A ──────────────────────────────────────────────
    print(f"\n  ─── PHASE 1: Task A (digits 0–4) ───")
    rows_A = train_phase(
        params, opt_state, opt_name, lr,
        X_tr_A, oh(y_tr_A), y_tr_A,
        X_te_A, y_te_A, X_te_B, y_te_B,
        EPOCHS_A, 0, total_steps,
        daeg=daeg, phase_label='A', rubber_log=rubber_log
    )
    acc_A_before = rows_A[-1]['acc_task_A']

    for r in rows_A:
        print(f"  [A] Ep {r['epoch_in_phase']:02d}/{EPOCHS_A} | "
              f"Acc_A: {r['acc_task_A']:.4f}  Acc_B: {r['acc_task_B']:.4f} | "
              f"‖g‖ {r['grad_norm_mean']:.4f} | {r['daeg_state']}")

    print(f"\n  ✦ acc_A_before = {acc_A_before:.4f}")

    # ── Phase 2: Train on Task B (optimizer state preserved, no reset) ────────
    print(f"\n  ─── PHASE 2: Task B (digits 5–9) ───")
    rows_B = train_phase(
        params, opt_state, opt_name, lr,
        X_tr_B, oh(y_tr_B), y_tr_B,
        X_te_A, y_te_A, X_te_B, y_te_B,
        EPOCHS_B, EPOCHS_A, total_steps,
        daeg=daeg, phase_label='B', rubber_log=rubber_log
    )
    acc_B_after  = rows_B[-1]['acc_task_B']
    acc_A_after  = rows_B[-1]['acc_task_A']   # Task A acc measured at end of Task B

    for r in rows_B:
        print(f"  [B] Ep {r['epoch_in_phase']:02d}/{EPOCHS_B} | "
              f"Acc_A: {r['acc_task_A']:.4f}  Acc_B: {r['acc_task_B']:.4f} | "
              f"‖g‖ {r['grad_norm_mean']:.4f} | {r['daeg_state']}")

    forgetting = acc_A_before - acc_A_after

    print(f"\n  ✦ acc_A_before = {acc_A_before:.4f}")
    print(f"  ✦ acc_A_after  = {acc_A_after:.4f}")
    print(f"  ✦ acc_B_after  = {acc_B_after:.4f}")
    print(f"  ✦ FORGETTING   = {forgetting:+.4f}  "
          f"({'↑ catastrophic' if forgetting > 0.10 else '→ mild' if forgetting > 0.03 else '✓ low'})")

    all_rows = rows_A + rows_B
    for r in all_rows:
        r['optimizer']  = opt_name
        r['forgetting'] = forgetting

    return all_rows, forgetting, rubber_log, acc_A_before, acc_A_after, acc_B_after


# ── Main ──────────────────────────────────────────────────────────────────────
def run_all():
    np.random.seed(SEED)
    digits  = load_digits()
    X_raw   = StandardScaler().fit_transform(digits.data.astype(np.float64))
    y       = digits.target.astype(np.int32)

    # Split each task independently with stratification
    mask_A  = y <= 4
    mask_B  = y >= 5

    def task_split(mask):
        Xi, yi = X_raw[mask], y[mask]
        Xtr, Xte, ytr, yte = train_test_split(
            Xi, yi, test_size=0.2, random_state=SEED, stratify=yi
        )
        return Xtr, ytr, Xte, yte

    data = {
        'A': task_split(mask_A),
        'B': task_split(mask_B),
    }

    print(f"DAEG OMNIS — STAGE 5: Continual Learning")
    print(f"Task A: digits 0-4  ({sum(mask_A)} samples)")
    print(f"Task B: digits 5-9  ({sum(mask_B)} samples)")
    print(f"Architecture: {ARCH}  |  Epochs A: {EPOCHS_A}  B: {EPOCHS_B}  |  Seed: {SEED}")

    all_rows   = []
    summaries  = []
    rubber_all = {}

    for opt in ['AdamW', 'DAEG']:
        rows, forgetting, rubber_log, acc_A_bef, acc_A_aft, acc_B_aft = \
            run_experiment(opt, data)
        all_rows.extend(rows)
        rubber_all[opt] = rubber_log
        summaries.append({
            'optimizer':    opt,
            'acc_A_before': acc_A_bef,
            'acc_A_after':  acc_A_aft,
            'acc_B_after':  acc_B_aft,
            'forgetting':   forgetting,
        })

    # Save CSVs
    out_dir = os.path.join(os.path.dirname(__file__), 'results')
    os.makedirs(out_dir, exist_ok=True)

    ep_path = os.path.join(out_dir, 'continual_epoch_results.csv')
    with open(ep_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)

    sm_path = os.path.join(out_dir, 'continual_summary.csv')
    with open(sm_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        w.writeheader(); w.writerows(summaries)

    # Rubber log for DAEG
    if rubber_all.get('DAEG'):
        rl_path = os.path.join(out_dir, 'rubber_log.csv')
        with open(rl_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rubber_all['DAEG'][0].keys()))
            w.writeheader(); w.writerows(rubber_all['DAEG'])

    print(f"\n✅  Results → {ep_path}")

    # ── Final comparison ──────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("  STAGE 5 FINAL SUMMARY")
    print("="*70)
    print(f"  {'Opt':<8} {'Acc_A_before':>13} {'Acc_A_after':>12} "
          f"{'Acc_B_after':>12} {'Forgetting':>11}")
    print("-"*70)
    for s in summaries:
        marker = ('✓ LOW' if s['forgetting'] < 0.03
                  else '→ MILD' if s['forgetting'] < 0.10
                  else '✗ CATASTROPHIC')
        print(f"  {s['optimizer']:<8} {s['acc_A_before']:>13.4f} "
              f"{s['acc_A_after']:>12.4f} {s['acc_B_after']:>12.4f} "
              f"{s['forgetting']:>+10.4f}  {marker}")
    print("="*70)

    adw = next(s for s in summaries if s['optimizer'] == 'AdamW')
    dag = next(s for s in summaries if s['optimizer'] == 'DAEG')
    advantage = adw['forgetting'] - dag['forgetting']
    print(f"\n  DAEG forgetting advantage: {advantage:+.4f} pp "
          f"({'DAEG forgets less' if advantage > 0 else 'AdamW forgets less'})")

    return all_rows, summaries, rubber_all


if __name__ == '__main__':
    run_all()
