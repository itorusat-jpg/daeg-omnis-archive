# DAEG OMNIS — Symmetry & Stability Edition

**Bio-mimetic gradient modulation system for neural network optimization.**

DAEG OMNIS treats each training step as a moment in a living cognitive cycle.
Rather than applying a fixed learning rate, it modulates gradients through a
cascade of biological analogues: rhythmic oscillation, logical compatibility
sensing, adaptive memory, and state-driven learning intensity.

---

## Core Concepts

### The Cognitive Cycle

The system maintains a 10-state machine that mirrors biological learning phases:

| State | Meaning | Gradient Multiplier |
|---|---|---|
| `INIT` | Initialisation, probing | 0.8× |
| `LEARN` | Active learning phase | 1.2× |
| `CONF` | Consolidating confidence | 1.1× |
| `PRIDE` | High confidence (+ L2 penalty) | 1.3× |
| `OVER` | Over-extended, braking | 0.7× |
| `UNCERT` | High uncertainty, caution | 0.9× |
| `FOOL` | Low gradient / stagnant | 0.5× |
| `CURIOUS` | Exploratory burst | 1.4× |
| `SURPRISE` | Novel pattern encountered | 1.5× |
| `BALANCE` | Steady-state equilibrium | 1.0× |

State transitions are governed by the Phi-Oscillator (Cantor-set frequencies)
and the Symmetry/Logic Membrane. A minimum dwell-time of 2 steps (R6) prevents
rapid oscillation between states.

---

### The Modulation Pipeline

Each gradient tensor passes through 13 sequential stages per training step:

```
Input gradient
    │
    ▼
1.  Φ-Π Engine         — ΦΠ(g, t) = (g + g/φ) + (g + g·e^{i·2π·t/T_p})
    │                    Applies golden-ratio spatial recursion + π temporal oscillation.
    │                    Returns |complex result| — real-valued, φ-harmonically shaped.
    ▼
2.  Symmetry Membrane  — Dynamic Logic Membrane (R3)
    │                    Maps loss/confidence deltas to Fibonacci-coded indices.
    │                    Computes compatibility coefficient compat ∈ [0, 1].
    │                    compat < 0.20 → lock state to UNCERT.
    ▼
3.  State Selection    — Cantor oscillator → nearest-neighbour state mapping
    │                    R4 warmup: force LEARN for first φ⁻¹ fraction of training.
    │                    R6 dwell: minimum 2 steps before any transition commits.
    ▼
4.  Meta-Auto-Tuner   — Adjusts base_lr, η, T_p, λ_rubber by cognitive state.
    │                    φ-harmonic rules: UNCERT→T_p×φ⁻¹, PRIDE→lr×φ⁻¹, etc.
    │                    γ_step dampens η during discrete MetaTuner jumps.
    ▼
5.  Fisher / Rubber   — Per-parameter auto-rubber:
    │                    h_rel = h_rubber / (h_rubber + EMA(h_rubber))
    │                    λ_auto = λ_base × (1 + φ × h_rel)  ∈ [λ_base, λ_base·φ²]
    │                    Fisher protection layers on top for consolidated tasks.
    ▼
6.  Confidence        — Bayesian confidence: λ·C_entropy + (1-λ)·C_marginal
    │                    + 0.1·exp(-‖g‖) gradient-uncertainty correction.
    ▼
7.  Living Memory     — φ-growth law: |M_t| = M_0 · φ^{⌊t/τ_M⌋}
    │                    balance_factor = ξ · (|M_t| / (C_t · φ))  capped at φ⁻¹ (R1)
    ▼
8.  Meta-Regulation   — M_t = σ(w · [C, δ, ∂L/∂t, ∂C/∂t, R(t)])
    │                    g_delta = 2/(1+e^{-3δ_norm}) - 1
    │                    g_total = g_delta · (1 + η_eff · (M_t·γ_r − 0.5)) · (1 + balance)
    ▼
9.  Anti-Vanishing    — If ‖g‖ < threshold: g_total × (threshold / ‖g‖)
    ▼
10. Clip [-φ, φ]      — R2: natural harmonic ceiling on gradient amplification.
    ▼
11. PRIDE L2          — R5: when state=PRIDE, gradient += φ⁻¹·C_t·gradient
    │                    Confidence-scaled weight decay on overconfident states.
    ▼
12. Consolidation     — Fisher elastic pull: Δg += φ⁻¹ · F_i · (θ - θ_A)
    │                    Active only during consolidation phase after task boundary.
    ▼
13. Momentum          — g_out = gradient · g_total · state_mult + μ · prev_grad
    ▼
Output: modulated gradient (same shape as input)
```

---

### Auto-Rubber: Anomaly-Driven Damping

The key insight from Stage 3-4 benchmarks: rubber damping should react to
*relative anomalies*, not absolute gradient magnitude.

```python
# Standard rubber (naive): always damps by the same amount
gamma = 1 / (1 + lambda * h_rubber)

# Auto-rubber (validated): only fires during anomalous spikes
h_ema   = 0.95 * h_ema + 0.05 * h_rubber     # rolling "normal" level
h_rel   = h_rubber / (h_rubber + h_ema)        # 0 when normal, 1 during spike
lambda_t = lambda_base * (1 + φ * h_rel)       # ∈ [base, base·φ²]
gamma   = 1 / (1 + lambda_t * h_rubber)
```

Result: λ_auto stabilises in the range [1.58, 2.34] during normal training,
spiking toward φ² ≈ 2.618 only when h_rubber anomalously exceeds its own EMA.
Measured improvement over fixed λ: +0.3–0.8 percentage points accuracy under
20–60% label noise, zero degradation on clean data.

---

### Fisher-Weighted Protection (Continual Learning)

When training sequential tasks, DAEG OMNIS activates per-parameter protection:

```python
# After Task A — accumulate Fisher information:
for batch in task_a_data:
    daeg.accumulate_fisher({f'W_{i}': grad_flat for i, grad_flat in enumerate(grads)})

# Finalise — stores Fisher norms and weight snapshot θ_A:
daeg.finalise_task({f'W_{i}': weight_flat for i, weight_flat in enumerate(weights)})

# During Task B — protection is automatic:
# lambda_r_i = lambda_r_base × (1 + φ × F_norm_i)
# Critical parameters: lambda up to lambda_base × φ² ≈ 2.62 (strong damping)
# Unimportant parameters: lambda stays at lambda_base (no overhead)
```

Task boundary detection (consolidated automatically):
- `grad_norm > φ × rolling_mean_grad_norm`, OR
- State machine transitions rapidly (2 consecutive boundary signals)
- Triggers consolidation phase lasting `⌊τ_M × φ⁻¹⌋` steps

---

## Quick Start

```python
import torch
import torch.nn as nn
import torch.optim as optim
from daeg.core import DAEGOptimizer

config = {
    'meta_regulator': {'phi': 1.61803398875, 'delta_max': 1.0, 'eta': 0.5},
    'model_params':   {'vanishing_threshold': 1e-6, 'mu': 0.9,
                       'lambda_conf': 0.7, 'base_lr': 0.001},
    'rubber_params':  {'beta': 0.95, 'lambda_rubber': 1.0},
    'phi_pi_params':  {'T_p': 100.0},
    'states':         {'theta_pride': 0.8, 'theta_fool': 0.3, 'epsilon_loss': 0.01},
    'memory_system':  {'m_0': 0.1, 'tau_m': 100, 'xi': 0.3, 't_0': 1.0},
    'training':       {'total_steps': n_epochs * steps_per_epoch},
}

model     = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 10))
optimizer = optim.SGD(model.parameters(), lr=config['model_params']['base_lr'])
daeg      = DAEGOptimizer(config)

for epoch in range(n_epochs):
    for X_batch, y_batch in dataloader:
        optimizer.zero_grad()
        out  = model(X_batch)
        loss = criterion(out, y_batch)
        loss.backward()

        with torch.no_grad():
            probs  = torch.softmax(out.detach(), dim=-1).mean(dim=0)
            rhythm = current_step / total_steps
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.copy_(
                        daeg.modulate_gradient(
                            param.grad, probs, loss.item(), rhythm, id(param)
                        )
                    )
                    # Optional: consolidation penalty during continual learning
                    penalty = daeg.get_consolidation_penalty(str(id(param)), param.data)
                    if penalty is not None:
                        param.grad.add_(penalty)

        optimizer.step()
```

---

## Configuration Reference

| Key | Default | Description |
|---|---|---|
| `phi` | 1.61803… | Golden ratio φ — drives all harmonic scaling |
| `delta_max` | 1.0 | Max uncertainty gap δ fed into meta-regulator |
| `eta` | 0.5 | Meta-regulator sensitivity (auto-tuned during training) |
| `base_lr` | 0.001 | Base SGD learning rate (auto-tuned during training) |
| `mu` | 0.9 | Momentum coefficient |
| `lambda_conf` | 0.7 | Weight of entropy confidence vs marginal confidence |
| `lambda_rubber` | 1.0 | Base rubber damping strength |
| `beta` (rubber) | 0.95 | EMA decay for h_rubber accumulation |
| `T_p` | 100.0 | Phi-Pi operator period (auto-tuned during training) |
| `theta_pride` | 0.8 | Confidence threshold above which PRIDE-L2 activates |
| `theta_fool` | 0.3 | Confidence threshold below which FOOL state activates |
| `m_0` | 0.1 | Initial living memory volume |
| `tau_m` | 100 | Steps between memory φ-growth events (min 10) |
| `xi` | 0.3 | Memory-to-confidence balance gain |
| `total_steps` | 0 | Total training steps (enables R4 warmup; set before training) |

---

## Validated Benchmark Results

| Stage | Setup | Key Finding |
|---|---|---|
| 1 | Digits MLP (baseline) | Identified 3 compounding failure modes; R1–R3 applied |
| 2 | Deep MLP 256-128-64 | First stable cognitive cycle observed; −1.6pp vs AdamW |
| 3 | ResNet-equiv, CIFAR-10 scale | Gap narrowed to −0.5pp; grad std **40× lower** than AdamW |
| 4 | 0–60% label noise | Fewer loss spikes than AdamW/Lion at 40–60% noise; state transitions = noise sensor |
| 5 | Continual (Task A → B) | Fisher delays forgetting; task boundary auto-detected |

Auto-Rubber (v3) noise-stability results:

| Noise | Baseline (fixed λ) | Auto-Rubber | Δ |
|---|---|---|---|
| 0% | 96.39% | 96.39% | 0 |
| 20% | 95.83% | **96.39%** | +0.56pp |
| 40% | 95.00% | **95.28%** | +0.28pp |
| 60% | 90.00% | **90.83%** | +0.83pp |

---

## Architecture Overview

```
daeg/
├── core.py          DAEGOptimizer — master pipeline
├── logic.py         PhiLogic — Symmetry/Logic Membrane (iterative kappa)
├── states.py        DAEGState — 10-state machine with Cantor-freq mapping + R6
├── oscillators.py   PhiOscillator — Cantor-set frequency generator
├── memory.py        DAEGMemory — Living Memory with φ-growth law + R1
├── metrics.py       DAEGMetrics — Bayesian confidence estimation
├── fisher.py        FisherMemory + ConsolidationState — continual learning
├── meta_tuner.py    MetaAutoTuner — φ-harmonic hyper-parameter regulation
└── embeddings.py    PhiEmbedding — Zeckendorf φ-decay position vectors

benchmarks/
└── numpy_engine.py  DAEGPort — 1:1 numpy mirror of core.py for verification

app.py               Streamlit dashboard (live metrics: auto_lambda, gamma_step,
                     cognitive state, balance_factor)
```

---

## Design Principles

**No standard ML regularisers.** DAEG OMNIS does not use dropout, batch
normalisation, AdamW weight decay, or learning rate schedules. Every
stabilisation mechanism derives from the φ-harmonic framework: the golden
ratio provides the natural scale for ceilings (φ²), floors (φ⁻²), and
transition thresholds across all components.

**Numerical stability by construction.** The clip to [−φ, φ] (R2) and
balance_factor ceiling at φ⁻¹ (R1) guarantee that g_total is always finite
and bounded. Zero NaN/Inf events across all 36 Stage 4 experiments.

**Interpretability as a feature.** The cognitive state sequence is a
diagnostic signal: prolonged UNCERT → training has stalled; CURIOUS/SURPRISE
bursts → model is adapting to new structure; state transition frequency
correlates with dataset noise level.
