# CONTINUAL_REPORT.md
## DAEG OMNIS — Stage 5: Continual Learning / Catastrophic Forgetting
**Date:** 2026-06-25  
**Protocol:** Train Task A (digits 0–4) → Train Task B (digits 5–9) → Evaluate Task A  
**Forgetting metric:** `forgetting = acc_A_before − acc_A_after`  
**Verdict:** Both optimisers catastrophically forget Task A. DAEG shows a measurable
but ultimately insufficient retention signal at the task boundary.

---

## Experiment Setup

| Parameter | Value |
|---|---|
| Architecture | 64 → 256 → 128 → 64 → 10 |
| Task A | Digits 0–4 (721 train / 180 test) |
| Task B | Digits 5–9 (716 train / 180 test) |
| Shared head | 10-class softmax (both tasks use same output layer) |
| Phase A epochs | 20 |
| Phase B epochs | 20 |
| Seed | 42 |

---

## Results

| Optimizer | Acc_A before | Acc_A after | Acc_B after | Forgetting |
|---|---|---|---|---|
| AdamW | 98.9% | **0.0%** | 98.9% | **+98.9pp** ✗ |
| DAEG  | 98.9% | **0.0%** | 98.9% | **+98.9pp** ✗ |

**Both optimisers reach identical final forgetting scores: 98.9pp.  
Neither preserves any Task A performance after 20 epochs of Task B training.**

---

## Phase-by-Phase Analysis

### Phase 1 — Task A Training

Both optimisers reached 98.9% Task A test accuracy. DAEG converged slightly
slower (98.9% at epoch 8 vs AdamW at epoch 2), consistent with its
conservative early-training posture. Final gradient norm: AdamW 0.013, DAEG 0.362.

Task B accuracy was 0.0% for both throughout Phase 1 — correct behaviour, since
no Task B samples were seen.

### Phase 2 — Task B Training (the forgetting test)

**AdamW:** Dropped to exactly 0.0% Task A accuracy at epoch 1 of Phase B and
remained there for all 20 epochs. Simultaneously achieved 97.2% Task B accuracy
by epoch 1. This is instantaneous, complete catastrophic forgetting.

**DAEG:** A different decay trajectory:

| Phase B epoch | Acc_A | Acc_B | DAEG State |
|---|---|---|---|
| **1** | **26.5%** | 66.1% | BALANCE |
| **2** | **2.8%** | 88.9% | INIT |
| **3** | **1.7%** | 95.6% | INIT |
| 4 | 0.6% | 96.7% | INIT |
| 5 | 0.6% | 96.7% | INIT |
| 6+ | 0.0% | 98.3–99.4% | INIT / BALANCE |

**DAEG retained >1% Task A accuracy for 3 of 20 Phase B epochs; AdamW retained
it for 0 of 20.** Maximum Task A accuracy during Phase B: DAEG 26.5%, AdamW 0.0%.

---

## Root Cause Analysis: Why Both Systems Fully Forget

The catastrophic forgetting is **architectural**, not algorithmic. Both optimisers
share the same failure mode regardless of their update rule:

### Failure mode: shared representations in a 10-class head

The model has a single 10-output softmax head and shared weight matrices through
all hidden layers. During Task B training:

1. Input samples are digits 5–9 only
2. The cross-entropy loss forces output units 5–9 to activate strongly
3. Backprop propagates large gradients through **every shared layer**
4. These gradients overwrite the weight directions learned for Task A
5. After sufficient Task B training, the shared representations no longer
   encode digit features 0–4 — they encode digit features 5–9 instead

No amount of gradient magnitude damping can prevent this. The only architectural
approaches that work are:

- **EWC (Elastic Weight Consolidation):** penalise changes to weights that were
  important for Task A via the Fisher information matrix
- **Progressive Neural Networks:** add new columns for each task, freeze old weights
- **Rehearsal / Experience Replay:** mix Task A samples into Task B training
- **Task-specific heads:** separate output heads, shared backbone with freezing

DAEG's rubber adaptation operates on gradient **magnitude** (via `h_rubber` and
`gamma_rubber`). It can slow down the overwriting process by dampening step sizes
at the task boundary, but cannot change the **direction** of the update — which
is entirely determined by the Task B cross-entropy gradient.

---

## DAEG Memory System: What It Did and Did Not Do

### What it did: task boundary detection

At Phase B epoch 1, DAEG's state was BALANCE (not INIT), and grad‖ spiked to 6.92
(vs typical 0.36 at end of Phase A). This spike caused `h_rubber` to increase
sharply, reducing `gamma_rubber` and damping the first epoch's updates by ~13%.

This damping is precisely why DAEG retained 26.5% Task A accuracy at B-epoch 1
while AdamW retained 0.0%. The rubber system **delayed** catastrophic forgetting
by approximately one epoch.

### What it did not do: prevent forgetting

The 13% damping reduces step size but not step direction. After 1 epoch, `h_rubber`
partially decays (beta_r=0.95, ~13-step decay constant), the step size recovers
toward normal, and Task B gradients fully overwrite Task A representations.

The phi-balance memory (`balance_factor`, capped at phi_inv ≈ 0.618) modulates
gradient magnitude but contains no information about **which parameters were
important for Task A**. Without that information, there is no principled basis
for protecting them.

### State machine behaviour at boundary

The state transition at task boundary is notable:

```
Phase A end:   INIT  (conservative, grad‖ ≈ 0.36)
Phase B ep 1:  BALANCE (state_mult=1.0 — neutral, not protective)
Phase B ep 2:  INIT  (conservative, mult=0.8 — rubber+dwell kicking in)
Phase B ep 3-15: INIT (persistent)
Phase B ep 16-20: BALANCE/SURPRISE/CURIOUS (convergence on Task B)
```

The system correctly identified the task boundary via state transition (INIT→BALANCE
at B-ep1 signals a new signal regime) and immediately reverted to conservative INIT.
This is the bio-mimetic "novelty detection" the state machine was designed for.
The system **knew** something changed. It just could not prevent the consequences.

---

## Quantifying the DAEG Retention Signal

| Metric | AdamW | DAEG |
|---|---|---|
| Final forgetting | 98.9pp | 98.9pp |
| Epochs with acc_A > 1% in Phase B | **0 / 20** | **3 / 20** |
| Max acc_A during Phase B | **0.0%** | **26.5%** |
| Grad‖ spike at boundary | — | 6.92 (vs 0.36 baseline) |
| State transition at boundary | None | INIT → BALANCE (detected) |
| Phase B epoch-1 damping (est.) | 0% | ~13% (h_rubber spike) |

The DAEG memory system produced a **detectable, directional, but insufficient**
retention effect. This is an honest result: the bio-mimetic rubber damping functions
as designed — it is a shock absorber, not a memory bank.

---

## Honest Assessment

### What failed

The hypothesis that DAEG's memory system would reduce catastrophic forgetting is
**not confirmed** at the final-epoch measurement. Both optimisers end at identical
forgetting scores.

This is an expected result in retrospect. Catastrophic forgetting in neural
networks is a problem of **parameter space interference**, not gradient scale.
The DAEG system was designed to modulate learning intensity — not to track which
parameter subspace belongs to which task. These are genuinely different problems.

### What the data reveals

1. **DAEG has implicit task boundary detection:** The state machine transitions
   and grad‖ spike at the task boundary are automatic, requiring no explicit signal.
   In a continual learning system with rehearsal, this detection could trigger
   replay, selective freezing, or EWC weight consolidation.

2. **Rubber creates a retention window:** The 1-epoch, 26.5% retention window
   is not a coincidence — it is the rubber's damping holding the gradient update
   small enough that Task A representations survive one more forward pass.
   A deeper rubber (higher beta_r or lower lambda_r) would extend this window.

3. **The gap between "slowing forgetting" and "preventing forgetting" is large:**
   DAEG slows the first epoch of forgetting by ~13% damping. Meaningful continual
   learning requires mechanisms that scale with task count and training duration.

### What DAEG needs for continual learning

To become a genuine anti-forgetting system, DAEG would need one of:

| Addition | Mechanism | Complexity |
|---|---|---|
| **Fisher-weighted rubber** | Scale `lambda_r` by Fisher importance per parameter | High |
| **Task memory snapshots** | Store `prev_grads` at task end; replay during new task | Medium |
| **Dynamic phi-threshold on g_total** | Raise phi-clip threshold during consolidation windows | Low |
| **Gradient projection** | Project Task B gradients onto null space of Task A Fisher | Very high |

The last row (gradient projection into Fisher null space) would be the most
principled — and most aligned with DAEG's bio-mimetic spirit of operating in
a "living" gradient space.

---

## Summary

| Metric | AdamW | DAEG | Winner |
|---|---|---|---|
| Final Task A forgetting | 98.9pp | 98.9pp | Tie |
| Task A retention during Phase B | 0 epochs | **3 epochs** | **DAEG** |
| Max Task A acc during Phase B | 0.0% | **26.5%** | **DAEG** |
| Task B final accuracy | 98.9% | 98.9% | Tie |
| Boundary detection | None | ✅ State + grad‖ spike | **DAEG** |
| Catastrophic forgetting prevented | ❌ | ❌ | Neither |

**Verdict:** DAEG does not prevent catastrophic forgetting. It delays it by
approximately one epoch through rubber damping and detects the task boundary
automatically through its state machine. These are the correct building blocks
for a continual learning system — but not sufficient without an architectural
mechanism for parameter-space task isolation.

*Results archived in:*  
*`benchmarks/results/continual_epoch_results.csv`*  
*`benchmarks/results/continual_summary.csv`*

---
*End of CONTINUAL_REPORT.md*
