# DAEG OMNIS — Research Archive

**Bio-mimetic gradient modulation system for neural network optimization — research consolidation.**

This repository consolidates the DAEG OMNIS research line into one place:
the core 13-stage gradient modulation pipeline, the experimental numpy
engine variants, the multi-stage benchmark suite (MNIST / Fashion / CIFAR /
label-noise / continual-learning), and the FractalMemory Concept (FMC) side
research into resonance-based episodic memory for catastrophic forgetting.

This is a consolidation/archive repo — code was gathered from prior
research drops, not freshly authored here. See `reports/` for the
narrative write-ups behind each benchmark stage, and `README_ORIGINAL.md`
for the original detailed technical writeup of the 13-stage pipeline.

Note: this is a separate repository from any other "daeg-omnis"-named
project — it holds only the research/benchmark archive, not a
production API/client/Docker deployment.

---

## Repository Layout

```
daeg-omnis-archive/
├── core/        DAEGOptimizer pipeline and its sub-systems
│   ├── core.py          DAEGOptimizer — master 13-stage pipeline
│   ├── logic.py         PhiLogic — Symmetry/Logic Membrane
│   ├── states.py        DAEGState — 10-state cognitive machine
│   ├── oscillators.py   PhiOscillator — Cantor-set frequency generator
│   └── memory.py        DAEGMemory — Living Memory (φ-growth law)
│   └── metrics.py       DAEGMetrics — Bayesian confidence estimation
├── engine/      Experimental numpy mirrors of the core pipeline
│   ├── numpy_engine*.py     successive numpy-only ports (v2 → v5, "final")
│   └── resnet_numpy.py      numpy ResNet building blocks
├── benchmarks/  Benchmark drivers, models, datasets, training loop
│   ├── datasets.py, models.py, train.py, fisher.py, meta_tuner.py
│   ├── run_stage2.py … run_stage5.py   staged benchmark progression
│   ├── run_benchmark.py
│   └── app.py            Streamlit live-metrics dashboard
├── fmc/         FractalMemory Concept — resonance-based episodic memory
│   ├── fractal_memory_concept.py    concept demo (resonance + decay dynamics)
│   └── fractal_memory_test.py       A→B→C continual-learning mini-benchmark
├── results/     Raw CSV outputs from benchmark runs
└── reports/     Markdown write-ups per benchmark stage
    ├── MNIST_REPORT.md, FASHION_REPORT.md, CIFAR_REPORT.md
    ├── NOISE_REPORT.md, CONTINUAL_REPORT.md
    └── FINAL_RESEARCH_REPORT.md
```

---

## Quick Start

```python
import torch
import torch.nn as nn
import torch.optim as optim
from core.core import DAEGOptimizer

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
        optimizer.step()
```

## FractalMemory Concept (FMC)

```
python fmc/fractal_memory_test.py
```

Runs an A→B→C continual-learning mini-benchmark comparing accuracy with
and without a resonance-based episodic memory archive. See the FMC source
files for the underlying resonance/decay mechanics, and the mini-report
delivered alongside this archive for the numeric result interpretation.

---

## Status

This repository is a **private research archive** — code quality varies
across files (multiple numpy engine versions exist side-by-side as
historical snapshots, not a single canonical implementation). Treat
`core/` as the most maintained pipeline and `engine/numpy_engine_v5.py` /
`numpy_engine_final.py` as the latest numpy ports.
