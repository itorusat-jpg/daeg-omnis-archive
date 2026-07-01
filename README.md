# DAEG OMNIS — Research Archive

Consolidated research archive for the DAEG OMNIS gradient-modulation line — not a distributable package.

Copyright (c) 2026 Pavlov Kirill Leonidovich <itorusat@gmail.com>
All rights reserved.

## Status

**Archive / research history — not a package.** No `pyproject.toml`, no
`LICENSE` file, and no `tests/` directory exist here, intentionally:
this repo consolidates prior research drops (the core 13-stage pipeline,
experimental numpy engine ports, the multi-stage benchmark suite, and
the FractalMemory Concept side research) into one place for reference,
not for `pip install`. For an installable, tested version of the core
pipeline, use `daeg-pure` or the unified `daeg` package instead.

Code quality varies across files — multiple numpy engine versions exist
as historical snapshots, not a single canonical implementation.
`core/` is the most maintained pipeline. `engine/numpy_engine_final.py`
is the latest numpy port kept at the top level; `engine/history/`
holds the superseded iterations (`numpy_engine.py` through `_v5`) for
reference.

## Repository layout

```
daeg-omnis-archive/
├── core/            DAEGOptimizer pipeline and its sub-systems
│   ├── core.py            DAEGOptimizer — master 13-stage pipeline
│   ├── logic.py           PhiLogic — Symmetry/Logic Membrane
│   ├── states.py          DAEGState — 10-state cognitive machine
│   ├── oscillators.py     PhiOscillator — Cantor-set frequency generator
│   ├── memory.py          DAEGMemory — Living Memory (φ-growth law)
│   └── metrics.py         DAEGMetrics — Bayesian confidence estimation
├── engine/          Experimental numpy mirror of the core pipeline
│   ├── numpy_engine_final.py   latest numpy-only port
│   ├── resnet_numpy.py         numpy ResNet building blocks
│   └── history/                superseded iterations (v1 → v5)
├── benchmarks/      Benchmark drivers, models, datasets, training loop
├── fmc/             FractalMemory Concept — resonance-based episodic memory
├── results/         Raw CSV outputs from benchmark runs
└── reports/         Markdown write-ups per benchmark stage
```

## Usage

Not installable — clone and import directly:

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

FractalMemory Concept demo (A→B→C continual-learning mini-benchmark):

```bash
python fmc/fractal_memory_test.py
```

## Tests

None — this is an archive, not a package. See `reports/` for the
narrative write-ups behind each benchmark stage's results instead of a
pytest suite.

## Contact

itorusat@gmail.com
