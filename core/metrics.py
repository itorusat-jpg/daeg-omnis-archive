"""
benchmarks/metrics.py
Metric collection utilities for DAEG OMNIS benchmark suite.

Stability definition (per audit spec):
  - Gradient norm variance across batches in an epoch
  - Loss spike frequency: count of steps where loss > mean + 2*std
"""
import time
import numpy as np
import torch


class EpochMetrics:
    """Accumulates per-epoch statistics."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.losses = []
        self.grad_norms = []
        self.correct = 0
        self.total = 0
        self.start_time = time.time()

    def update(self, loss: float, grad_norm: float, n_correct: int, n_total: int):
        self.losses.append(loss)
        self.grad_norms.append(grad_norm)
        self.correct += n_correct
        self.total += n_total

    def summary(self) -> dict:
        losses = np.array(self.losses)
        gnorms = np.array(self.grad_norms)
        mean_loss = float(np.mean(losses))
        spike_threshold = mean_loss + 2 * float(np.std(losses))
        n_spikes = int(np.sum(losses > spike_threshold))

        return {
            'train_loss':      mean_loss,
            'train_acc':       self.correct / max(self.total, 1),
            'grad_norm_mean':  float(np.mean(gnorms)),
            'grad_norm_std':   float(np.std(gnorms)),
            'loss_spikes':     n_spikes,
            'epoch_time_s':    time.time() - self.start_time,
        }


def compute_grad_norm(model: torch.nn.Module) -> float:
    """L2 norm of all parameter gradients concatenated."""
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += p.grad.data.norm(2).item() ** 2
    return total ** 0.5


def evaluate(model, loader, criterion, device) -> dict:
    """Run one full evaluation pass, return loss and accuracy."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_loss += criterion(out, y).item() * y.size(0)
            correct += out.argmax(1).eq(y).sum().item()
            total += y.size(0)
    model.train()
    return {
        'test_loss': total_loss / max(total, 1),
        'test_acc':  correct / max(total, 1),
    }
