"""
FractalMemory — автономное тестовое исследование.
Не требует изменений в daeg-pure или daeg-hybrid.

Тестирует:
1. Последовательное обучение A → B → C (catastrophic forgetting)
2. Активацию старых слепков при новых данных
3. Визуализацию резонанса
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# ── Константы ────────────────────────────────────────────────────────────────
PHI = 1.618033988749895
STATES = ['INIT', 'LEARN', 'CONF', 'PRIDE', 'OVER',
          'UNCERT', 'FOOL', 'CURIOUS', 'SURPRISE', 'BALANCE']


# ── Снимок ───────────────────────────────────────────────────────────────────
@dataclass
class Snapshot:
    embedding: np.ndarray    # нормализованный вектор
    state: str               # одно из 10 состояний
    task_id: int             # A=0, B=1, C=2
    timestamp: int           # батч когда создан
    activation: float = 1.0  # текущая активация [0,1]

    def blink(self, current_time: int, decay: float = 0.005) -> float:
        """
        Мигание: новые активны, старые угасают.
        Используем exp decay + синусоидальную пульсацию.
        """
        age = current_time - self.timestamp
        # Базовое угасание
        base = np.exp(-decay * age)
        # Пульсация с периодом φ (не φ^-k, но φ-кратным)
        period = PHI * (1 + age / 100)
        pulse = 0.5 + 0.5 * np.sin(2 * np.pi * current_time / period)
        self.activation = base * (0.7 + 0.3 * pulse)
        return self.activation


# ── FractalMemory (исправленная версия) ──────────────────────────────────────
class FractalMemory:
    """
    Фрактальная память с исправленными проблемами оригинального псевдокода.

    Ключевые отличия от оригинала:
    - Частота угасает со временем (новые активнее, старые тише)
    - Wave — нормализованный запрос, без decay к нулю
    - Состояния как мягкий фильтр (не жёсткий)
    - Eviction удаляет наименее активные, не самые новые
    """

    def __init__(
        self,
        max_size: int = 256,
        activation_threshold: float = 0.3,
        resonance_threshold: float = 0.5,
        state_same_weight: float = 1.0,
        state_diff_weight: float = 0.4,
    ):
        self.archive: List[Snapshot] = []
        self.max_size = max_size
        self.activation_threshold = activation_threshold
        self.resonance_threshold = resonance_threshold
        self.state_same_weight = state_same_weight
        self.state_diff_weight = state_diff_weight
        self.time = 0

        # Для визуализации
        self.resonance_log: List[dict] = []
        self.activation_log: List[dict] = []

    def add_snapshot(
        self,
        embedding: np.ndarray,
        state: str,
        task_id: int,
    ) -> None:
        emb = embedding / (np.linalg.norm(embedding) + 1e-8)
        snap = Snapshot(
            embedding=emb,
            state=state,
            task_id=task_id,
            timestamp=self.time,
        )
        self.archive.append(snap)

        # Eviction: удаляем наименее активный (не самый новый)
        if len(self.archive) > self.max_size:
            acts = [s.blink(self.time) for s in self.archive]
            min_idx = int(np.argmin(acts))
            self.archive.pop(min_idx)

        self.time += 1

    def query(
        self,
        query_embedding: np.ndarray,
        current_state: str,
        top_k: int = 3,
    ) -> List[Tuple[float, Snapshot]]:
        """
        Запрос: находим резонирующие снимки.
        Возвращает [(resonance_score, snapshot), ...]
        """
        wave = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)

        results = []
        active_count = 0

        for snap in self.archive:
            act = snap.blink(self.time)
            if act < self.activation_threshold:
                continue
            active_count += 1

            # Мягкий фильтр по состоянию
            state_w = (self.state_same_weight if snap.state == current_state
                       else self.state_diff_weight)

            cos_sim = float(np.dot(wave, snap.embedding))
            score = cos_sim * act * state_w

            if score > self.resonance_threshold:
                results.append((score, snap))

        results.sort(key=lambda x: x[0], reverse=True)

        # Логируем
        self.resonance_log.append({
            'time': self.time,
            'active_count': active_count,
            'results_count': len(results),
            'top_score': results[0][0] if results else 0.0,
        })

        return results[:top_k]

    def log_activations(self) -> dict:
        """Логирует текущую активацию всех слепков."""
        by_task = {}
        for snap in self.archive:
            act = snap.blink(self.time)
            tid = snap.task_id
            if tid not in by_task:
                by_task[tid] = []
            by_task[tid].append(act)
        means = {k: float(np.mean(v)) for k, v in by_task.items()}
        self.activation_log.append({'time': self.time, **means})
        return means


# ── Маленькая сеть для тестов ─────────────────────────────────────────────────
class TinyNet(nn.Module):
    def __init__(self, input_dim: int = 20, hidden: int = 64, n_classes: int = 4):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 32),
            nn.ReLU(),
        )
        self.head = nn.Linear(32, n_classes)

    def forward(self, x):
        emb = self.encoder(x)
        return self.head(emb), emb


# ── Синтетические задачи ─────────────────────────────────────────────────────
def make_task(task_id: int, n_samples: int = 400, input_dim: int = 20, n_classes: int = 4):
    """Каждая задача — другое распределение данных."""
    torch.manual_seed(task_id * 42)
    centers = torch.randn(n_classes, input_dim) * 2.0 + task_id * 3.0
    X, y = [], []
    for c in range(n_classes):
        n = n_samples // n_classes
        X.append(centers[c] + torch.randn(n, input_dim) * 0.5)
        y.append(torch.full((n,), c, dtype=torch.long))
    return torch.cat(X), torch.cat(y)


# ── Определение состояния из уверенности ─────────────────────────────────────
def get_state(confidence: float) -> str:
    if confidence > 0.90:
        return 'PRIDE'
    elif confidence > 0.75:
        return 'CONF'
    elif confidence > 0.60:
        return 'BALANCE'
    elif confidence > 0.40:
        return 'LEARN'
    elif confidence > 0.25:
        return 'UNCERT'
    else:
        return 'FOOL'


# ── Обучение с FractalMemory ──────────────────────────────────────────────────
def train_with_memory(
    net: nn.Module,
    tasks: List[Tuple],
    memory: Optional[FractalMemory],
    epochs_per_task: int = 5,
    lr: float = 0.01,
    memory_mix_ratio: float = 0.3,
) -> dict:
    """
    Последовательное обучение A → B → C.
    С памятью: смешиваем текущий батч + снимки из архива.
    Без памяти: стандартное fine-tuning.
    """
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    history = {'task_accs': [], 'all_task_eval': []}

    n_tasks = len(tasks)

    for task_id, (X_task, y_task) in enumerate(tasks):
        task_name = ['A', 'B', 'C'][task_id]
        n = len(X_task)
        batch_size = 32

        for epoch in range(epochs_per_task):
            net.train()
            idx = torch.randperm(n)
            epoch_loss = 0.0

            for start in range(0, n, batch_size):
                batch_idx = idx[start:start + batch_size]
                xb = X_task[batch_idx]
                yb = y_task[batch_idx]

                # Прямой проход
                logits, emb = net(xb)
                loss = F.cross_entropy(logits, yb)

                # Добавляем replay из памяти
                if memory is not None and len(memory.archive) > 0:
                    conf = float(F.softmax(logits, dim=-1).max(dim=-1).values.mean())
                    state = get_state(conf)

                    query_vec = emb.detach().mean(0).numpy()
                    recalled = memory.query(query_vec, state)

                    if recalled:
                        # Используем recalled embeddings как регуляризацию
                        recalled_embs = torch.tensor(
                            np.stack([r[1].embedding for r in recalled]),
                            dtype=torch.float32
                        )
                        # Cosine consistency loss: текущий эмбеддинг не должен
                        # слишком далеко уходить от вспомненных
                        current_mean = F.normalize(emb.mean(0, keepdim=True), dim=-1)
                        recalled_mean = F.normalize(recalled_embs.mean(0, keepdim=True), dim=-1)
                        memory_loss = 1.0 - F.cosine_similarity(current_mean, recalled_mean).mean()
                        loss = loss + memory_mix_ratio * memory_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

                # Сохраняем снимок в память
                if memory is not None and start % (batch_size * 4) == 0:
                    with torch.no_grad():
                        _, emb_snap = net(xb)
                        conf = float(F.softmax(net(xb)[0], dim=-1).max(dim=-1).values.mean())
                        state = get_state(conf)
                    memory.add_snapshot(emb_snap.mean(0).numpy(), state, task_id)
                    memory.log_activations()

        # Оцениваем на всех задачах после текущей
        net.eval()
        task_scores = []
        with torch.no_grad():
            for eval_id, (X_eval, y_eval) in enumerate(tasks):
                logits_eval, _ = net(X_eval)
                pred = logits_eval.argmax(dim=-1)
                acc = (pred == y_eval).float().mean().item()
                task_scores.append(acc)
        history['all_task_eval'].append(task_scores)
        print(f"  После задачи {task_name}: A={task_scores[0]:.2f} "
              f"B={task_scores[1]:.2f} C={task_scores[2]:.2f}")

    return history


# ── Визуализация ─────────────────────────────────────────────────────────────
def visualize(
    history_no_mem: dict,
    history_with_mem: dict,
    memory: FractalMemory,
):
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle('FractalMemory — Тестовое исследование', fontsize=14, fontweight='bold')
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.4, wspace=0.35)

    task_names = ['A', 'B', 'C']
    colors = ['#e74c3c', '#3498db', '#2ecc71']

    # ── График 1: Точность без памяти ────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    evals_no = history_no_mem['all_task_eval']
    x = range(len(evals_no))
    for i, name in enumerate(task_names):
        ax1.plot(x, [e[i] for e in evals_no], color=colors[i],
                 marker='o', label=f'Задача {name}', linewidth=2)
    ax1.axvline(0, color='gray', linestyle='--', alpha=0.5, label='Конец A')
    ax1.axvline(1, color='gray', linestyle=':', alpha=0.5, label='Конец B')
    ax1.set_title('Без памяти (стандартное fine-tuning)')
    ax1.set_xlabel('После задачи')
    ax1.set_ylabel('Точность')
    ax1.legend(fontsize=8)
    ax1.set_ylim(0, 1.05)
    ax1.grid(alpha=0.3)

    # ── График 2: Точность с памятью ─────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    evals_m = history_with_mem['all_task_eval']
    for i, name in enumerate(task_names):
        ax2.plot(x, [e[i] for e in evals_m], color=colors[i],
                 marker='o', label=f'Задача {name}', linewidth=2)
    ax2.axvline(0, color='gray', linestyle='--', alpha=0.5)
    ax2.axvline(1, color='gray', linestyle=':', alpha=0.5)
    ax2.set_title('С FractalMemory')
    ax2.set_xlabel('После задачи')
    ax2.set_ylabel('Точность')
    ax2.legend(fontsize=8)
    ax2.set_ylim(0, 1.05)
    ax2.grid(alpha=0.3)

    # ── График 3: Средняя активация по задачам во времени ────────────────────
    ax3 = fig.add_subplot(gs[1, :])
    if memory.activation_log:
        times = [l['time'] for l in memory.activation_log]
        for i, (name, color) in enumerate(zip(task_names, colors)):
            vals = [l.get(i, 0.0) for l in memory.activation_log]
            ax3.plot(times, vals, color=color, label=f'Задача {name}',
                     linewidth=1.5, alpha=0.8)
        ax3.set_title('Средняя активация слепков по задачам во времени')
        ax3.set_xlabel('Время (шаги)')
        ax3.set_ylabel('Активация')
        ax3.legend()
        ax3.grid(alpha=0.3)

    # ── График 4: Резонанс во времени ────────────────────────────────────────
    ax4 = fig.add_subplot(gs[2, 0])
    if memory.resonance_log:
        rtimes = [l['time'] for l in memory.resonance_log]
        top_scores = [l['top_score'] for l in memory.resonance_log]
        active_counts = [l['active_count'] for l in memory.resonance_log]
        ax4.plot(rtimes, top_scores, color='#9b59b6', linewidth=1.5,
                 label='Лучший резонанс')
        ax4_twin = ax4.twinx()
        ax4_twin.plot(rtimes, active_counts, color='#f39c12', linewidth=1,
                      alpha=0.6, label='Активных слепков')
        ax4_twin.set_ylabel('Активных слепков', color='#f39c12')
        ax4.set_title('Резонанс и активность архива')
        ax4.set_xlabel('Время (шаги)')
        ax4.set_ylabel('Косинусное сходство × активация', color='#9b59b6')
        ax4.grid(alpha=0.3)
        ax4.legend(loc='upper left', fontsize=8)
        ax4_twin.legend(loc='upper right', fontsize=8)

    # ── График 5: Сравнение forgetting ───────────────────────────────────────
    ax5 = fig.add_subplot(gs[2, 1])
    final_no = history_no_mem['all_task_eval'][-1]
    final_mem = history_with_mem['all_task_eval'][-1]
    x_pos = np.arange(3)
    width = 0.35
    ax5.bar(x_pos - width/2, final_no, width, label='Без памяти',
            color='#e74c3c', alpha=0.8)
    ax5.bar(x_pos + width/2, final_mem, width, label='С FractalMemory',
            color='#2ecc71', alpha=0.8)
    ax5.set_title('Итоговая точность после обучения A→B→C')
    ax5.set_xticks(x_pos)
    ax5.set_xticklabels([f'Задача {n}' for n in task_names])
    ax5.set_ylabel('Точность')
    ax5.legend()
    ax5.set_ylim(0, 1.05)
    ax5.grid(alpha=0.3, axis='y')
    for i, (v1, v2) in enumerate(zip(final_no, final_mem)):
        ax5.text(i - width/2, v1 + 0.02, f'{v1:.2f}', ha='center', fontsize=8)
        ax5.text(i + width/2, v2 + 0.02, f'{v2:.2f}', ha='center', fontsize=8)

    plt.savefig('fractal_memory_research.png',
                dpi=150, bbox_inches='tight')
    print("\nГрафик сохранён: fractal_memory_research.png")


# ── Главный эксперимент ───────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("FractalMemory — Тестовое исследование")
    print("=" * 60)

    # Синтетические задачи
    input_dim = 20
    n_classes = 4
    print("\nСоздаём задачи A, B, C...")
    tasks = [make_task(i, n_samples=400, input_dim=input_dim, n_classes=n_classes)
             for i in range(3)]

    # ── Эксперимент 1: Без памяти ─────────────────────────────────────────────
    print("\n[1/2] Обучение БЕЗ FractalMemory...")
    torch.manual_seed(0)
    net_no_mem = TinyNet(input_dim=input_dim, n_classes=n_classes)
    history_no_mem = train_with_memory(net_no_mem, tasks, memory=None, epochs_per_task=5)

    # ── Эксперимент 2: С памятью ──────────────────────────────────────────────
    print("\n[2/2] Обучение С FractalMemory...")
    torch.manual_seed(0)
    net_with_mem = TinyNet(input_dim=input_dim, n_classes=n_classes)
    memory = FractalMemory(
        max_size=256,
        activation_threshold=0.25,
        resonance_threshold=0.4,
        state_same_weight=1.0,
        state_diff_weight=0.4,
    )
    history_with_mem = train_with_memory(
        net_with_mem, tasks, memory=memory, epochs_per_task=5, memory_mix_ratio=0.3
    )

    # ── Статистика архива ─────────────────────────────────────────────────────
    print(f"\n── Статистика архива ──")
    print(f"Слепков в архиве: {len(memory.archive)}")
    task_counts = {}
    for s in memory.archive:
        task_counts[s.task_id] = task_counts.get(s.task_id, 0) + 1
    for tid, count in sorted(task_counts.items()):
        print(f"  Задача {['A','B','C'][tid]}: {count} слепков")

    # Активация по задачам сейчас
    print("\nСредняя активация слепков сейчас:")
    acts = memory.log_activations()
    for tid, mean_act in sorted(acts.items()):
        print(f"  Задача {['A','B','C'][tid]}: {mean_act:.3f}")

    # ── Итоговое сравнение ────────────────────────────────────────────────────
    print("\n── Итоговая точность после A→B→C ──")
    final_no = history_no_mem['all_task_eval'][-1]
    final_mem = history_with_mem['all_task_eval'][-1]
    print(f"{'Задача':<10} {'Без памяти':>12} {'С памятью':>12} {'Δ':>8}")
    print("-" * 44)
    for i, name in enumerate(['A', 'B', 'C']):
        delta = final_mem[i] - final_no[i]
        sign = '+' if delta >= 0 else ''
        print(f"  {name:<8} {final_no[i]:>12.3f} {final_mem[i]:>12.3f} {sign}{delta:>7.3f}")

    avg_no = np.mean(final_no)
    avg_mem = np.mean(final_mem)
    print(f"\n  Среднее: {avg_no:.3f} → {avg_mem:.3f} "
          f"({'+'if avg_mem>=avg_no else ''}{avg_mem-avg_no:.3f})")

    # ── Визуализация ──────────────────────────────────────────────────────────
    print("\nСтроим визуализацию...")
    visualize(history_no_mem, history_with_mem, memory)

    return history_no_mem, history_with_mem, memory


if __name__ == '__main__':
    history_no_mem, history_with_mem, memory = main()
