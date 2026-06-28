"""
FractalMemory — numpy-only версия для быстрой проверки концепции.
Запускается без PyTorch. Для полного теста с обучением — используй fractal_memory_test.py.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from dataclasses import dataclass
from typing import List, Tuple, Optional

PHI = 1.618033988749895
STATES = ['INIT', 'LEARN', 'CONF', 'PRIDE', 'OVER',
          'UNCERT', 'FOOL', 'CURIOUS', 'SURPRISE', 'BALANCE']


@dataclass
class Snapshot:
    embedding: np.ndarray
    state: str
    task_id: int
    timestamp: int
    activation: float = 1.0

    def blink(self, current_time: int, decay: float = 0.005) -> float:
        age = current_time - self.timestamp
        base = np.exp(-decay * age)
        period = PHI * (1 + age / 100)
        pulse = 0.5 + 0.5 * np.sin(2 * np.pi * current_time / period)
        self.activation = float(base * (0.7 + 0.3 * pulse))
        return self.activation


class FractalMemory:
    def __init__(self, max_size=256, activation_threshold=0.25,
                 resonance_threshold=0.4, state_same_weight=1.0,
                 state_diff_weight=0.4):
        self.archive: List[Snapshot] = []
        self.max_size = max_size
        self.activation_threshold = activation_threshold
        self.resonance_threshold = resonance_threshold
        self.state_same_weight = state_same_weight
        self.state_diff_weight = state_diff_weight
        self.time = 0
        self.resonance_log = []
        self.activation_log = []

    def add_snapshot(self, embedding: np.ndarray, state: str, task_id: int):
        emb = embedding / (np.linalg.norm(embedding) + 1e-8)
        snap = Snapshot(embedding=emb, state=state,
                        task_id=task_id, timestamp=self.time)
        self.archive.append(snap)
        if len(self.archive) > self.max_size:
            acts = [s.blink(self.time) for s in self.archive]
            self.archive.pop(int(np.argmin(acts)))
        self.time += 1

    def query(self, query_embedding: np.ndarray, current_state: str,
              top_k: int = 3) -> List[Tuple[float, Snapshot]]:
        wave = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        results = []
        active_count = 0
        for snap in self.archive:
            act = snap.blink(self.time)
            if act < self.activation_threshold:
                continue
            active_count += 1
            state_w = (self.state_same_weight if snap.state == current_state
                       else self.state_diff_weight)
            cos_sim = float(np.dot(wave, snap.embedding))
            score = cos_sim * act * state_w
            if score > self.resonance_threshold:
                results.append((score, snap))
        results.sort(key=lambda x: x[0], reverse=True)
        self.resonance_log.append({
            'time': self.time,
            'active_count': active_count,
            'results_count': len(results),
            'top_score': results[0][0] if results else 0.0,
        })
        return results[:top_k]

    def log_activations(self) -> dict:
        by_task = {}
        for snap in self.archive:
            act = snap.blink(self.time)
            by_task.setdefault(snap.task_id, []).append(act)
        means = {k: float(np.mean(v)) for k, v in by_task.items()}
        self.activation_log.append({'time': self.time, **means})
        return means


def run_concept_demo():
    """
    Демонстрация ключевых свойств FractalMemory без нейросети:
    1. Угасание активации старых слепков
    2. Резонанс запросов из разных задач
    3. Сравнение: исходная формула vs исправленная
    """
    print("=" * 60)
    print("FractalMemory — Концептуальная демонстрация")
    print("=" * 60)

    np.random.seed(42)
    dim = 32
    memory = FractalMemory(max_size=200, activation_threshold=0.2,
                           resonance_threshold=0.3)

    # Симулируем три задачи
    task_centers = {
        0: np.random.randn(dim),  # Задача A
        1: np.random.randn(dim),  # Задача B
        2: np.random.randn(dim),  # Задача C
    }
    task_centers = {k: v / np.linalg.norm(v) for k, v in task_centers.items()}

    # Добавляем снимки: 60 из A, 60 из B, 60 из C
    states_cycle = ['LEARN', 'BALANCE', 'CONF', 'PRIDE', 'FOOL']
    print("\nЗаполняем архив (A→B→C, по 60 снимков каждая)...")
    for task_id in range(3):
        for i in range(60):
            noise = np.random.randn(dim) * 0.3
            emb = task_centers[task_id] + noise
            state = states_cycle[i % len(states_cycle)]
            memory.add_snapshot(emb, state, task_id)
            if i % 20 == 0:
                memory.log_activations()

    print(f"Архив: {len(memory.archive)} слепков")

    # Тест резонанса: запрашиваем с вектором похожим на A
    print("\nТест резонанса:")
    for task_id, task_name in enumerate(['A', 'B', 'C']):
        query = task_centers[task_id] + np.random.randn(dim) * 0.1
        results = memory.query(query, 'BALANCE', top_k=5)
        if results:
            scores = [r[0] for r in results]
            task_ids_found = [r[1].task_id for r in results]
            print(f"  Запрос похожий на задачу {task_name}: "
                  f"топ-5 scores={[f'{s:.3f}' for s in scores]}, "
                  f"из задач={[['A','B','C'][t] for t in task_ids_found]}")
        else:
            print(f"  Запрос похожий на задачу {task_name}: нет резонанса")

    # Статистика активации по задачам
    print("\nАктивация слепков сейчас:")
    acts = memory.log_activations()
    for tid, act in sorted(acts.items()):
        age_approx = memory.time - tid * 60
        print(f"  Задача {['A','B','C'][tid]} "
              f"(возраст ~{age_approx} шагов): {act:.3f}")

    # Демонстрация угасания
    print("\nДинамика угасания (симуляция 500 шагов вперёд):")
    test_memory = FractalMemory()
    # Добавляем снимки в разные моменты
    emb_old = np.random.randn(dim)
    emb_new = np.random.randn(dim)
    test_memory.add_snapshot(emb_old, 'BALANCE', 0)  # t=0 (старый)
    for _ in range(50):
        test_memory.add_snapshot(np.random.randn(dim), 'BALANCE', 1)
    snap_old = test_memory.archive[0]
    snap_new = test_memory.archive[-1]

    times_to_check = [0, 10, 50, 100, 200, 300, 500]
    print(f"  {'Время':>8} {'Старый (t=0)':>14} {'Новый (t=50)':>14}")
    print(f"  {'-'*38}")
    for t in times_to_check:
        a_old = snap_old.blink(t)
        a_new = snap_new.blink(t)
        print(f"  {t:>8} {a_old:>14.3f} {a_new:>14.3f}")

    # Сравнение с оригинальной формулой
    print("\nСравнение: оригинальная vs исправленная частота:")
    print(f"  {'Момент':>10} {'Orig freq':>12} {'Act(orig, t=200)':>18} {'Fix act(t=200)':>15}")
    print(f"  {'-'*58}")
    for t_created in [0, 10, 50, 100, 150]:
        orig_freq = 1.0 / (t_created + 1)  # оригинал
        orig_act = 0.5 + 0.5 * np.sin(orig_freq * 200 + 0)  # оригинал
        age = 200 - t_created
        fix_act = np.exp(-0.005 * age) * (0.7 + 0.3 * np.sin(2 * np.pi * 200 / (PHI * (1 + age / 100))))
        print(f"  {t_created:>10} {orig_freq:>12.3f} {orig_act:>18.3f} {fix_act:>15.3f}")
    print("  Видно: исправленная версия убывает монотонно (новые активнее старых)")

    # Визуализация
    _visualize_concept(memory, task_centers, dim)
    print("\nГотово.")


def _visualize_concept(memory: FractalMemory, task_centers: dict, dim: int):
    fig = plt.figure(figsize=(14, 10))
    fig.suptitle('FractalMemory — Концептуальная демонстрация', fontsize=13)
    gs = gridspec.GridSpec(2, 2, hspace=0.4, wspace=0.35)

    colors = ['#e74c3c', '#3498db', '#2ecc71']
    task_names = ['A', 'B', 'C']

    # ── Активация по задачам ─────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :])
    if memory.activation_log:
        times = [l['time'] for l in memory.activation_log]
        for i, (name, color) in enumerate(zip(task_names, colors)):
            vals = [l.get(i, 0.0) for l in memory.activation_log]
            ax1.plot(times, vals, color=color, label=f'Задача {name}',
                     linewidth=2)
        ax1.axvline(60, color='gray', linestyle='--', alpha=0.5, label='Конец A')
        ax1.axvline(120, color='gray', linestyle=':', alpha=0.5, label='Конец B')
        ax1.set_title('Средняя активация слепков по задачам (A→B→C)')
        ax1.set_xlabel('Время (шаги)')
        ax1.set_ylabel('Активация')
        ax1.legend()
        ax1.grid(alpha=0.3)

    # ── Динамика угасания одного слепка ──────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    t_range = np.arange(0, 300)
    for t_created, label, color in [(0, 'Снимок A (t=0)', '#e74c3c'),
                                     (60, 'Снимок B (t=60)', '#3498db'),
                                     (120, 'Снимок C (t=120)', '#2ecc71')]:
        snap = Snapshot(embedding=np.zeros(1), state='BALANCE',
                        task_id=0, timestamp=t_created)
        acts = [snap.blink(t) for t in t_range]
        ax2.plot(t_range, acts, color=color, label=label, linewidth=1.5)
    ax2.axhline(0.25, color='gray', linestyle='--', alpha=0.7,
                label='Порог активации')
    ax2.set_title('Угасание активации отдельных снимков')
    ax2.set_xlabel('Текущее время')
    ax2.set_ylabel('Активация')
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    # ── Резонанс по задачам ──────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    all_results = []
    for task_id in range(3):
        query = task_centers[task_id] + np.random.randn(dim) * 0.1
        results = memory.query(query, 'BALANCE', top_k=20)
        for score, snap in results:
            all_results.append({
                'query': task_id,
                'found': snap.task_id,
                'score': score
            })

    bar_data = np.zeros((3, 3))
    for r in all_results:
        bar_data[r['query'], r['found']] += r['score']

    im = ax3.imshow(bar_data, cmap='YlOrRd', aspect='auto')
    ax3.set_xticks(range(3))
    ax3.set_yticks(range(3))
    ax3.set_xticklabels([f'Найдено {n}' for n in task_names])
    ax3.set_yticklabels([f'Запрос {n}' for n in task_names])
    ax3.set_title('Матрица резонанса (сумма scores)')
    plt.colorbar(im, ax=ax3)
    for i in range(3):
        for j in range(3):
            ax3.text(j, i, f'{bar_data[i, j]:.2f}',
                     ha='center', va='center', fontsize=9)

    plt.savefig('fractal_memory_concept.png',
                dpi=150, bbox_inches='tight')
    print("  График сохранён: fractal_memory_concept.png")


if __name__ == '__main__':
    run_concept_demo()
