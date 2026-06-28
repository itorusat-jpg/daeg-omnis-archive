"""
benchmarks/numpy_engine.py

Pure-numpy MLP training engine with faithful DAEG port.

Architecture: input → 128 → 64 → 10  (ReLU activations, softmax output)
Loss:         Cross-entropy
All operations are equivalent to the PyTorch version in train.py.

DAEG port notes:
  - phi_pi_operator  : applied to gradient arrays as complex numbers
  - kappa / compat   : identical iterative implementation from logic.py
  - memory growth    : identical phi-exponent law from memory.py
  - state machine    : identical Cantor-freq + resonance logic from states.py
  - g_delta formula  : identical normalised sigmoid from fixed core.py
  - momentum         : identical mu * prev_grad accumulation
"""

import numpy as np
import time

PHI     = (1 + np.sqrt(5)) / 2
PHI_INV = 1.0 / PHI

# ══════════════════════════════════════════════════════════════════════
#  MLP — forward / backward
# ══════════════════════════════════════════════════════════════════════

def init_mlp(layer_sizes, seed=42):
    """He-initialised weights for ReLU MLP."""
    rng = np.random.default_rng(seed)
    params = []
    for i in range(len(layer_sizes) - 1):
        fan_in = layer_sizes[i]
        W = rng.standard_normal((fan_in, layer_sizes[i+1])).astype(np.float64) \
            * np.sqrt(2.0 / fan_in)
        b = np.zeros(layer_sizes[i+1], dtype=np.float64)
        params.append({'W': W, 'b': b})
    return params


def relu(x):
    return np.maximum(0.0, x)


def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(probs, y_onehot):
    return -np.mean(np.sum(y_onehot * np.log(probs + 1e-9), axis=1))


def forward(params, X):
    """Returns (probs, cache) where cache holds pre- and post-activations."""
    cache = []
    h = X
    for i, p in enumerate(params):
        z = h @ p['W'] + p['b']
        if i < len(params) - 1:
            a = relu(z)
        else:
            a = softmax(z)
        cache.append({'h_in': h, 'z': z, 'a': a})
        h = a
    return h, cache          # h = probs at output layer


def backward(params, cache, y_onehot):
    """Backprop → returns list of {'dW', 'db'} matching params order."""
    grads = [None] * len(params)
    n = y_onehot.shape[0]

    # Output layer delta (softmax + cross-entropy combined)
    delta = (cache[-1]['a'] - y_onehot) / n

    for i in reversed(range(len(params))):
        h_in = cache[i]['h_in']
        dW   = h_in.T @ delta
        db   = delta.sum(axis=0)
        grads[i] = {'dW': dW, 'db': db}
        if i > 0:
            dh    = delta @ params[i]['W'].T
            delta = dh * (cache[i-1]['z'] > 0).astype(np.float64)  # ReLU mask

    return grads


def compute_accuracy(probs, y_int):
    return np.mean(probs.argmax(axis=1) == y_int)


def compute_grad_norm(grads):
    total = 0.0
    for g in grads:
        total += np.sum(g['dW'] ** 2) + np.sum(g['db'] ** 2)
    return float(np.sqrt(total))


# ══════════════════════════════════════════════════════════════════════
#  Task 4: Fisher-Weighted Rubber (numpy port of daeg/fisher.py)
# ══════════════════════════════════════════════════════════════════════

class FisherMemoryPort:
    """
    Diagonal Fisher Information accumulator and per-parameter lambda_r provider.
    Numpy port of daeg/fisher.py — mathematically identical.
    """
    def __init__(self, lambda_r_base=1.0, tau_m=100.0):
        self.lambda_r_base  = float(lambda_r_base)
        self.n_consolidate  = int(np.floor(max(tau_m, 10.0) * PHI_INV))
        self._accum: dict   = {}
        self._n_accum       = 0
        self.fisher_norm: dict = {}
        self.theta_A: dict  = {}
        self.has_snapshot   = False

    def accumulate(self, grads: dict):
        for key, g in grads.items():
            g_flat = np.asarray(g, dtype=np.float64).ravel()
            if key not in self._accum:
                self._accum[key] = np.zeros_like(g_flat)
            self._accum[key] += g_flat ** 2
        self._n_accum += 1

    def finalise(self):
        if self._n_accum == 0: return
        for key in self._accum:
            f_raw = self._accum[key] / self._n_accum
            self.fisher_norm[key] = float(np.sqrt(np.mean(f_raw ** 2)))
        if self.fisher_norm:
            f_max = max(self.fisher_norm.values()) + 1e-9
            for key in self.fisher_norm:
                self.fisher_norm[key] /= f_max

    def snapshot_weights(self, params_flat: dict):
        """params_flat: {key: numpy_array}"""
        self.theta_A     = {k: v.copy() for k, v in params_flat.items()}
        self.has_snapshot = True

    def reset_accumulation(self):
        self._accum = {}; self._n_accum = 0

    def get_lambda(self, param_key: str) -> float:
        if not self.has_snapshot: return self.lambda_r_base
        f = self.fisher_norm.get(param_key, 0.0)
        return self.lambda_r_base * (1.0 + PHI * f)

    def get_penalty(self, param_key: str, theta_current: np.ndarray) -> np.ndarray:
        if not self.has_snapshot or param_key not in self.theta_A:
            return np.zeros_like(theta_current)
        f    = self.fisher_norm.get(param_key, 0.0)
        diff = (theta_current.ravel() - self.theta_A[param_key].ravel())
        return (PHI_INV * f * diff).reshape(theta_current.shape)


class ConsolidationStatePort:
    """Numpy port of daeg/fisher.py ConsolidationState."""
    def __init__(self, tau_m=100.0):
        self.n_consolidate    = int(np.floor(max(tau_m, 10.0) * PHI_INV))
        self._active          = False
        self._steps_remaining = 0
        self._rolling_gn      = 0.0
        self._boundary_count  = 0
        self._boundary_thresh = 2

    @property
    def is_active(self): return self._active

    def update(self, grad_norm: float, state_changed: bool) -> bool:
        self._rolling_gn = PHI_INV * self._rolling_gn + (1.0 - PHI_INV) * grad_norm
        triggered = False
        if self._active:
            self._steps_remaining -= 1
            if self._steps_remaining <= 0:
                self._active = False
        else:
            gn_spike = (self._rolling_gn > 1e-6 and
                        grad_norm > PHI * self._rolling_gn)
            if gn_spike or state_changed:
                self._boundary_count += 1
            else:
                self._boundary_count = max(0, self._boundary_count - 1)
            if self._boundary_count >= self._boundary_thresh:
                self._active          = True
                self._steps_remaining = self.n_consolidate
                self._boundary_count  = 0
                triggered             = True
        return triggered


# ══════════════════════════════════════════════════════════════════════
#  Task 3: Meta-Auto-Tuner (numpy port of daeg/meta_tuner.py)
# ══════════════════════════════════════════════════════════════════════

PHI_INV2 = PHI_INV ** 2   # ≈ 0.382

def _clamp(v, lo, hi): return max(lo, min(hi, v))

LR_BOUNDS     = (1e-5,  1e-2)
ETA_BOUNDS    = (1e-2,  2.0)
TP_BOUNDS     = (1.0,   1000.0)
LAMBDA_BOUNDS = (0.1,   PHI ** 2)


class MetaTunerPort:
    """Numpy port of daeg/meta_tuner.py MetaAutoTuner."""
    def __init__(self, init_lr=0.001, init_eta=0.5, init_T_p=100.0,
                 init_lambda_r=1.0, min_dwell=3):
        self.base_lr    = float(init_lr)
        self.eta        = float(init_eta)
        self.T_p        = float(init_T_p)
        self.lambda_r   = float(init_lambda_r)
        self.min_dwell  = int(min_dwell)
        self._cooldown  = int(np.ceil(PHI ** 2))
        self._cd_left   = 0
        self._dwell     = 0
        self._last_state = None
        self._loss_ema  = None
        self.history    = []

    def step(self, state, grad_norm, loss):
        if self._loss_ema is None: self._loss_ema = loss
        else: self._loss_ema = PHI_INV2 * loss + (1 - PHI_INV2) * self._loss_ema
        if state == self._last_state: self._dwell += 1
        else: self._dwell = 1; self._last_state = state
        if self._cd_left > 0: self._cd_left -= 1; return None
        if self._dwell < self.min_dwell: return None

        adj = self._adj(state, loss)
        if adj is None: return None

        self.base_lr  = _clamp(self.base_lr  * adj.get('lr_scale',   1.0), *LR_BOUNDS)
        self.eta      = _clamp(self.eta       + adj.get('eta_delta',  0.0), *ETA_BOUNDS)
        self.T_p      = _clamp(self.T_p      * adj.get('T_p_scale',  1.0), *TP_BOUNDS)
        self.lambda_r = _clamp(self.lambda_r * adj.get('lr_scale_r', 1.0), *LAMBDA_BOUNDS)

        self._cd_left = self._cooldown
        self._dwell   = 0
        res = {'base_lr': self.base_lr, 'eta': self.eta,
               'T_p': self.T_p, 'lambda_r': self.lambda_r, 'trigger': state}
        self.history.append(res)
        return res

    def _adj(self, state, loss):
        trend = (loss - self._loss_ema) if self._loss_ema else 0.0
        if state == 'UNCERT':   return {'T_p_scale': PHI_INV, 'eta_delta': PHI_INV2}
        if state == 'SURPRISE': return {'lr_scale_r': PHI}
        if state == 'PRIDE':    return {'lr_scale': PHI_INV}
        if state == 'FOOL':     return {'lr_scale': PHI}
        if state == 'INIT' and trend > 0: return {'T_p_scale': PHI}
        if state == 'OVER':     return {'lr_scale': PHI_INV, 'eta_delta': -PHI_INV2}
        if state == 'CURIOUS' and self._dwell > self.min_dwell * 2:
            return {'eta_delta': -PHI_INV2}
        return None


class PhiLogicPort:
    """Iterative kappa — identical to fixed logic.py."""
    def __init__(self, max_depth=3):
        self.max_depth  = max_depth
        self.props      = {}   # name → index

    def _fib(self, n):
        a, b = 0, 1
        for _ in range(n):
            a, b = b, a + b
        return a

    def _kappa(self, name, index):
        is_neg  = name.startswith('not_')
        if is_neg:
            pos_val = self._fib(2 * index)
            neg_val = self._fib(2 * index - 1)
        else:
            pos_val = self._fib(2 * index - 1)
            neg_val = self._fib(2 * index)
        for _ in range(self.max_depth):
            pos_val, neg_val = (pos_val + neg_val * PHI_INV,
                                neg_val + pos_val * PHI_INV)
        return pos_val

    def prop(self, name):
        if name not in self.props:
            self.props[name] = len(self.props) + 1
        return name, self.props[name]

    def get_compatibility(self, p_names_idxs, c_names_idxs):
        total_p = sum(self._kappa(n, i) for n, i in p_names_idxs)
        total_c = sum(self._kappa(n, i) for n, i in c_names_idxs)
        ideal   = PHI * total_c
        diff    = abs(total_p - ideal)
        return 1.0 / (1.0 + diff)

    def get_dynamic_compatibility(self, loss_delta, conf_delta, rhythm):
        """R3: dynamic compat — mirrors logic.py get_dynamic_compatibility()."""
        loss_abs = abs(loss_delta)
        if loss_abs < 0.01:   p_idx = 1
        elif loss_abs < 0.05: p_idx = 2
        elif loss_abs < 0.20: p_idx = 3
        else:                  p_idx = 4

        conf_abs = abs(conf_delta)
        if conf_abs < 0.02:   q_idx = 1
        elif conf_abs < 0.08: q_idx = 2
        elif conf_abs < 0.20: q_idx = 3
        else:                  q_idx = 4

        if rhythm > 0.7 and p_idx > 1:
            p_idx -= 1

        kp   = self._kappa(f'signal_{p_idx}',    p_idx)
        kq   = self._kappa(f'knowledge_{q_idx}', q_idx)
        diff = abs(kp - PHI * kq)
        return 1.0 / (1.0 + diff)


class PhiOscillatorPort:
    """Cantor-based oscillator — identical to fixed oscillators.py."""
    def __init__(self, n_freqs=8):
        self.freqs = self._cantor(n_freqs)

    def _cantor(self, n):
        freqs     = [0.5]
        intervals = [(0.0, 1.0)]
        while len(freqs) < n:
            new_ivs = []
            for lo, hi in intervals:
                t        = (hi - lo) / 3.0
                left_hi  = lo + t
                right_lo = hi - t
                new_ivs.append((lo, left_hi))
                new_ivs.append((right_lo, hi))
                freqs.append((left_hi + right_lo) / 2.0)
                if len(freqs) >= n:
                    break
            intervals = new_ivs
        return np.array(freqs[:n])

    def get_current_state(self, t, signal):
        scores  = np.abs(np.cos(2 * np.pi * self.freqs * t + signal))
        best    = int(np.argmax(scores))
        return self.freqs[best], scores[best]


STATE_MAP = {
    "INIT":     0.056, "LEARN":    0.167, "CONF":     0.222,
    "PRIDE":    0.278, "OVER":     0.389, "UNCERT":   0.500,
    "FOOL":     0.611, "CURIOUS":  0.722, "SURPRISE": 0.833,
    "BALANCE":  0.944,
}
STATE_MULT = {
    "INIT": 0.8, "LEARN": 1.2, "CONF": 1.1, "PRIDE": 1.3,
    "OVER": 0.7, "UNCERT": 0.9, "FOOL": 0.5, "CURIOUS": 1.4,
    "SURPRISE": 1.5, "BALANCE": 1.0,
}


def _nearest_state(freq, resonance):
    best, best_d = "BALANCE", float('inf')
    for s, f in STATE_MAP.items():
        d = abs(freq - f)
        if d < best_d:
            best_d, best = d, s
    # resonance secondary signal (identical to fixed states.py)
    if resonance < 0.4:
        shadow = {"INIT": "CONF", "PRIDE": "OVER", "UNCERT": "FOOL",
                  "LEARN": "CONF", "CURIOUS": "OVER",
                  "BALANCE": "FOOL", "SURPRISE": "OVER"}
        best = shadow.get(best, best)
    elif resonance < 0.7:
        shift = {"BALANCE": "OVER", "INIT": "LEARN"}
        best  = shift.get(best, best)
    return best


class DAEGPort:
    """
    Numpy-native DAEG modulator.
    Mathematically identical to DAEGOptimizer.modulate_gradient() in core.py.
    Operates on flat gradient arrays instead of torch tensors.
    """
    def __init__(self, cfg):
        mr  = cfg['meta_regulator']
        mp  = cfg['model_params']
        rp  = cfg['rubber_params']
        pp  = cfg['phi_pi_params']
        ms  = cfg['memory_system']
        st  = cfg['states']

        self.phi       = float(mr['phi'])
        self.phi_inv   = 1.0 / self.phi
        self.delta_max = float(mr['delta_max'])
        self.eta       = float(mr['eta'])
        self.v_thresh  = float(mp['vanishing_threshold'])
        self.mu        = float(mp['mu'])
        self.lam_conf  = float(mp['lambda_conf'])
        self.beta_r    = float(rp['beta'])
        self.lam_r     = float(rp['lambda_rubber'])
        self.lam_r_base = float(rp['lambda_rubber'])  # авто-резина читает только это
        self.T_p       = float(pp['T_p'])
        self.m0        = float(ms['m_0'])
        self.tau_m     = max(float(ms['tau_m']), 10.0)
        self.xi        = float(ms['xi'])

        # weights (identical to _calculate_phi_weights)
        p  = self.phi;  pi = self.phi_inv
        w  = np.array([p, 1.0, pi, pi**2, p])
        self.weights = w / w.sum()

        # state
        self.h_rubber      = 0.0
        self.mem_step      = 0
        self.mem_vol       = self.m0
        self.prev_loss     = None
        self.prev_conf     = None
        self.prev_gn       = None
        self.prev_grads    = {}
        self.current_state = "BALANCE"
        self.global_step   = 0

        # Резиновый Познавательный Контур (из РЕЗИНОВЫЙ_ПОЗНАВАТЕЛЬНЫЙ_КОНТУР.txt)
        # Три независимых H с разными λ — каждый компонент адаптируется в своём ритме
        # λ_meta=5.0  — мета-регулятор: средняя чувствительность
        # λ_mem=3.0   — память: инерционна, реагирует медленнее
        # λ_step=7.0  — eta/шаг: чувствителен к изменениям
        self._h_meta     = 0.0   # память о прогибе мета-регулятора
        self._h_mem      = 0.0   # память о прогибе balance_factor
        self._h_step     = 0.0   # память о прогибе eta
        self._lam_meta   = 5.0
        self._lam_mem    = 3.0
        self._lam_step   = 7.0
        self._beta_cog   = 0.95  # единый β для всех трёх
        self._prev_mt    = 0.0   # предыдущий M_t для H_meta
        self._prev_bal   = 0.0   # предыдущий balance_factor для H_mem
        self._prev_eta   = self.eta  # предыдущий eta для H_step

        # Резиновый Волновой Контур (REZINOVYY_VOLNOVOY_KONTUR)
        # Global filter on g_total — dampens spikes via blending
        # g_wave = gamma_wave * g_total + (1-gamma_wave) * g_ema
        self._h_wave       = 0.0    # H_wave: memory of g_total flex
        self._h_ema_wave   = 1e-9   # EMA of H_wave for normalisation
        self._g_ema        = 0.0    # fast EMA of g_total (blending target)
        self._prev_g_total = 0.0    # previous g_total for delta
        self._lam_wave     = 4.0    # lambda_wave from spec
        self._beta_wave    = 0.95   # decay for H_wave
        self._beta_g_ema   = 0.80   # fast decay for g_ema

        # R4: warmup bypass
        total_steps        = int(cfg.get('training', {}).get('total_steps', 0))
        self.warmup_steps  = int(np.floor(total_steps * self.phi_inv)) if total_steps > 0 else 0

        # R6: dwell-time state
        self._dwell_min     = 2
        self._dwell_count   = 0
        self._pending_state = None
        self._prev_state_consol = 'BALANCE'

        # Task 4: Fisher-Weighted Rubber + Consolidation
        tau_m = max(float(cfg.get('memory_system', {}).get('tau_m', 100)), 10.0)
        self.fisher        = FisherMemoryPort(lambda_r_base=self.lam_r, tau_m=tau_m)
        self.consolidation = ConsolidationStatePort(tau_m=tau_m)

        # Task 3: Meta-Auto-Tuner
        self.meta_tuner    = MetaTunerPort(
            init_lr=float(cfg.get('model_params', {}).get('base_lr', 0.001)),
            init_eta=self.eta, init_T_p=self.T_p,
            init_lambda_r=self.lam_r, min_dwell=3,
        )
        self.base_lr = float(cfg.get('model_params', {}).get('base_lr', 0.001))

        self.logic      = PhiLogicPort(max_depth=3)
        self.oscillator = PhiOscillatorPort(n_freqs=8)

    # ── phi-pi operator (identical to core.py) ──────────────────────
    def _phi_pi(self, g, t):
        gc       = g.astype(complex)
        phi_part = gc + gc / self.phi
        phase    = np.exp(1j * 2 * np.pi * t / self.T_p)
        pi_part  = gc + gc * phase
        return np.abs(phi_part + pi_part)

    # ── Bayesian confidence (identical to metrics.py) ────────────────
    def _confidence(self, probs, grad_norm):
        eps     = 1e-8
        n       = probs.shape[0]
        # entropy confidence (per-sample mean)
        H       = -np.sum(probs * np.log(probs + eps), axis=1)
        c_ent   = 1.0 - H / (np.log(n) + eps)
        c_ent   = float(np.mean(c_ent))
        # marginal confidence
        top2    = np.sort(probs, axis=1)[:, -2:]
        p1, p2  = top2[:, 1], top2[:, 0]
        c_marg  = float(np.mean((p1 - p2) / (p1 + p2 + eps)))
        base    = self.lam_conf * c_ent + (1 - self.lam_conf) * c_marg
        corr    = 0.1 * np.exp(-grad_norm)
        return float(np.clip(base + corr, 0.0, 1.0))

    # ── meta-regulator (identical to core.py) ───────────────────────
    def _meta_reg(self, conf, delta, loss_d, conf_d, rhythm):
        z = (self.weights[0] * conf   + self.weights[1] * delta +
             self.weights[2] * loss_d + self.weights[3] * conf_d +
             self.weights[4] * rhythm)
        return 1.0 / (1.0 + np.exp(-z))

    # ── memory update (identical to memory.py + R1 fix) ─────────────
    def _update_memory(self, conf):
        self.mem_step += 1
        exp            = np.floor(self.mem_step / self.tau_m)
        self.mem_vol   = self.m0 * (self.phi ** exp)
        ratio          = self.mem_vol / (conf + 1e-9)
        balance        = self.xi * (ratio / self.phi)
        # R1: cap at phi_inv — keeps (1+balance) <= phi at all times
        return min(balance, 1.0 / self.phi)

    # ── main modulation (mirrors modulate_gradient in core.py) ───────
    def modulate(self, flat_grad, probs, loss, rhythm, param_key):
        """
        flat_grad : 1-D numpy array (flattened dW or db)
        probs     : (batch, n_classes) softmax output
        loss      : scalar float
        rhythm    : global progress [0,1]
        param_key : unique string key for momentum storage
        """
        # 1. Phi-Pi Engine
        working  = self._phi_pi(flat_grad, rhythm)
        gn       = float(np.linalg.norm(working))

        # 2. Logic Membrane — R3: dynamic compat from training signal
        try:
            prev_loss_val = self.prev_loss if self.prev_loss is not None else 0.0
            loss_d_logic  = loss - prev_loss_val
            compat = self.logic.get_dynamic_compatibility(loss_d_logic, 0.0, rhythm)
        except Exception:
            compat = 0.2
        compat_threshold = 0.20   # R3: adaptive threshold calibrated to kappa range

        self.global_step += 1

        # 3. Oscillator + State — R4 warmup / R6 dwell-time
        dom_freq, resonance = self.oscillator.get_current_state(rhythm, gn)

        if self.global_step <= self.warmup_steps:
            self.current_state = "LEARN"
            self._dwell_count  = 0
            self._pending_state = None
        elif compat < compat_threshold:
            candidate = "UNCERT"
            self._apply_dwell(candidate)
        else:
            candidate = _nearest_state(dom_freq, resonance)
            self._apply_dwell(candidate)

        state_mult = STATE_MULT[self.current_state]

        # Task 3: Meta-Auto-Tuner — observe state and adjust live parameters
        tuner_adj = self.meta_tuner.step(self.current_state, gn, loss)
        if tuner_adj:
            self.eta      = tuner_adj['eta']
            self.T_p      = tuner_adj['T_p']
            self.lam_r    = tuner_adj['lambda_r']
            self.base_lr  = tuner_adj['base_lr']

        # Task 4a: Consolidation detection
        state_changed = (self.current_state != self._prev_state_consol)
        self._prev_state_consol = self.current_state
        self.consolidation.update(gn, state_changed)

        # 4. Rubber Adaptation — Fisher-Weighted (Task 4)
        fisher_lambda = self.fisher.get_lambda(param_key)
        ref_gn       = self.prev_gn if self.prev_gn is not None else gn
        bend         = (gn - ref_gn) ** 2
        self.h_rubber = self.beta_r * self.h_rubber + (1 - self.beta_r) * bend

        # Авто-резина v2: реагирует на АНОМАЛИИ, а не на абсолютный уровень h
        # h_ema — скользящая средняя h_rubber (что "нормально" для этой системы)
        # h_rel = h / (h + h_ema) — высокий только когда h >> своей нормы
        self._h_ema = getattr(self, '_h_ema', self.h_rubber)
        self._h_ema = 0.95 * self._h_ema + 0.05 * self.h_rubber
        h_rel       = self.h_rubber / (self.h_rubber + self._h_ema + 1e-9)
        auto_lambda  = self.lam_r_base * (1.0 + self.phi * h_rel)
        eff_lam      = auto_lambda * (2.0 - compat)
        gamma_r      = 1.0 / (1.0 + eff_lam * self.h_rubber)

        # 5. Confidence
        conf  = self._confidence(probs, gn)
        delta = self.delta_max * (1.0 - conf)

        # 6. Memory
        balance = self._update_memory(conf)

        loss_d = (loss - self.prev_loss) if self.prev_loss is not None else 0.0
        conf_d = (conf - self.prev_conf) if self.prev_conf is not None else 0.0

        # 7. Meta-Regulation + Резиновый Познавательный Контур
        m_t    = self._meta_reg(conf, delta, loss_d, conf_d, rhythm)

        # Резиновый Познавательный Контур v2 — точечное применение
        # γ_meta убран: M_t уже ограничен сигмоидой [0,1], гашение только вредит
        # γ_step: eta резко скачет от MetaTuner → нужна защита
        # γ_balance: balance_factor может нарасти при низкой confidence → нужна инерция
        m_t_r = gamma_r * m_t   # только rubber, без meta-гашения

        # H_step — eta скачет когда MetaTuner срабатывает
        delta_step      = (self.eta - self._prev_eta) ** 2
        self._h_step    = self._beta_cog * self._h_step + (1 - self._beta_cog) * delta_step
        self._ema_step  = getattr(self, '_ema_step', max(self._h_step, 1e-9))
        self._ema_step  = 0.95 * self._ema_step + 0.05 * self._h_step
        h_rel_step      = self._h_step / (self._h_step + self._ema_step + 1e-9)
        gamma_step      = 1.0 / (1.0 + self._lam_step * h_rel_step)
        self._prev_eta  = self.eta
        eta_r           = self.eta * gamma_step

        # H_balance — balance_factor должен нарастать плавно
        delta_bal       = (balance - self._prev_bal) ** 2
        self._h_mem     = self._beta_cog * self._h_mem + (1 - self._beta_cog) * delta_bal
        self._ema_mem   = getattr(self, '_ema_mem', max(self._h_mem, 1e-9))
        self._ema_mem   = 0.95 * self._ema_mem + 0.05 * self._h_mem
        h_rel_mem       = self._h_mem / (self._h_mem + self._ema_mem + 1e-9)
        gamma_mem       = 1.0 / (1.0 + self._lam_mem * h_rel_mem)
        self._prev_bal  = balance
        balance_r       = balance * gamma_mem

        # Unused — keep for logging interface
        gamma_meta = 1.0

        d_norm   = delta / (self.delta_max + 1e-9)
        g_delta  = 2.0 / (1.0 + np.exp(-3.0 * d_norm)) - 1.0
        g_meta   = g_delta * (1.0 + eta_r * (m_t_r - 0.5))
        g_total  = g_meta * (1.0 + balance_r)

        # Expose for logging
        self.gamma_meta  = gamma_meta
        self.gamma_mem   = gamma_mem
        self.gamma_step  = gamma_step

        # Anti-vanishing guard
        raw_gn = float(np.linalg.norm(flat_grad))
        if raw_gn < self.v_thresh:
            g_total *= self.v_thresh / (raw_gn + 1e-9)

        # R2: clip g_total to [-phi, phi] — natural harmonic ceiling
        g_total = float(np.clip(g_total, -self.phi, self.phi))

        # Резиновый Волновой Контур — применяем к g_total
        # H_wave = EMA((g_total - prev_g_total)^2) — память о прогибе
        # h_rel_wave = H / (H + H_ema) — относительное отклонение
        # gamma_wave = 1/(1 + lam*h_rel) — резиновый коэффициент
        # g_ema = быстрая EMA g_total — цель blending при спайке
        # g_wave = gamma_wave * g_total + (1-gamma_wave) * g_ema
        _delta_g        = (g_total - self._prev_g_total) ** 2
        self._h_wave    = self._beta_wave * self._h_wave + (1 - self._beta_wave) * _delta_g
        self._h_ema_wave = 0.95 * self._h_ema_wave + 0.05 * self._h_wave
        _h_rel_wave     = self._h_wave / (self._h_wave + self._h_ema_wave + 1e-9)
        _gamma_wave     = 1.0 / (1.0 + self._lam_wave * _h_rel_wave)
        self._g_ema     = self._beta_g_ema * self._g_ema + (1 - self._beta_g_ema) * g_total
        g_total         = _gamma_wave * g_total + (1.0 - _gamma_wave) * self._g_ema
        self._prev_g_total = g_total
        self.gamma_wave = _gamma_wave   # доступно снаружи для логирования

        # Momentum
        prev     = self.prev_grads.get(param_key, np.zeros_like(flat_grad))
        momentum = self.mu * prev
        self.prev_grads[param_key] = flat_grad.copy()

        # R5: confidence-scaled L2 penalty when state is PRIDE
        if self.current_state == "PRIDE":
            wd_scale  = self.phi_inv * conf
            flat_grad = flat_grad * (1.0 + wd_scale)

        # Task 4b: Consolidation penalty — elastic pull toward θ_A
        if self.consolidation.is_active and self.fisher.has_snapshot:
            penalty  = self.fisher.get_penalty(param_key, flat_grad)
            flat_grad = flat_grad + penalty   # pull gradient toward Task A direction

        # Persist state
        self.prev_loss    = loss
        self.prev_conf    = conf
        self.prev_gn      = gn
        self.auto_lambda  = auto_lambda   # доступно снаружи для логирования

        return flat_grad * g_total * state_mult + momentum

    def accumulate_fisher(self, grads_flat: dict):
        """
        Task 4 helper: accumulate squared gradients for Fisher estimation.
        Call on each batch during the final epochs of a task.
        grads_flat: {param_key: flat_numpy_array}
        """
        self.fisher.accumulate(grads_flat)

    def finalise_task(self, weights_flat: dict):
        """
        Task 4 helper: finalise Fisher estimate and snapshot weights.
        Call after the last batch of a task, before starting the next task.
        weights_flat: {param_key: flat_numpy_array of current weights}
        """
        self.fisher.finalise()
        self.fisher.snapshot_weights(weights_flat)
        self.fisher.reset_accumulation()

    def _apply_dwell(self, candidate):
        """R6: enforce minimum dwell-time before committing a state transition."""
        if candidate != self.current_state:
            self._pending_state = candidate
            self._dwell_count  += 1
            if self._dwell_count >= self._dwell_min:
                self.current_state  = self._pending_state
                self._pending_state = None
                self._dwell_count   = 0
        else:
            self._dwell_count   = 0
            self._pending_state = None
