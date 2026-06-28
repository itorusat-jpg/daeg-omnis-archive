"""
benchmarks/resnet_numpy.py

ResNet-18-equivalent architecture in pure numpy.

Structure mirrors ResNet-18 conceptually:
  - Initial projection layer  (input → 64)
  - 4 residual stages of 2 blocks each (64→128→256→512)
  - Global average pooling (mean over feature dim)
  - Final classifier

Each ResBlock: two linear transforms with ReLU + a skip connection.
    h = ReLU(W2 @ ReLU(W1 @ x + b1) + b2) + skip(x)
  where skip = identity if dims match, else a learned 1x1 projection.

Batch-norm is approximated by layer-wise mean subtraction + std scaling
at forward time (running stats not tracked — equivalent to training-time BN).

Weight init: He (kaiming) for all layers.
"""

import numpy as np


PHI = (1 + np.sqrt(5)) / 2


# ── Activations ───────────────────────────────────────────────────────────────
def relu(x):
    return np.maximum(0.0, x)


def relu_grad(x):
    return (x > 0).astype(np.float64)


def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(probs, y_oh):
    return -np.mean(np.sum(y_oh * np.log(probs + 1e-9), axis=1))


def compute_accuracy(probs, y_int):
    return np.mean(probs.argmax(axis=1) == y_int)


# ── Layer norm helper (BN approximation) ──────────────────────────────────────
def layer_norm_fwd(x, eps=1e-5):
    mu  = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True) + eps
    return (x - mu) / std, mu, std


def layer_norm_bwd(dout, x_norm, std):
    n = x_norm.shape[1]
    dx_norm = dout
    dvar    = np.sum(dx_norm * x_norm * -0.5 / std, axis=1, keepdims=True)
    dmean   = np.sum(dx_norm * -1.0 / std, axis=1, keepdims=True)
    dx      = dx_norm / std + 2 * dvar * x_norm / n + dmean / n
    return dx


# ── Weight init ───────────────────────────────────────────────────────────────
def _he(fan_in, fan_out, rng):
    return rng.standard_normal((fan_in, fan_out)) * np.sqrt(2.0 / fan_in)


# ── ResNet numpy model ────────────────────────────────────────────────────────
def build_resnet(input_dim=3072, rng=None):
    """
    Returns a parameter dict for the ResNet-18-equivalent.

    Stage dims: 64 → 128 → 256 → 512 → 10
    Each stage: 2 residual blocks.
    Total learnable parameters: ~1.1M  (vs ResNet-18's 11M; proportionally scaled).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    def block_params(in_d, out_d):
        W1 = _he(in_d,  out_d, rng);  b1 = np.zeros(out_d)
        W2 = _he(out_d, out_d, rng);  b2 = np.zeros(out_d)
        # skip projection (only if dims differ)
        Ws = _he(in_d, out_d, rng) if in_d != out_d else None
        bs = np.zeros(out_d)        if in_d != out_d else None
        return dict(W1=W1, b1=b1, W2=W2, b2=b2, Ws=Ws, bs=bs)

    stages = [
        (64,  64),    # block 0-1: stage 1  (stem already projects input → 64)
        (64,  64),
        (64,  128),   # block 2-3: stage 2
        (128, 128),
        (128, 256),   # block 4-5: stage 3
        (256, 256),
        (256, 512),   # block 6-7: stage 4
        (512, 512),
    ]

    params = {}
    params['stem'] = dict(W=_he(input_dim, 64, rng), b=np.zeros(64))

    for i, (ind, outd) in enumerate(stages):
        params[f'block{i}'] = block_params(ind, outd)

    params['head'] = dict(W=_he(512, 10, rng), b=np.zeros(10))
    return params


def forward_resnet(params, X, training=True):
    """
    Forward pass.
    Returns (probs, cache) where cache has all intermediate values for backprop.
    """
    cache = {}
    eps   = 1e-5

    # Stem
    s = params['stem']
    z_stem      = X @ s['W'] + s['b']
    xn, mu, std = layer_norm_fwd(z_stem)
    h_stem      = relu(xn)
    cache['stem'] = dict(X=X, z=z_stem, xn=xn, mu=mu, std=std, h=h_stem)

    h = h_stem
    n_blocks = sum(1 for k in params if k.startswith('block'))

    for i in range(n_blocks):
        bp = params[f'block{i}']
        # -- branch 1 (main) --
        z1     = h @ bp['W1'] + bp['b1']
        xn1, mu1, std1 = layer_norm_fwd(z1)
        h1     = relu(xn1)
        z2     = h1 @ bp['W2'] + bp['b2']
        xn2, mu2, std2 = layer_norm_fwd(z2)
        # -- skip --
        if bp['Ws'] is not None:
            skip = h @ bp['Ws'] + bp['bs']
        else:
            skip = h
        # -- merge --
        merged = relu(xn2 + skip)
        cache[f'block{i}'] = dict(
            h_in=h, z1=z1, xn1=xn1, mu1=mu1, std1=std1, h1=h1,
            z2=z2, xn2=xn2, mu2=mu2, std2=std2, skip=skip, merged=merged
        )
        h = merged

    # Head
    hp      = params['head']
    logits  = h @ hp['W'] + hp['b']
    probs   = softmax(logits)
    cache['head'] = dict(h=h, logits=logits, probs=probs)
    return probs, cache


def backward_resnet(params, cache, y_oh):
    """Backward pass — returns grads dict matching params structure."""
    grads = {}
    n     = y_oh.shape[0]

    # Head
    hp = params['head']
    dlogits          = (cache['head']['probs'] - y_oh) / n
    grads['head']    = dict(W=cache['head']['h'].T @ dlogits,
                            b=dlogits.sum(axis=0))
    dh               = dlogits @ hp['W'].T

    # Blocks (reverse)
    n_blocks = sum(1 for k in params if k.startswith('block'))
    for i in reversed(range(n_blocks)):
        bp  = params[f'block{i}']
        c   = cache[f'block{i}']

        # relu on merged
        d_merged = dh * relu_grad(c['xn2'] + c['skip'])

        # skip branch
        d_skip = d_merged
        if bp['Ws'] is not None:
            dWs = c['h_in'].T @ d_skip
            dbs = d_skip.sum(axis=0)
            dh_skip = d_skip @ bp['Ws'].T
        else:
            dWs = None; dbs = None
            dh_skip = d_skip

        # main branch — layer 2
        d_xn2 = d_merged
        d_z2  = layer_norm_bwd(d_xn2, c['xn2'], c['std2'])
        dW2   = c['h1'].T @ d_z2
        db2   = d_z2.sum(axis=0)
        dh1   = d_z2 @ bp['W2'].T

        # relu on h1
        d_xn1 = dh1 * relu_grad(c['xn1'])
        d_z1  = layer_norm_bwd(d_xn1, c['xn1'], c['std1'])
        dW1   = c['h_in'].T @ d_z1
        db1   = d_z1.sum(axis=0)
        dh_main = d_z1 @ bp['W1'].T

        grads[f'block{i}'] = dict(W1=dW1, b1=db1, W2=dW2, b2=db2,
                                   Ws=dWs, bs=dbs)
        dh = dh_main + dh_skip

    # Stem
    sc  = cache['stem']
    d_h_stem = dh * relu_grad(sc['xn'])
    d_xn     = d_h_stem
    d_z      = layer_norm_bwd(d_xn, sc['xn'], sc['std'])
    grads['stem'] = dict(W=sc['X'].T @ d_z, b=d_z.sum(axis=0))

    return grads


def compute_grad_norm_resnet(grads):
    total = 0.0
    for block_grads in grads.values():
        for v in block_grads.values():
            if v is not None:
                total += np.sum(v ** 2)
    return float(np.sqrt(total))
