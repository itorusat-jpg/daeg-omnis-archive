"""
app.py — DAEG OMNIS Control Panel (Streamlit dashboard).

Tracks the four validated live metrics:
    auto_lambda    — relative rubber activity (anomaly-driven λ scaling)
    gamma_step     — eta-damping coefficient (MetaTuner transition smoothing)
    cognitive state — current bio-mimetic state from the 10-state machine
    balance_factor — living memory / confidence coupling strength

Run:  streamlit run app.py
"""

import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import time
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from daeg.core import DAEGOptimizer
from daeg.embeddings import PhiEmbedding

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="DAEG OMNIS", layout="wide", page_icon="🧠")
st.title("🧠 DAEG OMNIS — Symmetry & Stability Edition")

# ── Sidebar controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")

    st.subheader("Learning")
    base_lr = st.slider("Base LR", 1e-5, 1e-2, 1e-3, step=1e-5, format="%.5f")
    eta     = st.slider("Meta-Reg η", 0.01, 2.0, 0.5, step=0.01)
    mu      = st.slider("Momentum μ", 0.5, 0.99, 0.9, step=0.01)

    st.subheader("Φ-Π Rhythm")
    phi = st.slider("φ (Golden Ratio)", 1.4, 2.0, 1.618, step=0.001)
    T_p = st.slider("Period T_p", 1.0, 500.0, 100.0, step=1.0)

    st.subheader("Rubber & Memory")
    lam_r    = st.slider("λ_rubber base", 0.1, 3.0, 1.0, step=0.1)
    beta_r   = st.slider("β_rubber (EMA)", 0.8, 0.99, 0.95, step=0.01)
    tau_m    = st.slider("τ_M (memory period)", 10, 500, 100, step=10)
    xi       = st.slider("ξ (balance gain)", 0.01, 1.0, 0.3, step=0.01)

    st.subheader("Training")
    epochs    = st.slider("Epochs", 5, 100, 30, step=5)
    n_samples = st.slider("Samples", 100, 2000, 500, step=100)

# ── Config dict ───────────────────────────────────────────────────────────────
def make_config(total_steps: int) -> dict:
    return {
        'meta_regulator': {'phi': phi, 'delta_max': 1.0, 'eta': eta},
        'model_params':   {
            'vanishing_threshold': 1e-6, 'mu': mu,
            'lambda_conf': 0.7, 'base_lr': base_lr,
        },
        'rubber_params':  {'beta': beta_r, 'lambda_rubber': lam_r},
        'phi_pi_params':  {'T_p': T_p},
        'states':         {'theta_pride': 0.8, 'theta_fool': 0.3, 'epsilon_loss': 0.01},
        'memory_system':  {'m_0': 0.1, 'tau_m': tau_m, 'xi': xi, 't_0': 1.0},
        'training':       {'total_steps': total_steps},
    }

# ── Training loop ─────────────────────────────────────────────────────────────
def run_training():
    device   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    phi_emb  = PhiEmbedding(dim=10)
    model    = nn.Sequential(
        nn.Linear(10, 64), nn.ReLU(),
        nn.Linear(64, 32), nn.ReLU(),
        nn.Linear(32, 4),
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=base_lr)
    config    = make_config(total_steps=epochs)
    daeg      = DAEGOptimizer(config)

    raw_data = torch.randint(1, 1000, (n_samples,))
    targets  = torch.randint(0, 4, (n_samples,)).to(device)

    history: list[dict] = []

    # UI placeholders
    progress    = st.progress(0)
    status      = st.empty()

    col1, col2 = st.columns(2)
    loss_chart  = col1.empty()
    state_chart = col2.empty()

    col3, col4 = st.columns(2)
    rubber_chart = col3.empty()
    eta_chart    = col4.empty()

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        embedded = torch.stack([phi_emb.embed(n.item()) for n in raw_data]).to(device)
        out      = model(embedded)
        probs    = torch.softmax(out, dim=-1)
        loss     = criterion(out, targets)
        loss.backward()

        with torch.no_grad():
            rhythm     = (epoch + 1) / epochs
            mean_probs = torch.mean(probs, dim=0)
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.copy_(
                        daeg.modulate_gradient(
                            param.grad, mean_probs, loss.item(), rhythm, id(param)
                        )
                    )

        optimizer.step()

        row = {
            'Epoch':         epoch + 1,
            'Loss':          round(loss.item(), 5),
            'State':         daeg.state_manager.current_state,
            'auto_lambda':   round(daeg.auto_lambda, 4),
            'gamma_step':    round(daeg.gamma_step, 4),
            'balance':       round(daeg.balance_factor, 4),
        }
        history.append(row)
        df = pd.DataFrame(history)

        progress.progress((epoch + 1) / epochs)
        status.markdown(
            f"**Epoch {epoch+1}/{epochs}** &nbsp;|&nbsp; "
            f"Loss `{row['Loss']:.4f}` &nbsp;|&nbsp; "
            f"State **{row['State']}** &nbsp;|&nbsp; "
            f"λ_auto `{row['auto_lambda']:.4f}` &nbsp;|&nbsp; "
            f"γ_step `{row['gamma_step']:.4f}`"
        )

        loss_chart.line_chart(
            df.set_index('Epoch')[['Loss']],
            use_container_width=True,
        )
        state_order = [
            'INIT','LEARN','CONF','PRIDE','OVER',
            'UNCERT','FOOL','CURIOUS','SURPRISE','BALANCE',
        ]
        state_num = df['State'].map(
            {s: i for i, s in enumerate(state_order)}
        ).rename('State index')
        state_chart.line_chart(state_num, use_container_width=True)

        rubber_chart.line_chart(
            df.set_index('Epoch')[['auto_lambda']],
            use_container_width=True,
        )
        eta_chart.line_chart(
            df.set_index('Epoch')[['gamma_step']],
            use_container_width=True,
        )

        time.sleep(0.02)

    return df

# ── Main ──────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "**Metrics tracked:** `auto_lambda` (rubber anomaly response) · "
    "`gamma_step` (η-transition damping) · cognitive state · balance factor"
)

if st.button("▶ Start Training", type="primary"):
    results = run_training()
    st.success("Training complete.")
    with st.expander("Full epoch log"):
        st.dataframe(results, use_container_width=True)
