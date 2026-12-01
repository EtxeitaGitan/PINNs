"""Shared building blocks for the PINN experiments: network, derivatives, sampling and training loop."""
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Rutas absolutas: los scripts funcionan igual se ejecuten desde donde se ejecuten.
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"


def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    """GPU si hay; la variable de entorno PINN_DEVICE=cpu|cuda lo fuerza.

    En problemas diminutos (fase 1: 1 entrada, 200 puntos) la CPU suele ganar a la GPU, porque el
    coste lo domina lanzar miles de kernels pequeños y no el cálculo.
    """
    forced = os.environ.get("PINN_DEVICE")
    if forced:
        return torch.device(forced)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MLP(nn.Module):
    """Fully connected tanh network. Inputs are rescaled from [lb, ub] to [-1, 1]."""

    def __init__(self, n_in, n_out, width, depth, lb=None, ub=None):
        super().__init__()
        lb = [-1.0] * n_in if lb is None else [float(v) for v in lb]
        ub = [1.0] * n_in if ub is None else [float(v) for v in ub]
        # Se guarda la arquitectura para poder reconstruir la red al cargar un checkpoint.
        self.config = dict(n_in=n_in, n_out=n_out, width=width, depth=depth, lb=lb, ub=ub)
        dims = [n_in] + [width] * depth + [n_out]
        self.layers = nn.ModuleList()
        for a, b in zip(dims[:-1], dims[1:]):
            layer = nn.Linear(a, b)
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
            self.layers.append(layer)
        self.register_buffer("lb", torch.tensor(lb))
        self.register_buffer("ub", torch.tensor(ub))

    def forward(self, x):
        x = 2.0 * (x - self.lb) / (self.ub - self.lb) - 1.0
        for layer in self.layers[:-1]:
            x = torch.tanh(layer(x))
        return self.layers[-1](x)


def save_mlp(net: MLP, path, **extra) -> None:
    """Guarda pesos + arquitectura (+ metadatos opcionales) en un único archivo."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": net.config, "state_dict": net.state_dict(), "extra": extra}, path)


def load_mlp(path, device):
    """Reconstruye la red con la arquitectura con la que se guardó. Devuelve (net, extra)."""
    ckpt = torch.load(path, map_location=device)
    if "config" not in ckpt:
        raise ValueError(f"{path} es un checkpoint antiguo (solo pesos, sin arquitectura): vuelve a entrenar.")
    net = MLP(**ckpt["config"]).to(device)
    net.load_state_dict(ckpt["state_dict"])
    return net, ckpt.get("extra", {})


def grad(y, x):
    """dy/dx keeping the graph, so higher derivatives can be taken."""
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y), create_graph=True)[0]


def rad_resample(residual_fn, sampler, n, k=1.0, c=1.0, oversample=10, chunk=20000):
    """Remuestreo adaptativo según el residuo (RAD, Wu et al. 2023).

    Genera `oversample * n` candidatos con `sampler(m)` (tensor (m, d)), evalúa |residuo| en ellos
    y elige n con probabilidad  p ∝ |r|^k / mean(|r|^k) + c.  c > 0 conserva una parte uniforme
    para no olvidar el resto del dominio. Devuelve un tensor nuevo con requires_grad=True.
    """
    cand = sampler(oversample * n)
    r = []
    for i in range(0, len(cand), chunk):
        xb = cand[i:i + chunk].clone().requires_grad_(True)
        r.append(residual_fn(xb).detach().abs().reshape(-1))
    r = torch.cat(r).pow(k)
    p = r / r.mean() + c
    idx = torch.multinomial(p / p.sum(), n, replacement=False)
    return cand[idx].detach().clone().requires_grad_(True)


def _grad_norm(loss, params):
    g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.sqrt(sum(gi.pow(2).sum() for gi in g if gi is not None))


def train(params, loss_fn, adam_iters=2000, lr=1e-3, lbfgs_iters=0, log_every=500, extra_log=None,
          weights=None, adaptive=False, adapt_every=100, adapt_params=None, adapt_keys=None, alpha=0.9,
          resample=None, resample_every=0):
    """Adam warm-up followed by optional full-batch L-BFGS.

    loss_fn() devuelve un dict {nombre: término}; la pérdida total es  sum(w_k * término_k).
    - weights: pesos iniciales (por defecto 1).
    - adaptive: durante Adam, cada `adapt_every` iteraciones se reequilibran los pesos para que todos
      los términos tengan la misma norma de gradiente (Wang, Teng y Perdikaris 2021; variante de
      Wang et al. 2023). Media móvil con factor `alpha`. En L-BFGS los pesos quedan fijos.
      adapt_keys limita qué términos se reequilibran; el resto conserva su peso. Hace falta para
      términos auxiliares casi sin gradiente (p. ej. fijar p(0,0) = 0), que si no reciben pesos
      enormes (~1e6) y dejan la optimización mal condicionada.
    - resample(): se llama cada `resample_every` iteraciones de Adam y una vez justo antes de L-BFGS,
      que necesita un conjunto de puntos fijo.
    Devuelve (history, weights) con la pérdida total por paso y los pesos finales.
    """
    history = []
    t0 = time.time()
    weights = dict(weights or {})
    adapt_params = [p for p in (adapt_params or params) if p.requires_grad]

    def total_of(parts):
        return sum(weights.setdefault(k, 1.0) * v for k, v in parts.items())

    def log(step, total, parts, phase):
        msg = f"[{phase}] it {step:6d}  loss {total:.3e}  " + "  ".join(f"{k} {v.item():.2e}" for k, v in parts.items())
        if adaptive:
            msg += "  w[" + " ".join(f"{k}={w:.2g}" for k, w in weights.items()) + "]"
        if extra_log is not None:
            msg += "  " + extra_log()
        print(msg + f"  ({time.time() - t0:.0f}s)", flush=True)

    opt = torch.optim.Adam(params, lr=lr)
    for it in range(adam_iters):
        if resample is not None and resample_every > 0 and it > 0 and it % resample_every == 0:
            resample()
        opt.zero_grad()
        parts = loss_fn()
        if adaptive and it % adapt_every == 0:
            norms = {k: _grad_norm(v, adapt_params).item() for k, v in parts.items()
                     if adapt_keys is None or k in adapt_keys}
            s = sum(norms.values())
            for k, g in norms.items():
                new = s / max(g, 1e-12)
                weights[k] = new if it == 0 else alpha * weights.get(k, 1.0) + (1 - alpha) * new
        total = total_of(parts)
        total.backward()
        opt.step()
        history.append(total.detach())  # sin .item(): evita sincronizar con la GPU en cada paso
        if it % log_every == 0 or it == adam_iters - 1:
            log(it, total.item(), parts, "Adam")

    if lbfgs_iters > 0:
        if resample is not None and resample_every > 0:
            resample()
        opt = torch.optim.LBFGS(
            params, lr=1.0, max_iter=lbfgs_iters, max_eval=int(lbfgs_iters * 1.25),
            tolerance_grad=1e-9, tolerance_change=1e-12, history_size=50,
            line_search_fn="strong_wolfe",
        )
        state = {"n": 0}

        def closure():
            opt.zero_grad()
            parts = loss_fn()
            total = total_of(parts)
            total.backward()
            history.append(total.detach())
            if state["n"] % log_every == 0:
                log(state["n"], total.item(), parts, "L-BFGS")
            state["n"] += 1
            return total

        opt.step(closure)
        parts = loss_fn()
        log(state["n"], total_of(parts).item(), parts, "L-BFGS final")

    print(f"Training time: {time.time() - t0:.1f}s")
    return (torch.stack(history).cpu().numpy() if history else np.array([])), weights


def rel_l2(pred, exact):
    return float(np.linalg.norm(pred - exact) / np.linalg.norm(exact))


def run_seeds(run_fn, seeds):
    """Run run_fn(seed, first) for each seed and print mean ± std of the returned metrics.

    run_fn must return a dict {name: float}. Only the first seed saves figures and weights,
    so the outputs on disk correspond to that seed.
    """
    results = []
    for i, seed in enumerate(seeds):
        print(f"\n===== Semilla {seed} ({i + 1}/{len(seeds)}) =====", flush=True)
        results.append(run_fn(seed, i == 0))
    if len(seeds) > 1:
        print(f"\n===== Resumen de {len(seeds)} semillas: {list(seeds)} =====")
        for k in results[0]:
            vals = np.array([r[k] for r in results])
            print(f"{k:>14s}: media {vals.mean():.4e}  desv. típica {vals.std(ddof=1):.2e}  "
                  f"valores " + ", ".join(f"{v:.3e}" for v in vals))
    return results
