"""Fase 1 — PINN para el oscilador armónico amortiguado.

    x'' + mu x' + k x = 0,   x(0) = 1,   x'(0) = 0,   t in [0, 1]

La red no ve ningún dato de la solución: solo la ecuación y las condiciones iniciales.
Se compara con la solución analítica (régimen subamortiguado).

v2: las condiciones iniciales se imponen de forma exacta en la arquitectura,
    x(t) = 1 + phi(t) N(t),   phi(t) = 1 - exp(-(t/tau)^2),
con phi(0) = phi'(0) = 0, y tras Adam se afina con L-BFGS. --soft recupera la penalización original.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.pinn import FIGURES, MLP, get_device, grad, rel_l2, run_seeds, set_seed, train

D, W0 = 2.0, 20.0                     # amortiguamiento y frecuencia natural
MU, K = 2 * D, W0 ** 2
TAU = 0.05                            # escala de phi(t): mucho menor que el periodo (~0,31)


def exact(t):
    w = np.sqrt(W0 ** 2 - D ** 2)
    phi = np.arctan(-D / w)
    a = 1 / (2 * np.cos(phi))
    return np.exp(-D * t) * 2 * a * np.cos(phi + w * t)


def main(adam_iters, lbfgs_iters, n_f, soft, seed=0, save=True):
    set_seed(seed)
    dev = get_device()
    mlp = MLP(1, 1, width=32, depth=3, lb=[0.0], ub=[1.0]).to(dev)

    if soft:
        model = mlp
    else:
        def model(t):
            return 1.0 + (1.0 - torch.exp(-(t / TAU) ** 2)) * mlp(t)

    t0 = torch.zeros(1, 1, device=dev, requires_grad=True)
    t_phys = torch.linspace(0, 1, n_f, device=dev).view(-1, 1).requires_grad_(True)

    def loss_fn():
        x = model(t_phys)
        dx = grad(x, t_phys)
        res = grad(dx, t_phys) + MU * dx + K * x
        parts = {"pde": 1e-4 * res.pow(2).mean()}          # escala ~1/K^2 para equilibrar términos
        if soft:
            x0 = model(t0)
            parts["ic"] = (x0 - 1).pow(2).mean() + 1e-1 * grad(x0, t0).pow(2).mean()
        return parts

    history, _ = train(list(mlp.parameters()), loss_fn, adam_iters=adam_iters, lr=1e-3,
                       lbfgs_iters=lbfgs_iters, log_every=1000)

    t_test = np.linspace(0, 1, 500)
    with torch.no_grad():
        pred = model(torch.tensor(t_test, dtype=torch.float32, device=dev).view(-1, 1)).cpu().numpy().ravel()
    err = rel_l2(pred, exact(t_test))
    print(f"Error L2 relativo frente a la solución analítica: {err:.2e}")
    if not save:
        return {"error L2": err}

    FIGURES.mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(t_test, exact(t_test), "k-", lw=2, label="Analítica")
    ax[0].plot(t_test, pred, "r--", lw=2, label=f"PINN (error {err:.1e})")
    ax[0].set(xlabel="t", ylabel="x(t)", title="Oscilador amortiguado")
    ax[0].legend()
    ax[1].semilogy(history)
    if lbfgs_iters > 0:
        ax[1].axvline(adam_iters, color="gray", ls=":", label="Adam → L-BFGS")
        ax[1].legend()
    ax[1].set(xlabel="iteración", ylabel="pérdida", title="Entrenamiento")
    fig.tight_layout()
    fig.savefig(FIGURES / "fase1_oscilador.png", dpi=150)
    plt.close(fig)
    return {"error L2": err}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--adam-iters", type=int, default=2000)
    p.add_argument("--lbfgs-iters", type=int, default=3000)
    p.add_argument("--n-f", type=int, default=200, help="puntos de colocación")
    p.add_argument("--soft", action="store_true", help="condiciones iniciales como penalización (versión original)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="semillas aleatorias (p. ej. --seeds 0)")
    a = p.parse_args()
    run_seeds(lambda seed, first: main(a.adam_iters, a.lbfgs_iters, a.n_f, a.soft, seed, save=first), a.seeds)
