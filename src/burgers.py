"""Piezas comunes de Burgers 1D (fases 2 y 3): residuo, red con condiciones exactas, predicción y figura."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from src.pinn import grad


class HardBurgers(nn.Module):
    """u(x, t) = -sin(pi x) + t (1 - x^2) N(x, t).

    Cumple de forma exacta la condición inicial u(x, 0) = -sin(pi x) y las de contorno u(±1, t) = 0,
    así que la pérdida solo contiene el residuo de la ecuación y no hay pesos que ajustar.
    """

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, xt):
        x, t = xt[:, :1], xt[:, 1:]
        return -torch.sin(np.pi * x) + t * (1 - x ** 2) * self.net(xt)


def burgers_residual(net, xt, lam1, nu):
    u = net(xt)
    du = grad(u, xt)
    u_x, u_t = du[:, :1], du[:, 1:]
    u_xx = grad(u_x, xt)[:, :1]
    return u_t + lam1 * u * u_x - nu * u_xx


def uniform_sampler(dev):
    lo = torch.tensor([-1.0, 0.0], device=dev)
    hi = torch.tensor([1.0, 1.0], device=dev)
    return lambda m: lo + (hi - lo) * torch.rand(m, 2, device=dev)


def predict(net, x, t, dev):
    X, T = np.meshgrid(x, t)
    xt = torch.tensor(np.stack([X.ravel(), T.ravel()], 1), dtype=torch.float32, device=dev)
    with torch.no_grad():
        return net(xt).cpu().numpy().reshape(X.shape)


def plot_solution(x, t, u_ref, u_pred, title, path, points=None):
    err = np.abs(u_pred - u_ref)
    fig = plt.figure(figsize=(13, 7))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1])
    for i, (data, name, cmap) in enumerate([(u_pred, "PINN u(x,t)", "RdBu_r"), (err, "|error|", "magma")]):
        ax = fig.add_subplot(gs[0, 0:2] if i == 0 else gs[0, 2])
        im = ax.imshow(data.T, extent=[t[0], t[-1], x[0], x[-1]], origin="lower", aspect="auto", cmap=cmap)
        fig.colorbar(im, ax=ax)
        ax.set(xlabel="t", ylabel="x", title=name)
        if points is not None and i == 0:
            ax.plot(points[:, 1], points[:, 0], "kx", ms=2, alpha=0.5)
    for j, tj in enumerate([0.25, 0.5, 0.75]):
        k = int(np.argmin(np.abs(t - tj)))
        ax = fig.add_subplot(gs[1, j])
        ax.plot(x, u_ref[k], "k-", lw=2, label="Exacta")
        ax.plot(x, u_pred[k], "r--", lw=2, label="PINN")
        ax.set(xlabel="x", ylabel="u", title=f"t = {t[k]:.2f}", ylim=(-1.1, 1.1))
        if j == 0:
            ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
