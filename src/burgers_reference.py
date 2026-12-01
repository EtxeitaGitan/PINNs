"""Exact reference solution of the viscous Burgers equation via the Cole-Hopf transform.

    u_t + u u_x = nu u_xx,  x in [-1, 1], t in [0, 1]
    u(x, 0) = -sin(pi x),   u(-1, t) = u(1, t) = 0

Cole-Hopf turns Burgers into the heat equation, which gives the closed form

    u(x, t) = - int sin(pi (x - e)) f(x - e) G(e) de / int f(x - e) G(e) de
    f(y) = exp(-cos(pi y) / (2 pi nu)),   G(e) = exp(-e^2 / (4 nu t))

The integrals are evaluated with the trapezoidal rule in log space (log-sum-exp),
which stays accurate despite the very large exponents (up to ~50 for nu = 0.01/pi).
"""
from pathlib import Path

import numpy as np

NU = 0.01 / np.pi


def burgers_exact(x, t, nu=NU, n_quad=20001):
    x = np.asarray(x, dtype=np.float64)
    if t == 0:
        return -np.sin(np.pi * x)
    sigma = np.sqrt(4 * nu * t)
    eta = np.linspace(-12 * sigma, 12 * sigma, n_quad)            # beyond ~10 sigma the kernel is < e^-100
    y = x[:, None] - eta[None, :]
    log_w = -cos_pi(y) / (2 * np.pi * nu) - eta[None, :] ** 2 / (4 * nu * t)
    log_w -= log_w.max(axis=1, keepdims=True)                     # log-sum-exp stabilisation
    w = np.exp(log_w)
    num = np.trapezoid(np.sin(np.pi * y) * w, eta, axis=1)
    den = np.trapezoid(w, eta, axis=1)
    return -num / den


def cos_pi(y):
    return np.cos(np.pi * y)


def reference_grid(nx=256, nt=100, nu=NU, cache=Path(__file__).resolve().parents[1] / "data" / "burgers_reference.npz"):
    """u on a (nt, nx) grid, cached to disk because it takes a few seconds."""
    if cache.exists():
        d = np.load(cache)
        if d["u"].shape == (nt, nx) and np.isclose(d["nu"], nu):
            return d["x"], d["t"], d["u"]
    x = np.linspace(-1, 1, nx)
    t = np.linspace(0, 1, nt)
    u = np.stack([burgers_exact(x, ti, nu) for ti in t])
    u[:, 0] = u[:, -1] = 0.0                                      # exact boundary values (removes round-off)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, x=x, t=t, u=u, nu=nu)
    return x, t, u


if __name__ == "__main__":
    x, t, u = reference_grid()
    # Sanity check: PDE residual with finite differences, away from the shock at x = 0
    dt, dx = t[1] - t[0], x[1] - x[0]
    ut = (u[2:, 1:-1] - u[:-2, 1:-1]) / (2 * dt)
    uc = u[1:-1, 1:-1]
    ux = (u[1:-1, 2:] - u[1:-1, :-2]) / (2 * dx)
    uxx = (u[1:-1, 2:] - 2 * uc + u[1:-1, :-2]) / dx ** 2
    res = ut + uc * ux - NU * uxx
    smooth = np.abs(x[1:-1]) > 0.2
    print(f"grid {u.shape}, max|u| = {np.abs(u).max():.4f}")
    print(f"max |FD residual| away from shock: {np.abs(res[:, smooth]).max():.2e}")
    print(f"u(0, t) max |.| (should be ~0 by symmetry): {np.abs(u[:, 128] + u[:, 127]).max():.2e}")
