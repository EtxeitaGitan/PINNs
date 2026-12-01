"""Reference solution for the lid-driven cavity (steady, incompressible Navier-Stokes).

Classic stream-function / vorticity finite-difference solver on a uniform grid:

    psi_xx + psi_yy = -omega,      u = psi_y,  v = -psi_x
    omega_t + u omega_x + v omega_y = (1/Re) (omega_xx + omega_yy)

Pseudo-time marching to steady state, Thom's formula for wall vorticity, and a
pre-factorised sparse LU for the Poisson problem. Unit square, lid (y = 1) moves with u = 1.
Validated against the benchmark tables of Ghia, Ghia & Shin (1982), see GHIA_RE100.

v2: lid="smooth" usa una tapa regularizada u(x) = 1 - (2x - 1)^16, que elimina la discontinuidad
de velocidad en las esquinas superiores (muy difícil para una PINN). Así la PINN con tapa suave se
compara con una referencia del MISMO problema; Ghia (tapa uniforme) sigue sirviendo de control.
"""
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

DATA = Path(__file__).resolve().parents[1] / "data"
LID_POWER = 16


def lid_velocity(x, lid="sharp"):
    """Velocidad horizontal de la tapa (y = 1)."""
    x = np.asarray(x, dtype=float)
    if lid == "sharp":
        return np.ones_like(x)
    if lid == "smooth":
        return 1.0 - (2.0 * x - 1.0) ** LID_POWER
    raise ValueError(f"lid desconocido: {lid}")

# Ghia, Ghia & Shin (1982), J. Comput. Phys. 48, 387-411. Re = 100.
# u along the vertical centreline x = 0.5, and v along the horizontal centreline y = 0.5.
GHIA_RE100 = {
    "y": np.array([0.0000, 0.0547, 0.0625, 0.0703, 0.1016, 0.1719, 0.2813, 0.4531, 0.5000,
                   0.6172, 0.7344, 0.8516, 0.9531, 0.9609, 0.9688, 0.9766, 1.0000]),
    "u": np.array([0.00000, -0.03717, -0.04192, -0.04775, -0.06434, -0.10150, -0.15662, -0.21090,
                   -0.20581, -0.13641, 0.00332, 0.23151, 0.68717, 0.73722, 0.78871, 0.84123, 1.00000]),
    "x": np.array([0.0000, 0.0625, 0.0703, 0.0781, 0.0938, 0.1563, 0.2266, 0.2344, 0.5000,
                   0.8047, 0.8594, 0.9063, 0.9453, 0.9531, 0.9609, 0.9688, 1.0000]),
    "v": np.array([0.00000, 0.09233, 0.10091, 0.10890, 0.12317, 0.16077, 0.17507, 0.17527, 0.05454,
                   -0.24533, -0.22445, -0.16914, -0.10313, -0.08864, -0.07391, -0.05906, 0.00000]),
}


def _poisson_solver(n):
    """LU factorisation of the 5-point Laplacian on the (n-2)^2 interior nodes, h = 1/(n-1)."""
    m = n - 2
    h = 1.0 / (n - 1)
    d1 = sp.diags([1, -2, 1], [-1, 0, 1], shape=(m, m))
    eye = sp.identity(m)
    lap = (sp.kron(eye, d1) + sp.kron(d1, eye)) / h**2
    return spla.splu(lap.tocsc())


def solve_cavity(re=100.0, n=129, t_end=40.0, tol=1e-8, verbose=False, lid="sharp"):
    """Return x, y (1-D grids) and u, v, psi, omega arrays indexed [j (y), i (x)]."""
    h = 1.0 / (n - 1)
    dt = 0.2 * min(h * h * re / 4.0, h)  # explicit stability (diffusion and convection limits)
    lu = _poisson_solver(n)
    U = lid_velocity(np.linspace(0.0, 1.0, n), lid)
    psi = np.zeros((n, n))
    w = np.zeros((n, n))
    for step in range(int(t_end / dt)):
        # Wall vorticity (Thom), lid velocity U = 1 at the top row j = n-1
        w[0, :] = -2.0 * psi[1, :] / h**2
        w[-1, :] = -2.0 * (psi[-2, :] + h * U) / h**2
        w[:, 0] = -2.0 * psi[:, 1] / h**2
        w[:, -1] = -2.0 * psi[:, -2] / h**2

        u = (psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2 * h)
        v = -(psi[1:-1, 2:] - psi[1:-1, :-2]) / (2 * h)
        w_x = (w[1:-1, 2:] - w[1:-1, :-2]) / (2 * h)
        w_y = (w[2:, 1:-1] - w[:-2, 1:-1]) / (2 * h)
        lap_w = (w[1:-1, 2:] + w[1:-1, :-2] + w[2:, 1:-1] + w[:-2, 1:-1] - 4 * w[1:-1, 1:-1]) / h**2
        dw = dt * (-u * w_x - v * w_y + lap_w / re)
        w[1:-1, 1:-1] += dw

        psi[1:-1, 1:-1] = lu.solve(-w[1:-1, 1:-1].ravel()).reshape(n - 2, n - 2)

        change = np.abs(dw).max() / dt
        if verbose and step % 2000 == 0:
            print(f"  step {step:6d}  t = {step * dt:6.2f}  max|d(omega)/dt| = {change:.2e}")
        if change < tol:
            break

    u = np.zeros((n, n))
    v = np.zeros((n, n))
    u[1:-1, :] = (psi[2:, :] - psi[:-2, :]) / (2 * h)
    v[:, 1:-1] = -(psi[:, 2:] - psi[:, :-2]) / (2 * h)
    u[-1, :] = U  # lid (the corner nodes are singular; the lid value is used there)
    x = np.linspace(0.0, 1.0, n)
    return x, x.copy(), u, v, psi, w


def reference_grid(re=100.0, n=129, lid="sharp"):
    """Load the cached reference solution, computing it on first use.

    La ruta es absoluta (antes era relativa al directorio de trabajo y, al ejecutar desde otra
    carpeta, se recalculaba la referencia y se guardaba en otro sitio).
    """
    suffix = "" if lid == "sharp" else f"_{lid}"
    path = DATA / f"cavity_re{re:g}{suffix}_reference.npz"
    if path.exists():
        d = np.load(path)
        if d["u"].shape == (n, n):
            return d["x"], d["y"], d["u"], d["v"]
    x, y, u, v, _, _ = solve_cavity(re=re, n=n, verbose=True, lid=lid)
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, x=x, y=y, u=u, v=v, re=re)
    return x, y, u, v


if __name__ == "__main__":
    import sys
    x, y, u, v = reference_grid(lid=sys.argv[1] if len(sys.argv) > 1 else "sharp")
    mid = len(x) // 2
    u_c = np.interp(GHIA_RE100["y"], y, u[:, mid])
    v_c = np.interp(GHIA_RE100["x"], x, v[mid, :])
    print(f"max |u - Ghia| on x = 0.5: {np.abs(u_c - GHIA_RE100['u']).max():.4f}")
    print(f"max |v - Ghia| on y = 0.5: {np.abs(v_c - GHIA_RE100['v']).max():.4f}")
