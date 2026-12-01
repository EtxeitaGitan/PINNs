"""Fase 3b — ¿Por qué una PINN? Comparación con la regresión clásica según el nivel de ruido.

El problema inverso de Burgers también se puede abordar de forma clásica: como la ecuación es
lineal en los coeficientes,

    u_t = -lambda1 (u u_x) + nu u_xx,

basta con estimar las derivadas a partir de los datos y resolver un ajuste por mínimos cuadrados
(la idea de PDE-FIND / SINDy). Aquí se compara, para varios niveles de ruido:

  * Regresión con diferencias finitas sobre la malla COMPLETA (25 600 puntos).
  * Lo mismo, suavizando antes los datos con un filtro de Savitzky-Golay.
  * La PINN de la fase 3, con solo 2000 medidas DISPERSAS.

La comparación favorece a los métodos clásicos en cantidad y disposición de los datos.

v2: rutas absolutas (results/ y figures/ de este proyecto, se ejecute desde donde se ejecute) y
opción --rad para usar en la PINN el remuestreo adaptativo de la fase 3.
"""
import argparse
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import savgol_filter

from fase3_burgers_inverso import main as pinn_inverse
from src.burgers_reference import NU, reference_grid
from src.pinn import FIGURES, ROOT

RESULTS = ROOT / "results"


def out_name(rad):
    """Con --rad se usan otros nombres, para no pisar los resultados de la PINN original."""
    return "fase3b_regresion_vs_pinn" + ("_rad" if rad else "")


def regression_fd(u, dx, dt, smooth_window=0):
    """Least-squares estimate of (lambda1, nu) from gridded data using central differences."""
    if smooth_window:
        u = savgol_filter(u, smooth_window, 3, axis=1)                    # en x
        u = savgol_filter(u, min(smooth_window, 7), 3, axis=0)            # en t
    u_t = (u[2:, 1:-1] - u[:-2, 1:-1]) / (2 * dt)
    uc = u[1:-1, 1:-1]
    u_x = (u[1:-1, 2:] - u[1:-1, :-2]) / (2 * dx)
    u_xx = (u[1:-1, 2:] - 2 * uc + u[1:-1, :-2]) / dx**2
    A = np.stack([-(uc * u_x).ravel(), u_xx.ravel()], axis=1)
    lam1, nu = np.linalg.lstsq(A, u_t.ravel(), rcond=None)[0]
    return lam1, nu


def errors(lam1, nu):
    return abs(lam1 - 1) * 100, abs(nu - NU) / NU * 100


def main(noise_levels, seeds, adam_iters, lbfgs_iters, n_data, rad=False):
    x, t, u = reference_grid()
    dx, dt = x[1] - x[0], t[1] - t[0]
    rows = []
    for noise in noise_levels:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            u_noisy = u + noise * u.std() * rng.standard_normal(u.shape)
            for name, w in [("DF (malla completa)", 0), ("DF + Savitzky-Golay (malla completa)", 5)]:
                e1, enu = errors(*regression_fd(u_noisy, dx, dt, w))
                rows.append({"metodo": name, "ruido %": noise * 100, "semilla": seed,
                             "error lambda1 %": e1, "error nu %": enu})
            print(f"\n===== PINN: ruido {noise * 100:g} %, semilla {seed} =====", flush=True)
            m = pinn_inverse(n_data, noise, adam_iters, lbfgs_iters, 10000, rad=rad, seed=seed, save=False)
            rows.append({"metodo": f"PINN{' + RAD' if rad else ''} ({n_data} puntos dispersos)", "ruido %": noise * 100, "semilla": seed,
                         "error lambda1 %": m["error lambda1 %"], "error nu %": m["error nu %"]})

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f"{out_name(rad)}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    summarize_and_plot(rows, rad)


def summarize_and_plot(rows, rad=False):
    """Markdown table (mean over seeds) and bar chart of the errors, both on a log scale."""
    methods = list(dict.fromkeys(r["metodo"] for r in rows))
    noise_levels = sorted({float(r["ruido %"]) for r in rows})
    print("\n| Ruido | " + " | ".join(f"{m}: λ₁ / ν" for m in methods) + " |")
    print("|---|" + "---|" * len(methods))
    summary = {}
    for noise in noise_levels:
        cells = []
        for m in methods:
            sel = [r for r in rows if r["metodo"] == m and float(r["ruido %"]) == noise]
            e1 = np.mean([float(r["error lambda1 %"]) for r in sel])
            enu = np.mean([float(r["error nu %"]) for r in sel])
            summary[(m, noise)] = (e1, enu)
            cells.append(f"{e1:.2f} % / {enu:.1f} %")
        print(f"| {noise:g} % | " + " | ".join(cells) + " |")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    xs = np.arange(len(noise_levels))
    width = 0.8 / len(methods)
    for k, (ax, label) in enumerate(zip(axes, ["Error en λ₁ (%)", "Error en ν (%)"])):
        for i, m in enumerate(methods):
            vals = [max(summary[(m, n)][k], 1e-3) for n in noise_levels]  # suelo para la escala log
            ax.bar(xs + (i - (len(methods) - 1) / 2) * width, vals, width, label=m)
        ax.set_yscale("log")
        ax.set_xticks(xs, [f"{n:g} %" for n in noise_levels])
        ax.set(xlabel="Ruido en los datos", ylabel=label, title=label)
        ax.grid(axis="y", alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(methods), frameon=False)
    fig.suptitle("Burgers inverso: regresión clásica frente a PINN")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{out_name(rad)}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.001, 0.01, 0.05])
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--adam-iters", type=int, default=2000)
    p.add_argument("--lbfgs-iters", type=int, default=8000)
    p.add_argument("--n-data", type=int, default=2000)
    p.add_argument("--rad", action="store_true", help="PINN con remuestreo adaptativo de la colocación")
    p.add_argument("--plot-only", action="store_true", help="rehace la tabla y la figura desde el CSV guardado")
    a = p.parse_args()
    if a.plot_only:
        with open(RESULTS / f"{out_name(a.rad)}.csv") as f:
            summarize_and_plot(list(csv.DictReader(f)), a.rad)
    else:
        main(a.noise, a.seeds, a.adam_iters, a.lbfgs_iters, a.n_data, a.rad)
