"""Fase 3 — Problema inverso: descubrir los coeficientes de Burgers a partir de datos con ruido.

    u_t + lambda1 u u_x - nu u_xx = 0

lambda1 (valor real 1) y nu (valor real 0.01/pi ≈ 0.00318) son DESCONOCIDOS.
Se dan a la red N medidas dispersas de u con ruido gaussiano, y aprende a la vez
la solución y los coeficientes. Es lo que un método clásico (FEM, diferencias finitas)
no hace directamente: aquí la física y los datos se combinan en una sola optimización.

v2: opciones --rad (remuestreo adaptativo de la colocación) y --adaptive (pesos de la pérdida
equilibrados por norma de gradiente). Desactivadas por defecto: con 5 semillas bajan la media del
error en nu, pero una repetición suelta con RAD dio 2,5 %, así que la mejora no es concluyente
(ver comparacion/COMPARACION.md).
"""
import argparse

import numpy as np
import torch

from src.burgers import burgers_residual, plot_solution, predict, uniform_sampler
from src.burgers_reference import NU, reference_grid
from src.pinn import FIGURES, MLP, get_device, rad_resample, rel_l2, run_seeds, set_seed, train


def main(n_data, noise, adam_iters, lbfgs_iters, n_f, rad=False, adaptive=False, seed=0, save=True):
    set_seed(seed)  # cambia la inicialización de la red, las medidas elegidas, el ruido y la colocación
    dev = get_device()
    x_ref, t_ref, u_ref = reference_grid()

    # Medidas sintéticas: N puntos al azar de la solución exacta + ruido
    X, T = np.meshgrid(x_ref, t_ref)
    idx = np.random.choice(X.size, n_data, replace=False)
    xt_d = np.stack([X.ravel()[idx], T.ravel()[idx]], 1)
    u_d = u_ref.ravel()[idx][:, None]
    u_d = u_d + noise * np.std(u_d) * np.random.randn(*u_d.shape)
    xt_d_t = torch.tensor(xt_d, dtype=torch.float32, device=dev)
    u_d_t = torch.tensor(u_d, dtype=torch.float32, device=dev)

    pts = {"f": torch.tensor(np.random.uniform([-1, 0], [1, 1], (n_f, 2)), dtype=torch.float32,
                             device=dev, requires_grad=True)}

    net = MLP(2, 1, width=20, depth=8, lb=[-1.0, 0.0], ub=[1.0, 1.0]).to(dev)
    lam1 = torch.zeros(1, device=dev, requires_grad=True)          # se parte de 0 (sin término no lineal)
    log_nu = torch.full((1,), -6.0, device=dev, requires_grad=True)  # nu inicial = e^-6 ≈ 0.0025

    sampler = uniform_sampler(dev)

    def resample():
        pts["f"] = rad_resample(lambda xt: burgers_residual(net, xt, lam1, torch.exp(log_nu)), sampler, n_f)

    def loss_fn():
        return {"datos": (net(xt_d_t) - u_d_t).pow(2).mean(),
                "pde": burgers_residual(net, pts["f"], lam1, torch.exp(log_nu)).pow(2).mean()}

    def status():
        return f"lambda1 {lam1.item():.4f}  nu {torch.exp(log_nu).item():.5f}"

    train(list(net.parameters()) + [lam1, log_nu], loss_fn, adam_iters=adam_iters, lr=1e-3,
          lbfgs_iters=lbfgs_iters, log_every=1000, extra_log=status,
          adaptive=adaptive, adapt_params=list(net.parameters()),
          resample=resample if rad else None, resample_every=1000)

    l1, nu = lam1.item(), torch.exp(log_nu).item()
    e1, enu = abs(l1 - 1) * 100, abs(nu - NU) / NU * 100
    u_pred = predict(net, x_ref, t_ref, dev)
    err = rel_l2(u_pred, u_ref)
    print(f"\nRuido {noise * 100:g} %, {n_data} medidas")
    print(f"lambda1 = {l1:.5f} (real 1)        -> error {e1:.2f} %")
    print(f"nu      = {nu:.6f} (real {NU:.6f}) -> error {enu:.2f} %")
    print(f"Error L2 relativo de la solución reconstruida: {err:.2e}")

    metrics = {"lambda1": l1, "error lambda1 %": e1, "nu": nu, "error nu %": enu, "error L2": err}
    if save:
        FIGURES.mkdir(exist_ok=True)
        # Antes: int(noise * 100) daba "ruido0" para 0.005 (pisando la figura sin ruido) y "ruido28" para 0.29.
        plot_solution(x_ref, t_ref, u_ref, u_pred,
                      f"Burgers inverso — {n_data} medidas, ruido {noise * 100:g} %:  "
                      f"lambda1 = {l1:.4f} (error {e1:.2f} %),  nu = {nu:.5f} (error {enu:.1f} %)",
                      FIGURES / f"fase3_inverso_n{n_data}_ruido{noise * 100:g}.png", points=xt_d)
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n-data", type=int, default=2000)
    p.add_argument("--noise", type=float, default=0.01, help="ruido relativo a la desviación típica de u")
    p.add_argument("--adam-iters", type=int, default=2000)
    p.add_argument("--lbfgs-iters", type=int, default=8000)
    p.add_argument("--n-f", type=int, default=10000)
    p.add_argument("--rad", action="store_true", help="remuestreo adaptativo de la colocación")
    p.add_argument("--adaptive", action="store_true", help="pesos de la pérdida adaptativos")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="semillas aleatorias (p. ej. --seeds 0)")
    a = p.parse_args()
    run_seeds(lambda seed, first: main(a.n_data, a.noise, a.adam_iters, a.lbfgs_iters, a.n_f, a.rad, a.adaptive,
                                       seed, save=first), a.seeds)
