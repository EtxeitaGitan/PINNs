"""Fase 2 — PINN para la ecuación de Burgers 1D (problema directo).

    u_t + u u_x - nu u_xx = 0,   nu = 0.01/pi
    u(x, 0) = -sin(pi x),   u(-1, t) = u(1, t) = 0

Caso de referencia de Raissi, Perdikaris y Karniadakis (2019). Con esta viscosidad se
forma un frente casi discontinuo (choque) en x = 0, lo que lo hace exigente para la red.
La red solo ve la condición inicial, las de contorno y la ecuación.

v2 (opciones desactivadas por defecto; ver comparacion/COMPARACION.md):
- --rad: remuestreo adaptativo de los puntos de colocación según el residuo (RAD), que los
  concentra en el choque. Aquí empata con la colocación fija y hace el resultado menos
  reproducible, así que por defecto los puntos son uniformes y fijos;
- --hard: condiciones inicial y de contorno exactas en la arquitectura (src/burgers.HardBurgers).
  Aquí dio MÁS error que la penalización.
Cada combinación guarda su figura y su red con sufijo (_hard, _rad), así que no se pisan.
"""
import argparse

import numpy as np
import torch

from src.burgers import HardBurgers, burgers_residual, plot_solution, predict, uniform_sampler
from src.burgers_reference import NU, reference_grid
from src.pinn import DATA, FIGURES, MLP, get_device, rad_resample, rel_l2, run_seeds, save_mlp, set_seed, train


def output_stem(soft, rad):
    """Nombre base de la figura y de la red: cada variante lleva su sufijo para no pisar la de por defecto."""
    return f"fase2_burgers{'' if soft else '_hard'}{'_rad' if rad else ''}"


def main(adam_iters, lbfgs_iters, n_f, soft=True, rad=False, resample_every=1000, seed=0, save=True):
    set_seed(seed)
    dev = get_device()
    x_ref, t_ref, u_ref = reference_grid()

    mlp = MLP(2, 1, width=20, depth=8, lb=[-1.0, 0.0], ub=[1.0, 1.0]).to(dev)
    model = mlp if soft else HardBurgers(mlp)

    # Puntos de condición inicial y de contorno: solo hacen falta en la versión con penalización
    x_ic = np.random.uniform(-1, 1, (200, 1))
    xt_ic = np.hstack([x_ic, np.zeros_like(x_ic)])
    u_ic = -np.sin(np.pi * x_ic)
    t_bc = np.random.uniform(0, 1, (100, 1))
    xt_bc = np.vstack([np.hstack([-np.ones_like(t_bc), t_bc]), np.hstack([np.ones_like(t_bc), t_bc])])
    xt_u = torch.tensor(np.vstack([xt_ic, xt_bc]), dtype=torch.float32, device=dev)
    u_u = torch.tensor(np.vstack([u_ic, np.zeros((200, 1))]), dtype=torch.float32, device=dev)

    # Puntos de colocación: donde se obliga a cumplir la ecuación
    xt_f = np.random.uniform([-1, 0], [1, 1], (n_f, 2))
    pts = {"f": torch.tensor(xt_f, dtype=torch.float32, device=dev, requires_grad=True)}
    sampler = uniform_sampler(dev)

    def resample():
        pts["f"] = rad_resample(lambda xt: burgers_residual(model, xt, 1.0, NU), sampler, n_f)

    def loss_fn():
        parts = {"pde": burgers_residual(model, pts["f"], 1.0, NU).pow(2).mean()}
        if soft:
            parts["ic/bc"] = (model(xt_u) - u_u).pow(2).mean()
        return parts

    train(list(mlp.parameters()), loss_fn, adam_iters=adam_iters, lr=1e-3, lbfgs_iters=lbfgs_iters,
          log_every=1000, resample=resample if rad else None, resample_every=resample_every)

    u_pred = predict(model, x_ref, t_ref, dev)
    err = rel_l2(u_pred, u_ref)
    print(f"Error L2 relativo frente a la solución exacta: {err:.2e}")
    if not save:
        return {"error L2": err}

    stem = output_stem(soft, rad)
    FIGURES.mkdir(exist_ok=True)
    plot_solution(x_ref, t_ref, u_ref, u_pred, f"Burgers 1D — PINN directo (error L2 relativo {err:.1e})",
                  FIGURES / f"{stem}.png", points=pts["f"].detach().cpu().numpy()[::5] if rad else None)
    save_mlp(mlp, DATA / f"{stem}_net.pt", hard=not soft, rad=rad)
    return {"error L2": err}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--adam-iters", type=int, default=2000)
    p.add_argument("--lbfgs-iters", type=int, default=8000)
    p.add_argument("--n-f", type=int, default=10000)
    p.add_argument("--hard", action="store_true", help="IC/BC exactas en la arquitectura")
    p.add_argument("--rad", action="store_true", help="remuestreo adaptativo de la colocación (por defecto, puntos uniformes y fijos)")
    p.add_argument("--resample-every", type=int, default=1000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="semillas aleatorias (p. ej. --seeds 0)")
    a = p.parse_args()
    run_seeds(lambda seed, first: main(a.adam_iters, a.lbfgs_iters, a.n_f, not a.hard, a.rad,
                                       a.resample_every, seed, save=first), a.seeds)
