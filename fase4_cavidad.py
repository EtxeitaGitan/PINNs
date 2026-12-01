"""Fase 4 — PINN para la cavidad con tapa móvil (Navier-Stokes 2D estacionario, incompresible).

    u u_x + v u_y + p_x - (1/Re)(u_xx + u_yy) = 0
    u v_x + v v_y + p_y - (1/Re)(v_xx + v_yy) = 0
    u_x + v_y = 0

Cuadrado unidad, Re = 100. Tapa superior (y = 1) con u = 1, v = 0; resto de paredes sin
deslizamiento. La red (x, y) -> (u, v, p) solo ve las condiciones de contorno y la ecuación.
Se valida contra una solución de diferencias finitas propia (src/cavity_reference.py) y contra
las tablas de Ghia, Ghia y Shin (1982).

Por defecto (--lid sharp) se resuelve la cavidad clásica, el benchmark de Ghia et al.

v2 (cada opción se puede activar por separado para comparar):
- --lid smooth: EXPERIMENTO, otro problema. Tapa regularizada u = 1 - (2x-1)^16, sin el salto de
  velocidad en las esquinas, comparada con diferencias finitas de ese mismo problema. Sus salidas
  llevan el sufijo _smooth (fase4_cavidad_smooth.png, fase4_cavidad_smooth_net.pt), así que no
  pisan las de la tapa uniforme;
- opcionales, porque aquí NO mejoraron (ver comparacion/COMPARACION.md):
  --rad (remuestreo adaptativo de la colocación), --adaptive (pesos de la pérdida adaptativos en
  lugar de w_bc fijo) y --psi (la red da (psi, p) con u = psi_y, v = -psi_x: continuidad exacta,
  pero el doble de tiempo);
- el checkpoint guarda la arquitectura, así que --load funciona con cualquier --width/--depth.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.cavity_reference import GHIA_RE100, lid_velocity, reference_grid
from src.pinn import DATA, FIGURES, MLP, get_device, grad, load_mlp, rad_resample, rel_l2, run_seeds, save_mlp, set_seed, train

RE = 100.0


def output_stem(lid, tag=""):
    """Nombre base de la figura y del checkpoint: la tapa suave lleva _smooth para no pisar la clásica."""
    return f"fase4_cavidad{'_smooth' if lid == 'smooth' else ''}{tag}"


def fields(net, xy, psi):
    """(u, v, p) en xy. Con psi=True la red devuelve (psi, p) y la velocidad se deriva de psi."""
    out = net(xy)
    if psi:
        d_psi = grad(out[:, :1], xy)
        return d_psi[:, 1:], -d_psi[:, :1], out[:, 1:2]
    return out[:, :1], out[:, 1:2], out[:, 2:3]


def ns_residual(net, xy, psi=False):
    u, v, p = fields(net, xy, psi)
    du, dv, dp = grad(u, xy), grad(v, xy), grad(p, xy)
    u_x, u_y = du[:, :1], du[:, 1:]
    v_x, v_y = dv[:, :1], dv[:, 1:]
    u_xx, u_yy = grad(u_x, xy)[:, :1], grad(u_y, xy)[:, 1:]
    v_xx, v_yy = grad(v_x, xy)[:, :1], grad(v_y, xy)[:, 1:]
    r_u = u * u_x + v * u_y + dp[:, :1] - (u_xx + u_yy) / RE
    r_v = u * v_x + v * v_y + dp[:, 1:] - (v_xx + v_yy) / RE
    r_c = u_x + v_y
    return r_u, r_v, r_c


def boundary_points(n_per_side, rng, lid):
    s = rng.uniform(0, 1, (n_per_side, 1))
    zeros, ones = np.zeros_like(s), np.ones_like(s)
    xy = np.vstack([np.hstack([s, ones]),      # tapa (y = 1)
                    np.hstack([s, zeros]),     # fondo
                    np.hstack([zeros, s]),     # pared izquierda
                    np.hstack([ones, s])])     # pared derecha
    uv = np.zeros((4 * n_per_side, 2))
    uv[:n_per_side, 0] = lid_velocity(s[:, 0], lid)
    return xy, uv


def predict(net, x, y, dev, psi=False, chunk=20000):
    X, Y = np.meshgrid(x, y)
    xy = torch.tensor(np.stack([X.ravel(), Y.ravel()], 1), dtype=torch.float32, device=dev)
    outs = []
    for i in range(0, len(xy), chunk):
        xb = xy[i:i + chunk].clone().requires_grad_(psi)
        with torch.set_grad_enabled(psi):
            u, v, p = fields(net, xb, psi)
        outs.append(torch.cat([u, v, p], 1).detach().cpu().numpy())
    out = np.concatenate(outs)
    return [out[:, k].reshape(X.shape) for k in range(3)]


def plot_results(x, y, u_ref, v_ref, u_pred, v_pred, err, path, lid):
    speed_ref, speed_pred = np.hypot(u_ref, v_ref), np.hypot(u_pred, v_pred)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    for ax, data, title, cmap in [(axes[0, 0], speed_pred, "PINN |u|", "viridis"),
                                  (axes[0, 1], speed_ref, "Diferencias finitas |u|", "viridis"),
                                  (axes[0, 2], np.abs(speed_pred - speed_ref), "|error| en |u|", "magma")]:
        im = ax.imshow(data, extent=[0, 1, 0, 1], origin="lower", cmap=cmap)
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax.set(xlabel="x", ylabel="y", title=title)
    axes[0, 0].streamplot(x, y, u_pred, v_pred, color="w", density=1.2, linewidth=0.6, arrowsize=0.6)
    axes[0, 0].set(xlim=(0, 1), ylim=(0, 1))

    mid = len(x) // 2
    ax = axes[1, 0]
    ax.plot(u_ref[:, mid], y, "k-", lw=2, label="Diferencias finitas")
    ax.plot(u_pred[:, mid], y, "r--", lw=2, label="PINN")
    ax.plot(GHIA_RE100["u"], GHIA_RE100["y"], "bo", ms=5, mfc="none", label="Ghia et al. (1982)")
    ax.set(xlabel="u", ylabel="y", title="u en x = 0,5")
    ax.legend()
    ax = axes[1, 1]
    ax.plot(x, v_ref[mid, :], "k-", lw=2)
    ax.plot(x, v_pred[mid, :], "r--", lw=2)
    ax.plot(GHIA_RE100["x"], GHIA_RE100["v"], "bo", ms=5, mfc="none")
    ax.set(xlabel="x", ylabel="v", title="v en y = 0,5")
    axes[1, 2].axis("off")
    axes[1, 2].text(0.02, 0.5, "\n".join(f"{k}: {v}" for k, v in err.items()), fontsize=11, va="center",
                    family="monospace")
    fig.suptitle(f"Cavidad con tapa móvil ({'tapa suave' if lid == 'smooth' else 'tapa uniforme'}), "
                 f"Re = {RE:.0f}: PINN frente a diferencias finitas")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(adam_iters, lbfgs_iters, n_f, n_b, width, depth, w_bc, load=False, lid="sharp",
         rad=False, adaptive=False, psi=False, resample_every=1000, tag="", seed=0, save=True):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    dev = get_device()
    x_ref, y_ref, u_ref, v_ref = reference_grid(lid=lid)
    stem = output_stem(lid, tag)
    ckpt = DATA / f"{stem}_net.pt"

    xy_b, uv_b = boundary_points(n_b, rng, lid)
    xy_b = torch.tensor(xy_b, dtype=torch.float32, device=dev, requires_grad=psi)
    uv_b = torch.tensor(uv_b, dtype=torch.float32, device=dev)
    pts = {"f": torch.tensor(rng.uniform(0, 1, (n_f, 2)), dtype=torch.float32, device=dev, requires_grad=True)}
    xy_p0 = torch.zeros((1, 2), device=dev)  # fija el nivel de presión: p(0, 0) = 0

    if load:
        net, extra = load_mlp(ckpt, dev)
        if extra.get("lid", lid) != lid:
            raise ValueError(f"{ckpt} se entrenó con --lid {extra['lid']}, no con --lid {lid}.")
        psi = extra.get("psi", psi)
    else:
        net = MLP(2, 2 if psi else 3, width=width, depth=depth, lb=[0.0, 0.0], ub=[1.0, 1.0]).to(dev)

    def p_index():
        return 1 if psi else 2

    def resample():
        def res(xy):
            r_u, r_v, r_c = ns_residual(net, xy, psi)
            return r_u.abs() + r_v.abs() + (0 if psi else r_c.abs())
        pts["f"] = rad_resample(res, lambda m: torch.rand(m, 2, device=dev), n_f)

    def loss_fn():
        u_b, v_b, _ = fields(net, xy_b, psi)
        parts = {"bc": (torch.cat([u_b, v_b], 1) - uv_b).pow(2).mean()}
        r_u, r_v, r_c = ns_residual(net, pts["f"], psi)
        parts["mom"] = r_u.pow(2).mean() + r_v.pow(2).mean()
        if not psi:
            parts["cont"] = r_c.pow(2).mean()   # con psi la continuidad es idénticamente 0
        parts["p0"] = net(xy_p0)[:, p_index():].pow(2).mean()
        return parts

    if not load:
        train(list(net.parameters()), loss_fn, adam_iters=adam_iters, lr=1e-3, lbfgs_iters=lbfgs_iters,
              log_every=500, weights={"bc": w_bc}, adaptive=adaptive, adapt_keys=("bc", "mom", "cont"),
              resample=resample if rad else None, resample_every=resample_every)
        if save:
            save_mlp(net, ckpt, psi=psi, lid=lid, seed=seed)

    u_pred, v_pred, _ = predict(net, x_ref, y_ref, dev, psi)
    mid = len(x_ref) // 2
    u_gh = np.interp(GHIA_RE100["y"], y_ref, u_pred[:, mid])
    v_gh = np.interp(GHIA_RE100["x"], x_ref, v_pred[mid, :])
    metrics = {
        "L2 rel. u": rel_l2(u_pred, u_ref),
        "L2 rel. v": rel_l2(v_pred, v_ref),
        "max|u-Ghia|": float(np.abs(u_gh - GHIA_RE100["u"]).max()),
        "max|v-Ghia|": float(np.abs(v_gh - GHIA_RE100["v"]).max()),
    }
    if lid != "sharp":
        # Error frente a la referencia de tapa uniforme, para comparar con la versión original
        _, _, u_sh, v_sh = reference_grid(lid="sharp")
        metrics["L2 rel. u (vs tapa unif.)"] = rel_l2(u_pred, u_sh)
        metrics["L2 rel. v (vs tapa unif.)"] = rel_l2(v_pred, v_sh)
    err = {k: (f"{v:.2e}" if k.startswith("L2") else f"{v:.3f}") for k, v in metrics.items()}
    print(json.dumps(err, indent=2))
    if not save:
        return metrics

    FIGURES.mkdir(exist_ok=True)
    plot_results(x_ref, y_ref, u_ref, v_ref, u_pred, v_pred, err, FIGURES / f"{stem}.png", lid)
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--adam-iters", type=int, default=3000)
    p.add_argument("--lbfgs-iters", type=int, default=6000)
    p.add_argument("--n-f", type=int, default=8000)
    p.add_argument("--n-b", type=int, default=250, help="puntos por pared")
    p.add_argument("--width", type=int, default=50)
    p.add_argument("--depth", type=int, default=5)
    p.add_argument("--w-bc", type=float, default=10.0, help="peso (inicial, si es adaptativo) de las condiciones de contorno")
    p.add_argument("--lid", choices=["sharp", "smooth"], default="sharp",
                   help="sharp: tapa uniforme (cavidad clásica); smooth: tapa suave (experimento, otro problema)")
    p.add_argument("--rad", action="store_true", help="remuestreo adaptativo de la colocación")
    p.add_argument("--adaptive", action="store_true", help="pesos de la pérdida adaptativos")
    p.add_argument("--psi", action="store_true", help="formulación con función de corriente")
    p.add_argument("--tag", default="", help="sufijo para la figura y el checkpoint (para comparar variantes)")
    p.add_argument("--load", action="store_true", help="carga la red ya entrenada en vez de entrenar")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="semillas aleatorias (p. ej. --seeds 0)")
    a = p.parse_args()

    def run(seed, first, load=False):
        return main(a.adam_iters, a.lbfgs_iters, a.n_f, a.n_b, a.width, a.depth, a.w_bc, load, a.lid,
                    a.rad, a.adaptive, a.psi, tag=a.tag, seed=seed, save=first)

    if a.load:  # la red guardada corresponde a una sola semilla
        run(a.seeds[0], True, load=True)
    else:
        run_seeds(run, a.seeds)
