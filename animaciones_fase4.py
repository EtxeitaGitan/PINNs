"""Animaciones de la fase 4 (cavidad con tapa móvil, Re = 100), como GIF en figures/.

Dos modos:
  --modo particulas   Partículas trazadoras que se mueven con el campo de velocidad que predice la PINN
                      ya entrenada (data/fase4_cavidad_net.pt). No entrena: tarda menos de un minuto.
                      El problema es estacionario, así que el campo no cambia; lo que se mueve son las
                      partículas, que muestran las trayectorias del flujo (vórtice principal y
                      recirculaciones de las esquinas inferiores).
  --modo aprendizaje  Cómo aprende la PINN: reentrena la red con la configuración por defecto de
                      fase4_cavidad.py y guarda una instantánea del campo cada --cada evaluaciones de
                      la pérdida. Se ve la red pasar de un campo sin estructura al vórtice, primero con
                      Adam y después con L-BFGS. Tarda lo mismo que un entrenamiento (~8 min en GPU).

Uso:
  python animaciones_fase4.py --modo particulas
  python animaciones_fase4.py --modo aprendizaje
  python animaciones_fase4.py --modo particulas --lid smooth   # con la red de la tapa suave
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.interpolate import RegularGridInterpolator

from fase4_cavidad import RE, boundary_points, fields, ns_residual, output_stem, predict
from src.cavity_reference import reference_grid
from src.pinn import DATA, FIGURES, MLP, get_device, load_mlp, rel_l2, set_seed, train


def particles(lid, n_particles, n_frames, t_end, fps):
    dev = get_device()
    stem = output_stem(lid)
    net, _ = load_mlp(DATA / f"{stem}_net.pt", dev)
    x = np.linspace(0, 1, 129)
    u, v, _ = predict(net, x, x, dev)
    speed = np.hypot(u, v)
    iu = RegularGridInterpolator((x, x), u, bounds_error=False, fill_value=0.0)
    iv = RegularGridInterpolator((x, x), v, bounds_error=False, fill_value=0.0)

    def vel(p):  # p: (n, 2) as (x, y); the grids are indexed [y, x]
        q = p[:, ::-1]
        return np.stack([iu(q), iv(q)], axis=1)

    rng = np.random.default_rng(0)
    pts = rng.uniform(0.02, 0.98, (n_particles, 2))
    colors = plt.cm.coolwarm(pts[:, 1])          # color según la altura inicial: se ve la mezcla
    dt_frame, sub = t_end / n_frames, 10
    h = dt_frame / sub
    frames = []
    for _ in range(n_frames):
        frames.append(pts.copy())
        for _ in range(sub):                     # Runge-Kutta 2 (punto medio)
            pts = np.clip(pts + h * vel(pts + 0.5 * h * vel(pts)), 0.001, 0.999)

    fig, ax = plt.subplots(figsize=(5.4, 5.6))
    ax.imshow(speed, extent=[0, 1, 0, 1], origin="lower", cmap="viridis", vmin=0, vmax=0.6, alpha=0.9)
    sc = ax.scatter(frames[0][:, 0], frames[0][:, 1], s=5, c=colors, linewidths=0)
    ax.annotate("", xy=(0.95, 1.025), xytext=(0.05, 1.025), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="->", lw=2, color="k"))
    title = ax.set_title("", pad=16, fontsize=10)
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
    tapa = "tapa suave" if lid == "smooth" else "tapa uniforme"

    def update(i):
        sc.set_offsets(frames[i])
        title.set_text(f"PINN, cavidad Re = {RE:.0f} ({tapa}): partículas en el flujo  t = {i * dt_frame:4.1f}")
        return sc, title

    out = FIGURES / f"{stem}_particulas.gif"
    FuncAnimation(fig, update, frames=n_frames).save(out, writer=PillowWriter(fps=fps), dpi=70)
    print(f"Guardado {out}")


def learning(lid, every, adam_iters, lbfgs_iters, fps, seed):
    """Reentrena con la configuración por defecto de fase4_cavidad.py y guarda instantáneas."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    dev = get_device()
    x_ref, y_ref, u_ref, v_ref = reference_grid(lid=lid)
    xg = np.linspace(0, 1, 65)
    xy_b, uv_b = boundary_points(250, rng, lid)
    xy_b = torch.tensor(xy_b, dtype=torch.float32, device=dev)
    uv_b = torch.tensor(uv_b, dtype=torch.float32, device=dev)
    xy_f = torch.tensor(rng.uniform(0, 1, (8000, 2)), dtype=torch.float32, device=dev, requires_grad=True)
    xy_p0 = torch.zeros((1, 2), device=dev)
    net = MLP(2, 3, width=50, depth=5, lb=[0.0, 0.0], ub=[1.0, 1.0]).to(dev)
    w_bc = 10.0
    snaps, state = [], {"n": 0}

    def loss_fn():
        u_b, v_b, _ = fields(net, xy_b, False)
        r_u, r_v, r_c = ns_residual(net, xy_f, False)
        parts = {"bc": (torch.cat([u_b, v_b], 1) - uv_b).pow(2).mean(),
                 "mom": r_u.pow(2).mean() + r_v.pow(2).mean(),
                 "cont": r_c.pow(2).mean(),
                 "p0": net(xy_p0)[:, 2:].pow(2).mean()}
        n = state["n"]
        if n % every == 0:
            total = (w_bc * parts["bc"] + parts["mom"] + parts["cont"] + parts["p0"]).item()
            u, v, _ = predict(net, xg, xg, dev)
            snaps.append((n, "Adam" if n < adam_iters else "L-BFGS", total, np.hypot(u, v)))
        state["n"] += 1
        return parts

    train(list(net.parameters()), loss_fn, adam_iters=adam_iters, lr=1e-3, lbfgs_iters=lbfgs_iters,
          log_every=500, weights={"bc": w_bc})
    u, v, _ = predict(net, x_ref, y_ref, dev)
    print(f"Error final: L2 u {rel_l2(u, u_ref):.2e}, L2 v {rel_l2(v, v_ref):.2e}")
    # Última instantánea: estado final
    ug, vg, _ = predict(net, xg, xg, dev)
    snaps.append((state["n"], "final", snaps[-1][2], np.hypot(ug, vg)))

    iters = np.array([s[0] for s in snaps])
    losses = np.array([s[2] for s in snaps])
    fig, (ax, axl) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"width_ratios": [1, 1.2]})
    im = ax.imshow(snaps[0][3], extent=[0, 1, 0, 1], origin="lower", cmap="viridis", vmin=0, vmax=0.6)
    ax.set(xticks=[], yticks=[], title="|u| que predice la red")
    fig.colorbar(im, ax=ax, fraction=0.046)
    axl.semilogy(iters, losses, color="0.7")
    axl.axvline(adam_iters, ls=":", color="0.4")
    axl.text(adam_iters, losses.max(), " Adam → L-BFGS", va="top", fontsize=9, color="0.3")
    dot, = axl.semilogy([iters[0]], [losses[0]], "o", color="C3")
    axl.set(xlabel="evaluaciones de la pérdida", ylabel="pérdida", title="Entrenamiento")
    sup = fig.suptitle("")
    fig.tight_layout()

    def update(i):
        n, phase, loss, speed = snaps[i]
        im.set_data(speed)
        dot.set_data([n], [loss])
        sup.set_text(f"Cómo aprende la PINN la cavidad (Re = {RE:.0f}): {phase}, evaluación {n}")
        return im, dot, sup

    frames = list(range(len(snaps))) + [len(snaps) - 1] * fps * 2   # pausa al final
    out = FIGURES / f"{output_stem(lid)}_aprendizaje.gif"
    FuncAnimation(fig, update, frames=frames).save(out, writer=PillowWriter(fps=fps), dpi=80)
    print(f"Guardado {out} ({len(snaps)} instantáneas)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--modo", choices=["particulas", "aprendizaje"], required=True)
    p.add_argument("--lid", choices=["sharp", "smooth"], default="sharp")
    p.add_argument("--particulas", type=int, default=900)
    p.add_argument("--frames", type=int, default=100)
    p.add_argument("--t-end", type=float, default=30.0, help="tiempo físico que recorren las partículas")
    p.add_argument("--cada", type=int, default=100, help="instantánea cada N evaluaciones de la pérdida")
    p.add_argument("--adam-iters", type=int, default=3000)
    p.add_argument("--lbfgs-iters", type=int, default=6000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fps", type=int, default=12)
    a = p.parse_args()
    if a.modo == "particulas":
        particles(a.lid, a.particulas, a.frames, a.t_end, a.fps)
    else:
        if a.lid != "sharp":
            raise SystemExit("El modo aprendizaje solo está preparado para la tapa clásica (--lid sharp).")
        learning(a.lid, a.cada, a.adam_iters, a.lbfgs_iters, a.fps, a.seed)
