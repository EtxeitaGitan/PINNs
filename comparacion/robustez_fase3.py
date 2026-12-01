"""Estudio de robustez de la fase 3: ¿en qué condiciones se puede fiar uno del error en nu, y mejora RAD?

Etapas, en orden de prioridad (si el estudio se corta, lo primero ya está hecho):
  1. variante original, ruido 0 %, 1 % y 5 %, N = 2000;
  3. --rad frente a original, ruido 1 %, N = 2000 (la original sale de la etapa 1);
  2. variante original, ruido 1 %, N = 250, 500 y 1000 (N = 2000 sale de la etapa 1).

Cada ejecución corre en su propio proceso de Python: en la GPU, la misma semilla da otro resultado si
no es la primera ejecución del proceso (comparacion/logs/v2_fase3_orden_ejecucion.txt: 2,83 % y luego
1,34 % en nu). Así cada resultado es reproducible por separado y coincide con
`fase3_burgers_inverso.py --seeds <s>`. Cada ejecución se guarda en el JSON en cuanto termina; si el
estudio se corta, al relanzarlo se saltan las que ya están. --plot-only rehace la figura y el resumen
sin entrenar.

    python comparacion/robustez_fase3.py                # unas 4,3 h con 10 semillas en una RTX 3060 Ti
    python comparacion/robustez_fase3.py --plot-only

Los datos son sintéticos y salen de la misma ecuación que impone la PINN ("crimen inverso"): los
resultados son optimistas frente a datos reales.
"""
import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

# (stage, variant, noise, n_data)
GRID = ([(1, "original", nz, 2000) for nz in (0.0, 0.01, 0.05)]
        + [(3, "rad", 0.01, 2000)]
        + [(2, "original", 0.01, n) for n in (250, 500, 1000)])


def key(variant, noise, n_data, seed):
    return f"{variant}/n{n_data}/ruido{noise * 100:g}/seed{seed}"


def values(results, variant, noise, n_data, metric="nu_err_pct"):
    """Values of one condition, ordered by seed, plus the seeds."""
    prefix = key(variant, noise, n_data, "")
    runs = sorted((int(k[len(prefix):]), r) for k, r in results.items() if k.startswith(prefix))
    return [s for s, _ in runs], np.array([r[metric] for _, r in runs])


def describe(v):
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return f"n = {len(v):2d}  mediana {med:6.3f}  RIC {q1:6.3f} – {q3:6.3f}  rango {v.min():6.3f} – {v.max():6.3f}"


def summary(results):
    lines = ["Estudio de robustez de la fase 3 (generado por comparacion/robustez_fase3.py)",
             f"Entorno: {results.get('_meta', {})}", "",
             "Error en ν (%) y en λ1 (%) por condición. RIC = rango intercuartílico (percentiles 25–75).", ""]
    for stage, variant, noise, n_data in GRID:
        seeds, nu = values(results, variant, noise, n_data)
        if not len(nu):
            continue
        _, lam = values(results, variant, noise, n_data, "lambda1_err_pct")
        lines.append(f"[etapa {stage}] {variant:8s} ruido {noise * 100:g} %, N = {n_data}")
        lines.append(f"    ν : {describe(nu)}")
        lines.append(f"    λ1: {describe(lam)}")
        lines.append("    ν por semilla: " + ", ".join(f"s{s} {x:.3g}" for s, x in zip(seeds, nu)))

    s_o, nu_o = values(results, "original", 0.01, 2000)
    s_r, nu_r = values(results, "rad", 0.01, 2000)
    common = sorted(set(s_o) & set(s_r))
    if common:
        a = np.array([nu_o[s_o.index(s)] for s in common])
        b = np.array([nu_r[s_r.index(s)] for s in common])
        lines += ["", f"RAD frente a original (ruido 1 %, N = 2000), emparejado por semilla ({len(common)} semillas):",
                  f"    RAD da menos error en ν en {int((b < a).sum())} de {len(common)} semillas",
                  f"    mediana de (RAD − original): {np.median(b - a):+.3f} puntos porcentuales"]
        if len(common) >= 6 and np.any(a != b):
            lines.append(f"    prueba de Wilcoxon de rangos con signo (bilateral): p = {wilcoxon(a, b).pvalue:.3f}")
    return "\n".join(lines) + "\n"


def plot(results, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    panels = [
        (axes[0], "Ruido (N = 2000)", [(f"{nz * 100:g} %", ("original", nz, 2000)) for nz in (0.0, 0.01, 0.05)]),
        (axes[1], "Número de medidas (ruido 1 %)", [(f"{n}", ("original", 0.01, n)) for n in (250, 500, 1000, 2000)]),
        (axes[2], "Colocación (ruido 1 %, N = 2000)", [("original", ("original", 0.01, 2000)), ("RAD", ("rad", 0.01, 2000))]),
    ]
    rng = np.random.default_rng(0)
    for ax, title, groups in panels:
        data, labels = [], []
        for label, cond in groups:
            _, v = values(results, *cond)
            if len(v):
                data.append(v)
                labels.append(label)
        if not data:
            ax.set_title(title + " (sin datos)")
            continue
        ax.boxplot(data, tick_labels=labels, whis=(0, 100), widths=0.5)  # bigotes = mínimo y máximo
        for i, v in enumerate(data, 1):
            ax.plot(i + rng.uniform(-0.12, 0.12, len(v)), v, "o", ms=4, alpha=0.6, color="tab:red")
        ax.set(title=title, yscale="log")
        ax.grid(axis="y", which="both", alpha=0.3)
    axes[0].set_ylabel("Error en ν (%)")
    fig.suptitle("Fase 3: robustez del error en ν (cada punto es una semilla; caja = RIC, bigotes = mínimo y máximo)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--stages", type=int, nargs="+", default=[1, 3, 2], help="etapas a ejecutar, en este orden")
    p.add_argument("--adam-iters", type=int, default=2000)
    p.add_argument("--lbfgs-iters", type=int, default=8000)
    p.add_argument("--n-f", type=int, default=10000)
    p.add_argument("--out", default=str(ROOT / "comparacion" / "robustez_fase3.json"))
    p.add_argument("--fig", default=str(ROOT / "figures" / "fase3_robustez.png"))
    p.add_argument("--summary", default=str(ROOT / "comparacion" / "logs" / "robustez_fase3_resumen.txt"))
    p.add_argument("--plot-only", action="store_true", help="rehace la figura y el resumen desde el JSON")
    p.add_argument("--run-one", nargs=4, metavar=("VARIANTE", "RUIDO", "N", "SEMILLA"),
                   help="uso interno: una sola ejecución, que imprime el resultado en JSON en la última línea")
    a = p.parse_args()

    if a.run_one:
        import torch
        from fase3_burgers_inverso import main
        from src.pinn import get_device

        variant, noise, n_data, seed = a.run_one[0], float(a.run_one[1]), int(a.run_one[2]), int(a.run_one[3])
        dev = get_device()
        m = main(n_data, noise, a.adam_iters, a.lbfgs_iters, a.n_f, rad=(variant == "rad"), seed=seed, save=False)
        meta = {"device": torch.cuda.get_device_name(0) if dev.type == "cuda" else platform.processor() or "cpu",
                "torch": torch.__version__}
        print(json.dumps({"lambda1_err_pct": m["error lambda1 %"], "nu_err_pct": m["error nu %"],
                          "l2": m["error L2"], "meta": meta}), flush=True)
        sys.exit(0)

    out, fig_path, summary_path = Path(a.out), Path(a.fig), Path(a.summary)
    results = json.loads(out.read_text()) if out.exists() else {}

    if not a.plot_only:
        todo = [(st, v, nz, n, s) for stage in a.stages for (st, v, nz, n) in GRID if st == stage for s in a.seeds
                if key(v, nz, n, s) not in results]
        print(f"{len(todo)} ejecuciones pendientes", flush=True)
        for i, (stage, variant, noise, n_data, seed) in enumerate(todo, 1):
            k = key(variant, noise, n_data, seed)
            print(f"\n===== [{i}/{len(todo)}] etapa {stage}: {k}", flush=True)
            t0 = time.time()
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--run-one", variant, str(noise), str(n_data),
                   str(seed), "--adam-iters", str(a.adam_iters), "--lbfgs-iters", str(a.lbfgs_iters), "--n-f", str(a.n_f)]
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            print(proc.stdout, end="", flush=True)
            if proc.returncode != 0:
                print(proc.stderr, flush=True)
                print(f"!!! {k} falló (código {proc.returncode}); se sigue con la siguiente", flush=True)
                continue
            res = json.loads(proc.stdout.strip().splitlines()[-1])
            meta = res.pop("meta")
            results.setdefault("_meta", {**meta, "adam_iters": a.adam_iters, "lbfgs_iters": a.lbfgs_iters,
                                         "n_f": a.n_f, "un proceso por ejecución": True})
            results[k] = {**res, "seconds": round(time.time() - t0, 1)}
            out.write_text(json.dumps(results, indent=2))

    text = summary(results)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(text, encoding="utf-8")
    plot(results, fig_path)
    print("\n" + text)
