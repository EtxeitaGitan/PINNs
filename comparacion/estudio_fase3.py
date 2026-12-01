"""Compara variantes del problema inverso (fase 3) con varias semillas.

Con una sola semilla el error en nu cambia mucho de una ejecución a otra (incluso entre CPU y GPU),
así que una mejora solo cuenta si se mantiene en la media de varias semillas.

    python comparacion/estudio_fase3.py --seeds 0 1 2
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fase3_burgers_inverso import main  # noqa: E402

VARIANTES = {
    "original": dict(rad=False, adaptive=False),
    "rad": dict(rad=True, adaptive=False),
    "adaptativo": dict(rad=False, adaptive=True),
    "rad+adaptativo": dict(rad=True, adaptive=True),
}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--variantes", nargs="+", default=list(VARIANTES))
    p.add_argument("--n-data", type=int, default=2000)
    p.add_argument("--noise", type=float, default=0.01)
    p.add_argument("--out", default=str(ROOT / "comparacion" / "fase3_variantes.json"))
    a = p.parse_args()

    out = Path(a.out)
    results = json.loads(out.read_text()) if out.exists() else {}
    for name in a.variantes:
        for seed in a.seeds:
            key = f"{name}/seed{seed}"
            if key in results:
                continue
            print(f"\n===== {key}", flush=True)
            m = main(a.n_data, a.noise, 2000, 8000, 10000, seed=seed, save=False, **VARIANTES[name])
            results[key] = {"lambda1_err_pct": m["error lambda1 %"], "nu_err_pct": m["error nu %"], "l2": m["error L2"]}
            out.write_text(json.dumps(results, indent=2))

    print("\nvariante            err λ1 %   err ν %   L2 u")
    for name in a.variantes:
        rows = [results[f"{name}/seed{s}"] for s in a.seeds if f"{name}/seed{s}" in results]
        if rows:
            m = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
            print(f"{name:18s} {m['lambda1_err_pct']:8.3f} {m['nu_err_pct']:9.2f} {m['l2']:9.2e}   (media de {len(rows)})")
