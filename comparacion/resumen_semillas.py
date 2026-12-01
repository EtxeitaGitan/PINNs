"""Mediana, rango y peor caso entre semillas de los resultados ya guardados (no entrena nada).

Lee los logs de la fase 2, comparacion/fase3_variantes.json y los CSV de la fase 3b, y escribe el
resumen en comparacion/logs/resumen_semillas.txt. Las medianas y rangos del README salen de ahí.

    python comparacion/resumen_semillas.py
"""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "comparacion" / "logs"
OUT = LOGS / "resumen_semillas.txt"


def stats(vals):
    v = np.asarray(vals, dtype=float)
    return f"mediana {np.median(v):.3g}  rango {v.min():.3g} – {v.max():.3g}  (n = {len(v)})"


def phase2(lines):
    pattern = re.compile(r"Error L2 relativo frente a la soluci.n exacta: ([0-9.e+-]+)")
    for name, label in [("v2_fase2_5semillas", "sin RAD (por defecto)"), ("v2_fase2_rad_5semillas", "con --rad")]:
        text = (LOGS / f"{name}.txt").read_text(encoding="utf-8", errors="replace")
        vals = [float(x) for x in pattern.findall(text)]
        lines.append(f"  {label:24s} L2: {stats(vals)}")
        lines.append(f"  {'':24s} valores: " + ", ".join(f"{x:.3g}" for x in vals) + f"   [{name}.txt]")


def phase3(lines):
    data = json.loads((ROOT / "comparacion" / "fase3_variantes.json").read_text())
    by_variant = defaultdict(list)
    for key, res in data.items():
        variant, seed = key.split("/seed")
        by_variant[variant].append((int(seed), res))
    for variant, runs in by_variant.items():
        runs.sort()
        lines.append(f"  {variant} (semillas {[s for s, _ in runs]})")
        for metric, label in [("nu_err_pct", "error ν %"), ("lambda1_err_pct", "error λ1 %"), ("l2", "L2 de u")]:
            vals = [r[metric] for _, r in runs]
            lines.append(f"    {label:11s} {stats(vals)}   valores: " + ", ".join(f"{x:.3g}" for x in vals))


def phase3b(lines):
    for fname in ["fase3b_regresion_vs_pinn.csv", "fase3b_regresion_vs_pinn_rad.csv"]:
        rows = list(csv.DictReader(open(ROOT / "results" / fname, encoding="utf-8")))
        lines.append(f"  [{fname}]")
        groups = defaultdict(list)
        for r in rows:
            groups[(r["metodo"], float(r["ruido %"]))].append(r)
        for (method, noise), rs in groups.items():
            if not method.startswith("PINN"):
                continue
            nu = [float(r["error nu %"]) for r in rs]
            lam = [float(r["error lambda1 %"]) for r in rs]
            lines.append(f"    ruido {noise:g} %: ν {stats(nu)} | λ1 mediana {np.median(lam):.3g}")


if __name__ == "__main__":
    lines = ["Resumen entre semillas (generado por comparacion/resumen_semillas.py)", "",
             "Fase 2: error L2 relativo, semillas 0-4, GPU"]
    phase2(lines)
    lines += ["", "Fase 3: 2000 medidas, 1 % de ruido, GPU [comparacion/fase3_variantes.json]"]
    phase3(lines)
    lines += ["", "Fase 3b: PINN con 2000 puntos, semillas 0-2 (la regresión es determinista)"]
    phase3b(lines)
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text)
