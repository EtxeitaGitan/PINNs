"""¿Cuándo compensa una PINN? Coste y precisión frente a los métodos clásicos del propio proyecto.

Mide en esta máquina el tiempo de las soluciones clásicas de referencia y lo pone junto al tiempo y el
error de las PINN, leídos de sus logs (medidos en una RTX 3060 Ti):

  * Cavidad (Navier-Stokes 2D, Re = 100): diferencias finitas, función de corriente-vorticidad,
    malla 129 x 129, frente a la PINN de la fase 4. Precisión: distancia máxima a Ghia et al. (1982).
  * Burgers directo: solución exacta por Cole-Hopf (cuadratura) frente a la PINN de la fase 2.
  * Burgers inverso: regresión clásica sobre la ecuación (fase 3b) frente a la PINN de la fase 3.

    python comparacion/coste_pinn_vs_clasico.py

Escribe el resumen en comparacion/logs/coste_pinn_vs_clasico.txt.
"""
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.burgers_reference import burgers_exact  # noqa: E402
from src.cavity_reference import GHIA_RE100, solve_cavity  # noqa: E402

LOGS = ROOT / "comparacion" / "logs"


def ghia_error(x, y, u, v):
    mid = len(x) // 2
    eu = np.abs(np.interp(GHIA_RE100["y"], y, u[:, mid]) - GHIA_RE100["u"]).max()
    ev = np.abs(np.interp(GHIA_RE100["x"], x, v[mid, :]) - GHIA_RE100["v"]).max()
    return eu, ev


def training_times(log):
    return [float(m) for m in re.findall(r"Training time: ([\d.]+)s", (LOGS / log).read_text(encoding="utf-8"))]


def main():
    lines = [f"Coste y precisión: PINN frente a métodos clásicos (generado por {Path(__file__).name})",
             f"Clásicos medidos en: {platform.processor() or platform.machine()}, {platform.system()}; "
             f"PINN: tiempos de los logs (RTX 3060 Ti).", ""]

    t0 = time.time()
    x, y, u, v, _, _ = solve_cavity(lid="sharp")
    t_fd = time.time() - t0
    eu_fd, ev_fd = ghia_error(x, y, u, v)
    t_pinn4 = training_times("v2_fase4.txt")[0]
    log4 = (LOGS / "v2_fase4.txt").read_text(encoding="utf-8")
    eu_p = float(re.search(r'"max\|u-Ghia\|": "([\d.]+)"', log4).group(1))
    ev_p = float(re.search(r'"max\|v-Ghia\|": "([\d.]+)"', log4).group(1))
    lines += ["Cavidad (directo, Re = 100):",
              f"  diferencias finitas 129x129: {t_fd:7.1f} s (CPU)   max|u-Ghia| {eu_fd:.4f}  max|v-Ghia| {ev_fd:.4f}",
              f"  PINN (fase 4):               {t_pinn4:7.1f} s (GPU)   max|u-Ghia| {eu_p:.4f}  max|v-Ghia| {ev_p:.4f}", ""]

    xb, tb = np.linspace(-1, 1, 256), np.linspace(0, 0.99, 100)
    t0 = time.time()
    for ti in tb:
        burgers_exact(xb, ti)
    t_ch = time.time() - t0
    t2 = training_times("v2_fase2_5semillas.txt")
    lines += ["Burgers directo (malla 256 x 100):",
              f"  Cole-Hopf (exacta):  {t_ch:7.1f} s (CPU)   error 0 por construcción",
              f"  PINN (fase 2):       {np.median(t2):7.1f} s (GPU, mediana de {len(t2)})   error L2 mediano 8,9e-4", ""]

    t3 = training_times("v2_fase3_robustez.txt")
    lines += ["Burgers inverso (2000 medidas, 1 % de ruido):",
              "  regresión clásica (fase 3b):  < 1 s, con la malla completa (25 600 puntos): error en nu 55 %, en lambda1 63 %",
              f"  PINN (fase 3):       {np.median(t3):7.1f} s (GPU, mediana de {len(t3)} entrenamientos)   "
              "error en nu: mediana 0,53 % (10 semillas)"]
    text = "\n".join(lines)
    print(text)
    (LOGS / "coste_pinn_vs_clasico.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
