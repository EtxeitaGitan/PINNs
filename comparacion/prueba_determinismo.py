"""¿Por qué la misma semilla da otro resultado según el orden de ejecución?

En la GPU, la fase 3 con la semilla 0 lanzada dos veces seguidas en el mismo proceso de Python da un
error en nu del 2,83 % y después del 1,34 % (logs/v2_fase3_orden_ejecucion.txt). La hipótesis es que
`set_seed` fija los números aleatorios pero no el estado interno de la GPU: cuBLAS puede elegir otro
algoritmo (otro orden de suma en coma flotante) a partir de la segunda ejecución, y el entrenamiento,
que es caótico, amplifica esa diferencia de ~1e-7 hasta acabar en otro mínimo.

Esta prueba lo comprueba. Cada modo lanza un proceso nuevo que entrena la fase 3 (semilla 0, ruido 1 %,
N = 2000) dos veces seguidas y compara los dos resultados:
  normal        tal como se ejecuta el proyecto;
  determinista  con torch.use_deterministic_algorithms(True) y CUBLAS_WORKSPACE_CONFIG=:4096:8, que
                obligan a usar algoritmos deterministas;
  limpiar       entre las dos ejecuciones se libera la memoria de la GPU (gc.collect +
                torch.cuda.empty_cache), para ver si lo que cambia es el estado del gestor de memoria;
  calentar      antes de la primera ejecución se hace un entrenamiento corto de calentamiento, para ver
                si basta con cualquier trabajo previo en la GPU para obtener el resultado de la "segunda";
  limpiar_cublas  entre las dos ejecuciones se liberan los espacios de trabajo de cuBLAS
                (torch._C._cuda_clearCublasWorkspaces), que empty_cache no libera, para ver si la
                segunda ejecución vuelve a dar el resultado de la primera.

Resultado en una RTX 3060 Ti (comparacion/prueba_determinismo.json): en modo normal y en modo
determinista se obtienen exactamente los mismos dos valores (2,826 % y 1,345 %). El efecto es
determinista y reproducible, así que la hipótesis del no determinismo de cuBLAS queda refutada: lo que
cambia entre la primera y la segunda ejecución es algún estado del proceso en la GPU. Con `limpiar`
(liberar la memoria) el efecto sigue; con `calentar` desaparece y las dos ejecuciones dan 1,345 %: el
resultado "raro" es el de la primera ejecución en frío, y basta cualquier entrenamiento previo para
cambiar ese estado. `limpiar_cublas` comprueba si ese estado son los espacios de trabajo de cuBLAS.

    python comparacion/prueba_determinismo.py                          # normal y determinista (~30 min)
    python comparacion/prueba_determinismo.py --modos limpiar calentar # ~35 min
    python comparacion/prueba_determinismo.py --modos limpiar_cublas   # ~15 min
    PINN_DEVICE=cpu python comparacion/prueba_determinismo.py          # control en CPU

Resultados en comparacion/prueba_determinismo.json (se añaden por dispositivo y modo).
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "comparacion" / "prueba_determinismo.json"


def run_pair(mode, seed, adam_iters, lbfgs_iters):
    """Child process: two consecutive trainings with the same seed."""
    if mode == "determinista":
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"   # must be set before CUDA initialises
    sys.path.insert(0, str(ROOT))
    import torch
    if mode == "determinista":
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    from fase3_burgers_inverso import main
    from src.pinn import get_device
    if mode == "calentar":
        print(">>> calentamiento: entrenamiento corto con la semilla 1 (no se mide)", flush=True)
        main(2000, 0.01, 200, 50, 10000, seed=1, save=False)
    results = []
    for rep in (1, 2):
        if mode == "limpiar" and rep == 2:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        if mode == "limpiar_cublas" and rep == 2 and torch.cuda.is_available():
            torch.cuda.synchronize()
            torch._C._cuda_clearCublasWorkspaces()
        t0 = time.time()
        m = main(2000, 0.01, adam_iters, lbfgs_iters, 10000, seed=seed, save=False)
        results.append({"repeticion": rep, "error nu %": m["error nu %"], "error lambda1 %": m["error lambda1 %"],
                        "nu": m["nu"], "lambda1": m["lambda1"], "segundos": round(time.time() - t0, 1)})
        print(f">>> {mode}, repetición {rep}: error nu = {m['error nu %']:.4f} %", flush=True)
    dev = get_device()
    name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    print("RESULT_JSON " + json.dumps({"dispositivo": name, "modo": mode, "semilla": seed,
                                       "torch": torch.__version__, "ejecuciones": results}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modos", nargs="+", default=["normal", "determinista"], choices=["normal", "determinista", "limpiar", "calentar", "limpiar_cublas"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--adam-iters", type=int, default=2000)
    p.add_argument("--lbfgs-iters", type=int, default=8000)
    p.add_argument("--child", default=None, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.child:
        run_pair(a.child, a.seed, a.adam_iters, a.lbfgs_iters)
        return

    data = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else []
    for mode in a.modos:
        print(f"\n===== Modo {mode}: proceso nuevo, semilla {a.seed} dos veces seguidas =====", flush=True)
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--child", mode, "--seed", str(a.seed),
               "--adam-iters", str(a.adam_iters), "--lbfgs-iters", str(a.lbfgs_iters)]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace")
        result = None
        for line in proc.stdout:
            print(line, end="", flush=True)
            if line.startswith("RESULT_JSON "):
                result = json.loads(line[len("RESULT_JSON "):])
        proc.wait()
        if result is None:
            print(f"El modo {mode} falló (código {proc.returncode}).")
            continue
        r1, r2 = (e["error nu %"] for e in result["ejecuciones"])
        result["identicas"] = r1 == r2
        result["diferencia_nu_puntos"] = abs(r1 - r2)
        data = [d for d in data if not (d["dispositivo"] == result["dispositivo"] and d["modo"] == mode)] + [result]
        OUT.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n===== Resumen =====")
    for d in data:
        r1, r2 = (e["error nu %"] for e in d["ejecuciones"])
        verdict = "idénticas" if d["identicas"] else f"distintas (diferencia {d['diferencia_nu_puntos']:.3f} puntos)"
        print(f"{d['dispositivo']:>28s} | {d['modo']:>12s} | error nu: {r1:.4f} % y {r2:.4f} % -> {verdict}")


if __name__ == "__main__":
    main()
