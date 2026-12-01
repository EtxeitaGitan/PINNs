#!/usr/bin/env bash
# Reproduce todas las variantes de COMPARACION.md con las opciones actuales y guarda los logs en
# comparacion/logs/. Las fases se ejecutan con una sola semilla (--seeds 0), salvo los estudios de varias
# semillas de las fases 2, 3 y 3b. Unas 3,5 h en una RTX 3060 Ti.
# Uso (desde Git Bash):  PY=ruta/a/python bash comparacion/run_all.sh
set -u
cd "$(dirname "$0")/.."
PY="${PY:-python}"
export PYTHONIOENCODING=utf-8
L=comparacion/logs
mkdir -p "$L"

run() { local name=$1; shift; echo "== $name"; "$PY" -u "$@" > "$L/$name.txt" 2>&1; tail -n 10 "$L/$name.txt" | grep -v Warning; }

# Fase 1 (en CPU, que aquí es más rápida que la GPU)
PINN_DEVICE=cpu run v2_fase1_soft_cpu        fase1_oscilador.py --soft --seeds 0
PINN_DEVICE=cpu run v2_fase1_hard_adamonly   fase1_oscilador.py --lbfgs-iters 0 --seeds 0
PINN_DEVICE=cpu run v2_fase1_cpu             fase1_oscilador.py --seeds 0

# Fase 2
run v2_fase2_soloHard    fase2_burgers.py --hard --seeds 0
run v2_fase2_hardRAD     fase2_burgers.py --hard --rad --seeds 0
run v2_fase2_rad         fase2_burgers.py --rad --seeds 0
run v2_fase2             fase2_burgers.py --seeds 0
# Dispersión entre semillas (la semilla 0 de cada una repite las dos anteriores)
run v2_fase2_rad_5semillas  fase2_burgers.py --rad --seeds 0 1 2 3 4
run v2_fase2_5semillas      fase2_burgers.py --seeds 0 1 2 3 4

# Fase 3: variantes x 5 semillas, y la versión por defecto
run v2_fase3_estudio     comparacion/estudio_fase3.py --seeds 0 1 2 3 4
run v2_fase3             fase3_burgers_inverso.py --seeds 0

# Fase 3b: regresión clásica frente a PINN (3 semillas)
run v2_fase3b           fase3b_regresion_vs_pinn.py --seeds 0 1 2
run v2_fase3b_rad       fase3b_regresion_vs_pinn.py --seeds 0 1 2 --rad

# Fase 4: variantes medidas con la tapa suave (experimento); luego la tapa suave y la cavidad clásica (por defecto)
run v2_fase4_rad         fase4_cavidad.py --lid smooth --rad --tag _rad --seeds 0
run v2_fase4_adapt       fase4_cavidad.py --lid smooth --adaptive --tag _adapt --seeds 0
run v2_fase4_radadapt    fase4_cavidad.py --lid smooth --rad --adaptive --tag _radadapt --seeds 0
run v2_fase4_psi         fase4_cavidad.py --lid smooth --psi --tag _psi --seeds 0
run v2_fase4_smooth      fase4_cavidad.py --lid smooth --seeds 0
run v2_fase4             fase4_cavidad.py --seeds 0

# Mediana y rango entre semillas (no entrena)
echo "== resumen_semillas"; "$PY" comparacion/resumen_semillas.py > /dev/null   # escribe logs/resumen_semillas.txt
echo "== comprobar_opciones"; "$PY" comparacion/comprobar_opciones.py > /dev/null || echo "  Hay opciones sin documentar: ver comparacion/logs/opciones_documentadas.txt"
echo ALL DONE
