# Comparación: versión original (v1) frente a v2

Todo medido en la misma máquina (RTX 3060 Ti, 12 hilos de CPU), noviembre de 2026. La v1 se ejecutó sin cambios sobre una copia temporal, así que la carpeta original no se tocó. Sus logs y figuras están en [`logs_v1/`](logs_v1) y [`figuras_v1_gpu/`](figuras_v1_gpu); los de la v2, en [`logs/`](logs).

> Los números de la v1 **no coinciden con los del README original**, que se midieron en otra máquina (CPU de 2 núcleos; por ejemplo, fase 2: 7,0·10⁻⁴; fase 3: ν 1,4 %; fase 4: 3,6 % / 6,4 %). Se consideran históricos y no se usan en ninguna comparación. Con el mismo código y la misma semilla, el error en ν pasa del 1,4 % (CPU) al 2,8 % (GPU); en la misma GPU también puede dar 1,34 % según el orden de ejecución (fase 3b, más abajo), así que la diferencia no es solo del hardware. Ese dato ya indica que una sola ejecución de la fase 3 dice poco.

Las medianas y rangos entre semillas de este informe salen de [`logs/resumen_semillas.txt`](logs/resumen_semillas.txt), que genera [`resumen_semillas.py`](resumen_semillas.py) a partir de los logs, el JSON y los CSV.

## Resumen

| Fase | v1 | v2 (por defecto) | Veredicto |
|---|---|---|---|
| 1. Oscilador | L2 6,2·10⁻³ · 213 s | **L2 2,3·10⁻⁴ · 22 s** (CPU) | **Mejora clara**: 27× menos error y 10× más rápido |
| 2. Burgers directo | L2 8,3·10⁻⁴ (semilla 0) · 188 s | L2 mediana 8,9·10⁻⁴, rango 4,3·10⁻⁴ – 2,2·10⁻³ (5 semillas) · ~210 s | Igual: el valor de la v1 cae dentro del rango de la v2 |
| 3. Burgers inverso, error en ν (10 semillas, un proceso por ejecución) | mediana 0,53 %, rango 0,09 – 2,8 % | sin cambios por defecto; con `--rad`: mediana 0,99 %, rango 0,05 – 3,4 % | **RAD no mejora** (p = 0,32; ver abajo) |
| 4. Cavidad clásica (tapa uniforme), L2 de u / v | 3,2 % / 6,0 % · 491 s | 3,4 % / 6,2 % · 484 s | Igual |
| 4. Cavidad clásica, máx. de \|u−Ghia\| / \|v−Ghia\| | 0,009 / 0,006 | 0,009 / 0,007 | Igual |
| 4. Experimento: tapa suave (otro problema), L2 de u / v frente a su propia referencia | – | 0,58 % / 1,0 % · 480 s | No comparable con la v1 (ver abajo) |

## Errores corregidos

| Error en la v1 | Corrección |
|---|---|
| `cavity_reference.py` usa `"data/..."`, una ruta relativa al directorio desde el que se ejecuta: lanzado desde otra carpeta, recalcula la referencia (≈6 min) y la guarda en otro sitio. Lo mismo pasaba con `figures/` y los `.pt`. | Todas las rutas parten de `src/pinn.py` (`ROOT`, `DATA`, `FIGURES`). Comprobado ejecutando la fase 4 desde otra carpeta (el directorio de usuario). |
| El nombre `fase3_inverso_ruido{int(noise*100)}` da `ruido0` con un ruido de 0,005, que pisa la figura sin ruido, y `ruido28` con 0,29. | `fase3_inverso_n{N}_ruido{noise*100:g}.png`. Incluye también N, para no pisar figuras al cambiar `--n-data`. |
| La fase 3 importaba funciones de `fase2_burgers.py`. | Movidas a `src/burgers.py`. |
| El checkpoint solo guardaba los pesos: `--load` con otro `--width` o `--depth` fallaba con un error confuso. | `save_mlp` y `load_mlp` guardan y leen también la arquitectura. Si se carga un checkpoint antiguo, el mensaje de error lo explica. |
| `history.append(total.item())` en cada iteración obligaba a sincronizar con la GPU. | Se guardan los tensores y se pasan a la CPU una sola vez al final. |
| `cavity_reference.py` fallaba en la consola de Windows al imprimir `ω` (`UnicodeEncodeError` con cp1252). | Se imprime `omega`. |
| La pérdida p(0,0)=0 de la cavidad no se registraba en el log. | Aparece como `p0`. |

## Fase 1: oscilador

| Variante | L2 | Tiempo |
|---|---|---|
| v1 (solo Adam, 20 000 iteraciones, 60 puntos) | 6,2·10⁻³ | 213 s en CPU, 224 s en GPU |
| v2: condiciones impuestas en la red + 2000 Adam + L-BFGS, 200 puntos | **2,3·10⁻⁴** | **22 s** en CPU |
| v2 `--soft` (penalización + L-BFGS) | 2,5·10⁻⁴ | 24 s |
| v2 sin L-BFGS (condiciones en la red, 2000 Adam) | 4,4·10⁻¹ ✗ | 11 s |

**Conclusión:** la mejora viene de **L-BFGS**. Imponer las condiciones en la red apenas aporta aquí, y sin L-BFGS no basta. La GPU no acelera este problema (1 entrada, 200 puntos), porque el tiempo se va en lanzar kernels pequeños. Por eso existe `PINN_DEVICE=cpu`.

## Fase 2: Burgers directo

| Variante | L2 (semilla 0) | L2 en 5 semillas | Tiempo |
|---|---|---|---|
| v1 (penalización, colocación fija) | 8,3·10⁻⁴ | – | 188 s |
| **v2 por defecto: penalización, colocación fija** | 4,3·10⁻⁴ | mediana 8,9·10⁻⁴, rango 4,3·10⁻⁴ – 2,2·10⁻³ | ~210 s |
| `--rad` (penalización + RAD) | 8,0·10⁻⁴ | mediana 1,1·10⁻³, rango 6,0·10⁻⁴ – 1,8·10⁻³ | 162–246 s |
| `--hard` (condiciones en la red) | 1,4·10⁻³ ✗ | – | 219 s |
| `--hard --rad` (condiciones en la red + RAD) | 8,6·10⁻⁴ | – | 278 s |

Logs: [`v2_fase2.txt`](logs/v2_fase2.txt) y su [repetición](logs/v2_fase2_repeticion.txt), [`v2_fase2_5semillas.txt`](logs/v2_fase2_5semillas.txt), [`v2_fase2_rad.txt`](logs/v2_fase2_rad.txt), [`v2_fase2_rad_5semillas.txt`](logs/v2_fase2_rad_5semillas.txt), [`v2_fase2_soloHard.txt`](logs/v2_fase2_soloHard.txt) y [`v2_fase2_hardRAD.txt`](logs/v2_fase2_hardRAD.txt).

**Conclusión:**
- **RAD no mejora Burgers.** Con 5 semillas, los rangos con y sin RAD se solapan, y la semilla cambia el error hasta ×5, mucho más que RAD. Por eso la v2 lo deja como opción (`--rad`) y usa por defecto la colocación fija de la v1. En la figura con RAD ([`fase2_burgers_rad.png`](../figures/fase2_burgers_rad.png)), las cruces muestran que los puntos remuestreados se concentran en el choque.
- **Sin RAD, la v2 resuelve el mismo problema que la v1, pero no da el mismo número con la misma semilla** (4,3·10⁻⁴ frente a 8,3·10⁻⁴). La v1, ejecutada de nuevo en la misma GPU, repite exactamente su 8,3·10⁻⁴ ([log](logs/v1_fase2_hoy_diagnostico.txt)), así que el entorno no ha cambiado. Las dos versiones coinciden en la iteración 0 y se separan en la cuarta cifra antes de la iteración 1000. Lo más probable es el redondeo, por la forma distinta de componer la pérdida, que el entrenamiento amplifica; no está aislado del todo. En cualquier caso, el 4,3·10⁻⁴ es una semilla favorable, no una mejora de la v2.
- **Reproducibilidad:** con la misma semilla en la misma GPU, la v2 repite el resultado exactamente, con y sin RAD (7,96·10⁻⁴ con RAD en dos ejecuciones). En la fase 3 pareció que RAD no era reproducible, pero era el efecto del orden de ejecución en la GPU, que afecta igual a la variante sin RAD (sección de la fase 3).
- **Imponer las condiciones en la red empeora Burgers.** Probablemente se debe a que el factor t(1−x²) obliga a la red a compensar con valores grandes cerca de t = 0 y de x = ±1, aunque no está comprobado. Se queda como opción `--hard`. Estas dos filas son de una sola semilla.

## Fase 3: Burgers inverso

Error en ν (%) con 2000 medidas y un 1 % de ruido. Cada columna es una semilla (datos y colocación distintos):

| Variante | s0 | s1 | s2 | s3 | s4 | mediana | media | peor |
|---|---|---|---|---|---|---|---|---|
| original | 2,83 | 1,15 | 0,20 | 0,21 | 0,29 | 0,29 | 0,93 | 2,83 |
| `--rad` | 0,05 | 0,93 | 0,45 | 0,24 | 0,52 | 0,45 | 0,44 | 0,93 |
| `--adaptive` | 0,40 | 0,97 | 0,06 | 0,54 | 0,25 | 0,40 | 0,45 | 0,97 |
| `--rad --adaptive` (3 semillas) | 0,22 | 0,90 | 1,51 | – | – | 0,90 | 0,88 | 1,51 |

El error en λ₁ está siempre por debajo del 0,25 % en todas las variantes. Los datos completos están en [`fase3_variantes.json`](fase3_variantes.json).

**Conclusión: no concluyente.** Con RAD o con pesos adaptativos, la media baja a la mitad y el peor caso pasa de 2,8 % a < 1 %. Pero **la mediana empeora** (0,29 → 0,45), y una repetición suelta de `--rad` con la semilla 0 dio **2,51 %** en vez de 0,05 % ([log](logs/v2_fase3_rad_seed0_suelta.txt)). En su momento se atribuyó a que RAD no era reproducible; el estudio de robustez muestra que era el orden de ejecución (abajo). La v2 mantiene por defecto la variante original porque RAD no la mejora.

**Estudio de robustez (10 semillas, un proceso nuevo por ejecución; [resumen](logs/robustez_fase3_resumen.txt), [datos](robustez_fase3.json)):** con 1 % de ruido y N = 2000, la variante original da una mediana de 0,53 % en ν (rango 0,09–2,83 %) y `--rad` 0,99 % (rango 0,05–3,39 %). Emparejado por semilla, RAD gana en 5 de 10; la mediana de la diferencia es +0,12 puntos y la prueba de Wilcoxon da p = 0,32. **Conclusión: RAD no mejora la fase 3.** El resto del estudio (ruido y N) está en el README.

**La tabla de arriba se midió en un solo proceso** (`estudio_fase3.py` entrena las semillas seguidas), así que, salvo la primera ejecución, sus valores dependen del orden ([teoria.md, 6.6](../docs/teoria.md#66-semillas-y-reproducibilidad)). En el estudio de robustez, con un proceso por ejecución, la semilla 0 repite el 2,83 % (original) y el 2,51 % (RAD), pero las semillas 1, 2 y 4 dan 0,90, 0,09 y 0,14 % en lugar de 1,15, 0,20 y 0,29 %. El 0,05 % de RAD con la semilla 0 tampoco era reproducible por el remuestreo: era el efecto del orden. La repetición suelta, que sí empieza en un proceso nuevo, da 2,51 %, igual que el estudio.

## Fase 3b y `run_seeds` (añadidos después en la carpeta original)

En paralelo a la v2, en la carpeta original se añadieron `run_seeds` en `src/pinn.py` (varias semillas, media y desviación típica) y `fase3b_regresion_vs_pinn.py`. Se han portado a la v2 sin tocar el original:
- `run_seeds` en las cuatro fases (`--seeds`, por defecto 0 1 2; solo la primera semilla guarda figura y red). `run_all.sh` usa `--seeds 0`, salvo en los estudios de varias semillas de las fases 2, 3 y 3b.
- `fase3b` con rutas absolutas y una opción `--rad`, que guarda en `results/…_rad.csv` y `figures/…_rad.png`.

La regresión clásica da exactamente los mismos números que el CSV original. Error en ν (%) de la PINN por semilla (2000 puntos; logs en [`logs/v2_fase3b.txt`](logs/v2_fase3b.txt) y [`logs/v2_fase3b_rad.txt`](logs/v2_fase3b_rad.txt)):

| Ruido | DF / DF+SG | PINN s0 · s1 · s2 (media) | PINN + RAD s0 · s1 · s2 (media) |
|---|---|---|---|
| 0 % | 38 / 7,3 | 2,58 · 0,17 · 0,20 (1,0) | 3,40 · 0,05 · 0,26 (1,2) |
| 0,1 % | 36 / 7,4 | 0,21 · 0,91 · 0,37 (0,5) | 3,00 · 0,42 · 1,07 (1,5) |
| 1 % | 55 / 18 | 1,34 · 1,15 · 0,20 (0,9) | 0,05 · 0,93 · 0,45 (0,5) |
| 5 % | 98 / 80 | 0,99 · 5,25 · 1,77 (2,7) | 1,92 · 5,58 · 1,51 (3,0) |

**Conclusión:** la ventaja de la PINN sobre la regresión es enorme y robusta (1–2 órdenes de magnitud en ν). RAD vuelve a ser no concluyente. El valor original de la fase 3b con 1 % y semilla 0 (1,41 %) se midió en otra máquina; aquí da 1,34 %.

**Diferencia en la semilla 0, explicada:** con 1 % de ruido, la PINN de la fase 3b repite exactamente el error en ν del estudio de la fase 3 con las semillas 1 y 2 (1,15 % y 0,20 %), pero no con la semilla 0 (1,34 % frente a 2,83 %). La causa es el orden de ejecución en la GPU: la semilla 0 dos veces seguidas en el mismo proceso da 2,83 % y luego 1,34 % ([log](logs/v2_fase3_orden_ejecucion.txt)), y en la fase 3b esa ejecución no es la primera del proceso. Lo mismo matiza que el 1,4 % (CPU) frente al 2,8 % (GPU) se deba solo al hardware ([teoria.md, 6.6](../docs/teoria.md#66-semillas-y-reproducibilidad)).

## Fase 4: cavidad

"Referencia" es la solución de diferencias finitas del mismo problema. Todas las filas son de una sola semilla (0).

**Cavidad clásica (tapa uniforme), el valor por defecto.** Es el benchmark de Ghia et al. (1982):

| Variante | L2 u | L2 v | máx\|u−Ghia\| | máx\|v−Ghia\| | Tiempo |
|---|---|---|---|---|---|
| v1 | 3,2·10⁻² | 6,0·10⁻² | 0,009 | 0,006 | 491 s |
| **v2 por defecto** ([log](logs/v2_fase4.txt)) | 3,4·10⁻² | 6,2·10⁻² | 0,009 | 0,007 | 484 s |

La v2 queda igual que la v1. La pequeña diferencia es compatible con el término p(0,0) = 0, que solo tiene la v2, aunque no se ha comprobado por separado.

**Experimento: tapa suave (`--lid smooth`), otro problema.** La tapa pasa a ser $u = 1 - (2x-1)^{16}$, que se anula en las esquinas y elimina el salto de velocidad. Su solución exacta difiere de la clásica un 8,2 % (L2 de u) y un 3,6 % (L2 de v), sobre todo junto a la tapa. En los ejes centrales sigue a ≤ 0,009 de Ghia. Las variantes opcionales se midieron con esta tapa:

| Variante (tapa suave) | L2 u | L2 v | máx\|u−Ghia\| | máx\|v−Ghia\| | Tiempo |
|---|---|---|---|---|---|
| tapa suave ([log](logs/v2_fase4_smooth.txt)) | 5,8·10⁻³ | 1,0·10⁻² | 0,004 | 0,007 | 480 s |
| + `--rad` | 7,5·10⁻³ | 1,2·10⁻² | 0,007 | 0,006 | 473 s |
| + `--psi` (función de corriente) | 1,0·10⁻² | 1,6·10⁻² | 0,006 | 0,004 | 1017 s |
| + `--adaptive` | 8,9·10⁻² ✗ | 1,5·10⁻¹ ✗ | 0,036 | 0,049 | 510 s |
| + `--rad --adaptive` | 2,2·10⁻¹ ✗ | 3,6·10⁻¹ ✗ | 0,090 | 0,125 | 562 s |

Cómo leerla:
- **El 0,58 % mide lo bien que la PINN resuelve su propio problema**: ×5,8 menos error que con la tapa clásica frente a la suya. Indica que la singularidad de las esquinas es lo que limita a la PINN en la cavidad clásica. **No es una mejora del benchmark**: frente a Ghia, las dos tapas quedan parecidas.
- Ninguna variante mejora la tapa suave sin opciones: RAD y `--psi` empatan o empeoran un poco (y `--psi` tarda el doble), y los pesos adaptativos empeoran mucho.
- La ejecución de la tapa suave se repitió el 29/11/2026 y dio exactamente el mismo resultado que la primera ([log anterior](logs/v2_fase4_smooth_anterior.txt)).
- Las variantes guardan su figura y su red como `fase4_cavidad_smooth_<tag>` (por ejemplo, [`fase4_cavidad_smooth_psi.png`](../figures/fase4_cavidad_smooth_psi.png)).

**Pesos adaptativos.** En el primer intento, el término p(0,0)=0, que casi no tiene gradiente, recibía un peso de ~10⁶ y bloqueaba L-BFGS. Los logs de ese intento están en [`logs/intento1_adaptativo_roto/`](logs/intento1_adaptativo_roto). Ya está corregido con `adapt_keys`, pero aun así empeora la cavidad: le da a la continuidad un peso de ~150 y descuida la ecuación de momento. En la fase 3 sí funciona razonablemente.

## Retoques finales antes de publicar (30/11/2026)

- **Fase 1:** el README explica por qué el entrenamiento es mixto (Adam + L-BFGS) y no solo Adam.
- **Fase 2:** la figura pasa a ser la de la **semilla mediana** (2) en lugar de la mejor (0), para no presentar el mejor caso como representativo. Se reentrenó en CPU: error 7,0·10⁻⁴, frente a 8,9·10⁻⁴ en GPU ([log](logs/v2_fase2_semilla2_cpu.txt)).
- **Fase 4:** dos animaciones nuevas (`animaciones_fase4.py`):
  - partículas trazadoras en el campo de la PINN entrenada;
  - el campo durante el entrenamiento. Muestra que el vórtice se forma casi entero durante L-BFGS: con Adam solo aparece la capa arrastrada por la tapa ([log](logs/v2_fase4_animacion_aprendizaje_cpu.txt)).
- `CLAUDE.md` y `HANDOFF.md` (notas internas de trabajo) salen del repositorio; las rutas locales se quitan de los logs.
- **Prueba de determinismo** (`prueba_determinismo.py`): en CPU, las 4 ejecuciones son idénticas (error en ν 1,4148 %, el mismo que daba la v1 en CPU). En la RTX 3060 Ti, el modo determinista da exactamente los mismos dos valores que el normal (2,826 % y 1,345 %): **la hipótesis de cuBLAS queda refutada**. El efecto es determinista y depende del estado del proceso en la GPU. Con `limpiar` (liberar memoria) sigue igual; con `calentar` (entrenamiento previo) las dos ejecuciones dan 1,345 %: lo distinto es la primera ejecución en frío. Identificar exactamente ese estado (`--modos limpiar_cublas`) se deja fuera del alcance del proyecto.
- README reorganizado con enfoque de divulgación e investigación, y versión completa en inglés (`README.en.md`).
- **Coste frente a los métodos clásicos** (`coste_pinn_vs_clasico.py`): en los problemas directos gana el método clásico (diferencias finitas 268 s en CPU frente a 484 s de la PINN en GPU para la cavidad); en el inverso, la PINN.
- README con portada animada y resumen en inglés.

## Propuestas que no se han hecho

- **`torch.compile`**: no admite bien el doble backward con `create_graph=True` que usan todas las PINN.
- **`torch.func` (derivadas en modo forward)**: sin hacer. Requiere reescribir los residuos y medir con cuidado.
- **float64 en L-BFGS**: sin hacer. En CPU duplica el coste y en una GPU de consumo es mucho más lenta.
- **Entrenamiento causal en Burgers**: sin hacer. Encaja mal con L-BFGS de lote completo.

## Cómo reproducirlo

```powershell
$env:PY = ".venv\Scripts\python.exe"
bash comparacion/run_all.sh
```
