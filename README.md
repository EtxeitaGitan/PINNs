# PINNs: redes neuronales que aprenden física

<p align="center">
  <img src="figures/fase4_cavidad_aprendizaje.gif" alt="Una PINN aprendiendo el flujo de una cavidad" width="720">
  <br><em>Una red neuronal aprende el flujo de un fluido en una cavidad (Navier-Stokes 2D) sin ver ningún dato: solo las ecuaciones y las paredes.</em>
</p>

<p align="center"><b>Español</b> · <a href="README.en.md">English</a></p>

Proyecto de divulgación e investigación sobre **redes neuronales informadas por la física** (*Physics-Informed Neural Networks*, PINNs; [Raissi, Perdikaris y Karniadakis, 2019](https://doi.org/10.1016/j.jcp.2018.10.045)), implementadas desde cero en PyTorch. Recorre cinco problemas de dificultad creciente, desde un muelle hasta un fluido en 2D, y se hace una pregunta que suele quedar fuera de los tutoriales: **¿cuándo funcionan de verdad, cuándo no y cuánto podemos fiarnos de un resultado?**

## Índice

- [Breve contexto sobre las PINNs](#breve-contexto-sobre-las-pinns)
- [Lo que muestra este proyecto](#lo-que-muestra-este-proyecto)
- [Resultados](#resultados)
- [Recorrido por las fases](#recorrido-por-las-fases)
  - [Fase 1: oscilador amortiguado](#fase-1-oscilador-amortiguado)
  - [Fase 2: Burgers directo](#fase-2-burgers-directo)
  - [Fase 3: Burgers inverso, descubrir la física a partir de datos](#fase-3-burgers-inverso-descubrir-la-física-a-partir-de-datos)
  - [Fase 3b: ¿por qué una PINN y no una regresión clásica?](#fase-3b-por-qué-una-pinn-y-no-una-regresión-clásica)
  - [Fase 4: cavidad con tapa móvil (Navier-Stokes 2D)](#fase-4-cavidad-con-tapa-móvil-navier-stokes-2d)
- [¿Cuánto podemos fiarnos de una PINN?](#cuánto-podemos-fiarnos-de-una-pinn)
  - [Robustez del problema inverso](#robustez-del-problema-inverso)
  - [Una trampa en el camino: la misma semilla, dos resultados](#una-trampa-en-el-camino-la-misma-semilla-dos-resultados)
- [¿Cuándo compensa una PINN? Coste y precisión frente a los métodos clásicos](#cuándo-compensa-una-pinn-coste-y-precisión-frente-a-los-métodos-clásicos)
- [Soluciones de referencia](#soluciones-de-referencia)
- [Cómo reproducirlo](#cómo-reproducirlo)
- [Estructura](#estructura)
- [Detalles técnicos](#detalles-técnicos)
- [Próximos pasos](#próximos-pasos)
- [Referencias](#referencias)

## Breve contexto sobre las PINNs

Una red neuronal normal aprende de ejemplos: le das miles de pares (entrada, salida) y aprende la relación. Una PINN aprende de **una ecuación**. La red propone una solución, por ejemplo la velocidad de un fluido en cada punto y en cada instante, y el entrenamiento la penaliza cada vez que incumple la física: si no conserva la masa, si no cumple las leyes de Newton, si no respeta lo que pasa en las paredes. Las derivadas que aparecen en las ecuaciones se calculan de forma exacta con la diferenciación automática de la propia red, sin malla.

Es como resolver un problema de física comprobando la solución en miles de puntos y corrigiéndola hasta que lo cumpla todo. Y si además hay **medidas** del sistema, aunque sean pocas y con ruido, la red puede usarlas para **descubrir lo que no sabemos**: por ejemplo, la viscosidad de un fluido.

## Lo que muestra este proyecto

**1. Una red puede resolver física sin ver ningún dato.** Con solo las ecuaciones y las condiciones de contorno, la red resuelve un oscilador, la ecuación de Burgers con una onda de choque y el flujo en una cavidad (Navier-Stokes 2D). En Burgers llega al nivel del artículo original (error 8,9·10⁻⁴); en la cavidad reproduce el benchmark clásico de Ghia et al. (1982) con una diferencia de menos de 0,01.

**2. Puede descubrir parámetros desconocidos a partir de datos con ruido.** Con 2000 medidas con un 1 % de ruido, la red recupera los coeficientes de la ecuación de Burgers: la viscosidad, con un error mediano del **0,53 %** en 10 repeticiones.

**3. Pero no sustituye a los métodos clásicos.** Para simular un problema conocido, un solver clásico es más rápido y más preciso (en este proyecto, incluso en una CPU modesta frente a una GPU). **Donde la PINN gana es en el problema inverso**: una regresión clásica sobre la misma ecuación falla incluso con 12 veces más datos (error en la viscosidad del 55 %).

**4. Un solo resultado no basta.** El error de una PINN cambia más de un orden de magnitud con la semilla aleatoria. Un estudio de 70 entrenamientos muestra en qué condiciones se puede confiar en la estimación (≥ 1000 medidas y ≤ 1 % de ruido) y en cuáles no (con 250 medidas, una de cada diez repeticiones da un 26 % de error).

**5. Los límites tienen explicación.** El optimizador importa: pasar de Adam a Adam + L-BFGS mejora ×27 el oscilador, y en la cavidad el vórtice se forma casi entero durante L-BFGS. En la cavidad, el error se debe a la singularidad física de las esquinas, no a la red: si se suaviza la tapa, baja ×6. Y en la GPU, la misma semilla da otro resultado si el entrenamiento es el primero del proceso, un efecto que llevó a una conclusión falsa y que se investigó hasta acotar su causa.

Todos los números salen de logs incluidos en el repositorio. Los datos de los problemas inversos son sintéticos y se generan con la misma ecuación que impone la red, así que los resultados son una cota optimista frente a datos reales.

## Resultados

Medidos en una RTX 3060 Ti. Donde hay varias semillas se da la **mediana y el rango**; las medianas salen de [`resumen_semillas.txt`](comparacion/logs/resumen_semillas.txt).

| Fase | Problema | Resultado | Referencia | Tiempo | Fuente |
|---|---|---|---|---|---|
| 1 | Oscilador amortiguado (EDO), sin datos | Error L2 relativo **2,3·10⁻⁴** (solo con Adam: 6,2·10⁻³) | Solución analítica | 22 s (CPU) | [log](comparacion/logs/v2_fase1_cpu.txt) |
| 2 | Burgers 1D directo (ν = 0,01/π, con choque), sin datos | Error L2: mediana **8,9·10⁻⁴**, rango 4,3·10⁻⁴ – 2,2·10⁻³ (5 semillas) | [Raissi et al. (2019)](https://doi.org/10.1016/j.jcp.2018.10.045): 6,7·10⁻⁴ | ~3,5 min por semilla | [log](comparacion/logs/v2_fase2_5semillas.txt) |
| 3 | Burgers 1D inverso: 2000 medidas, 1 % de ruido | Error en ν: mediana **0,53 %**, rango 0,09 – 2,8 %. En λ₁: mediana **0,08 %**, máx. 0,22 % (10 semillas) | [Raissi et al. (2019)](https://doi.org/10.1016/j.jcp.2018.10.045): ν 1,28 %, λ₁ 0,17 % (dentro del rango) | ~3,7 min por semilla | [resumen](comparacion/logs/robustez_fase3_resumen.txt) |
| 3b | Regresión clásica frente a PINN, 0–5 % de ruido | PINN: mediana de ν ≤ 1,8 %. Regresión: ≥ 7,3 % incluso sin ruido | – | ~45 min | [CSV](results/fase3b_regresion_vs_pinn.csv) |
| 4 | Cavidad con tapa móvil, Navier-Stokes 2D, Re = 100, sin datos | Error L2 **3,4 % en u y 6,2 % en v**; perfiles a **≤ 0,009** de Ghia et al. | Diferencias finitas propias; [Ghia et al. (1982)](https://doi.org/10.1016/0021-9991%2882%2990058-4) | ~8 min | [log](comparacion/logs/v2_fase4.txt) |
| 4 (experimento) | Cavidad con **tapa suave** (otro problema, sin esquinas singulares) | Error L2 0,58 % en u y 1,0 % en v | Diferencias finitas del mismo problema | ~8 min | [log](comparacion/logs/v2_fase4_smooth.txt) |

El proyecto se desarrolló en dos versiones. Qué cambió de una a otra, qué se probó, qué funcionó y qué no está en [`comparacion/COMPARACION.md`](comparacion/COMPARACION.md). La explicación física y numérica de cada script está en [`docs/teoria.md`](docs/teoria.md).

## Recorrido por las fases

### Fase 1: oscilador amortiguado
La red aprende x(t) de una masa con muelle y rozamiento ($\ddot{x} + \mu\dot{x} + kx = 0$) a partir solo de la ecuación y de las dos condiciones iniciales. Es el "hola mundo" de las PINNs.

**Lo que enseña: el optimizador importa.** Entrenando solo con Adam durante 20 000 iteraciones, la pérdida se estanca y el error final es de 6,2·10⁻³ en 213 s. Con 2000 iteraciones de Adam seguidas de L-BFGS, baja a **2,3·10⁻⁴ en 22 s**: ×27 más preciso y ×10 más rápido. La gráfica de la derecha lo muestra: Adam se queda casi plano y, al pasar a L-BFGS (línea de puntos), la pérdida cae cuatro órdenes de magnitud. Adam sirve para salir de la inicialización aleatoria, pero al ser de primer orden avanza muy despacio cerca del mínimo; L-BFGS usa información de la curvatura y converge mucho más deprisa en esa zona. Se comprobó que la mejora viene de L-BFGS y no de imponer las condiciones iniciales en la red: con las condiciones como penalización y L-BFGS, el error es prácticamente el mismo, 2,5·10⁻⁴ ([log](comparacion/logs/v2_fase1_soft_cpu.txt)); con ellas impuestas pero solo 2000 iteraciones de Adam, 0,44 ([log](comparacion/logs/v2_fase1_hard_adamonly.txt)).

![Fase 1](figures/fase1_oscilador.png)

### Fase 2: Burgers directo
La ecuación de Burgers, $u_t + u u_x = \nu u_{xx}$, es la versión 1D más sencilla de las ecuaciones de los fluidos: tiene advección no lineal y viscosidad. Con la condición inicial $u(x,0) = -\sin(\pi x)$, el fluido converge en x = 0 y forma un **choque**, un frente casi discontinuo de espesor ~0,003. La red lo resuelve viendo solo la condición inicial, las de contorno y la ecuación. El error se concentra precisamente en el choque, una vez formado (t > 0,4).

**¿Es fruto del azar?** El resultado de una PINN depende de la semilla aleatoria (inicialización de la red y puntos de colocación), así que se entrenó con **5 semillas**: el error L2 queda siempre entre 4,3·10⁻⁴ y 2,2·10⁻³ (mediana 8,9·10⁻⁴), al nivel del artículo original (6,7·10⁻⁴). El resultado es robusto: no depende de una semilla con suerte ([log](comparacion/logs/v2_fase2_5semillas.txt)).

La figura corresponde a la **semilla 2, la mediana de las cinco** (no la mejor), reentrenada en CPU para la figura: error 7,0·10⁻⁴ ([log](comparacion/logs/v2_fase2_semilla2_cpu.txt)); en GPU, la misma semilla dio 8,9·10⁻⁴.

![Fase 2](figures/fase2_burgers.png)

### Fase 3: Burgers inverso, descubrir la física a partir de datos
Ahora la ecuación tiene coeficientes desconocidos, $u_t + \lambda_1 u u_x = \nu u_{xx}$, y lo que hay son 2000 medidas de u con un 1 % de ruido (las cruces de la figura). La red ajusta los datos y cumple la ecuación a la vez, y los coeficientes salen como los únicos que hacen las dos cosas posibles. Parte de λ₁ = 0 y ν = 0,0025 y converge a los valores reales (λ₁ = 1, ν = 0,01/π ≈ 0,0032). La figura corresponde a la semilla 0, la peor de las diez en ν (2,8 %).

![Fase 3](figures/fase3_inverso_n2000_ruido1.png)

**Cómo leer la figura.** El panel superior izquierdo muestra el campo de velocidad u(x, t) reconstruido por la red, con el tiempo en el eje horizontal y la posición en el vertical; el color indica el sentido y la magnitud de la velocidad (rojo, hacia x positivo; azul, hacia x negativo). En t = 0 se reconoce la condición inicial, $u = -\sin(\pi x)$: las dos mitades del dominio se desplazan una hacia la otra, convergen en x = 0 y, hacia t ≈ 0,35, forman el choque, visible como la frontera horizontal donde el color cambia bruscamente. A partir de ahí, la viscosidad disipa energía y la velocidad decae, de modo que los colores se atenúan. Las cruces negras son las 2000 medidas con ruido, la única información sobre la solución que recibe la red: están dispersas y dejan amplias zonas sin datos, que la red completa imponiendo la ecuación en los puntos de colocación. El panel superior derecho muestra el error absoluto frente a la solución exacta, que se concentra en la línea del choque y en la región donde se forma (t < 0,35); son las zonas en las que el término viscoso es apreciable y, por tanto, las que determinan la estimación de ν. Los tres paneles inferiores comparan la solución exacta y la de la PINN en tres instantes: la formación del choque (t = 0,25), el choque desarrollado (t = 0,49) y su decaimiento (t = 0,75).

### Fase 3b: ¿por qué una PINN y no una regresión clásica?
Burgers es lineal en sus coeficientes ($u_t = -\lambda_1 u u_x + \nu u_{xx}$), así que también se pueden estimar de forma clásica: se calculan las derivadas de los datos y se hace un ajuste por mínimos cuadrados (la idea de PDE-FIND / SINDy). La comparación le da ventaja a los métodos clásicos, que usan la **malla completa** (25 600 puntos) mientras la PINN solo ve **2000 puntos dispersos**.

Error en λ₁ / ν. La regresión es determinista; para la PINN se da la mediana de 3 semillas (datos en [`results/`](results) y [`resumen_semillas.txt`](comparacion/logs/resumen_semillas.txt)):

| Ruido | Diferencias finitas | DF + Savitzky-Golay | PINN | PINN + RAD |
|---|---|---|---|---|
| 0 % | 0,14 % / 38 % | 42 % / 7,3 % | 0,02 % / 0,20 % | 0,02 % / 0,26 % |
| 0,1 % | 2,0 % / 36 % | 42 % / 7,4 % | 0,03 % / 0,37 % | 0,03 % / 1,1 % |
| 1 % | 63 % / 55 % | 48 % / 18 % | 0,05 % / 1,1 % | 0,01 % / 0,45 % |
| 5 % | 93 % / 98 % | 82 % / 80 % | 0,13 % / 1,8 % | 0,11 % / 1,9 % |

![Fase 3b](figures/fase3b_regresion_vs_pinn.png)

(La figura muestra la media de las 3 semillas; la tabla, la mediana. Con tan pocas semillas difieren, pero las dos dejan la misma conclusión.)

**Por qué falla la regresión:**
- Derivar datos con ruido lo amplifica: el error de $u_{xx}$ escala como $\sigma/h^2$.
- Incluso sin ruido, la malla no resuelve el choque (espesor ~0,003, menor que el paso de 0,008), así que justo donde la viscosidad importa las derivadas son erróneas.
- Suavizar ayuda con ν pero estropea λ₁, porque aplana el choque.

La PINN ajusta una función suave y deriva analíticamente (autograd), sin amplificar el ruido.

**Advertencias:**
- Con 3 semillas, el error en ν de la PINN varía mucho: entre 0,2 % y 2,6 % sin ruido, y entre 1,0 % y 5,3 % con un 5 %. La ventaja frente a la regresión es clara; las diferencias entre niveles de ruido bajos, no.
- RAD (remuestreo adaptativo de los puntos de colocación) no mejora de forma consistente.
- Los datos salen de la misma ecuación que impone la PINN (el "crimen inverso"), así que es el caso más favorable.

### Fase 4: cavidad con tapa móvil (Navier-Stokes 2D)
Un cuadrado lleno de fluido cuya tapa superior se desliza: es el benchmark clásico de la mecánica de fluidos computacional. La red (x, y) → (u, v, p) solo ve las condiciones de contorno (tapa con u = 1, resto de paredes sin deslizamiento) y las ecuaciones de Navier-Stokes estacionarias e incompresibles, a Re = 100. Reproduce el vórtice principal y los perfiles de velocidad de Ghia et al. (1982). El error se concentra en las esquinas superiores, donde la velocidad es discontinua, y en los picos de v, que la PINN subestima ligeramente.

![Fase 4](figures/fase4_cavidad.png)

**Animación: el flujo que predice la PINN.** Partículas trazadoras que se mueven con el campo de velocidad de la red entrenada. El problema es estacionario, así que el campo no cambia: lo que se mueve son las partículas, que dibujan el vórtice principal y la recirculación lenta del fondo. El color indica la altura inicial de cada partícula, de modo que se ve cómo el vórtice mezcla el fluido.

![Partículas en el flujo de la PINN](figures/fase4_cavidad_particulas.gif)

**Animación: cómo aprende la PINN.** El campo de velocidad que predice la red durante el entrenamiento, junto a la curva de pérdida. Parte de un campo sin estructura; durante las 3000 iteraciones de Adam solo aparece la capa arrastrada por la tapa y la pérdida se estanca en ~6·10⁻²; **el vórtice se forma casi entero durante L-BFGS**, mientras la pérdida baja tres órdenes de magnitud. Es lo mismo que se ve en la fase 1, ahora en 2D. (Reentrenada en CPU para generar la animación: error final 3,6 % en u y 6,4 % en v, frente al 3,4 % y 6,2 % de la ejecución en GPU de la tabla.) Es la animación de la portada.

**Experimento: tapa suave (`--lid smooth`).** En las esquinas superiores, la velocidad de la tapa salta de 1 a 0: es una singularidad que una red suave no puede representar. Si la tapa se sustituye por $u = 1 - (2x-1)^{16}$, que se anula en las esquinas, el error frente a la solución de diferencias finitas de ese mismo problema baja del 3,4 % al 0,58 % en u (×5,8) y del 6,2 % al 1,0 % en v, y los picos de v que la PINN subestimaba encajan con la referencia. Eso indica que la discontinuidad, y no la red, es lo que limita a la PINN en la cavidad clásica. Pero **es otro problema**: su solución difiere de la clásica un 8,2 % en u, así que no es una mejora del resultado anterior ([log](comparacion/logs/v2_fase4_smooth.txt)).

![Fase 4, tapa suave](figures/fase4_cavidad_smooth.png)

## ¿Cuánto podemos fiarnos de una PINN?

### Robustez del problema inverso
Una semilla suelta dice poco: con los mismos datos y ajustes, el error en ν cambia más de un orden de magnitud de una semilla a otra. Por eso la fase 3 se repitió con **10 semillas por condición** (70 entrenamientos, ~3,7 min cada uno), variando el ruido, el número de medidas N y la colocación. Cada entrenamiento corre en un proceso de Python nuevo (ver más abajo por qué).

Error en ν (%), 10 semillas ([resumen](comparacion/logs/robustez_fase3_resumen.txt), [datos](comparacion/robustez_fase3.json), [log](comparacion/logs/v2_fase3_robustez.txt)):

| Condición | Mediana | Rango intercuartílico | Mínimo – máximo | Error en λ₁, máximo |
|---|---|---|---|---|
| Ruido 0 %, N = 2000 | 0,51 | 0,19 – 0,62 | 0,008 – 2,6 | 0,08 % |
| Ruido 1 %, N = 2000 | 0,53 | 0,16 – 1,27 | 0,09 – 2,8 | 0,22 % |
| Ruido 5 %, N = 2000 | 1,15 | 0,69 – 4,4 | 0,08 – 6,6 | 0,73 % |
| Ruido 1 %, N = 1000 | 0,41 | 0,31 – 0,66 | 0,22 – 2,6 | 0,20 % |
| Ruido 1 %, N = 500 | 1,27 | 0,59 – 1,76 | 0,10 – 4,1 | 0,46 % |
| Ruido 1 %, N = 250 | 2,7 | 0,78 – 6,5 | 0,30 – 26 | 0,31 % |
| Ruido 1 %, N = 2000, `--rad` | 0,99 | 0,21 – 1,38 | 0,05 – 3,4 | 0,25 % |

![Robustez de la fase 3](figures/fase3_robustez.png)

**Conclusiones:**
- **Con N ≥ 1000 medidas y ruido ≤ 1 %, el error en ν queda entre 0,008 % y 2,8 % (mediana 0,4–0,5 % según la condición)**, y el de λ₁ por debajo del 0,22 %. En este régimen, pasar de 0 % a 1 % de ruido o de 1000 a 2000 medidas no cambia la mediana más que la dispersión entre semillas.
- Por debajo de 1000 medidas o con un 5 % de ruido, el error crece y, sobre todo, se dispersa: con N = 250, una de cada diez semillas da un 26 %.
- λ₁ es más fácil de identificar que ν: la mediana de su error es entre 6 y 15 veces menor. Tiene sentido físico: λ₁ afecta a todo el dominio a través de la advección, mientras que ν solo "se nota" en la zona estrecha del choque.
- **RAD no mejora:** emparejado por semilla, da menos error en ν en 5 de 10 semillas, y la prueba de Wilcoxon no distingue las dos variantes (p = 0,32). Por eso está desactivado por defecto.
- Los datos son sintéticos y salen de la misma ecuación que impone la PINN (el "crimen inverso"): con datos reales, que tienen errores de modelo, el resultado será peor.

### Una trampa en el camino: la misma semilla, dos resultados
En la GPU, la misma semilla da otro resultado si el entrenamiento no es el primero del proceso de Python: la semilla 0 dio un 2,83 % de error en ν y, lanzada justo después en el mismo proceso, un 1,34 % ([log](comparacion/logs/v2_fase3_orden_ejecucion.txt)). Este efecto llevó a una **conclusión falsa**: un primer estudio de 5 semillas, en un solo proceso, sugería que RAD no era reproducible, porque la semilla 0 dio 0,05 % en el estudio y 2,51 % al repetirla sola. Lanzada siempre en un proceso nuevo, da 2,51 %: lo que cambiaba era el orden de ejecución, no RAD.

**La investigación de la causa ([`comparacion/prueba_determinismo.py`](comparacion/prueba_determinismo.py)).** La primera hipótesis era que la GPU usaba algoritmos no deterministas. La prueba entrena la semilla 0 dos veces seguidas en el mismo proceso, en varias condiciones:

| Dispositivo | Modo | Error en ν: 1.ª y 2.ª ejecución |
|---|---|---|
| CPU | normal | 1,4148 % y 1,4148 % (idénticas) |
| CPU | determinista | 1,4148 % y 1,4148 % (idénticas) |
| RTX 3060 Ti | normal | 2,8260 % y 1,3448 % |
| RTX 3060 Ti | determinista (`torch.use_deterministic_algorithms`) | **2,8260 % y 1,3448 %** |
| RTX 3060 Ti | liberar la memoria de la GPU entre ejecuciones | 2,8260 % y 1,3448 % |
| RTX 3060 Ti | entrenamiento corto de calentamiento antes | **1,3448 % y 1,3448 %** |

- **La hipótesis queda refutada:** el modo determinista da exactamente los mismos dos valores que el normal, y los mismos que se midieron días antes. El efecto es **determinista y reproducible**, no ruido de la GPU.
- Liberar la memoria de la GPU no cambia nada, así que no es el gestor de memoria.
- Con un entrenamiento de calentamiento previo, las dos ejecuciones coinciden. El valor distinto es el de la **primera ejecución en frío**: durante el primer entrenamiento del proceso, la GPU inicializa algún estado interno que la semilla no controla. Identificarlo con exactitud (la candidata son los espacios de trabajo de cuBLAS) queda fuera del alcance del proyecto.

**Consecuencia práctica:** ejecutar cada entrenamiento en su propio proceso, o con un calentamiento previo, mide todo en las mismas condiciones. Lo que no es válido es comparar una ejecución en frío con otra en caliente ([resultados](comparacion/prueba_determinismo.json)).

## ¿Cuándo compensa una PINN? Coste y precisión frente a los métodos clásicos

Medido con [`comparacion/coste_pinn_vs_clasico.py`](comparacion/coste_pinn_vs_clasico.py) ([resultado](comparacion/logs/coste_pinn_vs_clasico.txt)). Las PINN se entrenaron en una RTX 3060 Ti; los métodos clásicos se midieron en una CPU modesta (2 núcleos virtuales en la nube), así que la comparación favorece a la PINN.

| Problema | Método clásico | PINN |
|---|---|---|
| **Cavidad, directo** | Diferencias finitas 129 × 129: **268 s** en CPU; a ≤ 0,004 (u) y 0,008 (v) de Ghia | 484 s en GPU; a ≤ 0,009 (u) y 0,007 (v) de Ghia |
| **Burgers, directo** | Solución exacta (Cole-Hopf): **18 s** en CPU, error 0 | ~207 s en GPU, error L2 mediano 8,9·10⁻⁴ |
| **Burgers, inverso** (2000 medidas, 1 % de ruido) | Regresión sobre la ecuación: < 1 s, pero **falla** aun con la malla completa (error en ν 55 %, en λ₁ 63 %) | ~215 s en GPU; **error en ν: mediana 0,53 %** |

- **En los problemas directos gana el método clásico:** es más rápido incluso en una CPU débil frente a una GPU, y tan preciso o más. Además, el solver de diferencias finitas de este proyecto es explícito y sencillo; uno implícito o con multimalla (el de Ghia) sería mucho más rápido.
- **En el problema inverso con datos escasos y con ruido, la PINN gana:** obtiene en unos minutos lo que la regresión clásica no consigue. La otra alternativa clásica, ajustar ν repitiendo simulaciones, necesitaría muchas simulaciones completas y conocer las condiciones iniciales y de contorno, que la PINN de la fase 3 no usa.
- **Conclusión:** una PINN no sustituye a un solver para simular; su sitio es **combinar física y datos** cuando faltan datos, sobran incógnitas o no se conocen las condiciones del problema.

## Soluciones de referencia

La solución exacta de Burgers se calcula en [`src/burgers_reference.py`](src/burgers_reference.py) con la **transformación de Cole-Hopf**, que convierte Burgers en la ecuación del calor y da una expresión integral cerrada. Las integrales se evalúan en espacio logarítmico (log-sum-exp) para evitar desbordamientos, porque los exponentes llegan a ~50. Así el proyecto no depende de datos externos.

Para la cavidad, [`src/cavity_reference.py`](src/cavity_reference.py) resuelve el problema con **diferencias finitas** (formulación función de corriente-vorticidad, malla 129 × 129, avance en pseudotiempo hasta el estado estacionario). Esta solución difiere como máximo en 0,004 (u) y 0,008 (v) de las tablas de Ghia et al. (1982), que también se incluyen en el código ([comprobación](comparacion/logs/referencia_cavidad_vs_ghia.txt)).

## Cómo reproducirlo

```powershell
python -m venv .venv
.venv\Scripts\activate          # en Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
# Con GPU NVIDIA, instala PyTorch con CUDA siguiendo https://pytorch.org/get-started/locally/

python fase1_oscilador.py
python fase2_burgers.py
python fase3_burgers_inverso.py --noise 0.01    # prueba también --noise 0 o --n-data 500
python fase3b_regresion_vs_pinn.py              # regresión clásica frente a PINN; --plot-only rehace la figura
python fase4_cavidad.py                         # cavidad clásica; --lid smooth para el experimento; --load reutiliza la red
python animaciones_fase4.py --modo particulas   # GIF de partículas en el flujo de la PINN (usa la red guardada, <1 min)
python animaciones_fase4.py --modo aprendizaje  # GIF de cómo aprende la PINN (reentrena, ~8 min en GPU)
```

Cada fase se entrena por defecto con **3 semillas** (`--seeds 0 1 2`) e imprime la media y la desviación típica de cada métrica. Solo la primera semilla guarda la figura y la red. Para una ejecución rápida, usa `--seeds 0`.

Las figuras se guardan en `figures/` y las redes en `data/`, con rutas absolutas: da igual desde qué carpeta lances el script. El código usa la GPU automáticamente si está disponible; `PINN_DEVICE=cpu` la desactiva (en la fase 1 la CPU es más rápida).

Cada técnica se puede activar o desactivar para comparar. Por defecto se usa la variante más sencilla y reproducible que no empeora el resultado; lo que dio cada una está en [`COMPARACION.md`](comparacion/COMPARACION.md). Las variantes guardan su figura y su red con un sufijo propio, así que no pisan las de por defecto.

| Script | Opciones |
|---|---|
| `fase1_oscilador.py` | `--soft` (condiciones iniciales como penalización), `--lbfgs-iters 0` (solo Adam) |
| `fase2_burgers.py` | `--rad` (remuestreo adaptativo de la colocación), `--hard` (IC/BC exactas en la red); desactivadas por defecto |
| `fase3_burgers_inverso.py` | `--rad`, `--adaptive` (desactivadas por defecto) |
| `fase3b_regresion_vs_pinn.py` | `--noise`, `--seeds`, `--rad` (resultados en archivos `_rad` aparte), `--plot-only` |
| `fase4_cavidad.py` | `--lid smooth` (tapa suave, experimento); opcionales `--rad`, `--adaptive`, `--psi` (función de corriente); `--tag` |
| `animaciones_fase4.py` | `--modo particulas` (usa la red guardada) o `--modo aprendizaje` (reentrena guardando instantáneas); `--lid smooth`, `--particulas`, `--frames`, `--cada` |
| `comparacion/prueba_determinismo.py` | `--modos normal determinista limpiar calentar limpiar_cublas`; con `PINN_DEVICE=cpu`, control en CPU |
| `comparacion/coste_pinn_vs_clasico.py` | mide los métodos clásicos y los compara con los tiempos y errores de las PINN (no entrena) |
| `comparacion/estudio_fase3.py` | variantes del problema inverso con varias semillas |
| `comparacion/robustez_fase3.py` | estudio de robustez de la fase 3 (ruido, N y RAD, 10 semillas, un proceso por ejecución); `--plot-only` rehace figura y resumen |
| `comparacion/resumen_semillas.py` | mediana y rango entre semillas de los resultados guardados (no entrena) |

## Estructura

```
├── fase1_oscilador.py          # EDO de 2.º orden, comparación con la solución analítica
├── fase2_burgers.py            # Burgers directo
├── fase3_burgers_inverso.py    # Burgers inverso: descubrimiento de λ₁ y ν
├── fase3b_regresion_vs_pinn.py # Burgers inverso: regresión clásica (PDE-FIND) frente a PINN
├── fase4_cavidad.py            # cavidad con tapa móvil (Navier-Stokes 2D)
├── animaciones_fase4.py        # GIF de la cavidad: partículas en el flujo y aprendizaje de la PINN
├── docs/teoria.md              # explicación física y numérica de cada script
├── src/
│   ├── pinn.py                 # red MLP, autograd, RAD, pesos adaptativos, Adam + L-BFGS, checkpoints
│   ├── burgers.py              # residuo de Burgers, red con IC/BC exactas, predicción y figura (fases 2 y 3)
│   ├── burgers_reference.py    # solución exacta (Cole-Hopf)
│   └── cavity_reference.py     # diferencias finitas (tapa uniforme o suave) + datos de Ghia et al. (1982)
├── comparacion/                # historial de versiones, estudios (robustez, determinismo, coste) y logs
├── results/                    # CSV de la fase 3b
└── figures/                    # figuras y animaciones
```

## Detalles técnicos

- **Red:** red neuronal multicapa (*Multi-Layer Perceptron*, MLP) con activación tanh, 8 capas ocultas de 20 neuronas (Burgers) o 5 de 50 (cavidad), inicialización de Xavier y entradas normalizadas a [-1, 1].
- **Entrenamiento:** Adam (2000–3000 iteraciones) para acercarse a la solución, seguido de L-BFGS de lote completo con búsqueda lineal de Wolfe para afinar, en todas las fases.
- **Colocación:** 10 000 puntos aleatorios uniformes en el dominio (8000 en la cavidad).
- **Inverso:** ν se parametriza como exp(log ν) para que sea siempre positiva y se optimiza junto a los pesos de la red.
- **Condiciones exactas:** en la fase 1, x(t) = 1 + (1 − e^{−(t/τ)²}) N(t); con `--hard` en la fase 2, u = −sin(πx) + t(1 − x²) N(x, t) (desactivado por defecto: dio más error).
- **RAD (opcional en las fases 2, 3 y 4):** cada 1000 iteraciones de Adam, y justo antes de L-BFGS, los puntos de colocación se vuelven a muestrear con probabilidad proporcional a |residuo| + una parte uniforme (Wu et al., 2023). No mejoró de forma consistente en ninguna fase.
- **Pesos adaptativos (opcionales):** cada 100 iteraciones de Adam, cada término de la pérdida recibe un peso inversamente proporcional a la norma de su gradiente (Wang et al., 2021, 2023). En L-BFGS los pesos quedan fijos.
- **Tapa suave (experimento con `--lid smooth`):** u_tapa = 1 − (2x − 1)¹⁶, que elimina la singularidad de las esquinas; la referencia de diferencias finitas se calcula para el mismo problema.

## Próximos pasos

- [ ] Robustez con otros valores reales de ν y con datos que no salgan de la misma ecuación.
- [ ] Cavidad: más puntos de colocación cerca de las esquinas y entrenamiento más largo.
- [ ] Problema inverso en 2D: estimar el número de Reynolds a partir de medidas de velocidad con ruido.

## Referencias

M. Raissi, P. Perdikaris, G. E. Karniadakis. *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations.* Journal of Computational Physics 378 (2019) 686–707. [doi:10.1016/j.jcp.2018.10.045](https://doi.org/10.1016/j.jcp.2018.10.045)

U. Ghia, K. N. Ghia, C. T. Shin. *High-Re solutions for incompressible flow using the Navier-Stokes equations and a multigrid method.* Journal of Computational Physics 48 (1982) 387–411. [doi:10.1016/0021-9991(82)90058-4](https://doi.org/10.1016/0021-9991%2882%2990058-4)

---
Autor: Iñigo De La Ossa — Ingeniería Física, Mondragon Unibertsitatea.
