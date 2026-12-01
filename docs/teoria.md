# Teoría: qué hace cada script y por qué

Explicación física y numérica del código del repositorio. Resume la idea común a todas las fases (`src/pinn.py`), cada fase con su solución de referencia y la elección de los optimizadores (Adam y L-BFGS).

---

## 0. La idea común: `src/pinn.py`

La solución desconocida de una ecuación diferencial se aproxima con una red neuronal de parámetros $\theta$:

$$u(x,t) \approx u_\theta(x,t)$$

En lugar de entrenarla con datos de la solución, se la obliga a **cumplir la física**. Para una ecuación genérica $\mathcal{N}[u] = 0$ con condiciones de contorno o iniciales $\mathcal{B}[u] = g$:

$$\mathcal{L}(\theta) = \underbrace{\frac{1}{N_b}\sum_{i=1}^{N_b} \big|\mathcal{B}[u_\theta](\mathbf{x}_i) - g_i\big|^2}_{\text{contorno / condición inicial}} \;+\; \underbrace{\frac{1}{N_f}\sum_{j=1}^{N_f} \big|\mathcal{N}[u_\theta](\mathbf{x}_j)\big|^2}_{\text{residuo de la EDP}}$$

Si $\mathcal{L} \to 0$, la red cumple la ecuación en los puntos de colocación $\mathbf{x}_j$ y las condiciones de contorno. Si el problema está bien planteado (solución única), eso fuerza $u_\theta \approx u$.

### El perceptrón multicapa (MLP)

**La neurona** es la pieza básica: una suma ponderada de las entradas, más un sesgo, pasada por una función no lineal:

$$h = \tanh\big(w_1 x_1 + \dots + w_n x_n + b\big)$$

Los pesos $w_i$ indican cuánto importa cada entrada y el sesgo $b$ desplaza el resultado. Con entradas $(x,t)$, una neurona es un **escalón suave** en el plano: vale ≈ −1 a un lado de la recta $w_1x + w_2t + b = 0$ y ≈ +1 al otro.

**Un MLP** organiza muchas neuronas en capas totalmente conectadas: cada neurona recibe todas las salidas de la capa anterior. Para una capa completa, en forma matricial:

$$\mathbf{h}^{(l+1)} = \tanh\big(W^{(l)}\mathbf{h}^{(l)} + \mathbf{b}^{(l)}\big), \qquad h^{(l+1)}_i = \tanh\Big(\sum_j W^{(l)}_{ij} h^{(l)}_j + b^{(l)}_i\Big)$$

- $\mathbf{h}^{(0)} = (x,t)$ es la entrada.
- $W^{(l)}$ es la matriz de pesos (la fila $i$ son los pesos de la neurona $i$) y $\mathbf{b}^{(l)}$ el vector de sesgos.
- La última capa es lineal, sin tanh, para que la salida no quede limitada a $[-1,1]$.

La red es una composición de funciones. La red de Burgers (entrada de 2, 8 capas ocultas de 20 neuronas, salida de 1) tiene 3021 parámetros.

**La analogía física** es una serie de Fourier en la que las funciones base también se aprenden. La última capa combina linealmente y las capas anteriores construyen formas cada vez más complejas (crestas, bultos, frentes empinados). El **teorema de aproximación universal** garantiza que un MLP suficientemente grande aproxima cualquier función continua.

**Por qué un MLP y no otra arquitectura:**
- Recibe puntos sueltos $(x,t)$ y no necesita malla. Una CNN exigiría una malla regular, como los píxeles de una imagen.
- Con tanh es $C^\infty$, así que se pueden calcular las derivadas de cualquier orden que aparezcan en la EDP.

**Por qué esos tamaños:**
- La red de Burgers (8×20) es la del artículo de Raissi et al. (2019); se usa para comparar los resultados en igualdad de condiciones.
- La profundidad permite representar frentes empinados con pocas neuronas, y un tamaño pequeño mantiene L-BFGS rápido.
- Las redes del oscilador (3×32) y de la cavidad (5×50) son elecciones heurísticas, no optimizadas.

### Detalles de implementación

- **Activación tanh, no ReLU:** la EDP necesita derivadas segundas. ReLU es lineal a trozos, así que su segunda derivada es nula en casi todas partes y el término difusivo $\nu u_{xx}$ desaparecería.
- **Entradas normalizadas a $[-1,1]$:** $\tilde{x} = 2\frac{x - x_{\min}}{x_{\max}-x_{\min}} - 1$. La tanh trabaja en su zona no saturada y todas las coordenadas pesan lo mismo.
- **Inicialización de Xavier (Glorot y Bengio, 2010):** la varianza de la suma ponderada de una neurona es $\mathrm{Var}(z) \approx n\,\mathrm{Var}(W)\,\mathrm{Var}(h)$.
  - Si los pesos son grandes, la señal crece capa a capa y la tanh se satura: su derivada es ≈ 0 y los gradientes mueren.
  - Si son pequeños, la señal se desvanece hasta que la red devuelve una constante.
  - Xavier elige $\mathrm{Var}(W) = \dfrac{2}{n_{\text{in}} + n_{\text{out}}}$ para conservar la escala de la señal hacia delante (activaciones) y hacia atrás (gradientes).
  - Solo fija el punto de partida: después, el optimizador mueve los pesos libremente.

  Desviación típica de las activaciones en la red de Burgers, con entradas uniformes en $[-1,1]$:

  | Inicialización | Capa 1 | Capa 2 | Capa 4 | Capa 8 | Neuronas saturadas (capa 8) |
  |---|---|---|---|---|---|
  | Pesos pequeños (σ = 0,05) | 0,039 | 0,008 | 0,000 | 0,000 | 0 % (la señal ha muerto) |
  | Xavier | 0,21 | 0,22 | 0,20 | 0,16 | 0 % |
  | Pesos grandes (σ = 1,5) | 0,62 | 0,90 | 0,95 | 0,93 | 62 % |

- **`grad(y, x)`:** diferenciación automática. Calcula $\partial u_\theta/\partial x$ de forma exacta, aplicando la regla de la cadena por la red, sin malla ni diferencias finitas. Con `create_graph=True` las derivadas se pueden encadenar ($u_{xx} = \partial_x(\partial_x u_\theta)$).
- **Métrica:** error L2 relativo, $\varepsilon = \|u_\theta - u\|_2 / \|u\|_2$.

---

## 1. Fase 1: oscilador amortiguado (`fase1_oscilador.py`)

$$\ddot{x} + \mu\,\dot{x} + k\,x = 0, \qquad x(0) = 1,\quad \dot{x}(0) = 0, \qquad t\in[0,1]$$

con $\mu = 2\delta$, $k = \omega_0^2$, $\delta = 2$ y $\omega_0 = 20$. El régimen es subamortiguado ($\zeta = \delta/\omega_0 = 0{,}1$) y la solución analítica es:

$$x(t) = A\,e^{-\delta t}\cos(\omega t + \varphi), \qquad \omega = \sqrt{\omega_0^2 - \delta^2}$$

- **Red:** recibe $t$ y devuelve $N_\theta(t)$, con 3 capas de 32 neuronas.
- **Condiciones iniciales impuestas en la red (v2):** la salida no es $N_\theta$ directamente, sino
  $$x_\theta(t) = 1 + \varphi(t)\,N_\theta(t), \qquad \varphi(t) = 1 - e^{-(t/\tau)^2}, \quad \tau = 0{,}05.$$
  Como $\varphi(0) = \varphi'(0) = 0$, se cumplen $x_\theta(0) = 1$ y $\dot{x}_\theta(0) = 0$ para cualquier red, y la pérdida solo contiene el residuo. $\tau$ es mucho menor que el periodo (≈ 0,31), así que $\varphi \approx 1$ casi en todo el intervalo. Con `--soft` se vuelve a la versión original, con las condiciones como penalización: $\big(x_\theta(0)-1\big)^2 + 0{,}1\,\dot{x}_\theta(0)^2$.
- **Residuo:** $r = \ddot{x}_\theta + \mu\dot{x}_\theta + kx_\theta$, en 200 puntos equiespaciados de $[0,1]$ (`--n-f`; la v1 usaba 60).
- **Factor $10^{-4}$ delante del residuo:** el residuo es del orden de $k\,x \sim 400$, y su cuadrado del orden de $10^5$. En la versión con penalización, sin ese reescalado, la red anularía el residuo con la solución trivial $x \equiv 0$ e ignoraría las condiciones iniciales: sin ellas la solución no es única.
- **Optimizador (v2):** 2000 iteraciones de Adam seguidas de L-BFGS (sección 5). La v1 usaba solo Adam, con 20 000 iteraciones.

### Por qué Adam solo se estancaba

Con solo Adam, la v1 se quedaba en un error L2 de $6{,}2\cdot10^{-3}$: en las últimas 5000 iteraciones, la pérdida apenas pasa de $1{,}8\cdot10^{-4}$ a $1{,}6\cdot10^{-4}$. La v2, después de 2000 iteraciones de Adam (pérdida $4{,}4\cdot10^{-2}$), pasa a L-BFGS, que la baja a $6{,}2\cdot10^{-6}$ en unas 1600 iteraciones: el error L2 queda en $2{,}3\cdot10^{-4}$, 27 veces menor, en 22 s en lugar de 213 s.

La mejora viene de L-BFGS, no de imponer las condiciones en la red: con `--soft` y L-BFGS el error es casi el mismo ($2{,}5\cdot10^{-4}$), y con las condiciones en la red pero sin L-BFGS (`--lbfgs-iters 0`) se queda en $4{,}4\cdot10^{-1}$. El motivo es el de la sección 5: el residuo de un oscilador con $k = 400$ da una pérdida mal condicionada, con direcciones de escalas muy distintas. Adam, con un paso fijo de primer orden, oscila en el valle; L-BFGS usa la curvatura y avanza por él. Los logs son `comparacion/logs_v1/v1_fase1_cpu.txt` y, en `comparacion/logs/`, `v2_fase1_cpu`, `v2_fase1_soft_cpu` y `v2_fase1_hard_adamonly`.

---

## 2. Fase 2: Burgers 1D directo (`fase2_burgers.py`)

$$u_t + u\,u_x = \nu\,u_{xx}, \qquad u(x,0) = -\sin(\pi x), \qquad u(\pm1,t) = 0, \qquad \nu = \frac{0{,}01}{\pi}$$

Es el modelo 1D más simple de Navier-Stokes, sin presión ni incompresibilidad:
- **Advección no lineal $u\,u_x$:** cada punto avanza a su propia velocidad. El fluido converge en $x=0$ y se forma un **choque**.
- **Difusión $\nu\,u_{xx}$:** suaviza el frente hasta un espesor de $\sim\nu \approx 0{,}003$. Ese frente casi discontinuo es lo que hace exigente el problema. El número de Reynolds equivalente es $Re \sim 1/\nu \approx 300$.

**Qué hace el código:**
- `burgers_residual` calcula $r = u_t + \lambda_1 u u_x - \nu u_{xx}$, con $\lambda_1 = 1$ en esta fase.
- Usa 200 puntos de condición inicial, 2×100 de contorno y 10 000 de colocación aleatorios.
- Pérdida: $\mathcal{L} = \mathrm{MSE}_{\text{CI/CC}} + \mathrm{MSE}_r$.
- Opciones de la v2, desactivadas por defecto: `--hard` (condiciones en la red, sección 6.1) y `--rad` (remuestreo de la colocación, sección 6.2).

### Referencia exacta: `src/burgers_reference.py`

La **transformación de Cole-Hopf**, $u = -2\nu\,\varphi_x/\varphi$, convierte Burgers en la ecuación del calor, $\varphi_t = \nu\varphi_{xx}$, que es lineal. Resolviéndola por convolución con el núcleo gaussiano y deshaciendo el cambio:

$$u(x,t) = -\frac{\int \sin\!\big(\pi(x-\eta)\big)\, f(x-\eta)\, G(\eta)\, d\eta}{\int f(x-\eta)\, G(\eta)\, d\eta}, \qquad f(y) = e^{-\cos(\pi y)/(2\pi\nu)}, \quad G(\eta) = e^{-\eta^2/(4\nu t)}$$

- Las integrales se evalúan con la regla del trapecio en espacio logarítmico (**log-sum-exp**), porque los exponentes llegan a $1/(2\pi\nu) = 50$.
- La integral se trunca en $|\eta| \le 12\sigma$, con $\sigma = \sqrt{4\nu t}$.
- El bloque `__main__` comprueba el residuo por diferencias finitas lejos del choque y la antisimetría $u(-x) = -u(x)$.

---

## 3. Fase 3: Burgers inverso (`fase3_burgers_inverso.py`)

$$u_t + \lambda_1\,u\,u_x - \nu\,u_{xx} = 0, \qquad \lambda_1,\ \nu \ \text{desconocidos}$$

**Datos sintéticos:** 2000 medidas tomadas de la solución exacta con ruido gaussiano, $\tilde{u}_i = u_i + \epsilon_i$, con $\epsilon_i \sim \mathcal{N}(0,\sigma^2)$ y $\sigma = 0{,}01\,\mathrm{std}(u)$.

**Pérdida:**

$$\mathcal{L}(\theta,\lambda_1,\nu) = \frac{1}{N_d}\sum_i \big|u_\theta(x_i,t_i) - \tilde{u}_i\big|^2 + \frac{1}{N_f}\sum_j \big|r_{\lambda_1,\nu}(x_j,t_j)\big|^2$$

- **Por qué funciona:**
  - Los datos fijan el campo.
  - El residuo solo se anula en todo el dominio con los coeficientes verdaderos.
  - La física regulariza: la red no puede sobreajustar el ruido sin romper la ecuación.
- **$\nu = e^{s}$:** se optimiza $s = \log\nu$. Así la viscosidad es siempre positiva (con $\nu < 0$ el problema estaría mal planteado) y se trabaja con una variable de orden 1.
- **Valores iniciales:** $\lambda_1 = 0$ y $\nu = e^{-6} \approx 0{,}0025$. No se usan condiciones iniciales ni de contorno: toda la información sale de los datos y de la ecuación.
- **Opciones:** `--n-data` fija el número de medidas y `--noise`, el ruido relativo a $\mathrm{std}(u)$; `--rad` y `--adaptive` (secciones 6.2 y 6.3) están desactivadas por defecto. La fase 3b (`fase3b_regresion_vs_pinn.py`) repite el problema para varios niveles de ruido (`--noise` admite una lista) y lo compara con la regresión clásica; `--plot-only` rehace la tabla y la figura desde el CSV guardado. `comparacion/estudio_fase3.py` ejecuta las variantes (`--variantes`) con varias semillas y guarda cada resultado en un JSON (`--out`) en cuanto termina, de modo que se puede reanudar.
- **Frente a FEM:** un método clásico necesita conocer $\nu$ para resolver. Para estimarla habría que repetir simulaciones dentro de un ajuste por mínimos cuadrados. La PINN lo hace en una sola optimización.

---

## 4. Fase 4: cavidad con tapa móvil (`fase4_cavidad.py`)

Navier-Stokes incompresible y estacionario, adimensionalizado con la velocidad de la tapa $U$ y el lado $L$:

$$(\mathbf{u}\cdot\nabla)\mathbf{u} = -\nabla p + \frac{1}{Re}\nabla^2\mathbf{u}, \qquad \nabla\cdot\mathbf{u} = 0, \qquad Re = \frac{UL}{\nu} = 100$$

$$u\,u_x + v\,u_y + p_x - \tfrac{1}{Re}(u_{xx} + u_{yy}) = 0, \qquad u\,v_x + v\,v_y + p_y - \tfrac{1}{Re}(v_{xx} + v_{yy}) = 0, \qquad u_x + v_y = 0$$

La tapa ($y=1$) se mueve con $u=1$ y el resto de paredes cumplen la condición de no deslizamiento. La presión actúa como multiplicador de Lagrange de la incompresibilidad. Se forma un vórtice principal en torno a $(0{,}62;\,0{,}74)$ y vórtices secundarios en las esquinas inferiores.

- **Red:** $(x,y) \to (u,v,p)$, con 5 capas de 50 neuronas.
- **Residuos:** `ns_residual` calcula los tres con autograd.
- **Contorno:** 250 puntos por pared, con peso $w_{bc} = 10$. Sin las condiciones de contorno, $\mathbf{u} = 0$ cumpliría las ecuaciones.
- **Nivel de presión:** solo aparece $\nabla p$, así que se fija $p(0,0) = 0$.
- **Esquinas superiores:** la velocidad salta de 1 a 0, una discontinuidad del problema idealizado donde la vorticidad diverge. El error de la PINN se concentra ahí. El experimento con la tapa suave (`--lid smooth`, sección 6.4) lo confirma.
- **Opciones de la v2:** `--psi` (función de corriente, sección 6.5), `--rad` y `--adaptive` (secciones 6.2 y 6.3). Ninguna mejora la cavidad.
- **Red y checkpoint:** `--width` y `--depth` cambian el tamaño de la red, `--n-f` y `--n-b` el número de puntos de colocación y de contorno, y `--w-bc` el peso del contorno. El checkpoint guarda la arquitectura, así que `--load` reconstruye la red sin repetir esas opciones. `--tag` añade un sufijo a la figura y a la red para comparar variantes sin pisar la de por defecto.

### Referencia: `src/cavity_reference.py`

Se resuelve por diferencias finitas en la **formulación función de corriente-vorticidad**:

$$u = \psi_y,\quad v = -\psi_x \;\Rightarrow\; \nabla\cdot\mathbf{u} = 0 \text{ automáticamente}; \qquad \omega = v_x - u_y$$

Al tomar el rotacional, la presión desaparece ($\nabla\times\nabla p = 0$):

$$\nabla^2\psi = -\omega, \qquad \omega_t + u\,\omega_x + v\,\omega_y = \frac{1}{Re}\nabla^2\omega$$

1. **Pseudotiempo:** se avanza hasta que $|\partial\omega/\partial t| < 10^{-8}$, es decir, hasta el estado estacionario.
2. **Paso de tiempo explícito:** al 20 % de los límites de estabilidad por difusión ($\Delta t \le h^2Re/4$) y por convección ($\Delta t \lesssim h/|u|$).
3. **Poisson:** Laplaciano de 5 puntos en una malla de 129 × 129, factorizado LU una sola vez (`splu`).
4. **Vorticidad en las paredes (fórmula de Thom):** sale de un desarrollo de Taylor de $\psi$ desde la pared. En la tapa:
   $$\psi_{N-1} = -hU + \tfrac{h^2}{2}\psi_{yy} \;\Rightarrow\; \omega_w = -\frac{2(\psi_{N-1} + hU)}{h^2}$$
   En las paredes fijas es lo mismo con $U = 0$.
5. **Validación:** frente a Ghia, Ghia y Shin (1982), la diferencia máxima es de 0,004 en $u$ y 0,008 en $v$.

---

## 5. Optimizadores: Adam y después L-BFGS

### Adam

Descenso por gradiente con inercia y paso adaptativo por parámetro. Con $g_k = \nabla_\theta\mathcal{L}$:

$$m_k = \beta_1 m_{k-1} + (1-\beta_1)g_k, \qquad v_k = \beta_2 v_{k-1} + (1-\beta_2)g_k^2$$

$$\hat{m}_k = \frac{m_k}{1-\beta_1^k},\quad \hat{v}_k = \frac{v_k}{1-\beta_2^k}, \qquad \theta_{k+1} = \theta_k - \eta\,\frac{\hat{m}_k}{\sqrt{\hat{v}_k}+\epsilon}$$

con $\beta_1 = 0{,}9$, $\beta_2 = 0{,}999$ y $\eta = 10^{-3}$.

- **Ventaja:** es robusto lejos del mínimo, cuando la pérdida es caótica y los términos tienen escalas muy distintas.
- **Limitación:** es de primer orden y con paso fijo; cerca del mínimo oscila y se estanca.

### L-BFGS

Método **cuasi-Newton**. El método de Newton, $\theta_{k+1} = \theta_k - H_k^{-1}g_k$, usa la curvatura, pero el hessiano $H$ tiene $n^2$ elementos. BFGS aproxima $H^{-1}$ a partir de los pares

$$s_k = \theta_{k+1} - \theta_k,\qquad y_k = g_{k+1} - g_k,$$

imponiendo la **ecuación de la secante** $H_{k+1}s_k = y_k$.

- La versión de memoria limitada guarda solo los últimos $m = 50$ pares (`history_size`) y aplica $H^{-1}g$ con la recursión de dos bucles, en $O(mn)$.
- **Búsqueda lineal de Wolfe fuerte:** elige un paso $\alpha$ que cumpla
  $$\mathcal{L}(\theta+\alpha d) \le \mathcal{L}(\theta) + c_1\alpha\nabla\mathcal{L}^\top d, \qquad |\nabla\mathcal{L}(\theta+\alpha d)^\top d| \le c_2|\nabla\mathcal{L}^\top d|$$
  Así la aproximación de $H^{-1}$ sigue siendo definida positiva.
- **Ventaja:** cerca del mínimo converge de forma superlineal.
- **Limitaciones:** necesita una pérdida determinista (aquí se cumple: puntos de colocación fijos y lote completo) y es frágil lejos del mínimo.

### Por qué los dos juntos

| | Adam | L-BFGS |
|---|---|---|
| Información | Gradiente (1.er orden) | Gradiente + curvatura aproximada |
| Fase | Exploración inicial | Afinado final |
| Robustez lejos del mínimo | Alta | Baja |
| Velocidad cerca del mínimo | Lenta, se estanca | Superlineal |

Adam lleva la red desde la inicialización aleatoria hasta la cuenca del mínimo, y L-BFGS la afina. Por ejemplo, en la fase 4 la pérdida baja de $6\cdot10^{-2}$ (al final de Adam) a $6\cdot10^{-5}$.

La pérdida de una PINN suele estar mal condicionada: contiene derivadas de orden alto y términos de escalas muy distintas, lo que crea valles largos y estrechos. Ahí un método de primer orden zigzaguea y uno que usa la curvatura avanza en línea recta. Esta combinación es el estándar desde Raissi et al. (2019).

---

## 6. Lo que añade la v2

Cada técnica se puede activar por separado. De lo nuevo, solo dos cosas están activadas por defecto, ambas en la fase 1: L-BFGS tras Adam y las condiciones impuestas en la red. El resto son opciones, porque al medirlas no mejoraron de forma consistente. Los números de esta sección salen de los logs de `comparacion/logs/` y de `comparacion/logs/resumen_semillas.txt`.

### 6.1 Condiciones impuestas en la red (`--hard`)

En lugar de penalizar las condiciones iniciales y de contorno, se construye la salida de forma que las cumpla para cualquier red (Lagaris et al., 1998):

$$u_\theta(\mathbf{x}) = g(\mathbf{x}) + d(\mathbf{x})\,N_\theta(\mathbf{x}),$$

donde $g$ cumple las condiciones y $d$ se anula donde se imponen. En Burgers (`src/burgers.HardBurgers`):

$$u_\theta(x,t) = -\sin(\pi x) + t\,(1-x^2)\,N_\theta(x,t).$$

En $t = 0$ queda $-\sin(\pi x)$, y en $x = \pm1$ queda 0. La pérdida solo contiene el residuo, así que desaparece el problema de equilibrar términos.

- **Oscilador:** apenas cambia el resultado ($2{,}3\cdot10^{-4}$ frente a $2{,}5\cdot10^{-4}$ con penalización); se deja por defecto porque es más limpio (sección 1).
- **Burgers:** empeora. Con la semilla 0, el error L2 pasa de $4{,}3\cdot10^{-4}$ (penalización) a $1{,}4\cdot10^{-3}$; con RAD se recupera hasta $8{,}6\cdot10^{-4}$. Es una sola semilla, así que la diferencia es indicativa.
- **Por qué (hipótesis no comprobada):** el factor $t(1-x^2)$ es pequeño cerca de $t = 0$ y de $x = \pm1$, de modo que, para representar allí la solución, la red tendría que dar valores grandes, lo que dificulta el entrenamiento. La hipótesis es débil: cerca de las paredes $u_t$ también se anula, así que $N_\theta$ no tiene por qué crecer. Otra explicación posible es que el factor cambie la escala de los gradientes respecto a los parámetros y empeore el condicionamiento. No se ha medido ninguna de las dos.

### 6.2 Remuestreo adaptativo de la colocación (RAD, `--rad`)

Los puntos de colocación uniformes desperdician esfuerzo donde la solución es suave y se quedan cortos en el choque. RAD (Wu et al., 2023) los vuelve a elegir según el residuo (`src/pinn.rad_resample`):

1. se generan $10N_f$ candidatos uniformes;
2. se evalúa $|r|$ en cada uno;
3. se eligen $N_f$ sin reemplazo con probabilidad
$$p(\mathbf{x}) \propto \frac{|r(\mathbf{x})|^k}{\overline{|r|^k}} + c, \qquad k = c = 1.$$

El término $c$ conserva una parte uniforme para no olvidar el resto del dominio. Se remuestrea cada 1000 iteraciones de Adam (`--resample-every`) y una vez justo antes de L-BFGS, que necesita un conjunto de puntos fijo (sección 5).

**Resultados:**
- Fase 2 (mediana de 5 semillas): $1{,}1\cdot10^{-3}$ con RAD frente a $8{,}9\cdot10^{-4}$ sin él; los rangos se solapan.
- Fase 3 (10 semillas, estudio de robustez): error en ν con mediana de 0,99 % frente a 0,53 %; RAD gana en 5 de 10 semillas emparejadas (Wilcoxon, p = 0,32).
- Cavidad (tapa suave, 1 semilla): $7{,}5\cdot10^{-3}$ frente a $5{,}8\cdot10^{-3}$.

No hay una mejora consistente, así que queda como opción.

**RAD y reproducibilidad.** La selección es aleatoria, con probabilidades que dependen del residuo. Una diferencia de redondeo en el residuo puede cambiar qué puntos se eligen; a partir de ahí, el entrenamiento sigue otro camino y L-BFGS amplifica la diferencia. En la práctica no se ha visto: en la fase 2 se repitió exactamente ($7{,}96\cdot10^{-4}$ dos veces), y en la fase 3 la semilla 0 con RAD da 2,51 % siempre que la ejecución empieza en un proceso nuevo. El 0,05 % que se midió antes con esa semilla venía del orden de ejecución en la GPU (sección 6.6), que afecta igual a la variante sin RAD.

### 6.3 Pesos adaptativos de la pérdida (`--adaptive`)

Con varios términos, $\mathcal{L} = \sum_k w_k \mathcal{L}_k$, el que tenga el gradiente más grande domina el entrenamiento y los demás se descuidan. Los pesos adaptativos (Wang, Teng y Perdikaris, 2021; Wang et al., 2023) los reequilibran para que todos tengan la misma norma de gradiente:

$$\hat{w}_k = \frac{\sum_j \|\nabla_\theta \mathcal{L}_j\|}{\|\nabla_\theta \mathcal{L}_k\|}, \qquad w_k \leftarrow \alpha\,w_k + (1-\alpha)\,\hat{w}_k, \quad \alpha = 0{,}9.$$

Se recalculan cada 100 iteraciones de Adam y quedan fijos durante L-BFGS, que necesita una pérdida que no cambie. En la cavidad, `--w-bc` es el peso inicial del contorno.

- **El fallo con p(0,0).** El término que fija el nivel de presión, $p(0,0)^2$, se cumple enseguida y casi no tiene gradiente. La fórmula le daba un peso de ~$4\cdot10^6$, que dejaba la pérdida tan mal condicionada que L-BFGS se paraba: L2 del 63 % en u (logs en `comparacion/logs/intento1_adaptativo_roto/`). Se corrigió limitando el reequilibrado a los términos físicos (`adapt_keys`).
- **Aun así, empeoran la cavidad ~×15** (L2 de u $8{,}9\cdot10^{-2}$ frente a $5{,}8\cdot10^{-3}$, tapa suave). El log muestra por qué: la continuidad tiene un gradiente pequeño y acaba con un peso de ~120–150, frente a ~1,4 del momento. La red cumple muy bien $\nabla\cdot\mathbf{u} = 0$ y descuida la ecuación de momento, cuyo residuo final es unas 40 veces mayor que sin pesos adaptativos. Igualar normas de gradiente no es lo mismo que igualar errores.
- **Fase 3:** mediana 0,40 % en ν frente a 0,29 %, peor caso 0,97 % frente a 2,8 % (5 semillas en un solo proceso, así que afectadas por el orden de ejecución de la sección 6.6). No concluyente; no entró en el estudio de robustez.

### 6.4 Tapa suave (`--lid smooth`)

En la cavidad clásica, la tapa se mueve con $u = 1$ y las paredes laterales están quietas: en las dos esquinas superiores la velocidad salta de 1 a 0. Es una singularidad del problema idealizado: la vorticidad y la presión divergen al acercarse a la esquina. Una red con tanh es una función suave y no puede representar ese salto, así que el error se concentra ahí. La tapa suave lo elimina:

$$u_{\text{tapa}}(x) = 1 - (2x-1)^{16}.$$

Vale 0 en $x = 0$ y $x = 1$ y es prácticamente 1 en el resto: en $x = 0{,}25$, $1 - 0{,}5^{16} \approx 1 - 1{,}5\cdot10^{-5}$.

- **Resultado:** frente a la solución de diferencias finitas de ese mismo problema, el error L2 baja del 3,4 % al 0,58 % en u (×5,8) y del 6,2 % al 1,0 % en v. Confirma que la singularidad era lo que limitaba a la PINN.
- **Pero es otro problema:** su solución difiere de la clásica un 8,2 % en u y un 3,6 % en v (L2), sobre todo junto a la tapa. En los ejes centrales sigue a ≤ 0,009 de Ghia. Por eso no se presenta como una mejora del benchmark, y la cavidad clásica (`--lid sharp`) es el valor por defecto.

### 6.5 Formulación con función de corriente (`--psi`)

En lugar de $(u, v, p)$, la red da $(\psi, p)$ y la velocidad se obtiene derivando:

$$u = \psi_y, \qquad v = -\psi_x \quad\Rightarrow\quad u_x + v_y = \psi_{yx} - \psi_{xy} = 0.$$

La continuidad se cumple de forma idéntica y desaparece de la pérdida. El precio es que la ecuación de momento contiene $u_{xx} = \psi_{yxx}$: hacen falta **derivadas de orden 3** de la red, con una pasada más de autograd en cada término. En la cavidad (tapa suave) tarda el doble (1017 s frente a 475 s) y no mejora el error (L2 de u $1{,}0\cdot10^{-2}$ frente a $5{,}8\cdot10^{-3}$), así que queda como opción.

### 6.6 Semillas y reproducibilidad

`set_seed` fija las semillas de `random`, NumPy y PyTorch (CPU y GPU), y `--seeds` permite repetir cada fase con varias. Eso hace reproducible el punto de partida (pesos iniciales, puntos de colocación y datos), pero no garantiza el mismo resultado en todas partes: el orden de las operaciones en coma flotante depende del hardware y de cómo está escrito el código, y el proyecto no activa `torch.use_deterministic_algorithms`. Lo medido:

- **Misma GPU, mismo código, proceso nuevo:** el resultado se repite exactamente (fases 2 y 4; en la fase 2, también con RAD).
- **Misma GPU, mismo proceso:** si la ejecución no es la primera del proceso de Python, la misma semilla da otro resultado. En la fase 3, la semilla 0 dos veces seguidas da un error en ν del 2,83 % y luego del 1,34 % ([log](../comparacion/logs/v2_fase3_orden_ejecucion.txt)). La causa es algún estado que la GPU guarda entre ejecuciones. Esto explica por qué la fase 3b, que entrena varios niveles de ruido seguidos, no repetía el 2,83 % del estudio de la fase 3. `comparacion/robustez_fase3.py` lanza cada ejecución en un proceso propio para evitarlo. `comparacion/prueba_determinismo.py` puso a prueba la hipótesis de los algoritmos no deterministas de cuBLAS repitiendo el experimento con `torch.use_deterministic_algorithms(True)` y `CUBLAS_WORKSPACE_CONFIG=:4096:8`. En la RTX 3060 Ti el resultado fue exactamente el mismo que en modo normal (2,826 % y después 1,345 %), así que **esa hipótesis queda refutada**: el efecto es determinista y depende de algún estado del proceso en la GPU que `set_seed` no reinicia (candidatos: el gestor de memoria y la inicialización perezosa de CUDA). En CPU las ejecuciones coinciden siempre (1,4148 %). Liberar la memoria de la GPU entre ejecuciones (`limpiar`) no lo cambia; un entrenamiento corto previo (`calentar`) hace que las dos ejecuciones den 1,345 %. El valor distinto es, por tanto, el de la primera ejecución en frío: algún estado de la GPU se inicializa durante el primer entrenamiento del proceso. La candidata más probable son los espacios de trabajo de cuBLAS (se crean en el primer uso y `empty_cache` no los libera); `--modos limpiar_cublas` lo comprobaría; se dejó fuera del alcance del proyecto.
- **Distinto hardware:** con el mismo código y la misma semilla, el error en ν de la fase 3 pasa del 1,4 % (CPU de 2 núcleos) al 2,8 % (GPU, primera ejecución del proceso). Como la misma GPU también da 1,34 % según el orden, esta diferencia no se puede atribuir solo al hardware.
- **Mismo problema, código reorganizado:** en la fase 2, v1 y v2 coinciden en la iteración 0, se separan en la cuarta cifra antes de la iteración 1000 y acaban en $8{,}3\cdot10^{-4}$ y $4{,}3\cdot10^{-4}$. Lo más probable es el redondeo por la forma distinta de componer la pérdida; no está aislado del todo.
- **Distinta semilla:** el error cambia hasta ×5 en la fase 2 y ×30 en el error en ν de la fase 3 (de 0,09 % a 2,8 % con 1 % de ruido y N = 2000).

La causa común es que el entrenamiento no es convexo: una diferencia minúscula lleva a otro camino, L-BFGS para en otra iteración y el resultado final cambia más que el efecto de muchas técnicas que se quieren comparar. Por eso los resultados se dan con **mediana y rango entre semillas**, y una mejora solo cuenta si se mantiene en esa comparación. Un valor suelto, aunque sea reproducible, puede ser una semilla afortunada.

La variable de entorno `PINN_DEVICE=cpu|cuda` fuerza el dispositivo. En la fase 1 la CPU es más rápida: con una entrada y 200 puntos, la GPU pierde el tiempo lanzando operaciones pequeñas.

---

## Apéndice: opciones de línea de comandos

Opciones comunes a las fases 1–4: `--seeds` (semillas; solo la primera guarda figura y red), `--adam-iters` y `--lbfgs-iters` (iteraciones de cada optimizador, sección 5; `--lbfgs-iters 0` deja solo Adam) y `--n-f` (puntos de colocación).

| Script | Opción | Qué hace | Dónde se explica |
|---|---|---|---|
| `fase1_oscilador.py` | `--soft` | Condiciones iniciales como penalización (versión original) | Sección 1 |
| `fase2_burgers.py` | `--hard` | Condiciones inicial y de contorno impuestas en la red | 6.1 |
| | `--rad`, `--resample-every` | Remuestreo de la colocación y cada cuántas iteraciones de Adam | 6.2 |
| `fase3_burgers_inverso.py` | `--n-data`, `--noise` | Número de medidas y ruido relativo | Sección 3 |
| | `--rad`, `--adaptive` | Remuestreo y pesos adaptativos | 6.2, 6.3 |
| `fase3b_regresion_vs_pinn.py` | `--noise` (lista), `--n-data`, `--rad` | Niveles de ruido, medidas y PINN con remuestreo | Sección 3, 6.2 |
| | `--plot-only` | Rehace la tabla y la figura desde el CSV | Sección 3 |
| `fase4_cavidad.py` | `--lid sharp\|smooth` | Tapa clásica (por defecto) o suave (experimento) | 6.4 |
| | `--psi` | Formulación con función de corriente | 6.5 |
| | `--rad`, `--adaptive` | Remuestreo y pesos adaptativos | 6.2, 6.3 |
| | `--w-bc` | Peso (inicial, si es adaptativo) de las condiciones de contorno | Sección 4, 6.3 |
| | `--width`, `--depth`, `--n-b` | Tamaño de la red y puntos por pared | Sección 4 |
| | `--tag`, `--load` | Sufijo para las salidas; cargar la red ya entrenada | Sección 4 |
| `comparacion/estudio_fase3.py` | `--variantes`, `--seeds`, `--n-data`, `--noise`, `--out` | Variantes y semillas del problema inverso; JSON de salida, reanudable | Sección 3 |
| `comparacion/robustez_fase3.py` | `--seeds`, `--stages`, `--adam-iters`, `--lbfgs-iters`, `--n-f` | Estudio de robustez de la fase 3 (ruido, N y RAD), con cada ejecución en un proceso propio | 6.6 |
| | `--out`, `--fig`, `--summary`, `--plot-only` | JSON reanudable, figura y resumen; rehacer figura y resumen sin entrenar | 6.6 |
| | `--run-one` | Uso interno: una sola ejecución en el proceso hijo | 6.6 |
| Todas | `PINN_DEVICE=cpu\|cuda` (variable de entorno) | Fuerza el dispositivo | 6.6 |

---

## Referencias

- M. Raissi, P. Perdikaris, G. E. Karniadakis (2019). *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations.* J. Comput. Phys. 378, 686–707.
- U. Ghia, K. N. Ghia, C. T. Shin (1982). *High-Re solutions for incompressible flow using the Navier-Stokes equations and a multigrid method.* J. Comput. Phys. 48, 387–411.
- X. Glorot, Y. Bengio (2010). *Understanding the difficulty of training deep feedforward neural networks.* AISTATS.
- D. P. Kingma, J. Ba (2015). *Adam: A method for stochastic optimization.* ICLR.
- D. C. Liu, J. Nocedal (1989). *On the limited memory BFGS method for large scale optimization.* Math. Programming 45, 503–528.
- I. E. Lagaris, A. Likas, D. I. Fotiadis (1998). *Artificial neural networks for solving ordinary and partial differential equations.* IEEE Trans. Neural Networks 9(5), 987–1000.
- C. Wu, M. Zhu, Q. Tan, Y. Kartha, L. Lu (2023). *A comprehensive study of non-adaptive and residual-based adaptive sampling for physics-informed neural networks.* Comput. Methods Appl. Mech. Engrg. 403, 115671.
- S. Wang, Y. Teng, P. Perdikaris (2021). *Understanding and mitigating gradient flow pathologies in physics-informed neural networks.* SIAM J. Sci. Comput. 43(5), A3055–A3081.
- S. Wang, S. Sankaran, H. Wang, P. Perdikaris (2023). *An expert's guide to training physics-informed neural networks.* arXiv:2308.08468.
