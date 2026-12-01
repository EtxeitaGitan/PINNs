# PINNs: neural networks that learn physics

<p align="center">
  <img src="figures/fase4_cavidad_aprendizaje.gif" alt="A PINN learning the flow in a lid-driven cavity" width="720">
  <br><em>A neural network learns the flow of a fluid in a cavity (2D Navier-Stokes) without seeing any data: only the equations and the walls.</em>
</p>

<p align="center"><a href="README.md">Español</a> · <b>English</b></p>

An outreach and research project on **Physics-Informed Neural Networks** (PINNs; [Raissi, Perdikaris and Karniadakis, 2019](https://doi.org/10.1016/j.jcp.2018.10.045)), implemented from scratch in PyTorch. It goes through five problems of increasing difficulty, from a spring to a 2D fluid, and asks a question that tutorials usually leave out: **when do they really work, when don't they, and how much can we trust a result?**

> The figures, file names and code output are in Spanish (the project was developed in Spanish). The theory notes in [`docs/teoria.md`](docs/teoria.md) and the version history in [`comparacion/COMPARACION.md`](comparacion/COMPARACION.md) are also in Spanish.

## Contents

- [Brief context on PINNs](#brief-context-on-pinns)
- [What this project shows](#what-this-project-shows)
- [Results](#results)
- [Walkthrough of the phases](#walkthrough-of-the-phases)
  - [Phase 1: damped oscillator](#phase-1-damped-oscillator)
  - [Phase 2: forward Burgers](#phase-2-forward-burgers)
  - [Phase 3: inverse Burgers, discovering physics from data](#phase-3-inverse-burgers-discovering-physics-from-data)
  - [Phase 3b: why a PINN and not a classical regression?](#phase-3b-why-a-pinn-and-not-a-classical-regression)
  - [Phase 4: lid-driven cavity (2D Navier-Stokes)](#phase-4-lid-driven-cavity-2d-navier-stokes)
- [How much can we trust a PINN?](#how-much-can-we-trust-a-pinn)
  - [Robustness of the inverse problem](#robustness-of-the-inverse-problem)
  - [A trap along the way: same seed, two results](#a-trap-along-the-way-same-seed-two-results)
- [When is a PINN worth it? Cost and accuracy against classical methods](#when-is-a-pinn-worth-it-cost-and-accuracy-against-classical-methods)
- [Reference solutions](#reference-solutions)
- [How to reproduce](#how-to-reproduce)
- [Structure](#structure)
- [Technical details](#technical-details)
- [Next steps](#next-steps)
- [References](#references)

## Brief context on PINNs

A regular neural network learns from examples: you give it thousands of (input, output) pairs and it learns the relationship. A PINN learns from **an equation**. The network proposes a solution, for example the velocity of a fluid at every point and every instant, and training penalises it whenever it breaks the physics: if it does not conserve mass, if it does not obey Newton's laws, if it does not respect what happens at the walls. The derivatives that appear in the equations are computed exactly by the network's own automatic differentiation, without a mesh.

It is like solving a physics problem by checking the solution at thousands of points and correcting it until it satisfies everything. And if there are also **measurements** of the system, even few and noisy ones, the network can use them to **discover what we do not know**: for example, the viscosity of a fluid.

## What this project shows

**1. A network can solve physics without seeing any data.** With only the equations and the boundary conditions, the network solves an oscillator, Burgers' equation with a shock wave, and the flow in a cavity (2D Navier-Stokes). On Burgers it reaches the level of the original paper (error 8.9·10⁻⁴); on the cavity it reproduces the classic benchmark by Ghia et al. (1982) to within 0.01.

**2. It can discover unknown parameters from noisy data.** From 2000 measurements with 1 % noise, the network recovers the coefficients of Burgers' equation: the viscosity, with a median error of **0.53 %** over 10 repetitions.

**3. But it does not replace classical methods.** To simulate a known problem, a classical solver is faster and more accurate (in this project, even on a modest CPU against a GPU). **Where the PINN wins is the inverse problem**: a classical regression on the same equation fails even with 12 times more data (55 % error in the viscosity).

**4. A single result is not enough.** A PINN's error changes by more than an order of magnitude with the random seed. A study of 70 trainings shows under which conditions the estimate can be trusted (≥ 1000 measurements and ≤ 1 % noise) and under which it cannot (with 250 measurements, one run in ten gives a 26 % error).

**5. The limits have an explanation.** The optimiser matters: going from Adam to Adam + L-BFGS improves the oscillator ×27, and in the cavity the vortex forms almost entirely during L-BFGS. In the cavity, the error comes from the physical singularity at the corners, not from the network: smoothing the lid brings it down ×6. And on the GPU, the same seed gives a different result if the training is the first one in the process, an effect that led to a false conclusion and was investigated until its cause was narrowed down.

Every number comes from logs included in the repository. The data in the inverse problems are synthetic and generated with the same equation the network enforces, so the results are an optimistic bound compared with real data.

## Results

Measured on an RTX 3060 Ti. Where there are several seeds, the **median and range** are given; the medians come from [`resumen_semillas.txt`](comparacion/logs/resumen_semillas.txt).

| Phase | Problem | Result | Reference | Time | Source |
|---|---|---|---|---|---|
| 1 | Damped oscillator (ODE), no data | Relative L2 error **2.3·10⁻⁴** (Adam only: 6.2·10⁻³) | Analytical solution | 22 s (CPU) | [log](comparacion/logs/v2_fase1_cpu.txt) |
| 2 | Forward 1D Burgers (ν = 0.01/π, with a shock), no data | L2 error: median **8.9·10⁻⁴**, range 4.3·10⁻⁴ – 2.2·10⁻³ (5 seeds) | [Raissi et al. (2019)](https://doi.org/10.1016/j.jcp.2018.10.045): 6.7·10⁻⁴ | ~3.5 min per seed | [log](comparacion/logs/v2_fase2_5semillas.txt) |
| 3 | Inverse 1D Burgers: 2000 measurements, 1 % noise | Error in ν: median **0.53 %**, range 0.09 – 2.8 %. In λ₁: median **0.08 %**, max 0.22 % (10 seeds) | [Raissi et al. (2019)](https://doi.org/10.1016/j.jcp.2018.10.045): ν 1.28 %, λ₁ 0.17 % (within the range) | ~3.7 min per seed | [summary](comparacion/logs/robustez_fase3_resumen.txt) |
| 3b | Classical regression vs PINN, 0–5 % noise | PINN: median ν error ≤ 1.8 %. Regression: ≥ 7.3 % even without noise | – | ~45 min | [CSV](results/fase3b_regresion_vs_pinn.csv) |
| 4 | Lid-driven cavity, 2D Navier-Stokes, Re = 100, no data | L2 error **3.4 % in u and 6.2 % in v**; profiles within **≤ 0.009** of Ghia et al. | In-house finite differences; [Ghia et al. (1982)](https://doi.org/10.1016/0021-9991%2882%2990058-4) | ~8 min | [log](comparacion/logs/v2_fase4.txt) |
| 4 (experiment) | Cavity with a **smooth lid** (a different problem, no singular corners) | L2 error 0.58 % in u and 1.0 % in v | Finite differences of the same problem | ~8 min | [log](comparacion/logs/v2_fase4_smooth.txt) |

The project was developed in two versions. What changed from one to the other, what was tried, what worked and what did not is in [`comparacion/COMPARACION.md`](comparacion/COMPARACION.md). The physical and numerical explanation of every script is in [`docs/teoria.md`](docs/teoria.md).

## Walkthrough of the phases

### Phase 1: damped oscillator
The network learns x(t) for a mass on a spring with friction ($\ddot{x} + \mu\dot{x} + kx = 0$) from the equation and the two initial conditions only. It is the "hello world" of PINNs.

**What it teaches: the optimiser matters.** Training with Adam alone for 20,000 iterations, the loss stalls and the final error is 6.2·10⁻³ in 213 s. With 2000 Adam iterations followed by L-BFGS, it drops to **2.3·10⁻⁴ in 22 s**: ×27 more accurate and ×10 faster. The right-hand plot shows it: Adam stays almost flat and, when L-BFGS takes over (dotted line), the loss falls by four orders of magnitude. Adam is good at leaving the random initialisation, but as a first-order method it moves very slowly near the minimum; L-BFGS uses curvature information and converges much faster there. The improvement was checked to come from L-BFGS and not from enforcing the initial conditions in the network: with the conditions as a penalty plus L-BFGS, the error is practically the same, 2.5·10⁻⁴ ([log](comparacion/logs/v2_fase1_soft_cpu.txt)); with them enforced but only 2000 Adam iterations, 0.44 ([log](comparacion/logs/v2_fase1_hard_adamonly.txt)).

![Phase 1](figures/fase1_oscilador.png)

### Phase 2: forward Burgers
Burgers' equation, $u_t + u u_x = \nu u_{xx}$, is the simplest 1D version of the fluid equations: it has non-linear advection and viscosity. With the initial condition $u(x,0) = -\sin(\pi x)$, the fluid converges at x = 0 and forms a **shock**, an almost discontinuous front about 0.003 thick. The network solves it seeing only the initial condition, the boundary conditions and the equation. The error is concentrated precisely at the shock, once it has formed (t > 0.4).

**Is it luck?** A PINN's result depends on the random seed (network initialisation and collocation points), so it was trained with **5 seeds**: the L2 error always stays between 4.3·10⁻⁴ and 2.2·10⁻³ (median 8.9·10⁻⁴), on par with the original paper (6.7·10⁻⁴). The result is robust: it does not depend on a lucky seed ([log](comparacion/logs/v2_fase2_5semillas.txt)).

The figure shows **seed 2, the median of the five** (not the best), retrained on CPU for the figure: error 7.0·10⁻⁴ ([log](comparacion/logs/v2_fase2_semilla2_cpu.txt)); on GPU the same seed gave 8.9·10⁻⁴.

![Phase 2](figures/fase2_burgers.png)

### Phase 3: inverse Burgers, discovering physics from data
Now the equation has unknown coefficients, $u_t + \lambda_1 u u_x = \nu u_{xx}$, and what we have are 2000 measurements of u with 1 % noise (the crosses in the figure). The network fits the data and satisfies the equation at the same time, and the coefficients come out as the only ones that make both possible. It starts from λ₁ = 0 and ν = 0.0025 and converges to the true values (λ₁ = 1, ν = 0.01/π ≈ 0.0032). The figure shows seed 0, the worst of the ten in ν (2.8 %).

![Phase 3](figures/fase3_inverso_n2000_ruido1.png)

**How to read the figure.** The top-left panel shows the velocity field u(x, t) reconstructed by the network, with time on the horizontal axis and position on the vertical one; the colour indicates the direction and magnitude of the velocity (red, towards positive x; blue, towards negative x). At t = 0 the initial condition, $u = -\sin(\pi x)$, can be recognised: the two halves of the domain move towards each other, converge at x = 0 and, around t ≈ 0.35, form the shock, visible as the horizontal boundary where the colour changes abruptly. From then on, viscosity dissipates energy and the velocity decays, so the colours fade. The black crosses are the 2000 noisy measurements, the only information about the solution the network receives: they are scattered and leave large regions without data, which the network fills in by enforcing the equation at the collocation points. The top-right panel shows the absolute error against the exact solution, concentrated along the shock and in the region where it forms (t < 0.35); these are the zones where the viscous term is significant and, therefore, the ones that determine the estimate of ν. The three bottom panels compare the exact and PINN solutions at three instants: shock formation (t = 0.25), the fully developed shock (t = 0.49) and its decay (t = 0.75).

### Phase 3b: why a PINN and not a classical regression?
Burgers' equation is linear in its coefficients ($u_t = -\lambda_1 u u_x + \nu u_{xx}$), so they can also be estimated classically: compute the derivatives of the data and fit by least squares (the idea behind PDE-FIND / SINDy). The comparison favours the classical methods, which use the **full grid** (25,600 points) while the PINN only sees **2000 scattered points**.

Error in λ₁ / ν. The regression is deterministic; for the PINN the median of 3 seeds is given (data in [`results/`](results) and [`resumen_semillas.txt`](comparacion/logs/resumen_semillas.txt)):

| Noise | Finite differences | FD + Savitzky-Golay | PINN | PINN + RAD |
|---|---|---|---|---|
| 0 % | 0.14 % / 38 % | 42 % / 7.3 % | 0.02 % / 0.20 % | 0.02 % / 0.26 % |
| 0.1 % | 2.0 % / 36 % | 42 % / 7.4 % | 0.03 % / 0.37 % | 0.03 % / 1.1 % |
| 1 % | 63 % / 55 % | 48 % / 18 % | 0.05 % / 1.1 % | 0.01 % / 0.45 % |
| 5 % | 93 % / 98 % | 82 % / 80 % | 0.13 % / 1.8 % | 0.11 % / 1.9 % |

![Phase 3b](figures/fase3b_regresion_vs_pinn.png)

(The figure shows the mean of the 3 seeds; the table, the median. With so few seeds they differ, but both lead to the same conclusion.)

**Why the regression fails:**
- Differentiating noisy data amplifies the noise: the error in $u_{xx}$ scales as $\sigma/h^2$.
- Even without noise, the grid does not resolve the shock (thickness ~0.003, smaller than the 0.008 grid spacing), so the derivatives are wrong exactly where viscosity matters.
- Smoothing helps with ν but spoils λ₁, because it flattens the shock.

The PINN fits a smooth function and differentiates it analytically (autograd), without amplifying the noise.

**Caveats:**
- With 3 seeds, the PINN's error in ν varies a lot: between 0.2 % and 2.6 % without noise, and between 1.0 % and 5.3 % with 5 %. The advantage over the regression is clear; the differences between low noise levels are not.
- RAD (residual-based adaptive resampling of the collocation points) does not improve consistently.
- The data come from the same equation the PINN enforces (the "inverse crime"), so this is the most favourable case.

### Phase 4: lid-driven cavity (2D Navier-Stokes)
A square full of fluid whose top lid slides: the classic benchmark of computational fluid dynamics. The network (x, y) → (u, v, p) only sees the boundary conditions (lid with u = 1, no-slip on the other walls) and the steady incompressible Navier-Stokes equations, at Re = 100. It reproduces the main vortex and the velocity profiles of Ghia et al. (1982). The error is concentrated in the top corners, where the velocity is discontinuous, and in the peaks of v, which the PINN slightly underestimates.

![Phase 4](figures/fase4_cavidad.png)

**Animation: the flow predicted by the PINN.** Tracer particles moving with the velocity field of the trained network. The problem is steady, so the field does not change: what moves are the particles, which trace the main vortex and the slow recirculation at the bottom. The colour shows each particle's initial height, so you can see how the vortex mixes the fluid.

![Particles in the PINN flow](figures/fase4_cavidad_particulas.gif)

**Animation: how the PINN learns.** The velocity field predicted by the network during training, next to the loss curve. It starts from a structureless field; during the 3000 Adam iterations only the layer dragged by the lid appears and the loss stalls at ~6·10⁻²; **the vortex forms almost entirely during L-BFGS**, while the loss drops three orders of magnitude. It is the same thing seen in phase 1, now in 2D. (Retrained on CPU to produce the animation: final error 3.6 % in u and 6.4 % in v, versus 3.4 % and 6.2 % for the GPU run in the table.) This is the animation at the top of the page.

**Experiment: smooth lid (`--lid smooth`).** At the top corners, the lid velocity jumps from 1 to 0: a singularity that a smooth network cannot represent. If the lid is replaced by $u = 1 - (2x-1)^{16}$, which vanishes at the corners, the error against the finite-difference solution of that same problem drops from 3.4 % to 0.58 % in u (×5.8) and from 6.2 % to 1.0 % in v, and the v peaks that the PINN underestimated now match the reference. This shows that the discontinuity, not the network, is what limits the PINN in the classic cavity. But **it is a different problem**: its solution differs from the classic one by 8.2 % in u, so it is not an improvement on the previous result ([log](comparacion/logs/v2_fase4_smooth.txt)).

![Phase 4, smooth lid](figures/fase4_cavidad_smooth.png)

## How much can we trust a PINN?

### Robustness of the inverse problem
A single seed says little: with the same data and settings, the error in ν changes by more than an order of magnitude from one seed to another. So phase 3 was repeated with **10 seeds per condition** (70 trainings, ~3.7 min each), varying the noise, the number of measurements N and the collocation. Each training runs in a fresh Python process (see below why).

Error in ν (%), 10 seeds ([summary](comparacion/logs/robustez_fase3_resumen.txt), [data](comparacion/robustez_fase3.json), [log](comparacion/logs/v2_fase3_robustez.txt)):

| Condition | Median | Interquartile range | Min – max | Error in λ₁, max |
|---|---|---|---|---|
| Noise 0 %, N = 2000 | 0.51 | 0.19 – 0.62 | 0.008 – 2.6 | 0.08 % |
| Noise 1 %, N = 2000 | 0.53 | 0.16 – 1.27 | 0.09 – 2.8 | 0.22 % |
| Noise 5 %, N = 2000 | 1.15 | 0.69 – 4.4 | 0.08 – 6.6 | 0.73 % |
| Noise 1 %, N = 1000 | 0.41 | 0.31 – 0.66 | 0.22 – 2.6 | 0.20 % |
| Noise 1 %, N = 500 | 1.27 | 0.59 – 1.76 | 0.10 – 4.1 | 0.46 % |
| Noise 1 %, N = 250 | 2.7 | 0.78 – 6.5 | 0.30 – 26 | 0.31 % |
| Noise 1 %, N = 2000, `--rad` | 0.99 | 0.21 – 1.38 | 0.05 – 3.4 | 0.25 % |

![Robustness of phase 3](figures/fase3_robustez.png)

**Conclusions:**
- **With N ≥ 1000 measurements and noise ≤ 1 %, the error in ν stays between 0.008 % and 2.8 % (median 0.4–0.5 % depending on the condition)**, and the error in λ₁ below 0.22 %. In this regime, going from 0 % to 1 % noise or from 1000 to 2000 measurements does not change the median by more than the spread between seeds.
- Below 1000 measurements or with 5 % noise, the error grows and, above all, spreads out: with N = 250, one seed in ten gives 26 %.
- λ₁ is easier to identify than ν: its median error is 6 to 15 times smaller. It makes physical sense: λ₁ affects the whole domain through advection, while ν only "shows" in the narrow region of the shock.
- **RAD does not help:** paired by seed, it gives a lower error in ν in 5 out of 10 seeds, and the Wilcoxon test cannot tell the two variants apart (p = 0.32). That is why it is off by default.
- The data are synthetic and come from the same equation the PINN enforces (the "inverse crime"): with real data, which carry model errors, the result will be worse.

### A trap along the way: same seed, two results
On the GPU, the same seed gives a different result if the training is not the first one in the Python process: seed 0 gave a 2.83 % error in ν and, run right after it in the same process, 1.34 % ([log](comparacion/logs/v2_fase3_orden_ejecucion.txt)). This effect led to a **false conclusion**: a first 5-seed study, in a single process, suggested that RAD was not reproducible, because seed 0 gave 0.05 % in the study and 2.51 % when rerun on its own. Always started in a fresh process, it gives 2.51 %: what was changing was the execution order, not RAD.

**Investigating the cause ([`comparacion/prueba_determinismo.py`](comparacion/prueba_determinismo.py)).** The first hypothesis was that the GPU used non-deterministic algorithms. The test trains seed 0 twice in a row in the same process, under several conditions:

| Device | Mode | Error in ν: 1st and 2nd run |
|---|---|---|
| CPU | normal | 1.4148 % and 1.4148 % (identical) |
| CPU | deterministic | 1.4148 % and 1.4148 % (identical) |
| RTX 3060 Ti | normal | 2.8260 % and 1.3448 % |
| RTX 3060 Ti | deterministic (`torch.use_deterministic_algorithms`) | **2.8260 % and 1.3448 %** |
| RTX 3060 Ti | freeing GPU memory between runs | 2.8260 % and 1.3448 % |
| RTX 3060 Ti | short warm-up training beforehand | **1.3448 % and 1.3448 %** |

- **The hypothesis is refuted:** deterministic mode gives exactly the same two values as normal mode, and the same ones measured days earlier. The effect is **deterministic and reproducible**, not GPU noise.
- Freeing GPU memory changes nothing, so it is not the memory allocator.
- With a warm-up training beforehand, both runs agree. The odd value is that of the **first, cold run**: during the first training in the process, the GPU initialises some internal state that the seed does not control. Identifying it exactly (the candidate is cuBLAS workspaces) is beyond the scope of this project.

**Practical consequence:** running each training in its own process, or after a warm-up, measures everything under the same conditions. What is not valid is comparing a cold run with a warm one ([results](comparacion/prueba_determinismo.json)).

## When is a PINN worth it? Cost and accuracy against classical methods

Measured with [`comparacion/coste_pinn_vs_clasico.py`](comparacion/coste_pinn_vs_clasico.py) ([output](comparacion/logs/coste_pinn_vs_clasico.txt)). The PINNs were trained on an RTX 3060 Ti; the classical methods were measured on a modest CPU (2 virtual cores in the cloud), so the comparison favours the PINN.

| Problem | Classical method | PINN |
|---|---|---|
| **Cavity, forward** | Finite differences 129 × 129: **268 s** on CPU; within ≤ 0.004 (u) and 0.008 (v) of Ghia | 484 s on GPU; within ≤ 0.009 (u) and 0.007 (v) of Ghia |
| **Burgers, forward** | Exact solution (Cole-Hopf): **18 s** on CPU, zero error | ~207 s on GPU, median L2 error 8.9·10⁻⁴ |
| **Burgers, inverse** (2000 measurements, 1 % noise) | Regression on the equation: < 1 s, but it **fails** even with the full grid (error in ν 55 %, in λ₁ 63 %) | ~215 s on GPU; **error in ν: median 0.53 %** |

- **In forward problems the classical method wins:** it is faster even on a weak CPU against a GPU, and as accurate or more. Moreover, this project's finite-difference solver is explicit and simple; an implicit or multigrid one (like Ghia's) would be much faster.
- **In the inverse problem with scarce, noisy data, the PINN wins:** it gets in a few minutes what the classical regression cannot. The other classical alternative, fitting ν by repeating simulations, would need many full simulations and known initial and boundary conditions, which the phase 3 PINN does not use.
- **Conclusion:** a PINN does not replace a solver for simulation; its place is **combining physics and data** when data are scarce, unknowns are many, or the problem's conditions are not known.

## Reference solutions

The exact solution of Burgers' equation is computed in [`src/burgers_reference.py`](src/burgers_reference.py) with the **Cole-Hopf transformation**, which turns Burgers into the heat equation and gives a closed integral expression. The integrals are evaluated in log space (log-sum-exp) to avoid overflow, because the exponents reach ~50. This way the project does not depend on external data.

For the cavity, [`src/cavity_reference.py`](src/cavity_reference.py) solves the problem with **finite differences** (stream function-vorticity formulation, 129 × 129 grid, pseudo-time marching to steady state). This solution differs by at most 0.004 (u) and 0.008 (v) from the tables of Ghia et al. (1982), which are also included in the code ([check](comparacion/logs/referencia_cavidad_vs_ghia.txt)).

## How to reproduce

```powershell
python -m venv .venv
.venv\Scripts\activate          # on Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
# With an NVIDIA GPU, install PyTorch with CUDA following https://pytorch.org/get-started/locally/

python fase1_oscilador.py
python fase2_burgers.py
python fase3_burgers_inverso.py --noise 0.01    # also try --noise 0 or --n-data 500
python fase3b_regresion_vs_pinn.py              # classical regression vs PINN; --plot-only redraws the figure
python fase4_cavidad.py                         # classic cavity; --lid smooth for the experiment; --load reuses the network
python animaciones_fase4.py --modo particulas   # GIF of particles in the PINN flow (uses the saved network, <1 min)
python animaciones_fase4.py --modo aprendizaje  # GIF of how the PINN learns (retrains, ~8 min on GPU)
```

Each phase trains with **3 seeds** by default (`--seeds 0 1 2`) and prints the mean and standard deviation of each metric. Only the first seed saves the figure and the network. For a quick run, use `--seeds 0`.

Figures are saved in `figures/` and networks in `data/`, with absolute paths: it does not matter which folder you run the script from. The code uses the GPU automatically if available; `PINN_DEVICE=cpu` disables it (in phase 1 the CPU is faster).

Each technique can be switched on or off for comparison. By default the simplest, most reproducible variant that does not worsen the result is used; what each one gave is in [`COMPARACION.md`](comparacion/COMPARACION.md). Variants save their figure and network with their own suffix, so they do not overwrite the default ones.

| Script | Options |
|---|---|
| `fase1_oscilador.py` | `--soft` (initial conditions as a penalty), `--lbfgs-iters 0` (Adam only) |
| `fase2_burgers.py` | `--rad` (adaptive resampling of collocation points), `--hard` (exact IC/BC built into the network); off by default |
| `fase3_burgers_inverso.py` | `--rad`, `--adaptive` (off by default) |
| `fase3b_regresion_vs_pinn.py` | `--noise`, `--seeds`, `--rad` (results in separate `_rad` files), `--plot-only` |
| `fase4_cavidad.py` | `--lid smooth` (smooth lid, experiment); optional `--rad`, `--adaptive`, `--psi` (stream function); `--tag` |
| `animaciones_fase4.py` | `--modo particulas` (uses the saved network) or `--modo aprendizaje` (retrains saving snapshots); `--lid smooth`, `--particulas`, `--frames`, `--cada` |
| `comparacion/prueba_determinismo.py` | `--modos normal determinista limpiar calentar limpiar_cublas`; with `PINN_DEVICE=cpu`, CPU control |
| `comparacion/coste_pinn_vs_clasico.py` | times the classical methods and compares them with the PINN times and errors (no training) |
| `comparacion/estudio_fase3.py` | variants of the inverse problem with several seeds |
| `comparacion/robustez_fase3.py` | robustness study of phase 3 (noise, N and RAD, 10 seeds, one process per run); `--plot-only` redraws figure and summary |
| `comparacion/resumen_semillas.py` | median and range across seeds of the saved results (no training) |

## Structure

```
├── fase1_oscilador.py          # 2nd-order ODE, compared with the analytical solution
├── fase2_burgers.py            # forward Burgers
├── fase3_burgers_inverso.py    # inverse Burgers: discovering λ₁ and ν
├── fase3b_regresion_vs_pinn.py # inverse Burgers: classical regression (PDE-FIND) vs PINN
├── fase4_cavidad.py            # lid-driven cavity (2D Navier-Stokes)
├── animaciones_fase4.py        # cavity GIFs: particles in the flow and the PINN learning
├── docs/teoria.md              # physical and numerical explanation of every script (Spanish)
├── src/
│   ├── pinn.py                 # MLP, autograd, RAD, adaptive weights, Adam + L-BFGS, checkpoints
│   ├── burgers.py              # Burgers residual, network with exact IC/BC, prediction and figure (phases 2 and 3)
│   ├── burgers_reference.py    # exact solution (Cole-Hopf)
│   └── cavity_reference.py     # finite differences (sharp or smooth lid) + Ghia et al. (1982) data
├── comparacion/                # version history, studies (robustness, determinism, cost) and logs
├── results/                    # phase 3b CSVs
└── figures/                    # figures and animations
```

## Technical details

- **Network:** multi-layer perceptron (MLP) with tanh activation, 8 hidden layers of 20 neurons (Burgers) or 5 of 50 (cavity), Xavier initialisation and inputs normalised to [-1, 1].
- **Training:** Adam (2000–3000 iterations) to approach the solution, followed by full-batch L-BFGS with a Wolfe line search to refine it, in every phase.
- **Collocation:** 10,000 uniform random points in the domain (8000 in the cavity).
- **Inverse:** ν is parametrised as exp(log ν) so it is always positive, and it is optimised together with the network weights.
- **Exact conditions:** in phase 1, x(t) = 1 + (1 − e^{−(t/τ)²}) N(t); with `--hard` in phase 2, u = −sin(πx) + t(1 − x²) N(x, t) (off by default: it gave a larger error).
- **RAD (optional in phases 2, 3 and 4):** every 1000 Adam iterations, and right before L-BFGS, the collocation points are resampled with probability proportional to |residual| plus a uniform part (Wu et al., 2023). It did not improve consistently in any phase.
- **Adaptive weights (optional):** every 100 Adam iterations, each loss term gets a weight inversely proportional to the norm of its gradient (Wang et al., 2021, 2023). During L-BFGS the weights are frozen.
- **Smooth lid (experiment with `--lid smooth`):** u_lid = 1 − (2x − 1)¹⁶, which removes the corner singularity; the finite-difference reference is computed for the same problem.

## Next steps

- [ ] Robustness with other true values of ν and with data that do not come from the same equation.
- [ ] Cavity: more collocation points near the corners and longer training.
- [ ] 2D inverse problem: estimate the Reynolds number from noisy velocity measurements.

## References

M. Raissi, P. Perdikaris, G. E. Karniadakis. *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations.* Journal of Computational Physics 378 (2019) 686–707. [doi:10.1016/j.jcp.2018.10.045](https://doi.org/10.1016/j.jcp.2018.10.045)

U. Ghia, K. N. Ghia, C. T. Shin. *High-Re solutions for incompressible flow using the Navier-Stokes equations and a multigrid method.* Journal of Computational Physics 48 (1982) 387–411. [doi:10.1016/0021-9991(82)90058-4](https://doi.org/10.1016/0021-9991%2882%2990058-4)

---
Author: Iñigo De La Ossa — Engineering Physics, Mondragon Unibertsitatea.
