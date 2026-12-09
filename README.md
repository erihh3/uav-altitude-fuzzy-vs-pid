<h1 align="center">PID, Mamdani or TSK for quadrotor altitude control</h1>

<p align="center">
  <b>An equal-budget tuning benchmark of a PID and two fuzzy PD+I controllers</b><br>
  <i>Same loop, same optimiser, same cost, same budget: 4,500 paired simulation runs on held-out scenarios.</i>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.12-blue">
  <img alt="Code licence" src="https://img.shields.io/badge/code-MIT-lightgrey">
  <img alt="Data licence" src="https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey">
  <img alt="Runs" src="https://img.shields.io/badge/paired%20runs-4500-informational">
  <img alt="Failures" src="https://img.shields.io/badge/failed%20runs-0-success">
  <img alt="Scope" src="https://img.shields.io/badge/scope-simulation-orange">
</p>

> **Português (pt-BR).** Este repositório traz o código, as configurações e os resultados por execução do artigo
> "PID, Mamdani ou TSK? Um benchmark com ajuste de orçamento igual para o controle de altitude de quadrirrotores".
> O restante deste arquivo está em inglês; a tabela [Where things are](#where-things-are) liga os nomes usados no
> artigo às pastas.

---

## In one paragraph

Many comparisons of fuzzy and classical altitude controllers tune the fuzzy one with care and the classical one
by hand, or don't say how the classical one was tuned. This study gives a **PID** (filtered derivative,
clamping anti-windup, hover feedforward), a **Mamdani PD+I** (25 rules, min–max, centroid) and a
**first-order TSK PD+I** (25 rules, weighted average) the **same tuning procedure**: CMA-ES, the same cost,
2,016 evaluations per restart, 5 restarts, the same 24 tuning scenarios. The frozen controllers are then
compared in paired runs on **300 held-out scenarios** with new seeds, kept apart from the tuning set.
Everything here is simulation of a quadrotor's vertical channel, with gusts, mass changes, a payload release,
80 ms measurement delay and sensor noise.

**Result:** no run failed, and each fuzzy controller reached an ITAE slightly lower than the PID's, within the
±5% equivalence band. For this task, in simulation, the two fuzzy PD+I controllers performed comparably to
the PID.

---

## The loop

All three controllers sit in the same loop; only the controller block changes.

```mermaid
flowchart LR
    R["reference steps"] --> RM["reference model<br/>3rd order"]
    RM -- "r(t)" --> E(("Σ"))
    E -- "error e" --> C["controller<br/>PID · Mamdani · TSK<br/>100 Hz, zero-order hold"]
    FF["weight feedforward<br/>m₀·g · starting mass · told payload release"] --> S(("Σ"))
    C --> S
    S --> SAT["saturation<br/>0 … 36.8 N"]
    SAT -- "thrust command T_c" --> A["thrust lag<br/>τ = 50 ms"]
    A -- "thrust T" --> P["vertical dynamics<br/>m(t)·z̈ = T − m(t)·g + F_gust"]
    G["gusts · mass change<br/>payload release"] --> P
    P -- "altitude z" --> M["sensor<br/>80 ms delay + noise"]
    M -- "measured z" --> E
```

The plant is integrated with fixed-step RK4 at 1 ms. The reference model and the feedforward terms
(`configs/feedforward.yaml`) are the same for the three controllers and are not tuned. The fuzzy membership
functions, rules and operators are fixed in `configs/controllers/`; only gains and filter constants are tuned.

---

## Results

### Primary endpoint: ITAE ratio against the PID

The geometric mean, over the 300 paired held-out runs, of the event-relative ITAE of each fuzzy controller
divided by the PID's. Below 1 means lower error than the PID. The band of practical equivalence is ±5%.

| Contrast | ITAE ratio | 97.5% CI (paired bootstrap) | Runs where the fuzzy one is lower | Failed runs | Decision |
|---|:---:|:---:|:---:|:---:|---|
| **Mamdani / PID** | **0.962** | [0.960, 0.964] | 95.3% | 0 / 300 | lower, within ±5% |
| **TSK / PID** | **0.995** | [0.995, 0.995] | 98.7% | 0 / 300 | lower, within ±5% |
| TSK / Mamdani | 1.035 | upper bound 1.036 (one-sided 95%) | — | — | TSK not more than 5% worse |

### Per scenario cell

Each cell holds 50 seeds; all cells have the same gust level, 80 ms delay and 1.5 cm noise.

| Cell | Mass | Reference | Mamdani / PID | TSK / PID |
|---|---|---|:---:|:---:|
| `F-L/R_E1` | light, 1.08 kg | two steps, profile 1 | 0.947 | 0.995 |
| `F-L/R_E2` | light, 1.08 kg | two steps, profile 2 | 0.945 | 0.995 |
| `F-H/R_E1` | heavy, 1.62 kg | two steps, profile 1 | 0.981 | 0.994 |
| `F-H/R_E2` | heavy, 1.62 kg | two steps, profile 2 | 0.982 | 0.993 |
| `F-D/R_E1` | 1.62 → 1.08 kg payload release at 15 s | two steps, profile 1 | 0.958 | 0.996 |
| `F-D/R_E2` | 1.62 → 1.08 kg payload release at 15 s | two steps, profile 2 | 0.958 | 0.996 |

```mermaid
xychart-beta
    title "ITAE ratio against the PID, per cell (below 1 = lower error)"
    x-axis ["F-L/R_E1", "F-L/R_E2", "F-H/R_E1", "F-H/R_E2", "F-D/R_E1", "F-D/R_E2"]
    y-axis "ratio" 0.93 --> 1.0
    line [0.947, 0.945, 0.981, 0.982, 0.958, 0.958]
    line [0.995, 0.995, 0.994, 0.993, 0.996, 0.996]
```

<sub>Upper line: TSK / PID. Lower line: Mamdani / PID. All 95% intervals per cell lie below 1; see
`results/stats/contrasts.csv`.</sub>

The ordering does not hang on one lucky tuning run: across all 25 pairings of the 5 restarts of each arm, every
Mamdani/PID ratio lies in [0.960, 0.962] and every TSK/PID ratio in [0.993, 0.996] (`results/stats/cross.csv`).

### Inference cost on embedded hardware

Per-call controller time on a Raspberry Pi Compute Module 5 (Python 3.12, NumPy), 12 runs of 2,400 calls each
at 100 Hz. This shows timing on an embedded board, not flight behaviour.

| Controller | Median | 99th percentile | Max | Missed 10 ms periods |
|---|:---:|:---:|:---:|:---:|
| PID | 63 µs | 86 µs | 150 µs | 0 / 28,800 |
| TSK | 257 µs | 325 µs | 440 µs | 0 / 28,800 |
| Mamdani | 380 µs | 459 µs | 639 µs | 0 / 28,800 |

<sub>Source: `results/board_timing.csv`. See [What is not here](#what-is-not-here) for which parameter sets
were timed.</sub>

---

## Getting started

**1 — Install** (Python 3.12 and the pinned packages):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

All commands below run from the repository root.

**2 — Check the code:**

```bash
.venv/bin/python -m pytest -q
```

The tests cover the plant (hover equilibrium, free fall, the thrust lag, the integrator's order), the metrics
on systems with known step responses, the fuzzy surfaces (zero at the origin, odd symmetry, the TSK equal to
the Mamdani at the cores), the scenario sets (nothing shared between tuning and test), the frozen sets, a
few test runs compared with the stored table, and the statistics rebuilt from the stored run tables.

**3 — Reproduce the final test** (4,500 runs):

```bash
.venv/bin/python -m scripts.run_test --out outputs/test_rerun --compare
```

This runs the 15 frozen parameter sets (3 controllers x 5 restarts) on the 300 test scenarios, 4,500 runs on
one set of gust, noise and reference arrays, and writes `outputs/test_rerun/test_metrics.csv`. With
`--compare` it says whether that file is byte for byte `results/test_metrics.csv`. Identical bytes need the
pinned package versions; another NumPy build can differ in the last digits.

**4 — Recompute the statistics:**

```bash
.venv/bin/python -m scripts.stats --out outputs/stats_rerun --compare
```

This reads `results/test_metrics.csv` and writes the ratio table (`contrasts.csv`: the geometric-mean ratio of
event-relative ITAE, pooled and per cell, with stratified paired-bootstrap intervals), the failure counts, the
secondary quantities, the restart table, the restart cross-ratios and `summary.json` with the verdicts of the
decision rule. With `--compare` each table is compared byte for byte with the one under `results/stats/`.
The paper's result tables and its per-cell figure take their numbers from these files; the response figure
plots `results/test_example.csv`. Pass `--table outputs/test_rerun/test_metrics.csv` to use a re-run instead.

The paper also quotes two ratios from a first test, made before the tuning was revised. Its controllers are
not in this repository; its per-run rows are, and the same code recomputes the ratios from them:

```bash
.venv/bin/python -m scripts.stats --ratios-only --table results/first_test_metrics.csv --out outputs/first_test_rerun --compare
```

**5 — Check the frozen parameter sets:**

```bash
.venv/bin/python -m scripts.check_frozen
```

This scores each frozen set on the tuning set with the tuning's own cost and compares the value with the one
the set's file holds from its tuning run.

**6 — Re-run the tuning** (several CPU hours):

```bash
.venv/bin/python -m scripts.tune --cores 8
.venv/bin/python -m scripts.freeze --out outputs/frozen_rerun
.venv/bin/python -m scripts.check_frozen --against outputs/frozen_rerun
```

Every controller gets the same method (CMA-ES through `pycma`'s ask/tell interface), the same cost, the same
budget (2,016 counted evaluations per restart, 5 restarts with seeds 9001 to 9005) and the same tuning set.
The tuning was not re-run from this repository. The last command says how many of the re-run's sets have
bit for bit the parameters of `configs/frozen/`.

### Command reference

| Command | What it does |
|---|---|
| `python -m pytest -q` | unit and reproduction tests |
| `python -m scripts.run_test` | runs the frozen sets on the 300 test scenarios |
| `python -m scripts.stats` | ratios, bootstrap intervals, failures, secondary quantities, verdicts |
| `python -m scripts.check_frozen` | re-scores each frozen set on the tuning set |
| `python -m scripts.tune` | CMA-ES tuning of all three controllers |
| `python -m scripts.freeze` | picks and writes the frozen sets from a tuning run |
| `python -m scripts.derive_tsk_consequents` | derives the TSK consequents from the Mamdani's core outputs |

---

## Where things are

| In the paper (pt-BR) | Here |
|---|---|
| planta (modelo reduzido do canal vertical) | `configs/plant.yaml`, `src/plant/` |
| malha comum aos três controladores | `configs/loop.yaml`, `src/sim/loop.py`, `src/sim/run.py` |
| controlador PID | `configs/controllers/pid.yaml`, `src/controllers/baselines/pid.py` |
| controladores Mamdani e TSK (funções de pertinência, regras, operadores) | `configs/controllers/mamdani_pdi.yaml`, `configs/controllers/tsk_pdi.yaml`, `src/controllers/fuzzy/` |
| consequentes do TSK derivados do Mamdani | `scripts/derive_tsk_consequents.py` |
| conjunto de ajuste (24 cenários) | `configs/scenarios/tuning_set.yaml` |
| conjunto de teste (300 cenários, 6 células de 50) | `configs/scenarios/test_set.yaml` |
| custo do ajuste, orçamento, reinícios, termo de margem de fase | `configs/tuning.yaml`, `src/tuning/`, `src/evaluation/margins.py` |
| conjuntos de parâmetros congelados e representantes | `configs/frozen/` |
| modelo de referência e ações antecipativas de peso | `configs/feedforward.yaml`, `src/sim/feedforward.py`, `configs/scenarios/payload_told.yaml` |
| ITAE relativo a eventos e demais grandezas | `src/evaluation/metrics.py` |
| execuções do teste final (4.500 linhas) | `results/test_metrics.csv` |
| execução de exemplo (figura de resposta) | `results/test_example.csv` |
| razões de ITAE, intervalos e veredictos | `scripts/stats.py`, `results/stats/contrasts.csv` |
| grandezas secundárias e falhas | `results/stats/secondary.csv`, `results/stats/failures.csv` |
| primeiro teste (as duas razões citadas) | `results/first_test_metrics.csv`, `results/first_test_stats/contrasts.csv` |
| custo de inferência na placa | `results/board_timing.csv` |

## What is not here

- The tuning histories (every candidate of every restart). Re-running the tuning produces them.
- Trajectories other than the one example run. `scripts/run_test.py` recomputes any of them.
- The study's internal record: plans, the dated log and earlier exploratory rounds. The paper's section on the
  order of events says what was decided before and after results were seen.
- The paper's source, and the scripts that format its tables and draw its figures.
- The code that timed the controllers on the board. `results/board_timing.csv` holds the measured times per
  call. As the paper says, the parameter sets that were timed are the representatives of the second tuning
  (the same structure as the reported ones, other gains), which are not in this repository either.

## Hashes

`SHA256SUMS` at the root lists every file of this repository. `configs/scenarios/SHA256SUMS` and
`configs/frozen/SHA256SUMS` list the scenario sets and the frozen parameter sets; the code refuses a file whose
hash differs. The configuration files here are clean-text editions of the files the study ran with: the same
values with comments rewritten, so their hashes are those of these editions. That the values are the same is
shown by the run above, which reproduces the stored table.

## Licence

Code (`src/`, `scripts/`, `tests/`): MIT, see `LICENSE`. Configurations, results and documentation: CC BY 4.0,
see `LICENSE-DATA`.
