# PID, Mamdani or TSK for quadrotor altitude control: code and data

> **Português (pt-BR).** Este repositório traz o código, as configurações e os resultados por execução do artigo
> "PID, Mamdani ou TSK? Um benchmark com ajuste de orçamento igual para o controle de altitude de quadrirrotores".
> O restante deste arquivo está em inglês; a tabela abaixo liga os nomes usados no artigo às pastas.

This repository holds what a reader needs to check the numbers of the paper: the simulated plant, the three
controllers (a PID baseline, a Mamdani PD+I and a first-order TSK PD+I), the tuning code, the frozen parameter
sets, the two scenario sets and the per-run results of the final test. Everything is simulation: a
one-dimensional model of a quadrotor's vertical channel, with gusts, mass changes, a payload release,
measurement delay and noise.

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

## Install

Python 3.12 and the pinned packages:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

All commands below run from the repository root.

## Check the code

```bash
.venv/bin/python -m pytest -q
```

The tests cover the plant (hover equilibrium, free fall, the thrust lag, the integrator's order), the metrics
on systems with known step responses, the fuzzy surfaces (zero at the origin, odd symmetry, the TSK equal to
the Mamdani at the cores), the scenario sets (nothing shared between tuning and test), the frozen sets, a
few test runs compared with the stored table, and the statistics rebuilt from the stored run tables.

## Reproduce the final test

```bash
.venv/bin/python -m scripts.run_test --out outputs/test_rerun --compare
```

This runs the 15 frozen parameter sets (3 controllers x 5 restarts) on the 300 test scenarios, 4,500 runs on
one set of gust, noise and reference arrays, and writes `outputs/test_rerun/test_metrics.csv`. With
`--compare` it says whether that file is byte for byte `results/test_metrics.csv`. Identical bytes need the
pinned package versions; another NumPy build can differ in the last digits.

## Recompute the statistics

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

## Check the frozen parameter sets

```bash
.venv/bin/python -m scripts.check_frozen
```

This scores each frozen set on the tuning set with the tuning's own cost and compares the value with the one
the set's file holds from its tuning run.

## Re-run the tuning (several CPU hours)

```bash
.venv/bin/python -m scripts.tune --cores 8
.venv/bin/python -m scripts.freeze --out outputs/frozen_rerun
.venv/bin/python -m scripts.check_frozen --against outputs/frozen_rerun
```

Every controller gets the same method (CMA-ES through `pycma`'s ask/tell interface), the same cost, the same
budget (2,016 counted evaluations per restart, 5 restarts with seeds 9001 to 9005) and the same tuning set.
The tuning was not re-run from this repository. The last command says how many of the re-run's sets have
bit for bit the parameters of `configs/frozen/`.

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
