# HERON: Hydrologic Evolving Reservoir Operator Network

A mass-conserving reservoir-network rainfall–runoff model whose storage→flux laws are small monotone neural networks, fitted end to end to outlet discharge with hand-derived (analytic) gradients, and grown one storage or connection at a time until validation skill stops improving.

This repository was split out of [HydroPINN](https://github.com/behzadshakouri/HydroPINN) (`proposals/reservoir-net-pinn/` and `preprints/neural-flux-laws/`) with its commit history kept. The Sligo Creek split and the comparison rows refer to the HydroPINN one-hour benchmark.

## Contents

| Path | What it is |
|---|---|
| `latex/methodology.tex`, `latex/methodology.pdf` | Formulation, the implicit scheme, forward-sensitivity and adjoint gradients, growth procedure, synthetic results |
| `code/resnet/model.py` | The model: network structure, monotone flux networks, implicit step (backward Euler + safeguarded Newton; an explicit step is kept for the comparison only), substeps, adjoint and forward-sensitivity gradients |
| `code/resnet/synthetic.py` | Known two-storage "true" watershed and data generator |
| `code/resnet/growth.py` | L-BFGS fitting, candidate expansions, warm starts, evaluation |
| `code/test_gradients.py` | Adjoint vs forward sensitivity vs central finite differences |
| `code/scheme_demo.py` | Forward discretisation error of the implicit step with the true laws (also computes the explicit step for reference; only implicit rows are reported) |
| `code/run_synthetic.py` | The growth experiment (always implicit; `--compare-explicit` adds the reference explicit refit) |
| `code/make_figures.py` | Figures and `latex/results_section.tex` from the results |
| `code/resnet/core.c` | Compiled forward and adjoint loops (same results as the pure-Python path, about 12× faster) |
| `code/sligo_data.py`, `code/sligo_dataset.py` | Hourly basin-mean AORC rain, gridMET ETo and USGS 01650800 discharge; HydroPINN 2015–16 / 2017 / 2018 split |
| `code/sligo_figures.py` | Sligo Creek figures and `latex/sligo_section.tex` |
| `data/sligo_hourly.npz` | Hourly Sligo Creek arrays used in the application |
| `code/resnet/store.py` | Saves and loads fitted models as plain JSON (`models.json`: structure edge lists and parameter vectors) |
| `code/hybrid_compare.py`, `code/structure_weight.py` | Blended $Q$ / $\log Q$ objective: comparison of growth runs at several weights, and each selected structure refitted at each weight |
| `preprint/` | arXiv paper on the flux-law mathematics (see `preprint/README.md`) |
| `results/seeds_queue.sh` | Multi-seed structure-stability runs on Sligo (4 weights × seeds 1–3) into `results/seeds/` |
| `results/` | JSON results (`results.json`), fitted models (`models.json`) and logs; `results/sligo_logq_rerun/` is a reviewer's rerun of the log-Q growth command, which selected a different structure |

## Requirements

Python 3 with numpy, scipy and matplotlib. No autodiff library is used. pdflatex for the document.

## Reproduce

```bash
cd code
gcc -O3 -shared -fPIC -o resnet/libcore.so resnet/core.c -lm   # optional; without it the pure-Python loops are used
python3 test_gradients.py ../results/gradcheck.json
python3 scheme_demo.py ../results/scheme_demo.json
OMP_NUM_THREADS=1 python3 run_synthetic.py ../results/synthetic_sub4 --substeps 4
OMP_NUM_THREADS=1 python3 run_synthetic.py ../results/synthetic   # 1-day step
python3 make_figures.py ../results ../latex synthetic_sub4
python3 sligo_data.py "<Sligo Creek OHQ model folder>" ../data/sligo_hourly.npz
OMP_NUM_THREADS=1 python3 run_synthetic.py ../results/sligo --data ../data/sligo_hourly.npz --s-ref 50 --q-ref 0.5 --starts 6
OMP_NUM_THREADS=1 python3 run_synthetic.py ../results/sligo_logq --data ../data/sligo_hourly.npz --s-ref 50 --q-ref 0.5 --starts 6 --objective lognse
for w in 0.3 0.7; do OMP_NUM_THREADS=1 python3 run_synthetic.py ../results/sligo_hyb$w --data ../data/sligo_hourly.npz --s-ref 50 --q-ref 0.5 --starts 6 --objective hybrid --log-weight $w; done
OMP_NUM_THREADS=1 python3 structure_weight.py ../data/sligo_hourly.npz ../results/structure_weight.json S2q:../results/sligo S2log:../results/sligo_logq S3:../results/sligo_hyb0.7 S4:../results/sligo_hyb0.3
python3 sligo_figures.py ../results/sligo_logq ../data/sligo_hourly.npz ../latex ../results/sligo
python3 hybrid_compare.py ../data/sligo_hourly.npz ../latex 0:../results/sligo 0.3:../results/sligo_hyb0.3 0.7:../results/sligo_hyb0.7 1:../results/sligo_logq --sw ../results/structure_weight.json
cd ../latex && pdflatex methodology.tex && pdflatex methodology.tex
```

The growth runs use a process pool (one fit per core); each takes roughly 20–60 minutes on a 32-core machine.

## Water ages and tracers (HERON-SAS, in progress)

An extension for a separate paper: every reservoir carries age-ranked storage, and every flux draws its water ages through its own storage selection (SAS) function, a monotone network $\Omega_e(u) = g(u)/g(1)$ built from the same units as the flux laws. Stream $\delta^{18}$O (carried by every flux) and chloride (left behind by ET) follow. Ages are one-way coupled to the flow: the flow model is unchanged. The age step is implicit (one safeguarded Newton solve per age bin), and the SAS parameters get exact gradients from a hand-derived discrete adjoint. Each reservoir can also hold passive storage $W_0$ (a mixing volume that no flux law sees; the ages run on $S + W_0$), and partition factors $\kappa$ (the share of a tracer a flux carries) can be fitted; the adjoint returns their gradients and $\partial L/\partial S$. SAS functions are fixed in time in this version, and internal edges must run from lower to higher index.

| Path | What it is |
|---|---|
| `code/sas/core_sas.c` | Forward age and tracer step and its adjoint (compiled on first import) |
| `code/sas/ages.py` | `AgeModel`: SAS families (learned, power law, uniform), tracer loss |
| `code/sas/truth.py` | Synthetic truth with known power-law SAS per flux, 6 h steps and age bins |
| `code/test_sas.py` | Water and solute mass balance, adjoint vs finite differences |
| `code/test_sas_passive.py` | Gradients for passive storage $W_0$ and partition factors $\kappa$ vs finite differences |
| `code/run_sas_e1.py`, `code/sas_e1_figures.py` | E1: flow known, SAS functions learned from both tracers |
| `code/run_sas_e1b.py` | E1b: as E1, with passive storage and a partial chloride partition for ET in the truth; recovers $W_0$ and $\kappa$ |
| `results/sas_gradcheck.json`, `results/sas_e1/`, `results/sas_e1b/` | Their outputs (logs in `results/sas_e1_log.txt`, `results/sas_e1b_log.txt`) |
| `notes/heron_sas_formulation.md` | Formulation note: age-ranked balance, learned SAS, implicit step, adjoint, synthetic test plan, public datasets |

```bash
cd code
python3 test_sas.py ../results/sas_gradcheck.json
OMP_NUM_THREADS=1 python3 run_sas_e1.py ../results/sas_e1 --starts 4 --procs 4
python3 sas_e1_figures.py ../results/sas_e1 ../results/sas_e1
```

## Related work

The closest published work is the Mass-Conserving Perceptron of Wang and Gupta, which also builds
catchment models from mass-conserving units with learned (gated) fluxes:

- Wang, Y., and Gupta, H. V. (2024). A Mass-Conserving-Perceptron for machine-learning-based modeling of geoscientific systems. *Water Resources Research*, 60. https://doi.org/10.1029/2023WR036461
- Wang, Y., and Gupta, H. V. (2024). Towards interpretable physical-conceptual catchment-scale hydrological modeling using the Mass-Conserving-Perceptron. *Water Resources Research*, 60. https://doi.org/10.1029/2024WR037224
- Wang, Y., and Gupta, H. V. (2025). Using machine learning to discover parsimonious and physically-interpretable representations of catchment-scale rainfall-runoff dynamics. *Water Resources Research*, 61. https://doi.org/10.1029/2025WR040178


## License

MIT (see `LICENSE`).
