# HERON: Hydrologic Evolving Reservoir Operator Network

A mass-conserving reservoir-network rainfall–runoff model whose storage→flux laws are small monotone neural networks, fitted end to end to outlet discharge with hand-derived (analytic) gradients, and grown one storage or connection at a time until the fit to the validation data stops improving.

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

## Reproducing the AWR paper

This section reproduces the tables and figures of Shakouri and Massoudieh, "HERON: growing watershed models
from data by stepwise structure selection of mass-conserving reservoir networks with neural storage–flux laws"
(*Advances in Water Resources*, submitted). Every fitted model, growth path and score used in the paper is
already in `results/` and `contrast/results/`, so the tables and figures can be redrawn from the saved
results in a few seconds; the growth runs are listed for completeness (each takes several hours on a
multi-core machine).

The tracer work in `code/sas/` and the `run_sas_*`, `sas_*`, `lpm_real.py`, `aic_real.py`,
`cl_budget_real.py`, `synth_lhf.py` and `synth_benchmarks.py` scripts belong to a separate study and are
not part of this paper.

**Input data** (already in the repository)

| File | Watershed | USGS gauge |
|---|---|---|
| `data/sligo_hourly.npz` | Sligo Creek, MD (urban) | 01650800 |
| `contrast/data/usgs01591400_hourly.npz`, `contrast/data/basin_01591400.geojson` | Cattail Creek, MD (rural) | 01591400 |
| `contrast/data/usgs11481200_hourly.npz`, `contrast/data/basin_11481200.geojson` | Little River, CA (forested) | 11481200 |

Each `.npz` file holds hourly `time` (Unix seconds, UTC), basin-mean rainfall `P`, PET and observed discharge
`Q` (all in mm/h) for October 2012 to September 2018, and the drainage area `area_km2`. They were built with
`code/sligo_data.py` (Sligo Creek) and `contrast/code/fetch_basin.py SITE OUTDIR` (the other two) from:

- Rainfall: NOAA Analysis of Record for Calibration (AORC) v1.1, 1 km, hourly. Fall, G., Kitzmiller, D.,
  Pavlovic, S., Zhang, Z., et al. (2023). The Office of Water Prediction's Analysis of Record for Calibration,
  version 1.1: Dataset description and precipitation evaluation. *JAWRA*, 59(6), 1246–1272.
  https://doi.org/10.1111/1752-1688.13143
- PET: gridMET daily ASCE grass reference evapotranspiration, spread evenly over the 24 hours of each day.
  Abatzoglou, J. T. (2013). Development of gridded surface meteorological data for ecological applications
  and modelling. *International Journal of Climatology*, 33(1), 121–131. https://doi.org/10.1002/joc.3413
- Discharge: hourly means of USGS instantaneous values, and watershed boundaries from the USGS Network-Linked
  Data Index. U.S. Geological Survey, National Water Information System (USGS Water Data for the Nation).
  https://doi.org/10.5066/F7P55KJN

AORC, gridMET and USGS data are public.

**Software used for the paper**: Python 3.12.3, numpy 1.26.4, scipy 1.11.4, matplotlib 3.6.3, gcc 13.3.0
(Ubuntu 24.04). No automatic-differentiation library is used.

**Tables and figures from the saved results** (run from the repository root)

```bash
gcc -O3 -shared -fPIC -o code/resnet/libcore.so code/resnet/core.c -lm   # optional, ~12x faster
python3 code/figures/basin_table.py          # Table 3 (watersheds)
python3 code/score_runs.py                   # Tables 5 and 10 and the selected models in Table 6 (all scores, test year 2018)
python3 code/figures/make_paper_figures.py   # Figs. 1, 4, 5, 6 -> figures/*.pdf (prints the numbers quoted in the text)
python3 code/figures/make_growth_paths.py    # Fig. 2 -> figures/growth_paths.pdf
```

Table 1 lists the growth moves. Table 2 (synthetic growth) is the `history` of
`results/synthetic_sub4/results.json`. Fig. 3 (selected structures) is drawn in the LaTeX source from the
`final` structures in the `results.json` files below. The single-reservoir columns of Table 6 are the first
entry of each run's `history`. Table 4 (Sligo Creek growth path) is the `history` of `results/twoway/sligo_w1/results.json`.
Table 7 (extra complexity) is `results/sligo_logq/complexity_check.json`, Table 8 (seeds) is
`results/seeds/`, and Table 9 (structures refitted at each weight) is `results/structure_weight.json`.

**Growth runs behind the paper** (from `code/` unless noted; add `--procs N` to set the number of
processes)

```bash
cd code
export OMP_NUM_THREADS=1
# Synthetic watershed (Table 2, Fig. 1) and the capillary-rise test (Section 5.6)
python3 run_synthetic.py ../results/synthetic_sub4 --substeps 4
python3 run_synthetic.py ../results/backedge/synthetic_rise0   --substeps 4 --back-edges --rise 0
python3 run_synthetic.py ../results/backedge/synthetic_rise0.5 --substeps 4 --back-edges --rise 0.5
# Sligo Creek, moves (a)-(e): the selected model (w = 1) and w = 0
python3 run_synthetic.py ../results/twoway/sligo_w1 --data ../data/sligo_hourly.npz --s-ref 50 --q-ref 0.5 --starts 6 --objective lognse --back-edges --two-way-links
python3 run_synthetic.py ../results/twoway/sligo_w0 --data ../data/sligo_hourly.npz --s-ref 50 --q-ref 0.5 --starts 6 --objective nse    --back-edges --two-way-links
# Sligo Creek, moves (a)-(c) and (a)-(d)
python3 run_synthetic.py ../results/sligo_logq          --data ../data/sligo_hourly.npz --s-ref 50 --q-ref 0.5 --starts 6 --objective lognse
python3 run_synthetic.py ../results/backedge/sligo_logq --data ../data/sligo_hourly.npz --s-ref 50 --q-ref 0.5 --starts 6 --objective lognse --back-edges
python3 check_complexity.py ../results/sligo_logq ../data/sligo_hourly.npz           # Table 7
bash ../results/seeds_queue.sh                                                       # Table 8
python3 structure_weight.py ../data/sligo_hourly.npz ../results/structure_weight.json S2q:../results/sligo S2log:../results/sligo_logq S3:../results/sligo_hyb0.7 S4:../results/sligo_hyb0.3   # Table 9
# Cattail Creek and Little River (from contrast/code)
cd ../contrast/code
for s in 01591400 11481200; do
  python3 run_basin.py ../../results/twoway/usgs${s}_w1 --data ../data/usgs${s}_hourly.npz --s-ref 50 --q-ref 0.5 --starts 6 --objective lognse --back-edges --two-way-links
  python3 run_basin.py ../../results/backedge/usgs${s}  --data ../data/usgs${s}_hourly.npz --s-ref 50 --q-ref 0.5 --starts 6 --objective lognse --back-edges
  python3 run_basin.py ../results/usgs${s}               --data ../data/usgs${s}_hourly.npz --s-ref 50 --q-ref 0.5 --starts 6 --objective lognse
done
```

The selected models of the paper are `results/twoway/sligo_w1` (Sligo Creek), `results/twoway/usgs01591400_w1`
(Cattail Creek) and `results/twoway/usgs11481200_w1` (Little River, 73 parameters), all with moves (a)-(e).
`contrast/results/usgs11481200` is the 97-parameter Little River model with moves (a)-(c), used only as a
comparison in Section 5.6 and Table 10. Multi-start fits use random
initial weights, so a rerun can select a different structure from the one saved (see Table 8 and
`results/sligo_logq_rerun/`).

## Related work

The closest published work is the Mass-Conserving Perceptron of Wang and Gupta, which also builds
catchment models from mass-conserving units with learned (gated) fluxes:

- Wang, Y., and Gupta, H. V. (2024). A Mass-Conserving-Perceptron for machine-learning-based modeling of geoscientific systems. *Water Resources Research*, 60. https://doi.org/10.1029/2023WR036461
- Wang, Y., and Gupta, H. V. (2024). Towards interpretable physical-conceptual catchment-scale hydrological modeling using the Mass-Conserving-Perceptron. *Water Resources Research*, 60. https://doi.org/10.1029/2024WR037224
- Wang, Y., and Gupta, H. V. (2025). Using machine learning to discover parsimonious and physically-interpretable representations of catchment-scale rainfall-runoff dynamics. *Water Resources Research*, 61. https://doi.org/10.1029/2025WR040178


## License

MIT (see `LICENSE`).
