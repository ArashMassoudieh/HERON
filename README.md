# ReservoirNetPINN

A mass-conserving reservoir-network rainfall–runoff model whose storage→flux laws are small monotone neural networks, fitted end to end to outlet discharge with hand-derived (analytic) gradients, and grown one storage or connection at a time until validation skill stops improving.

## Contents

| Path | What it is |
|---|---|
| `note_to_Behzad.md` | Why the current HydroPINN models are not PINNs (with file:line evidence), and the proposal |
| `latex/methodology.tex`, `latex/methodology.pdf` | Formulation, implicit/explicit schemes, forward-sensitivity and adjoint gradients, growth procedure, synthetic results |
| `code/resnet/model.py` | The model: network structure, monotone flux networks, implicit (backward Euler + safeguarded Newton) and explicit steps, substeps, adjoint and forward-sensitivity gradients |
| `code/resnet/synthetic.py` | Known two-storage "true" watershed and data generator |
| `code/resnet/growth.py` | L-BFGS fitting, candidate expansions, warm starts, evaluation |
| `code/test_gradients.py` | Adjoint vs forward sensitivity vs central finite differences |
| `code/scheme_demo.py` | Forward error of explicit vs implicit stepping with the true laws |
| `code/run_synthetic.py` | The growth experiment and the implicit/explicit fit comparison |
| `code/make_figures.py` | Figures and `latex/results_section.tex` from the results |
| `code/resnet/core.c` | Compiled forward and adjoint loops (same results as the pure-Python path, about 12× faster) |
| `code/sligo_data.py`, `code/sligo_dataset.py` | Hourly basin-mean AORC rain, gridMET ETo and USGS 01650800 discharge; HydroPINN 2015–16 / 2017 / 2018 split |
| `code/sligo_figures.py` | Sligo Creek figures and `latex/sligo_section.tex` |
| `data/sligo_hourly.npz` | Hourly Sligo Creek arrays used in the application |
| `results/` | JSON results, logs and pickled fitted models |

## Requirements

Python 3 with numpy, scipy and matplotlib. No autodiff library is used. pdflatex for the document.

## Reproduce

```bash
cd code
gcc -O3 -shared -fPIC -o resnet/libcore.so resnet/core.c -lm   # optional; without it the pure-Python loops are used
python3 test_gradients.py ../results/gradcheck.json
python3 scheme_demo.py ../results/scheme_demo.json
OMP_NUM_THREADS=1 python3 run_synthetic.py ../results/synthetic_sub4 --substeps 4
OMP_NUM_THREADS=1 python3 run_synthetic.py ../results/synthetic          # 1-day step
python3 make_figures.py ../results ../latex synthetic_sub4
python3 sligo_data.py "<Sligo Creek OHQ model folder>" ../data/sligo_hourly.npz
OMP_NUM_THREADS=1 python3 run_synthetic.py ../results/sligo --data ../data/sligo_hourly.npz --s-ref 50 --q-ref 0.5 --starts 6
python3 sligo_figures.py ../results/sligo ../data/sligo_hourly.npz ../latex
cd ../latex && pdflatex methodology.tex && pdflatex methodology.tex
```

The growth runs use a process pool (one fit per core); each takes roughly 20–60 minutes on a 32-core machine.
