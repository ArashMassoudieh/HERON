# Contrast basins for the reservoir-network model

These runs use the same procedure as the Sligo log-Q run (`../results/sligo_logq`):

- hourly data, with spin-up from 2012-10 to 2014
- calibration 2015–16, validation 2017 and test 2018
- objective 1 − NSE of log(Q + ε), with ε = 1% of mean Q
- L-BFGS-B with adjoint gradients
- growth by validation log-NSE (δ = 0.005, at most 4 stores)
- 6 starts per candidate, s_ref = 50 mm and q_ref = 0.5 mm/h

## Basins

| | Sligo Creek, MD (01650800) | Cattail Creek nr Glenwood, MD (01591400) | Little River nr Trinidad, CA (11481200) |
|---|---|---|---|
| setting | urban, Piedmont, humid | rural/agricultural, Piedmont, humid (same climate as Sligo) | forested (redwood/Douglas-fir), coastal, Mediterranean (wet winters, dry summers) |
| area | 16.7 km² | 59.5 km² (NLDI; USGS 59.3) | 106.6 km² (NLDI; USGS 104.9) |
| P / PET / Q, mm/yr (2015–18) | 1220 / 1168 / 506 | 1402 / 1161 / 477 | 1385 / 1134 / 1036 |

Data sources (`code/fetch_basin.py`):

- basin outline from the USGS NLDI basin polygon
- rain from AORC v1.1, as the mean of the 1 km cells inside the basin
- PET from gridMET ETo, as the basin mean, spread evenly over 24 h
- flow from USGS instantaneous values, averaged to hourly in UTC and divided by the NLDI area

## Selected structures and scores

| | Sligo | Cattail | Little River |
|---|---|---|---|
| selected | 2 stores: rain split 48% to S0 (ET, outflow) and 52% to S1 (outflow, deep loss) | same structure: rain split 80% to S0 (ET, outflow) and 20% to S1 (outflow, deep loss) | 4 stores: rain 73% to S0 (ET, outflow, feeds S3) and 27% to S1 (outflow, feeds S2); S2 has outflow and deep loss |
| parameters | 49 | 49 | 97 |
| NSE cal / val / test | 0.50 / 0.55 / 0.62 | 0.46 / 0.38 / 0.39 | 0.82 / 0.86 / 0.88 |
| log-NSE cal / val / test | 0.82 / 0.74 / 0.87 | 0.79 / 0.59 / 0.63 | 0.98 / 0.97 / 0.97 |
| KGE test | 0.54 | 0.54 | 0.88 |
| PBIAS test | −13% | +6% | −4% |
| one store (M1), test NSE / log-NSE | 0.23 / 0.43 | 0.21 / 0.43 | 0.84 / 0.94 |
| explicit-scheme cold start, test NSE | 0.43 (implicit 0.64) | 0.29 (implicit 0.42) | 0.85 (implicit 0.85) |
| mean ET / deep loss, mm/yr | 385 / 408 | 712 / 201 | 344 / 75 |

## How the learned structure differs from Sligo

1. **Same topology in both Maryland basins, with a different rain split.** Sligo and Cattail independently chose the same two-store structure:
   - S0 is a slow store that carries ET.
   - S1 is a small fast store that drains quickly and has a deep loss.

   The share of rain routed straight to the fast store is 52% at urban Sligo and 20% at rural Cattail. This is the urban signature: much more of the rain bypasses the ET-bearing store, which is consistent with impervious cover. Cattail's ET is correspondingly larger: 712 mm/yr against 385. A Budyko (1974) estimate for Cattail is about 880 mm/yr, so even here some ET is still booked as deep loss. The fast store's time constant (S/Q at its 90th-percentile storage) is about 52 h at Sligo and about 99 h at Cattail.
2. **Little River needs a deeper, slower network.** It accepted four growth steps (S1→S2, then S0→S3) and reached the 4-store cap. In step 5 only deep-loss moves were possible, and their gain was +0.0001, so the cap is probably not what stopped it.
   - The main store holds 0–210 mm, against about 100 mm at Sligo.
   - A groundwater-like store S2 sits at 230–316 mm, with a time constant of about 10,000 h (14 months). It sustains the long dry-season recession, which the one-store model visibly underpredicts in late summer.
   - Its runoff ratio is 0.75, against about 0.4 for the Maryland basins, and its deep loss is small (75 mm/yr).
3. **Shape of the storage–discharge curves** (`results/figures/storage_discharge.png`):
   - Every fast store is close to a power law, Q ∝ S^b with b ≈ 2–3.
   - Every large store is threshold-like, with b > 10 between its 90th- and 99.5th-percentile storage. It releases very little until it is nearly full, then spills. This is "fill-and-spill" behaviour.
   - Little River's large stores have the sharpest thresholds and the largest capacities.
4. **Cattail is where the model falls short.** Its largest test event (2018-05-28) came from about 10 mm/h of rain in about 2 h and peaked at 3.8 mm/h. The model barely responds, because only a fixed 20% share of rain reaches the fast store. Intense summer storms on a rural basin produce infiltration-excess runoff, which a rain split that does not depend on intensity cannot represent.

   The current growth moves cannot add an intensity- or storage-dependent split (overflow from S0 into a fast store). That would be the natural extra move, alongside an ET constraint.

   Cattail's flow record also has winter gaps (up to 75% missing in Feb 2015, probably ice-affected), and its 2017 validation year is dry (runoff ratio 0.23).
5. **Explicit vs implicit.** The explicit scheme loses badly in both Maryland basins (test NSE 0.43 vs 0.64 at Sligo, 0.29 vs 0.42 at Cattail). At the slow, smooth Little River the two schemes are equal. Stiffness comes from the fast stores, which is what the implicit-scheme argument predicts.

## Caveats

- ET and deep loss are still not separately identifiable from Q alone, and the same caveat as Sligo applies.
- At Little River, AORC rain looks low for a coastal redwood basin: the runoff ratio is 0.82–0.89 in 2016–17. Fog drip and orographic undercatch are likely causes. gridMET PET (about 1,130 mm/yr) is probably high for the foggy coast.
- Single run per basin. There is no seed spread yet.

## Files

- `results/usgs01591400/`, `results/usgs11481200/`: `results.json`, `results.pkl` and the growth logs `results/usgs*_log.txt`
- `results/figures/`:
  - `hydrographs_test2018.png` (test-year daily plus the largest event)
  - `hydrographs_all_periods.png`
  - `storage_discharge.png`
  - `storages.png`
  - `comparison.json` (all numbers above)
- `data/usgs*_hourly.npz` and the basin polygons
- Code:
  - `code/fetch_basin.py`
  - `code/run_basin.py` (a copy of `run_synthetic.py` with a `--procs` option)
  - `code/compare_figures.py`
