# Note for Behzad: what the HydroPINN models are now, and a proposed physics-informed alternative

Behzad, I read through the HydroPINN code alongside the paper draft. The modelling work and the data pipeline are careful. The problem is the label. The models described as PINNs do not let the physics shape what the network learns, and the paper says they do. A reviewer who opens the code will see this. Below is the evidence, followed by a proposal that would make the "physics-informed" claim true and, I think, gives a stronger paper.

All paths are relative to the HydroPINN repository (commit `53e45ba`).

## 1. Why the current models are not PINNs

A physics-informed neural network constrains the network with the governing equations: either the residual of the equations appears in the loss and is minimised together with the data misfit, or the equations are built into the network so that its outputs satisfy them. In both cases, training is what changes the physical behaviour. In HydroPINN neither of these happens.

**(a) The standalone "PINN" has no neural network and is not trained.**
- `HydroPINN/models/two_reservoir_routing.h:13-16`: the comment says this file is the shared exponential forward simulation used by the standalone PINN (`pinn_wrapper.cpp`) and by the residual-correction hybrids.
- `HydroPINN/models/two_reservoir_routing.h:30-71`: `simulateTwoReservoirBaseline` works on `std::vector<double>` with exact exponential recessions. It is not a torch graph, so no gradient can reach its parameters.
- The paper agrees: `paper.tex:224` says the standalone PINN "is evaluated as a direct forward simulation of the two-reservoir model (no data-fitting term)". This is a conceptual model. Calling it a PINN is a misnomer.

**(b) The reservoir parameters are fixed constants. They are never learned.**
- `HydroPINN/experiments/gistohq_sligo/hydrofusion_causal_physics.h:5`: `CausalPhysicsParams { double fast=1, slow=0.1, fraction=0.7, gain=1; }`. These are plain doubles used in `stepCausalReservoirs` (lines 20-36).
- `HydroPINN/models/two_reservoir_routing.h:17-28`: the defaults are `fastK = 1.0`, `slowK = 0.1`, `alpha = 0.5`.
- The only search over these constants was a small grid (24 and 27 combinations). Neither grid beat the defaults, and one was rejected for a −51% volume bias. Differential-evolution calibration exists only in the daily path.

**(c) In the hourly forecast models the physics weight is forced to zero.**
- `HydroPINN/models/hydrofusion_forecast_core.h:76-78`: `validateForecastConfig` throws unless `c.physics_weight == 0` ("Forecast prototype requires … positive training settings").
- So the hourly FFN-PINN and LSTM-PINN are trained on data loss alone. The term λ·L_phys in `paper.tex:198` (L_total = L_data + λ L_phys) is not in their objective.

**(d) The hybrids are residual-correction networks.**
- `HydroPINN/models/hydrofusion_forecast_core.h:93-94`: physical forecasts must use `hydrofusion_target_mode == "log_residual"`.
- `HydroPINN/models/hydrofusion_forecast_core.h:277`: `z = z + log1p(reference/qref)`. The network output is added, in log space, to the fixed reservoir model's prediction.
- `HydroPINN/models/residual_pinn_wrapper.h:23-30`: "a small FFN learns only the residual (observed - baseline)".
- The network's output can therefore violate the water balance freely. Nothing checks it.

**(e) The older joint-loss models do have a physics term, but it penalises a single linear reservoir with a fixed k.**
- `HydroPINN/models/ffn_reservoir_pinn_wrapper.h:134-145`: the residual is `dQ/dt − k (P_eff − Q)`, with `k` fixed at line 74 from `latent_storage_recession_per_hour`. The weight is `physics_weight` (default 0.2, `HydroPINN/models/hydro_run_types.h:46`).
- These are not the models reported for the hourly results.

**What this means for the paper.** The results compare a data-driven network, a data-driven network that corrects a fixed conceptual model, and the fixed conceptual model on its own. That is a legitimate comparison, but it is a comparison of *residual-correction hybrids*, not of PINNs. Either the text and the method names should say that, or the method should change so the physics shapes the learning. The rest of this note proposes the second option.

## 2. Proposed approach: a reservoir network that learns its own flux laws

The idea is to keep the physics exact and let the machine learning learn only what we do not know.

1. **The watershed is a network of storages with full water balance.** Each storage obeys dS_i/dt = inflows − outflows. Rain enters the top storage. Water leaves through the outlet, through ET, or through an optional deep loss. Mass is conserved by construction, for any parameter values, so there is no physics penalty to weight against the data.
2. **Each flux is a small neural network of the storage it drains,** F_e = f_θ(S_src). It is non-negative, zero at S = 0 and monotone increasing in S, and this is enforced exactly by the architecture (positive weights and monotone activations). ET is PET·tanh(g(S)), so it never exceeds PET. These learned curves *are* the storage–discharge relations of a conceptual model, but they are not restricted to k·S or a·S^b.
3. **The fluxes are learned from the outlet hydrograph only.** We never observe internal fluxes. The whole simulation is differentiated end to end and the networks are fitted to observed Q (1 − NSE plus a volume term).
4. **The gradient is analytic.** The model is a discrete recurrence, so ∂Loss/∂θ has a closed form: either forward sensitivities or a discrete adjoint (one backward sweep, cost independent of the number of parameters). No autodiff library is needed, and it ports directly to C++.
5. **The time step is implicit (backward Euler).** Each storage needs one scalar Newton solve per step, in order down the network. Because the fluxes are monotone with f(0) = 0, the root is unique and non-negative for any Δt, so storages can never go negative and stiff fast reservoirs are stable at hourly or daily steps. The gradients follow from the implicit function theorem.
6. **The structure is grown from data.** Start from one storage. At each step, try every one-step expansion (a new storage fed from an existing one, or a deep-loss path), warm-started from the current model. Keep the expansion that most improves skill on a validation period, and stop when the best gain is below a threshold. A separate test period is used only once, at the end. The chosen structure is itself a result: it is the complexity the data justify.

This is physics-informed in the strict sense, because the conservation law is a hard constraint inside the model and the network learns constitutive relations under that constraint. It is close to the "differentiable hydrology" and MC-LSTM lines of work, but it is interpretable down to the individual flux curves.

## 3. What I have tested so far (synthetic case)

The methodology document (`latex/methodology.pdf`) gives the equations and derivations. The standalone Python code is in `code/`. The synthetic test generates 14 years of daily data from a known two-storage watershed with nonlinear flux laws (ET, cubic quickflow, linear percolation, power-law baseflow), adds 10% multiplicative noise, and then checks three things:

- the analytic gradients against finite differences,
- whether the growth procedure stops at two storages, and
- whether the learned flux curves match the true ones.

Results (details in Section 9 of the PDF):

- **Gradients.** The adjoint gradient agrees with central finite differences to a relative error of at most 3e-7, for the implicit and explicit schemes, with and without substeps. It agrees with the forward-sensitivity gradient to machine precision.
- **Growth and stopping.** The procedure starts from one storage and adds the groundwater storage (validation NSE 0.938 → 0.968 at a 6-hour step). It then rejects all four three-element candidates, none of which improves validation NSE, so it stops at the true two-storage structure. A 1-day step gives the same structure.
- **Skill.** At a 6-hour step, test NSE is 0.974. The ceiling set by the noise is 0.977.
- **Internal fluxes.** These were never observed, yet the learned time series of ET, quickflow, percolation and baseflow match the true ones with NSE 0.99, 0.99, 0.99 and 0.95. The ET, quickflow and percolation laws match the true curves to within 4–8% over the range of storage visited. The baseflow law has the right shape but is shifted along the storage axis. That is expected: a storage that never empties is identifiable only up to a constant offset, because only changes in storage enter the balance.
- **Implicit vs explicit.** With the true laws in a flashy basin at a daily step, the implicit scheme gives NSE 0.86 against 0.33 for the explicit one. In the fitted synthetic case, implicit is also slightly better (test NSE 0.974 vs 0.970 at 6 h, and 0.932 vs 0.919 at 1 day).

## 4. First application to Sligo Creek (hourly, 2018 test year)

I ran the same procedure on USGS 01650800 with hourly AORC rain and gridMET reference ET for the basin, using the split of your one-hour benchmark (train 2015–2016, validation 2017, test 2018). The model runs as a pure simulation: it never sees observed discharge. Section 10 of the PDF has the details.

The fit uses log Q: the loss is 1 − NSE of log(Q + ε), with ε equal to 1% of mean flow, plus a volume term. The growth steps are accepted on validation log-NSE.

- **Selected structure.** Rain is split about evenly between a soil store, which carries ET and slow outflow, and a fast store with a deep-loss path. The model has 49 parameters, against 705 in your FFN and 6,945 in your LSTM.
- **Skill.** log-NSE is 0.82 for calibration, 0.74 for validation and 0.87 for test. Test NSE on Q is 0.62. Section 10.3 of the PDF has the modelled and measured hydrographs and flow-duration curves for each period.
- **Fitting on Q instead.** A fit on Q gives test NSE 0.76 but test log-NSE only 0.61, and it sends almost no water to ET. The log Q fit gives ET of about 385 mm/yr. Both fits underestimate the largest peak, at about 3 mm/h against a measured 10.
- **More complexity does not help.** I fitted three-store structures and an extra deep loss from 8 cold starts each, and the selected structure with 2× and 4× wider flux networks (up to 193 parameters). None improves validation log-NSE by the 0.005 threshold. Calibration skill rises slightly, but validation does not.
- **Comparison with your models.** Your recorded one-hour forecasts in `ALL_METHOD_FORECAST_RESULTS_2018.md` have test NSE between 0.05 and 0.57. This is not like for like: those models use observed discharge up to the forecast origin and a different rain input, while this one is a pure simulation.
- **Explicit scheme.** With the same structure, the explicit scheme gives test NSE 0.43 and drives storages negative.

## 5. Suggested next steps on the real data

1. Rerun with the GIStoOHQ forcing package, so the rain matches the current five methods exactly, and add an ET constraint. Replace the NASA POWER flux with a proper PET (Hargreaves or Penman from the T, RH, wind and radiation already in the package).
2. Report the selected structure, the learned flux curves, and the test skill next to the current FFN, LSTM and hybrids.
3. If the paper keeps the current hybrids, rename them as residual-correction hybrids and remove the λ·L_phys description for the runs where λ = 0.
