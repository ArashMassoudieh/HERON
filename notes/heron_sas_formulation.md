---
title: "HERON-SAS: learned storage selection per flux, fit to flow and tracers"
date: 2026-12-21
status: formulation note, draft 2 (prototype in HERON code/sas/)
---

# HERON-SAS: formulation note

This is a separate paper from the flow-only AWR paper. The flow part of HERON stays as it is. The extension adds water ages and a tracer on top of it.

## 1. What stays the same

HERON's state is the storage vector $S_i(t)$, $i = 0,\dots,N-1$. Every edge $e$ (outlet, internal $i \to j$, deep loss, ET) carries a monotone learned flux $F_e = f_e(S_{\mathrm{src}(e)};\theta_e)$. The balance is solved by backward Euler, one scalar safeguarded Newton solve per reservoir, with Gauss-Seidel sweeps when there are two-way edges, and gradients come from the discrete adjoint (`code/resnet/model.py`).

The ages do not feed back on the flow. The bulk storages and fluxes are exactly those of the flow-only model. The tracer layer is a second, one-way-coupled solve that takes $S^{n+1}$ and $F^{n+1}$ as given.

## 2. Age-ranked storage in every reservoir

For reservoir $i$, let $S_{T,i}(T,t)$ be the volume of water in storage that entered the catchment (as rain) less than $T$ ago. It rises from $0$ at $T = 0$ to $S_i(t)$ as $T \to \infty$. Its normalized rank is $u_i(T,t) = S_{T,i}/S_i \in [0,1]$.

Each outgoing edge $e$ of reservoir $i$ draws its water ages through its own storage selection (SAS) function $\Omega_e(u)$. This is a CDF on $[0,1]$: $\Omega_e(0) = 0$, $\Omega_e(1) = 1$, nondecreasing. The volume of flux $e$ younger than $T$ is $F_e(t)\,\Omega_e(u_i(T,t))$.

Age is counted from entry into the catchment, not entry into the reservoir. Then the age distribution of water arriving in reservoir $j$ through edge $e: i \to j$ is just the age distribution of that flux. The age-ranked balance of every reservoir is

$$
\frac{\partial S_{T,i}}{\partial t} + \frac{\partial S_{T,i}}{\partial T}
= b_i P(t) \;+\; \sum_{e:\,k \to i} F_e(t)\,\Omega_e\!\big(u_k(T,t)\big)
\;-\; \sum_{e \text{ leaving } i} F_e(t)\,\Omega_e\!\big(u_i(T,t)\big),
$$

with $S_{T,i}(0,t) = 0$. As $T \to \infty$ every $\Omega \to 1$ and this reduces to HERON's bulk balance, so water mass is conserved by construction. The coupling between reservoirs is only through the CDFs of the internal edges, so the network topology carries over unchanged, two-way edges included.

The transit-time distribution of streamflow is then

$$
\overleftarrow{p}_Q(T,t) = \frac{1}{Q(t)} \sum_{e \in \text{outlet}} F_e(t)\,\frac{\partial}{\partial T}\Omega_e\big(u_{\mathrm{src}(e)}(T,t)\big).
$$

The ET and deep-loss ages come out the same way, which gives the evaporation age and deep recharge age for free.

## 3. Tracers

**Conservative tracer, no fractionation** (a first-cut δ18O). All water of age $T$ entered at $t - T$, so it carries $C_P(t-T)$ wherever it is. Then

$$
C_Q(t) = \int_0^\infty C_P(t - T)\,\overleftarrow{p}_Q(T,t)\,dT .
$$

**Solute left behind by ET** (chloride, or δ18O with an enrichment term). Here water of one age can carry different concentrations in different reservoirs, so we also track solute mass $M_{T,i}(T,t)$ (solute younger than $T$). Each edge removes solute at the local concentration of the ages it takes, times a partition factor $\kappa_e$:

$$
\frac{\partial M_{T,i}}{\partial t} + \frac{\partial M_{T,i}}{\partial T}
= b_i\,P\,C_P \;+\; \sum_{e:\,k\to i} \kappa_e\!\int_0^T c_k\,dF_e^{(T')} \;-\; \sum_{e \text{ leaving } i} \kappa_e \int_0^T c_i\, dF_e^{(T')},
$$

where $c_i = \partial M_{T,i}/\partial S_{T,i}$ is the concentration at age $T$ and $dF_e^{(T)} = F_e\, d\Omega_e(u)$. Liquid fluxes have $\kappa_e = 1$. For chloride, ET has $\kappa = 0$ (evapoconcentration). For δ18O, ET can be given a small kinetic enrichment term later, as a correction. In the binned scheme below this is just "each bin carries a volume and a mass".

**Why this matters for HERON.** On Sligo Creek, Q alone left the ET versus deep-loss split unconstrained. Chloride evapoconcentration pins down the long-term ET volume (chloride mass balance), and the age signal of deep loss differs from that of ET. So the tracer should constrain exactly the part of the flow model that Q could not.

## 4. Learned SAS functions

HERON already has a monotone network $g(x)$ with $g(0) = 0$ (`flux_g`). A valid SAS function is obtained by normalizing it on $[0,1]$:

$$
\Omega_e(u;\phi_e) = \frac{g(u;\phi_e)}{g(1;\phi_e)} .
$$

This is a CDF on $[0,1]$ for every value of $\phi_e$, and with mixed softplus and tanh units it covers uniform selection ($\Omega = u$), young preference (concave), old preference (convex) and S-shapes. It reuses the existing code and its derivatives.

**State dependence** (version 2). Time-variable SAS functions matter (Harman 2015). A simple form that stays valid is a mixture with weights that depend on wetness:

$$
\Omega_e(u, S_i) = \sum_{m=1}^{M} w_{e,m}(S_i)\,\Omega_{e,m}(u), \qquad w_{e,\cdot} = \mathrm{softmax}\big(h_e(S_i/s_{\mathrm{ref}})\big),
$$

which is a CDF in $u$ for any $S_i$. Version 1 uses time-invariant $\Omega_e(u)$.

**Bounded density at u = 0 (found in the synthetic test).** For a flux that leaves solute behind ($\kappa_e = 0$, chloride under ET), $\Omega_e'(0)$ must be finite. With $\Omega = u^k$, $k < 1$, ET removes the youngest water completely, the solute stranded there has unbounded concentration, and the chloride solution depends on the age-bin width: halving the step from 1 day to 1/16 day never converged (NSE between resolutions about 0.75). With $\Omega = 1 - (1-u)^k$ (density $k$ at $u = 0$) it converges at first order (daily vs 1/16 day: NSE 0.98; 6 h: 0.999). The learned $\Omega = g(u)/g(1)$ has finite slope everywhere by construction, so it is well posed; the restriction matters for the parametric baselines.

**Comparison families.** Uniform (well-mixed), power law $\Omega = u^k$, and gamma or beta SAS, the standard choices in the SAS literature (Rinaldo et al. 2015; Benettin and Bertuzzo 2018, tran-SAS; Harman 2019, mesas.py). These are the baselines against the learned $\Omega_e$.

## 5. Discretization (implicit only)

Use age bins of width equal to the model step $h$, so the advection term $\partial_T$ is an exact one-bin shift per step. Let $s_{i,k}^n$ be the cumulative age-ranked storage at the upper edge of bin $k$, plus one lumped "older than $K h$" bin.

Each step:

1. Solve the flow step exactly as now: $S^{n+1}$, $F^{n+1}$.
2. Shift the bins of $s^n$ by one age bin to get $\tilde s^n$, and add the new rain as age zero.
3. For each reservoir in sweep order and each bin $k$, solve the scalar equation
   $$
   s_{i,k}^{n+1} + h \sum_{e \text{ leaving } i} F_e^{n+1}\,\Omega_e\!\Big(\frac{s_{i,k}^{n+1}}{S_i^{n+1}}\Big)
   = \tilde s_{i,k}^n + h\,b_i P^{n+1} + h\sum_{e:\,k'\to i} F_e^{n+1}\,\Omega_e\!\Big(\frac{s_{k',k}^{n+1}}{S_{k'}^{n+1}}\Big).
   $$

The left side is strictly increasing in $s_{i,k}^{n+1}$, so this is the same safeguarded scalar Newton solve that HERON already uses for storage, now once per bin. Its solution is increasing in the right side, so the implicit step keeps $s_{i,\cdot}$ nondecreasing in age and inside $[0, S_i]$ (a valid CDF) for any step size and any $\Omega$. At the last bin, $\Omega = 1$ and it reproduces the bulk storage exactly. This is the one-sentence justification for the implicit scheme here: with explicit evaluation, a strongly young-preferring $\Omega$ can draw more young water than is stored and make the age-ranked storage negative.

Two-way edges use the same Gauss-Seidel sweep as the flow solve, bin by bin.

**Cost.** With daily steps and three years of explicit bins ($K \approx 1100$), a 2-reservoir model over 14 years is about $2 \times 1100 \times 5100 \approx 10^7$ scalar solves per forward pass. That is well under a second in C. Bins are independent within a reservoir, so they vectorize.

## 6. Gradients

The loss is
$$
L = L_Q(\theta) + \lambda_C\, L_C(\theta,\phi),
$$
with $L_C$ the normalized squared error of the tracer at the sampling times (with the sample's composite window, for example weekly or 7-hourly). Since the flow does not depend on $\phi$:

- $\partial L/\partial\phi$ needs only the adjoint of the age solve. Each bin's scalar implicit equation gives a scalar adjoint equation, run backward in time with the bin shift reversed. This is the same structure as HERON's per-reservoir adjoint, once per bin.
- $\partial L/\partial\theta$ gets the existing flow adjoint plus a source term from the tracer, through $F^{n+1}$ and $S^{n+1}$ appearing in the age equations.

Gradients will be checked against forward sensitivities, as in `test_gradients.py`.

## 7. Stepwise growth

The growth moves become:

- the flow moves as now (add a reservoir, an edge, ET, deep loss, a rain split);
- **upgrade one $\Omega_e$** from uniform to a learned network;
- (v2) make one $\Omega_e$ state dependent.

Each move is accepted only if validation skill improves (same rule as HERON). Arash's rule applies: compare models only at the same weight $\lambda_C$, never across weights.

There is a real identifiability question here. A chain of well-mixed reservoirs can mimic one reservoir with a non-uniform $\Omega$. The growth path is how we decide between "more reservoirs" and "a shaped SAS", and the synthetic test (Section 8, E4) should show whether the tracer data can tell the two apart.

## 8. Synthetic twin test (do this first)

**Truth.** The existing synthetic watershed (`code/resnet/synthetic.py`): soil R0 with ET, quickflow and percolation, groundwater R1 with baseflow. Give each flux a known SAS:

| Flux | True $\Omega$ | Meaning |
|---|---|---|
| ET(R0) | $1-(1-u)^{2}$ | prefers young water |
| R0 → outlet (quick) | $1-(1-u)^{3.5}$ | strongly young |
| R0 → R1 (percolation) | $u$ | uniform |
| R1 → outlet (base) | $u^{1.5}$ | prefers old water |

A second truth adds a deep loss from R1 and uses chloride with ET evapoconcentration, to test the ET versus deep-loss split.

**Tracer input.** Synthetic rain δ18O: a seasonal cycle (amplitude about 3‰) plus event-to-event scatter (about 2‰), weighted by rain amount. Chloride: a constant wet deposition concentration plus scatter. Analytical noise of 0.1‰ (δ18O) or 3% (Cl) on stream samples.

**Avoid the inverse crime.** Generate the truth with a different discretization from the one being fit: 4 substeps per day with 6 h age bins (3 years of bins), compared with daily steps and daily bins (1 year plus a lumped older bin) in the fitted model.

**Experiments.**

- **E1: SAS only.** True flux laws fixed. Learn the four $\Omega_e$ from the tracer. Does the tracer identify each shape?
- **E2: Sequential.** Fit flux laws from Q (as now), then $\Omega_e$ from the tracer.
- **E3: Joint fit, ET versus deep loss.** Truth with deep loss. Show that Q alone leaves the split loose and Q + Cl closes it.
- **E4: Structure.** Fit (a) 2 reservoirs with uniform SAS and (b) 1 reservoir with learned SAS, (c) the true structure with learned SAS. Does the growth rule pick the right one?
- **E5: Sampling.** Daily, weekly and fortnightly stream samples, matching the real datasets (Plynlimon is 7-hourly and weekly; the Swiss sites and Weierbach are fortnightly).

**Metrics.** Tracer NSE on held-out years; $\int_0^1 |\Omega_e - \Omega_e^{\mathrm{true}}|\,du$ for each flux; error in the streamflow transit-time distribution and young-water fraction; error in long-term ET and deep-loss volumes.

Train, validation and test years as in the flow synthetic (1 spin-up, 7 train, 3 validation, 3 test), with an age spin-up long enough to fill the bins (repeat the first years as needed).

## 9. Public data for later (checked 2026-12-21)

| Site | Tracers and frequency | Flow and rain | Size | Access |
|---|---|---|---|---|
| **Plynlimon, Wales** (Upper Hafren, Lower Hafren, Tanllwyth) | δ18O, δ2H and Cl in rain and stream. 7-hourly at Upper Hafren, weekly at the other two, Dec 2004 to Mar 2009 | Not confirmed in this record. Plynlimon flow is in separate UKCEH datasets | about 1 to 3.5 km² (from memory) | EnviDat, [doi:10.16904/envidat.82](https://doi.org/10.16904/envidat.82), ODbL. Also UKCEH 7-hourly hydrochemistry 2007 to 2009 (50+ solutes, rain chemistry), [doi:10.5285/551a10ae-b8ed-4ebd-ab38-033dd597a374](https://doi.org/10.5285/551a10ae-b8ed-4ebd-ab38-033dd597a374), license not shown |
| **Weierbach, Luxembourg** | δ18O and δ2H in rain, throughfall, stream and groundwater, fortnightly, 2009 to 2019; tritium | 15-min discharge (4 sites), 10 to 15-min rain, temperature, humidity, soil moisture, groundwater level | 0.45 km² | Zenodo, [doi:10.5281/zenodo.4537700](https://doi.org/10.5281/zenodo.4537700), CC BY 4.0. Everything in one record (about 120 MB) |
| **Swiss catchments (CAMELS-CH-Chem)** | Stream isotopes for 20 catchments: 9 at 14-day to monthly (1992 to 2022), 11 at 14-day (2010 to 2020). Monthly rain isotopes for 115 catchments (2007 to 2020) | Daily flow and weather from CAMELS-CH | Many are large | Zenodo, [doi:10.5281/zenodo.16158375](https://doi.org/10.5281/zenodo.16158375); paper [doi:10.1038/s41597-025-05625-1](https://doi.org/10.1038/s41597-025-05625-1). License not stated on the page I read |
| **HJ Andrews, Oregon** (HF028) | δ18O and δ2H in streams (WS01, WS02, WS07, WS08, Mack, McRae, Lookout) and rain, about every 1 to 3 weeks, 2014 to 2023; 4-hourly storm samples at Mack Creek | Separate Andrews datasets | small (WS01 to WS08) | EDI, [doi:10.6073/pasta/460268c31591c065921bcb7426d987cc](https://doi.org/10.6073/pasta/460268c31591c065921bcb7426d987cc), CC BY 4.0, CSV |
| **Bruntland Burn, Scotland** | δ2H and δ18O in rain, stream, soil, xylem and groundwater, Jun 2011 to Sep 2016 | Not included | about 3 km² (from memory) | Aberdeen portal, one xlsx, [doi:10.20392/0a7f3ba2-e6f3-40fd-b504-2eb44b76e515](https://doi.org/10.20392/0a7f3ba2-e6f3-40fd-b504-2eb44b76e515), CC BY-NC |
| **Hubbard Brook, NH** | Weekly rain and stream chemistry (Cl among the solutes), 9 gauged watersheds, 1963 to now | Separate HBR datasets | small | EDI. I did not confirm a stream isotope record |

Not checked yet: USGS sites with both isotopes and a gauge.

**Recommendation.** Weierbach is the cleanest first real case: tiny basin, flow and isotopes in one CC BY record. Plynlimon Upper Hafren is the strongest test, since 7-hourly Cl and isotopes are the classic SAS benchmark and Cl constrains ET, but the flow record has to be found separately. The Swiss set is the multi-catchment follow-up, minus the large basins.

Note: none of these hosts are open from my cloud container, so downloads would run on Arash-i9.

## 10. Decisions

Answered by Arash on 2026-12-21:

1. Test both tracers (δ18O carried by every flux, chloride left behind by ET).
2. SAS functions fixed in time throughout.
3. Code goes on HERON's main branch (`code/sas/`).
4. Training: stage 1 flow only (HERON as now), stage 2 SAS with the flow fixed, then a joint fine-tune of $L_Q + \lambda L_C$ from that start, compared only at equal $\lambda$.
