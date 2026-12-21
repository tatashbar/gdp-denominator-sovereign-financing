# When the GDP denominator changes sovereign financing: a causal solvability result in a two-household economy

Tohid Atashbar. Version v1.0, 7 December 2026. Not yet peer reviewed.

Archived on Zenodo: https://doi.org/10.5281/zenodo.24915174 (all versions). Version 1.0: https://doi.org/10.5281/zenodo.24915175 .

## What this is

A paper (`paper/gdp_denominator.pdf`, 17 pages, with its LaTeX source), the programs that check its statements
and produce its tables (`code/`) and their saved outputs (`outputs/`).

## The question

Public debt can be divided by current, lagged or forecast GDP. Does changing the date of GDP in a sovereign
financing rule change the equilibrium, or only the reported ratio? If the rule fixes the amount that is
actually raised at auction, the date matters: a fixed number of pounds buys fewer real resources when today's
price level rises. The paper works out when this decides whether a bounded equilibrium exists.

## What is in the paper

- A two-household endowment economy with hand-to-mouth workers, an active interest-rate rule and one-period
  nominal bills. A rule that fixes real proceeds as a share of current output has no bounded equilibrium near
  the steady state once a fiscal-redistribution parameter `a` exceeds `1/(2R)`. The same rule written on last
  quarter's nominal GDP has a unique one up to the larger threshold `(phi+1)/(2(R phi-1))` (Theorem 1). At
  `R = 1.01` and `phi = 1.5` the thresholds are 0.495 and 2.427.
- This is not the test for active and passive fiscal policy. A tax rule that stabilizes debt at fixed prices
  can still leave the economy without a bounded equilibrium, because the taxes fall on hand-to-mouth
  households (Proposition 1).
- Sticky prices. With nearly flexible prices the contrast holds (Proposition 2). With ordinary stickiness and
  a 90 percent share of hand-to-mouth households every rule gives many equilibria (Proposition 3); this is the
  inverted aggregate-demand region of Bilbiie (2008), and it arises with no public debt at all (Remark 1).
  With a 30 percent share the contrast between the current-output rules and the lagged-nominal rules is still
  present at ordinary stickiness, in computed examples (Table 1).
- The age of the GDP figure is not what matters. A rule on the nominal GDP of two quarters ago fails where
  equal weights on one and three quarters ago, with the same average age, work; a four-quarter average fails
  where the latest quarter works (Proposition 4). The source of the fiscal shock and indexed principal are
  treated in the same section.
- A negative control in the published two-asset model of Auclert, Bardóczy, Rognlie and Straub (2021): a
  comparison of the latest quarter with a four-quarter average of nominal GDP changes the impulse responses
  but gives no switch in finite-horizon solvability, and no ranking of inflation responses that holds across
  shocks (Table 2).
- Why the fiscal rules of the United Kingdom and of the European Union are not rules of this kind, and an
  appendix that shows how a terminal condition can hide the absence of a bounded solution.

## What is known and is used as such

- The classification of active and passive policies (Leeper 1991) and the counting of stable and unstable
  roots (Blanchard and Kahn 1980). The paper uses an operator form of the count.
- That the active/passive classification loses its force without Ricardian equivalence: Rachel and Ravn
  (2025). Proposition 1 is a closed-form case of this with hand-to-mouth households.
- The inverted aggregate-demand logic at a high share of hand-to-mouth households: Bilbiie (2008); see also
  Galí, López-Salido and Vallés (2004).
- That the form of a debt target can change stability: Reicher (2014), Ferrero (2008), Schmitt-Grohé and
  Uribe (1997); fiscal rules with non-Ricardian households: Leith and von Thadden (2008), Rossi (2014),
  Dupraz and Rogantini Picco (2025).
- The two-asset model and the sequence-space Jacobian package are those of Auclert, Bardóczy, Rognlie and
  Straub (2021).
- No earlier statement was found that the date of the GDP figure in an issuance rule decides whether a
  bounded equilibrium exists.

## Limits

- The analytical results are local. They concern bounded equilibria near a steady state, driven by one fiscal
  innovation. Nothing is claimed at the thresholds.
- Every example is constructed to show a mechanism. No country is calibrated and no data are used.
- The passage from the linear to the nonlinear model rests on a lemma and on the smoothness of the equilibrium
  map, which is asserted and not proved in detail.
- The entries of Table 1 for a 30 percent worker share are computations at the listed parameter values, not a
  theorem. The remark on the inverted region and these computations are additions of this version; they were
  checked by two methods but have not been checked beyond that.
- The two-asset results are finite-horizon computations in one published model with one alternative fiscal
  block. They are not a theorem on existence or uniqueness.
- No actual debt office follows the hard rules studied here. The result is not a recommendation to change an
  official debt statistic.

## How to check

Python 3 with the packages in `code/requirements.txt`. No network access is needed.

```
cd code
python independent_checks.py

cd analytical
python verify_sticky_intervals.py
python check_vintage_roots.py
python averaged_denominator.py
python verify_terminal_artifact.py
python check_principal_indexation.py
node verify_tank_core.js

cd ../abrs
python denominator_abrs.py --horizons=80,160,320,640 --out=full.json
python cash_announcement.py --T=160 --windows=0,1,2,4,8,12,13,14,15,16,17,18,20 --out=cash_head160.json
python cash_paths_nonlinear.py --T=80 --K=4,8,16 --amp .00025
```

- `independent_checks.py` was written from the model equations and not from the operator formulas of the
  paper. It writes every variable as a moving average of the innovation and runs the resulting recursions in
  exact rational arithmetic. It tests Theorem 1, Propositions 1 to 4, Remark 1, the indexed-principal
  paragraph, Tables 1, 3 and 4 and the coordinated-purchases example, and ends with `ALL PASSED`. It needs
  `numpy` and `sympy` and takes about ten minutes.
- `code/analytical/` holds the short programs of the first draft: exact signs behind Table 3, exact root
  isolation for Proposition 4, the roots for longer averages, Table 4, the signs for indexed principal, and a
  JavaScript check of Theorem 1 and of the bounds of Proposition 2.
- `code/abrs/` holds the two-asset computations. They need `sequence-jacobian` 1.0.0 (the source digest of its
  two-asset example is recorded in `full.json`). `physical_abrs.py` has the changed fiscal and fund blocks;
  `denominator_abrs.py` gives the horizons, the singular values and Table 2 (about ten minutes); the other
  two give the experiment with a temporary plan in pounds.

`outputs/first_run/` holds the saved outputs that came with the first draft. `outputs/second_run/` holds a
separate run (Python 3.11 with numpy 2.4.2, scipy 1.17.1, sympy 1.14.0, numba 0.68.1). The two-asset outputs of
the two runs agree to a relative difference of 3e-7, apart from residuals at the level of rounding error and
one path with a plan of 16 quarters in pounds, on which the nonlinear solver took a different number of steps;
that path is not used in the paper. The JavaScript program was not run a second time; its checks are repeated
in `independent_checks.py`. To rebuild the paper: `pdflatex gdp_denominator.tex`, three times, in `paper/`.

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Astra 6.2 (OpenAI) and Claude Fable 5.2
(Anthropic), inside his own AI modeling tool, Economic Modeling Studio ("The Studio"),
https://github.com/tatashbar/Economic-Modeling-Studio, under the author's direction and step-by-step guidance;
see the section of that name in the paper. The author is responsible for the content and for any errors.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive
Board, or IMF management.

## Licence

Paper, saved outputs and text: CC BY 4.0. Programs: MIT License. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *When the GDP denominator changes sovereign financing: a causal solvability result in a two-household economy.* Version 1.0, 7 December 2026. https://doi.org/10.5281/zenodo.24915174 (all versions); https://github.com/tatashbar/gdp-denominator-sovereign-financing.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
