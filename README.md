# Inner horizons of nearly extremal Reissner-Nordström-de Sitter black holes: classically regular, quantum mechanically singular

**Arhan Canli** (Quantavane). Preprint, version 1.0, 30 December 2026: [`paper/main.pdf`](paper/main.pdf). Not peer reviewed.

**Credit.** Stefan Hollands, Robert Wald and Jochen Zahn ([arXiv:1912.06047](https://arxiv.org/abs/1912.06047)) found that the energy of a quantum field behaves like C/V² at the inner horizon of a charged black hole with a positive cosmological constant, with a number C that does not depend on the state. The formula for C used here is the one of Hollands, Christiane Klein and Zahn ([arXiv:2006.10991](https://arxiv.org/abs/2006.10991)). Peter Hintz and Klein ([arXiv:2310.19655](https://arxiv.org/abs/2310.19655)) proved the independence of the state for every positive spectral gap. The classical question goes back to Vitor Cardoso, João Costa, Kyriakos Destounis, Peter Hintz and Aron Jansen ([arXiv:1711.10502](https://arxiv.org/abs/1711.10502)) and to Óscar Dias, Harvey Reall and Jorge Santos ([arXiv:1808.02895](https://arxiv.org/abs/1808.02895)).

A charged black hole has a second horizon inside. Beyond it the past no longer determines what happens. Take a black hole whose charge is close to the largest possible value, in a universe with a positive cosmological constant Λ, and one free field of mass μ > 0 on it. The paper puts two statements about this one field next to each other.

## Results
M mass, Q charge, Q_e the largest charge, 0 < ΛM² < 2/9; horizons r₋ < r₊ < r_c with surface gravities κ₋, κ₊, κ_c; V a coordinate that vanishes on the inner horizon.

**Theorem 1.** Close enough to maximal charge:
- *The classical field.* Every solution with smooth data is continuously differentiable up to the inner horizon. So its stress tensor stays finite there.
- *The quantum field.* In every state that is Hadamard up to the event and the cosmological horizon, ⟨T_VV⟩ = (C + o(1))/V² with C > 0. The number C is the same for all these states, and two of them differ only by a bounded function.
- *The strength.* (Q_e² − Q²) C tends to r₀⁴ K_ext/(1 − 2Λr₀²), where r₀ is the radius of the extremal hole and K_ext > 0 the power per area that the extremal hole absorbs from the thermal radiation of the cosmological horizon.

**Theorem 2 (flux balance).** C = K/κ₋², and K equals the *net* power that enters through the event horizon (radiation of the cosmological horizon absorbed by the hole, minus its own Hawking radiation), divided by the area 4πr₋² of the inner horizon, up to an error of third order in r₊ − r₋. The error is uniform for bounded masses, down to zero.

**Lemma 10.** No continuous metric with locally square integrable Christoffel symbols solves the Einstein-Maxwell equations with an additional source as large as 1/V². The same is true for the linearised equations.

For linearised gravitational and electromagnetic waves on the same black holes the regularity at the inner horizon is in our earlier paper [quantavane-near-extremal-gravitational-modes](https://github.com/arhancanli/quantavane-near-extremal-gravitational-modes).

## What was public before, and what is added
Before: the law C/V² for this massive field in every such state, and C > 0 near maximal charge, with K_ext as a lower bound ([quantavane-quantum-cauchy-horizon](https://github.com/arhancanli/quantavane-quantum-cauchy-horizon)), and the decay rates of the classical waves ([quantavane-near-extremal-censorship](https://github.com/arhancanli/quantavane-near-extremal-censorship) and the paper above). Added: the same massive field on both sides, the regularity of its classical solutions, the bounded difference of two states, the equality in place of the lower bound, the flux balance with its error, Lemma 10 and the discussion of the order of limits. The mechanism was known: for Λ = 0 Noa Zilberman and Amos Ori found that the fluxes at the two horizons agree to leading order near maximal charge ([arXiv:2105.06521](https://arxiv.org/abs/2105.06521)), and Damien Easson describes the blueshift of a finite flux in a two-dimensional model ([arXiv:2511.05656](https://arxiv.org/abs/2511.05656)).

## What is not shown
- **No back-reaction.** The field is a test field on a fixed black hole. We do not know what replaces the inner horizon, and we do not say that quantum effects repair the loss of predictability.
- **Order of limits.** The absorbed radiation heats the hole and leads it away from maximal charge. The Planck constant has to go to zero before the charge goes to its maximum. The paper gives the condition, as an estimate.
- Real light and gravitational waves are not treated as quantum fields; they enter only by analogy.
- For the massless field Theorem 2 is a statement on the number K. That ⟨T_VV⟩ behaves like K/(κ₋V)² is not proved for it.
- Only the minimal stress tensor is treated, not the one of a field that is coupled to the curvature.
- The full nonlinear classical equations. A preprint by I. D'Ambrosio ([doi:10.5281/zenodo.25663791](https://doi.org/10.5281/zenodo.25663791), not peer reviewed) treats them for ΛM² close to 2/9. It is not used here.
- The proofs use published results on the decay of waves outside the hole, which are quoted and not proved again. For masses that are not small the source (Hintz and Klein) states them in a remark, not as a theorem.

The search for earlier work was limited; Section 9 of the paper says what was looked at. We make no claim of priority.

## Program
The proofs are by hand and do not use a computer. `programs/checks.py` computes K at three charges, for m = 0 and m = 2Λ/3, by two methods (scattering coefficients with a Runge-Kutta method; an exact identity with power series in the complex plane), compares it with the net power and with K_ext, and computes the decay rate of the classical field on the same black holes. It contains controls: known values, a wrong sign, and the gross in place of the net power. Floating-point arithmetic, no error bounds. About one or two minutes.

    cd programs
    pip install numpy scipy mpmath==1.4.1
    ./run_and_check.sh python3 checks.py

## Status
Not peer reviewed, and nobody outside the project has checked it. The proofs have not been formalized in a proof assistant. AI tools were used for assistance in all parts of this work: finding and writing the proofs, the program, the literature search, the internal checks and the text. The author takes responsibility for the content.

## Licence
Copyright (c) 2026 Arhan Canli (Quantavane). Text: CC BY 4.0 (`LICENSE`). Programs: MIT (`LICENSE-CODE`).
