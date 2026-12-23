# Weak causality and past support on free observable nets (PC-011822)

This package resolves PC-011822 on a connected globally hyperbolic spacetime $M$ for both the $U(1)$-invariant charged Klein–Gordon polynomial observable net $\mathcal A(M)=\mathcal F^{U(1)}$ and the parity-even free relativistic fermionic observable net (algebraic and $C^*$-norm-closed CAR, covering Dirac and self-dual Majorana fields).

## Summary of Results and Scope

- **Main Theorem.** On each physical observable net above, every weakly causal UCP update $\Phi:\mathcal A(M)\to\mathcal A(M)$ local to a compact set $K\subset M$ satisfies past-support non-increase (PSNI): $\Phi(\mathcal A(R_+))\subseteq\mathcal A(R_-)$ for all open, causally convex, globally hyperbolic regions $R_+\subset K_{\rm out}$ and $R_-\subset K_{\rm in}$ (possibly disconnected) with $\overline{R_+}\subset D(R_-)$.
- **Comparison with Prior Partial Work (`#4205`) and Matrix-Order Scope.** Prior partial work by Q. Qian and H.-M. Yu (*Weak causality implies PSNI for the parity-even CAR net*, Physics Commons `#4205`, accepted December 2026) established the parity-even CAR case under the Haag property via a two-copy state-sliced swap channel, while leaving open the intrinsic $U(1)$-invariant charged-scalar $*$-algebra because two-copy bosonic state-slicing fails intrinsic Kadison–Schwarz positivity on $\mathcal F^{U(1)}$. Here, the charged-scalar test $\Psi_\theta$ is a single-copy localized symplectic $SO(2)$ Cauchy-data rotation that acts as a unital $*$-algebra automorphism of $\mathcal A(M)=\mathcal F^{U(1)}$ (identically zero Kadison–Schwarz defect). It is therefore UCP simultaneously for the intrinsic sums-of-squares matrix order, the universal $*$-representation order, the inherited field-algebra order, and finite-mode regular Schrödinger quadratic-form positivity. In addition, the direct proofs dispense with the Haag property in both the charged-scalar and fermionic nets.
- **Spacetime Convention & UV Boundary.** The ambient globally hyperbolic spacetime $M$ is connected (standard convention in `[1, 4, 5, 6]`), while subregions $R_-$, $K^\perp$, and $H^\perp$ may have multiple connected components. Section 6 records the sharp ultraviolet boundary in spatial dimension $d\ge 2$, where Shale's criterion `[8]` and Powers–Størmer `[9]` prevent sharp Cauchy-slice probes $\Psi_\theta$ from extending to ultraweakly continuous (normal) maps on Fock von Neumann algebras.

## Contents

- `PC11822.pdf`: Complete illustrated 7-page paper with TikZ Cauchy-cut diagram and 10 verified primary references.
- `PC11822.tex`: Self-contained LaTeX source (`pdflatex -interaction=nonstopmode -halt-on-error PC11822.tex`, run twice).
- `PROOF.md`: Plain-text Markdown version synchronized with `PC11822.tex`.
- `check.py`: Deterministic pure-stdlib Python 3 verification script using exact integer and Gaussian-rational (`fractions.Fraction`) arithmetic.
- `checks.txt`: Exact deterministic stdout captured from `check.py`.
- `requirements.txt`: Runtime specification (Python 3 standard library only; no third-party dependencies required).
- `SHA256SUMS`: SHA-256 checksums covering every file in the directory except `SHA256SUMS`.

## Offline Reproduction

From inside the unpacked `PC11822/` directory:

```sh
shasum -a 256 -c SHA256SUMS
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -B check.py | diff -u checks.txt -
```

Both commands require no network access and zero third-party Python packages (assertions must remain enabled; do not pass `-O`). To recompile the PDF from source:

```sh
pdflatex -interaction=nonstopmode -halt-on-error PC11822.tex
pdflatex -interaction=nonstopmode -halt-on-error PC11822.tex
```

## What `check.py` Verifies

1. **Charged scalar CCR, gauge commutation, and matrix-order tests:** Exact integer 3-site simultaneous $SO(2)$ rotation ($T^T\Omega T = 25\Omega$, $[T, G] = 0$, $q$-only and discrete-diagonal negative controls), exact Gaussian-rational Kadison–Schwarz negativity (`-5504/625 < 0`) of two-copy scalar state-slicing on $\mathcal F^{U(1)}$, and exact zero Schwarz defect plus $M_2(\mathcal A)$ neutral matrix-square preservation for the single-copy symplectic automorphism $\Psi_\theta$.
2. **Fermionic CAR parity-graded Stinespring dilation (Dierckx–Fannes–Pogorzelska form):** All 36 exact CAR anticommutators on the 64-dimensional joint space, ungraded negative control, parity preservation, locality, and commutation with $\theta = \pi/2$ modes across all 32 even Clifford basis words for both pure Fock vacuum and tracial auxiliary states, plus exact rational Hermitian $LDL^*$ positive-semidefiniteness certificates for both $64\times 64$ Choi matrices (exact trace `8`).
3. **Causal support inclusion (Section 4 eq. (4)):** Exhaustive verification across all 357 labelled 5-element partial orders (13,540 admissible triples) confirming independent necessity of all three hypotheses `[0, 1, 2]`, plus an exact rational 1+1D Minkowski bilocal check across disconnected wedges of $H^\perp\cap E_{\rm out}$ (minimum spacelike margin `1/2`).
4. **Finite-mode symplectic extension (Section 6):** Exact rational $\mathrm{Sp}(10)$ lift of $T_\theta$ from a degenerate 3-dimensional subspace $U_1\subset\mathbb Q^{16}$ containing an isotropic vector.
5. **UV normality obstruction bounds (Section 6):** Exact rational bounds via Lagrange's identity certifying $d=1$ convergence versus $d=2$ logarithmic and $d=3$ linear divergence of $\|[M_c, P_1]\|_{\mathcal{HS}}^2$.

Finite algebraic and combinatorial checks confirm consistency of the finite-dimensional mechanisms and controls; the full infinite-dimensional spacetime proof is analytic and presented in `PC11822.pdf` and `PROOF.md`.
