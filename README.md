# Standalone Verification Artifact

Zero-dependency Python 3.9+ standard-library verification suite accompanying *Adaptively Secure KP-ABE for Odd-Prime Span Programs from Pure SXDH: Algebraic Compression, Matrix-Level Lower Bounds, and the Root-Entropy Barrier*.

## Contents

| File | Description |
|---|---|
| `verify_paper_artifact.py` | Standalone zero-dependency verification script (deterministic seed `2026122501`, Suites 1–6) |
| `expected_output.txt` | Exact captured console output for reproducibility cross-checking (excluding wall-clock runtime) |

## Reproduction

No third-party packages are required. Run cleanly in isolated mode (`-I -B`):

```bash
python3 -I -B verify_paper_artifact.py
```

Observed runtime: ~2.4 s on Apple Silicon (Python 3.9.6), completing **6/6 suites** with **0 assertion failures** and **0 false accepts**.

## Suite-to-Theorem Mapping (Table 4)

- **Suite 1 (Theorem 1 & Corollary 1):** Exact finite-tape TV histograms (`fractions.Fraction`), degenerate-free $(e_1, U)$ basis at $p=17, \sigma_A=4$, `FoldVecBlock-K` E2E (ABP and $G=3, h=2, s=1$ rational block), 16/16 fixture hybrid bijections ($E_0$, $\Phi_{q,m}$ + algebraic inverse, $s=1$ center with nonzero $\zeta'$ shifts, normal-root post-challenge bridge exercising both `choice_bit` $\in\{0,1\}$ on distinct Boolean predicates), and $\mathbb{F}_5$ `PartTree` telescoping on $T_1, T_2$ (8/8 fixed with 4 distinct diffs; 20/20 adaptive-$X$ exact).
- **Suite 2 (Theorem 1 — `DAG-Adjoint`):** Bit-exact cross-check of $O(N+E)$ reverse-mode `DAG-Adjoint` against `FoldVecBlockScheme.keygen_direct` on fan-out DAGs and $D\in\{16, 64, 256\}$ chains.
- **Suite 3 (Theorem 2):** Exhaustive $19{,}683$ $\mathbb{F}_3^{3\times 3}$ Krylov & adjugate equivalence, Direct Dual $Z$ ($d=1$ & degenerate rows), 4 SP families $\times$ 32 tapes ($p\in\{101, 257\}$) for Toeplitz $L'$, Direct Dual $Z$, Forward `Aff-S`, and Dual `Aff-S`, compiled Forward/Dual `FoldVec Aff-S` E2E (explicitly distinguishing compiled decryption agreement from raw projection misses), complementary-idempotent commutators, deterministic per-rank evaluation, and raw $K_k^*$ SP vs.\ $D=5k+1$ rewrite (640/640).
- **Suite 4 (Theorem 3):** Non-nilpotent trivial-spectrum & tight upper-triangular affine $\mathrm{GL}_d$ examples, Cauchy–Binet–Jacobi single-power determinant minors, and Guarded LUT SP $\equiv$ `LUT-Fold-K` on all 512/512 inputs.
- **Suite 5 (Theorem 4):** Selective `FoldBiRoot-K(4,4)` E2E + mixed-bit $x^\star$ message-swap and 2 transcript-dependent post-keys, direct rank-1 $\det=0$ event vs.\ uniform $\mathbb{F}_p^{4\times 4}$, and constrained $k$-Lin shift-space dimensions + spanning multi-basis $\dim=0$.
- **Suite 6:** Small-$n$ ($n=4..7$) meet-in-the-middle triangular baseline sanity check.

## Scope Note

All checks run in the exact $\mathbb{F}_p$ exponent model on finite test fixtures; the script does not instantiate elliptic-curve pairings and complements rather than replaces the mathematical proofs in Appendices A–E.

## SHA-256 Checksum

```text
4a3a75883e9cb6b3fb3f9fb28fe09916e90fd84994dacbb4ab1de6630202849d  verify_paper_artifact.py
```
