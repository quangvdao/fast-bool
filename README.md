# fast-bool

Optimized kernels for FastBool, a Booleanity check for sumcheck-based proof
systems that uses an integer lift and structured ternary projections in place
of the eq-weighted check.

This repository is private and under construction. It will hold:

- a portable reference implementation and per-architecture kernels
  (NEON, SME, AVX2, AVX-512);
- the benchmark harness behind the paper's tables;
- Lean certificates for the soundness and completeness of the structured
  projections.

The paper lives in the separate `fast-bool-paper` repository. Both will be made
public together when ready.
