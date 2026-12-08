# FastBool parameters

The `fastbool-params` crate picks FastBool projection parameters with exact
arithmetic. It certifies a projection topology once, sizes it for any prime q
and source size n, and searches the topology space for Pareto frontiers. The
`fastbool` crate loads its parameters from the crate's JSON files or sizes
them at runtime. The Python package `tools/params` is the crate's test oracle.

This page lists the knobs and the constraints, says which constraints depend
on q and n, summarizes the current frontiers, and shows how to regenerate
every file.

## The crate

`crates/fastbool-params` has three layers.

1. **Certify** a topology (`certify`, `Certifier`). The certificate is the
   smallest grid point rho at which the exact lower tail of the projected
   energy is at most 2^-136. It depends only on the topology, takes about
   20 ms for the paper's point, and is stored as `certificates/<hash>.json`.
2. **Size** a certificate for a prime q and n = 2^k (`size`, `size_with`,
   `size_all`). This computes the honest cap, Q0, every modulus check, the
   per-stage no-overflow check and the exact radix search. It takes about a
   millisecond and is meant to run at runtime. A failure returns an
   `Infeasible` value that names the failing inequality.
3. **Search** (`search::run`, the `fastbool-params search` binary). It
   enumerates topologies, screens them with a float model, certifies the
   candidates near the frontier, sizes the certified pool for each (q, n),
   and writes the frontiers and params files.

Every accepted inequality uses exact integers (`num-bigint` and fixed-width
limb vectors). Floats appear only in the screen, in ranking the honest cap's
moment orders (as the Python oracle does), and in fields whose names end in
`_approx` or `_bits`.

### Public API

```rust
// Certificates (independent of q and n).
pub fn certify(top: &Topology) -> Result<Certificate, CertifyError>;
pub fn certificate_hash(top: &Topology) -> String;
impl Certificate {
    pub fn check(&self) -> Result<(), CertifyError>;            // stored inequalities
    pub fn recompute_matches(&self) -> Result<(), CertifyError>; // recertify and compare
}

// Sizing (any prime q as a BigUint, any log_n).
pub fn size(q: &BigUint, log_n: u32, cert: &Certificate) -> Result<Parameters, Infeasible>;
pub fn size_with(q: &BigUint, log_n: u32, cert: &Certificate, opts: &SizeOptions)
    -> Result<Parameters, Infeasible>;
impl Parameters { pub fn check(&self) -> Result<(), Infeasible>; } // full exact recheck
impl Infeasible { pub fn name(&self) -> &'static str; }

// Params files.
impl ParamsFile {
    pub fn load(bytes: &[u8]) -> Result<(ParamsFile, [u8; 32]), String>; // parse, recheck, SHA-256
    pub fn check(&self) -> Result<(), String>;
}
```

`SizeOptions` sets `theta` (the radix search minimizes `den(theta) V + num(theta) S`,
default `theta = 1`), `enforce_overflow` (whether the no-overflow check is
enforced, default `true`), and `max_first_exp` (optional upper bound on the
first-stage radix exponent `e_1`, default `Some(DEFAULT_MAX_FIRST_EXP)` =
`Some(15)`, which bounds `V_1` for near-constant verification and keeps
layer-1 values inside `i16`). The modules `cap`, `radix`, `size` and `model`
expose the pieces: `joint_energy_cap`, `radix::optimize`, `radix::no_overflow`,
`size::topology_checks` and the primes `model::p64()` and `model::p128()`.

The `search`, `screen` and `report` modules and the binary need the default
`parallel` feature (rayon). `fastbool` depends on the crate with
`default-features = false`.

### Use from `fastbool`

`fastbool::params::Parameters` has three constructors:

- `Parameters::from_json::<F>(bytes)` loads `params/<prime>/n<k>.json`,
  rejects a file whose prime is not `F::MODULUS`, recomputes and verifies the
  certificate's lower-tail CDF, rechecks every sizing inequality exactly, and
  keeps the file's SHA-256. `encode()` appends that hash, so the transcript
  binds the file.
- `Parameters::sized::<F>(log_n, &certificate)` recomputes and verifies the
  certificate's lower-tail CDF and sizes it at runtime.
- `Parameters::balanced(log_n)` is a precomputed table of the balanced
  family. The crate reproduces it exactly for log_n = 20 to 34, and a test
  checks that.

`Parameters::validate::<F>()` rechecks every inequality that involves n, the
cap or the modulus, including the no-overflow bound.

## Knobs

| knob | symbol | range searched | where it enters |
|---|---|---|---|
| groups | g | 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 32, 40, 80, 160 | soundness (g independent copies), cap, all costs |
| depth | L | 2 to 16 | soundness, cap, no-overflow thresholds |
| widths | c_1..c_L | first width a, middle widths b, last width z = ceil(160/g) | soundness, cap, costs |
| terminal rule | | per-group integer cap: reveal every final coordinate and accept a group whose centered squared norm is at most C | soundness, cap |
| radices | d_i = 2^e_i | every composition of k = log2 n into L parts | costs, no-overflow |
| prime | q | p64 = 2^64 - 59, p128 = 2^128 - 1780711455 | modulus checks |
| source size | n = 2^k | k = 20 to 34 | cap, modulus checks, costs |

The soundness target is 2^-136 for the projection and 2^-40 for an honest
abort.

The screen enumerates, for each (g, L, b), the narrowest first width a_min
that passes the float soundness screen, keeps a in {a_min, a_min + 1,
a_min + 2} and the uniform a = b, and lets b range over [floor(140/g),
ceil(320/g)] (up to 8z for g >= 32). This keeps 28,181 topologies.

## Constraints

### Independent of q and n: the certificate

The certificate builds the full distribution of the projected energy for one
topology on the geometric grid a = 1/1024, r = 33/32, with 192-bit masses
rounded up, and finds the smallest grid point rho = a^L r^e at which the
failure probability is at most 2^-136. It uses the earlier clipped-energy
scalar estimate Pr[E' <= zQ] <= K^c e^(tz) with K = 681/1250 and
t = 25123/10000 (`Scalar::PAPER`; the published paper's Section 3 and Lean
repository certify the same schedules and caps using K = 21/40, t = 3 with
a collapse term and the no-overflow bound). The certificate stores rho, the
failure fraction and the next grid point's failure fraction (which exceeds
2^-136), so a reader can check that rho is the smallest grid point. The hash
covers the topology, the scalar and the grid.

The exp table that bounds e^(t a r^j) uses a degree-128 Taylor bound, which
covers only grid points with t a r^j < 130. Very wide layers need more grid
points and fail with `WidthTooLarge`; in the search every such failure had a
width of 213 or more. The Python oracle has the same limit.

### Dependent on n: the honest cap

The per-group cap C is the smallest integer with
g 2^40 n^p prod_i (c_i/2)_p <= C^p for the best moment order p in 1..256.
It grows like n. The source threshold is Q0 = (C + 1)/rho.

### Dependent on q and n

| check (`Infeasible` name) | inequality | depends on |
|---|---|---|
| `terminal_cap_below_comparison_ceiling` | 9C < q^2 | q, n |
| `comparison_chain_never_clips` | 9 Q0 max_k prod_{i<=k} (121/500) c_i <= q^2 | q, n, widths |
| `source_threshold_below_modulus` | Q0 < q | q, n, topology |
| `canonical_defect_no_wrap` | n Q0 < (q - Q0)^2 | q, n, topology |
| `no_overflow` at stage i | c_{i-1} d_i (tau_i - 1) <= (q-1)/2, with tau_i = 2^(L-i) (2 isqrt(C) + 1) and c_0 = 1 | q, n, widths, radices |

The first four come from the earlier clipped-energy certificate (`Scalar::PAPER`).
The no-overflow check is the hypothesis of `ctr_mul_eq_mul_ctr` in the Lean
development (`MultiStage/Lemmas/NoOverflow.lean` in
<https://github.com/quangvdao/projection-certificates>) and Section 3 of the
paper. Our thresholds are at least those of `FastBool/Params.lean`, so the
check implies the fan-in condition of the FastBool proof.
The clipped-energy proof does not need it, so the search reports every
frontier twice: with the check enforced (`overflow`, the default) and without
it (`free`). It is the only check that depends on the radices, so the radix
search gets a per-stage upper bound on e_i.

### Radices are powers of two

Since n = 2^k and prod d_i = n, unique factorization forces every d_i to be a
power of two. A radix such as 3 or 6 needs padding to prod d_i >= n. Section
7 of `results/frontier-tables.md` bounds the gain: it lets every d_i be any
real number of at least 2 with prod d_i = n, which no padded choice can beat.
The bound is a float estimate on an exponent grid of 1/16. It allows at most
4.8% savings at n = 2^27, 1.1% at 2^20 and 0.2% at 2^34.

## Costs

For radix exponents e_1..e_L with D_i = d_1 ... d_i:

| axis | formula | meaning |
|---|---|---|
| R1 | g c_1 | rows of the first layer |
| V | sum_i g c_{i-1} c_i d_i | entries of the public matrices |
| S | sum_{i<L} g c_i n / D_i | retained nonterminal prefix entries |
| W | sum_{i>=2} g c_{i-1} c_i n / D_{i-1} | forward work after the first layer |
| P | `radix::verifier_products` | verifier extension-field products |

For each topology the radix search minimizes den(theta) V + num(theta) S
exactly by dynamic programming for theta in {0, 1/16, 1/4, 1, 4, 16, 1024},
subject to the no-overflow bounds. A frontier is the exact Pareto set over
(R1, V, S, W) of every resulting geometry.

## Current frontiers

The search certified 2,315 of 2,373 candidate topologies. Of the other 58,
54 have a width above the exp table's range and 4 (`5x(32,40^k,32)`, from the
curated list) miss 2^-136 even as rho goes to 0. `results/frontier-tables.md`
has every frontier table; the numbers below come from it.

### Frontier sizes (exact, certified pool)

| n | p64, overflow | p128, overflow | new under p128 | largest gap | p64, free | p128, free |
|--:|--:|--:|--:|--:|--:|--:|
| 2^20 | 292 | 292 | 0 | 1.0000 | 292 | 292 |
| 2^27 | 495 | 509 | 81 | 1.0267 | 505 | 509 |
| 2^34 | 529 | 672 | 253 | 1.2062 | 566 | 672 |

A p128 point counts as new when no p64 frontier point is at most as large on
all four axes. Its gap is min over p64 frontier points y of max over axes of
y_axis / x_axis, so a gap of 1.0267 means every p64 point is at least 2.67%
worse than it on some axis.

### Best scalarized points (exact, no-overflow enforced)

| n | objective | p64 | p128 |
|--:|---|---|---|
| 2^27 | min R1 | 1x(156,160^6) R1 = 156 | same |
| 2^27 | min V + S | 4x(40,47^4,40) [14,4,3,2,2,2]: V = 2,913,216, S = 1,422,768 | same |
| 2^27 | min V + 4S | 3x(53,57^4,54) [15,4,3,2,2,1]: V = 5,529,540, S = 702,222 | same |
| 2^34 | min V + S | 3x(53,57^5,54) [17,6,3,2,2,2,2]: V = 21,652,356, S = 21,248,796 | same |
| 2^34 | min V | 12x(18^9,14): V = 300,672 | 12x(17,19^13,14): V = 249,264 |

The engine's point 4x(43^4,40) [14,4,3,3,3] at 2^27 (R1 = 172, V = 3,109,760,
S = 1,509,472, W = 64,903,168) is certified and feasible for both primes but
is not on either frontier. Thirteen certified geometries beat it on all four
axes, for example 4x(41,43^3,40) [14,4,3,3,3] with R1 = 164 and V, S and W
about 4.4% lower.

### Shapes feasible under p128 but not p64

At n = 2^27 with the no-overflow check, 402 certified topologies are feasible
under p128 and not under p64. Most fail p64 only on `no_overflow`. 30 of them
have a geometry on the p128 frontier, and all 81 new frontier points have
depth 7 to 15. Without the no-overflow check, 56 topologies are p128-only and
7 frontier points are new (gap at most 1.0128). The float screen agrees: at
2^27 it finds 10,710 p128-only (topology, n) pairs with the check and 3,337
without it, with largest gap 1.0267. `results/exact-frontiers.json` lists
every certified p128-only topology for every n, and
`results/screen-paper.json` lists every screened one.

### Uncertified float estimate with the Lean constants

Section 5 of the tables repeats the screen with K = 21/40, t = 3, the
collapse term 2^-c_i per stage and no clipping check. These numbers are
float estimates and nothing certifies them. At n = 2^27 the best V + S drops
from 4,335,984 (4x(40,47^4,40)) to 4,030,680 (5x(30,38^4,32)), about 7%, and
the smallest R1 drops from 156 to 147. Both primes give the same scalarized
points.

## Regenerate

Run builds, tests and searches on a machine with spare cores. Every command
runs from the repository root. `RAYON_NUM_THREADS` bounds the threads.

```sh
# Tests: agreement with the Python oracle, the paper's point, the engine table.
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

# One topology.
cargo run --release -p fastbool-params -- certify --groups 4 --widths 43,43,43,43,40
cargo run --release -p fastbool-params -- size --groups 4 --widths 43,43,43,43,40 --prime p64 --log-n 27

# Everything: params/, certificates/, results/ (about 2 minutes on 4 threads).
RAYON_NUM_THREADS=4 cargo run --release -p fastbool-params -- search --log-n 20-34

# Recheck every certificate and params file exactly (--recompute recertifies).
cargo run --release -p fastbool-params -- verify --recompute

# Time one certificate.
cargo run --release -p fastbool-params -- bench-certify --groups 4 --widths 43,43,43,43,40
```

Outside a git checkout, set `FASTBOOL_PARAMS_COMMIT` to the commit the code
came from; the search records it in every file's `provenance`.

On a Mac with 4 threads, the search spends about 24 s on the paper screen,
22 s on the Lean-constant screen, 36 s certifying 2,373 candidates and 17 s
sizing the pool for 2 primes and 15 values of n.

## Output files

| file | content |
|---|---|
| `certificates/<hash>.json` | one exact certificate for each topology a frontier or a params file uses |
| `params/<prime>/n<k>.json` | for one (q, n): the selected engine-family point with Q0 and rho as exact fractions, its certificate, the exact frontier with the no-overflow check, the pool size and provenance |
| `results/exact-frontiers.json` | compact exact frontiers with and without the no-overflow check, infeasibility reasons, every certified p128-only topology, timings |
| `results/frontier-tables.md` | the tables on this page and more |
| `results/screen-<route>.json` | float screen frontiers and p128-only shapes (not committed, about 15 MB each) |

The search caches certificates in `results/cache/` (not committed).

## Python oracle

`tools/params` is the original Python implementation and now serves as the
test oracle. It uses Python integers and `fractions.Fraction` for every
accepted check. Its certificate and radix code is adapted from
`fast-bool-paper` commit 048db09, `experiments/optimizer/dense160_search.py`;
`tools/params/exact.py` names the copied functions and the SHA-256 of each
source file.

```sh
python3 -m unittest discover -s tools/params/tests -t .   # paper point and engine table
python3 -m tools.params oracle   # writes crates/fastbool-params/tests/fixtures/oracle.json
python3 -m tools.params certify --groups 4 --widths 43,43,43,43,40
python3 -m tools.params size --groups 4 --widths 43,43,43,43,40 --prime p64 --log-n 27
```

The fixture holds exact certificates and sized records for 7 topologies, both
primes, n = 2^20, 2^27 and 2^34, with and without the no-overflow check.
`crates/fastbool-params/tests/oracle.rs` compares them with the crate field
by field.

Certifying one topology on the same Mac takes:

| topology | Python, fresh process | Rust, fresh certifier, 4 threads | Rust, 1 thread |
|---|--:|--:|--:|
| 4x(43^4,40) (paper) | 0.96 s | 17 ms | 21 ms |
| 1x(157,160) | 0.93 s | 17 ms | 18 ms |
| 16x(15,17^10,10) | 2.78 s | 54 ms | 117 ms |
| 10x(24^15,16) | 6.33 s | 108 ms | 286 ms |

The Python pipeline (`screen`, `candidates`, `certify --candidates`, `params`,
`report`) still runs, but it needs hours where the crate needs minutes.
