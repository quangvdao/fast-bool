# FastBool parameters

`tools/params` picks FastBool projection parameters with exact arithmetic. It
certifies a projection topology once, sizes it for each prime q and source
size n, and ranks the feasible points. This page lists the knobs, the
constraints and the current frontiers, and shows how to regenerate every file.

Every accepted check uses Python integers and `fractions.Fraction`. Floats
appear only in the screen (`screen.py`, `floatmodel.py`), in log2 values
printed for reading, and in tables marked "float". The certificate and radix
code is adapted from `fast-bool-paper` commit 048db09,
`experiments/optimizer/dense160_search.py`; `tools/params/exact.py` names the
copied functions and the sha256 of each source file.

## Knobs

| knob | symbol | range searched | where it enters |
|---|---|---|---|
| groups | g | 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 32, 40, 80, 160 | soundness (g independent copies), cap, all costs |
| depth | L | 2 to 16 | soundness, cap, Lean thresholds |
| widths | c_1..c_L | asymmetric: first width a, middle widths b, last width z = ceil(160/g) | soundness, cap, costs |
| terminal rule | | per-group integer cap: reveal every final coordinate, accept each group whose centered squared norm is at most C | soundness, cap |
| radices | d_i = 2^e_i | every composition of k = log2 n into L positive parts | costs, no-overflow |
| prime | q | p64 = 2^64 - 59, p128 = 2^128 - 1780711455 | modulus checks |
| source size | n = 2^k | k = 20 to 34 | cap, modulus checks, costs |

The soundness target is 2^-136 for the projection and 2^-40 for an honest
abort.

## Constraints

### Independent of q and n: the certificate

`python3 -m tools.params certify` builds the full CDF of the projected energy
for one topology (g, c_1..c_L, terminal rule) on the geometric grid a = 1/1024,
r = 33/32, with 192-bit masses rounded up, and finds the smallest grid point
rho = a^L r^e at which the failure probability is at most 2^-136. It uses the
paper's scalar estimate Pr[E' <= zQ] <= K^c e^(tz) with K = 681/1250 and
t = 25123/10000. The certificate stores rho, the failure fraction and the
next grid point's failure fraction (which exceeds 2^-136), so a reader can
check that rho is the smallest grid point. It is cached at
`certificates/<hash>.json`, where the hash covers the topology, the scalar and
the grid.

### Dependent on n: the honest cap

The per-group cap C is the smallest integer with
g * 2^40 * n^p * prod_i (c_i/2)_p <= C^p for some moment order p in 1..256.
It grows like n. The source threshold is Q0 = (C + 1)/rho.

### Dependent on q and n

| check | inequality | depends on |
|---|---|---|
| terminal cap below the comparison ceiling | 9C < q^2 | q, n |
| comparison chain never clips | 9 Q0 max_k prod_{i<=k} (121/500) c_i <= q^2 | q, n, widths |
| source threshold below the modulus | Q0 < q | q, n, topology |
| canonical defect does not wrap | n Q0 < (q - Q0)^2 | q, n, topology |
| no overflow at stage i | c_{i-1} d_i (tau_i - 1) <= (q-1)/2, with tau_i = 2^(L-i)(2 isqrt(C) + 1) and c_0 = 1 | q, n, widths, radices |

The first four come from the paper's proof (Section 3). The no-overflow check
is the hypothesis of `ctr_mul_eq_mul_ctr` in the Lean development
(`MultiStage/Lemmas/NoOverflow.lean`, thresholds from `Aerie/Params.lean`).
The paper's clipped-energy proof does not need it, so the tool reports every
frontier twice: with the check enforced (the default) and without it. It is
the only constraint that depends on the radices, so it turns the radix search
into a search with a per-stage upper bound on e_i.

### Radices must be powers of two

Since n = 2^k and prod d_i = n, unique factorization forces every d_i to be a
power of two. A radix such as 3 or 6 needs padding to prod d_i >= n.
Section 7 of `results/frontier-tables.md` bounds the possible gain: it lets
every d_i be any real number of at least 2 with prod d_i = n, which no padded
choice can beat.

## Costs

For radix exponents e_1..e_L with D_i = d_1 ... d_i:

| axis | formula | meaning |
|---|---|---|
| R1 | g c_1 | rows of the first layer |
| V | sum_i g c_{i-1} c_i d_i | entries of the public matrices |
| S | sum_{i<L} g c_i n / D_i | retained nonterminal prefix entries |
| W | sum_{i>=2} g c_{i-1} c_i n / D_{i-1} | forward work after the first layer |
| P | see `radix.verifier_products` | verifier extension-field products |

For each topology the radix search minimizes den(theta) V + num(theta) S
exactly by dynamic programming for theta in {0, 1/16, 1/4, 1, 4, 16, 1024},
subject to the no-overflow bounds. The frontier is the exact Pareto set over
(R1, V, S, W) of every resulting geometry.

FRONTIER_SECTION

## Regenerate

Run every command from the repository root. Heavy steps accept `-j` for the
number of worker processes.

```sh
# Regression test: the paper's point at n = 2^27, p64, and the engine table.
python3 -m unittest discover -s tools/params/tests -t .

# One topology.
python3 -m tools.params certify --groups 4 --widths 43,43,43,43,40
python3 -m tools.params size --groups 4 --widths 43,43,43,43,40 --prime p64 --log-n 27

# Full pipeline.
python3 -m tools.params screen --route paper -j 4     # float screen, about 25 min at -j 8
python3 -m tools.params candidates                    # results/candidates.json
python3 -m tools.params certify --candidates results/candidates.json -j 4
python3 -m tools.params params -j 4                   # params/p64, params/p128, results/exact-frontiers.json
python3 -m tools.params screen --route lean -j 4      # float screen with K = 21/40, t = 3
python3 -m tools.params report                        # results/frontier-tables.md, results/p128-only.json
python3 -m tools.params verify                        # re-check certificates and params exactly
python3 -m tools.params rank --prime p64 --log-n 27 --axes R1,V,S
```

`results/screen-*.json` (about 140 MB each) are not committed; the screen
regenerates them. `results/candidates.json` is committed, so the exact steps
can run without the screen.

## Output files

| file | content |
|---|---|
| `certificates/<hash>.json` | one exact certificate per topology |
| `params/<prime>/n<k>.json` | for one (q, n): the selected engine-family point with Q0 and rho as exact fractions, the exact frontier, the pool size, provenance |
| `results/exact-frontiers.json` | exact frontiers with and without the no-overflow check, and why each infeasible topology fails |
| `results/frontier-tables.md` | every table on this page and more |
| `results/p128-only.json` | every topology feasible under p128 but not p64: exact (certified pool) and float (screen) |

Each params file records the tool version, the commit, the sha256 of every
source file of the tool and the inputs in a `provenance` block.
