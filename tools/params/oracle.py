"""Write the Python oracle's answers for the Rust crate's agreement tests.

Run from the repository root:

    python3 -m tools.params oracle

It writes crates/fastbool-params/tests/fixtures/oracle.json: exact
certificates and sized records (both primes, n = 2^20, 2^27, 2^34, with and
without the no-overflow bound) for a few topologies, and the time each
certificate took in this Python process.
"""
from __future__ import annotations

import json
import time

from . import certify
from .model import PRIMES, REPO, Topology
from .size import size

TOPOLOGIES = [
    Topology(4, (43, 43, 43, 43, 40)),     # the paper's point
    Topology(1, (157, 160)),
    Topology(2, (80, 80, 80)),
    Topology(5, (35, 35, 32)),
    Topology(10, (24, 24, 24, 16)),
    Topology(16, (15,) + (17,) * 10 + (10,)),
    Topology(10, (24,) * 15 + (16,)),
]
LOG_NS = (20, 27, 34)
OUT = REPO / "crates/fastbool-params/tests/fixtures/oracle.json"


def main():
    records = []
    for top in TOPOLOGIES:
        t = time.perf_counter()
        cert = certify.compute(top)
        seconds = time.perf_counter() - t
        cert.pop("provenance", None)
        sized = []
        for prime in PRIMES:
            for log_n in LOG_NS:
                for overflow in (True, False):
                    rec = size(cert, prime, log_n, overflow=overflow)
                    sized.append({k: rec[k] for k in (
                        "prime", "log_n", "cap_per_group", "honest_moment_order",
                        "source_threshold_Q0", "comparison_prefix_max", "checks",
                        "overflow_enforced", "overflow_exponent_bounds", "feasible",
                        "geometries")})
        records.append({"topology": top.as_json(), "python_certify_seconds": seconds,
                        "certificate": cert, "sized": sized})
        print(f"{top.label()}: {seconds:.2f} s", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"topologies": records}, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(REPO)}")
