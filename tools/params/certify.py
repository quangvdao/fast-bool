"""Stage 1: certify a topology. The certificate depends on neither q nor n.

A certificate states: for every fixed source with centered energy at least
Q0 = (C+1)/rho, all g groups pass their integer cap C with probability at
most 2^-136, where rho = a^L r^e is the grid point it records. The statement
is conditional on the supplied scalar estimates (paper Section 3) and on the
support condition, which the sizing stage checks for each q.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import exact
from .model import REPO, SOUNDNESS_BITS, Topology, frac, provenance, short_hash

CERT_DIR = REPO / "certificates"


def certificate_inputs(top: Topology, s: exact.Scalar = exact.PAPER,
                       bits: int = SOUNDNESS_BITS) -> dict:
    return {"schema": "fastbool-topology-certificate/1", "topology": top.as_json(),
            "scalar": s.as_json(), "projection_bits": bits}


def certificate_hash(top: Topology, s: exact.Scalar = exact.PAPER,
                     bits: int = SOUNDNESS_BITS) -> str:
    return short_hash(certificate_inputs(top, s, bits))


def compute(top: Topology, s: exact.Scalar = exact.PAPER, bits: int = SOUNDNESS_BITS) -> dict:
    """Run the exact certificate. Returns a JSON-ready dict (certified or not)."""
    exact.scalar_self_check(s)
    inputs = certificate_inputs(top, s, bits)
    lower = exact.certify_lower(s, top.widths, top.groups, bits)
    out = {**inputs, "hash": short_hash(inputs)}
    if lower is None:
        out["certified"] = False
        out["reason"] = "zero-atom mass alone exceeds the 2^-bits budget"
        return out
    rho = exact.rho_of(s, top.depth, lower["rho_grid_exponent"])
    out.update({
        "certified": True,
        "rho_grid_exponent": lower["rho_grid_exponent"],
        "rho": frac(rho),
        "rho_expression": f"({frac(s.a)})^{top.depth}*({frac(s.r)})^{lower['rho_grid_exponent']}",
        "failure_numerator": str(lower["failure_numerator"]),
        "failure_denominator": str(lower["failure_denominator"]),
        "next_failure_numerator": str(lower["next_failure_numerator"]),
        "exact_checks": {
            "failure^g * 2^bits <= denominator^g": True,
            "next grid point fails": True,
        },
        "projection_bits_approx": lower["projection_bits_approx"],
        "atom_barrier_bits_approx": lower["atom_barrier_bits_approx"],
        "distribution_bins": lower["distribution_bins"],
        "provenance": provenance({"stage": "certify"}),
    })
    return out


def verify(cert: dict) -> bool:
    """Re-check a stored certificate's integer inequalities from its own numbers,
    then recompute it and compare."""
    if not cert.get("certified"):
        return True
    g = cert["topology"]["groups"]
    bits = cert["projection_bits"]
    a = int(cert["failure_numerator"])
    b = int(cert["failure_denominator"])
    nxt = int(cert["next_failure_numerator"])
    assert a**g * 2**bits <= b**g
    assert nxt**g * 2**bits > b**g
    top = Topology.from_json(cert["topology"])
    fresh = compute(top)
    for key in ("rho_grid_exponent", "rho", "failure_numerator", "failure_denominator",
                "next_failure_numerator"):
        assert fresh[key] == cert[key], key
    return True


def load_or_compute(top: Topology, cache: bool = True) -> dict:
    h = certificate_hash(top)
    path = CERT_DIR / f"{h}.json"
    if path.exists():
        cert = json.loads(path.read_text())
        assert cert["hash"] == h
        return cert
    cert = compute(top)
    if cache:
        CERT_DIR.mkdir(exist_ok=True)
        path.write_text(json.dumps(cert, indent=1) + "\n")
    return cert


def load(h: str) -> dict:
    return json.loads((CERT_DIR / f"{h}.json").read_text())
