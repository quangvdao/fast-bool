"""Command line: python3 -m tools.params <command> ...

  certify   certify one topology, or every topology in a candidates file
  size      size one certified topology for one prime and one n
  params    write params/<prime>/n<k>.json for every prime and n
  rank      print the Pareto set from params files
  screen    float screen of the broad topology space (investigation)
  candidates  collect topologies to certify from screen results
  report    write the investigation tables (results/*.md, results/*.json)
  verify    re-check certificates and params files exactly

See docs/params.md.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .model import REPO


def parse_widths(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in text.split(","))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -m tools.params")
    sub = ap.add_subparsers(dest="command", required=True)

    c = sub.add_parser("certify")
    c.add_argument("--groups", type=int)
    c.add_argument("--widths", type=parse_widths)
    c.add_argument("--candidates", type=Path)
    c.add_argument("-j", "--jobs", type=int, default=8)

    s = sub.add_parser("size")
    s.add_argument("--groups", type=int, required=True)
    s.add_argument("--widths", type=parse_widths, required=True)
    s.add_argument("--prime", choices=["p64", "p128"], required=True)
    s.add_argument("--log-n", type=int, required=True)
    s.add_argument("--no-overflow", action="store_true",
                   help="do not enforce the Lean per-stage no-overflow bound")

    p = sub.add_parser("params")
    p.add_argument("-j", "--jobs", type=int, default=8)

    r = sub.add_parser("rank")
    r.add_argument("--prime", choices=["p64", "p128"], required=True)
    r.add_argument("--log-n", type=int, required=True)
    r.add_argument("--axes", default="R1,V,S,W")
    r.add_argument("--limit", type=int, default=0)

    sc = sub.add_parser("screen")
    sc.add_argument("--route", choices=["paper", "lean"], default="paper")
    sc.add_argument("-j", "--jobs", type=int, default=8)
    sc.add_argument("--log-n", type=str, default="20-34")
    sc.add_argument("--output", type=Path)

    cd = sub.add_parser("candidates")
    cd.add_argument("--screen", type=Path, default=REPO / "results/screen-paper.json")
    cd.add_argument("--output", type=Path, default=REPO / "results/candidates.json")

    rp = sub.add_parser("report")
    sub.add_parser("oracle")

    v = sub.add_parser("verify")
    v.add_argument("--recompute", action="store_true",
                   help="also recompute every certificate from scratch (slow)")

    args = ap.parse_args(argv)
    if args.command == "certify":
        from . import pipeline
        pipeline.cmd_certify(args)
    elif args.command == "size":
        from . import pipeline
        pipeline.cmd_size(args)
    elif args.command == "params":
        from . import pipeline
        pipeline.cmd_params(args)
    elif args.command == "rank":
        from . import pipeline
        pipeline.cmd_rank(args)
    elif args.command == "screen":
        from . import screen
        lo, _, hi = args.log_n.partition("-")
        log_ns = range(int(lo), int(hi or lo) + 1)
        out = args.output or REPO / f"results/screen-{args.route}.json"
        screen.run(args.route, args.jobs, log_ns, out)
    elif args.command == "candidates":
        from . import pipeline
        pipeline.cmd_candidates(args)
    elif args.command == "report":
        from . import report
        report.main()
    elif args.command == "oracle":
        from . import oracle
        oracle.main()
    elif args.command == "verify":
        from . import pipeline
        pipeline.cmd_verify(args)


if __name__ == "__main__":
    sys.exit(main())
