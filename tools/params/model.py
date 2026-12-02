"""Shared definitions: primes, topologies, hashing, provenance."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess

VERSION = "1.0.0"
REPO = Path(__file__).resolve().parents[2]
PACKAGE = Path(__file__).resolve().parent

PRIMES = {
    # Akita fp64 prime; challenges in Ext2 with u^2 = 2.
    "p64": (1 << 64) - 59,
    # Akita Prime128Offset6A23801F.
    "p128": (1 << 128) - 1780711455,
}
LOG_N_RANGE = range(20, 35)
SOUNDNESS_BITS = 136
HONEST_BITS = 40
TERMINAL_RULE = "per-group-integer-cap"
TERMINAL_RULE_TEXT = ("Reveal every final coordinate; each group's centered integer "
                      "energy must be at most the cap.")


@dataclass(frozen=True)
class Topology:
    groups: int
    widths: tuple[int, ...]
    terminal_rule: str = TERMINAL_RULE

    @property
    def depth(self) -> int:
        return len(self.widths)

    @property
    def first_layer_rows(self) -> int:
        return self.groups * self.widths[0]

    @property
    def terminal_coordinates(self) -> int:
        return self.groups * self.widths[-1]

    def as_json(self) -> dict:
        return {"groups": self.groups, "widths": list(self.widths),
                "terminal_rule": self.terminal_rule}

    @staticmethod
    def from_json(d: dict) -> "Topology":
        return Topology(int(d["groups"]), tuple(int(c) for c in d["widths"]),
                        d.get("terminal_rule", TERMINAL_RULE))

    def label(self) -> str:
        return f"{self.groups}x{compact_widths(self.widths)}"


def compact_widths(widths) -> str:
    """(43,43,43,43,40) -> '43^4,40'."""
    parts = []
    i = 0
    while i < len(widths):
        j = i
        while j < len(widths) and widths[j] == widths[i]:
            j += 1
        parts.append(f"{widths[i]}^{j - i}" if j - i > 1 else f"{widths[i]}")
        i = j
    return "(" + ",".join(parts) + ")"


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def short_hash(obj) -> str:
    return hashlib.sha256(canonical(obj)).hexdigest()[:20]


def git_commit() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True,
                                  text=True, check=True).stdout.strip()
        except Exception:
            return None
    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--", "tools/params")
    if commit is None and os.environ.get("FASTBOOL_PARAMS_COMMIT"):
        # Runs on a remote host from an rsync'd copy: the caller names the
        # commit, and source_sha256 below lets anyone check the copy matches it.
        return {"commit": os.environ["FASTBOOL_PARAMS_COMMIT"], "commit_source": "environment",
                "host": platform.node(), "tools_params_dirty": None}
    return {"commit": commit, "tools_params_dirty": bool(status) if status is not None else None}


def source_hashes() -> dict:
    return {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(PACKAGE.glob("*.py"))}


def provenance(inputs: dict) -> dict:
    return {"tool": "tools.params", "version": VERSION, **git_commit(),
            "python": platform.python_version(), "source_sha256": source_hashes(),
            "copied_from": {
                "fast-bool-paper commit": "048db09414f43f3b35e848f7e5ded701f182364e",
                "experiments/optimizer/dense160_search.py":
                    "128aa64daf9792ae293fe270e7b6bcd4f7741f35b509a86d90bd76c05b612f94",
                "experiments/optimizer/parameters.py":
                    "07fea39087bd3a5c7f94423037637b4136d03c55565ce698e0754f6d0afef07d",
                "experiments/analysis/tail_bounds.py":
                    "4ba22d243f51824ea9632abf21ecc6de2753c4a15bb9548f19cfbd4945578898",
                "evidence/check_radix_optimization.py":
                    "b33ce4f53e9eb4c6dacf84a49b52d47c78397c607a6fec8a89292a66d6a0bbe2"},
            "inputs": inputs}


def frac(x) -> str:
    return f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator)
