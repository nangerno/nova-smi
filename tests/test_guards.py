"""Tests for the defensive fixes found by code review.

Each one covers a path that costs the whole epoch when it goes wrong, and that
never runs in a healthy local run -- so only a test pins the behaviour down.

    python3 -I test_guards.py [--variant /root/nova-lab/variant]
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time

import numpy as np

FAILURES = []


def check(name, condition, detail=""):
    if condition:
        print(f"  ok   {name}")
    else:
        print(f"  FAIL {name} {detail}")
        FAILURES.append(name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    parser.add_argument("--challenge",
                        default="/root/nova-lab/challenges/fixed_v1/input.json")
    args = parser.parse_args()
    sys.path.insert(0, os.path.abspath(args.variant))
    cfg = json.load(open(args.challenge))["config"]

    gate = importlib.import_module("submission_gate")
    portfolio = importlib.import_module("portfolio")
    pacq = importlib.import_module("portfolio_acquisition")
    print(f"loaded from {args.variant}")

    # ---- 1. gate: a missing helper disables its rule, not every write --------
    names = [f"rxn:1:{i}" for i in range(int(cfg["num_molecules"]))]
    saved = {k: getattr(gate, k) for k in
             ("get_smiles", "check_filters", "validate_thresholds",
              "find_chemically_identical", "compute_fingerprint_entropy")}
    try:
        gate.get_smiles = None
        gate._WARNED.clear()
        why = gate.reject_reason(names, cfg)
        check("missing get_smiles still permits a write", why is None, f"got {why!r}")
        check("wrong count still rejected with a helper missing",
              gate.reject_reason(names[:5], cfg) is not None)
        check("duplicate names still rejected with a helper missing",
              gate.reject_reason([names[0]] * len(names), cfg) is not None)
        # one missing symbol must not null the others
        for key, value in saved.items():
            setattr(gate, key, value)
        gate.compute_fingerprint_entropy = None
        gate._WARNED.clear()
        check("other helpers survive one missing symbol",
              gate.get_smiles is not None and gate.check_filters is not None)
    finally:
        for key, value in saved.items():
            setattr(gate, key, value)

    # ---- 2. gate: string-typed thresholds must not raise --------------------
    stringy = dict(cfg, tanimoto_max_threshold="0.9", entropy_min_threshold="0.35")
    try:
        why = gate.reject_reason(names, stringy)
        check("string thresholds do not raise", True)
    except Exception as exc:  # noqa: BLE001
        check("string thresholds do not raise", False, f"{type(exc).__name__}: {exc}")

    # ---- 3. portfolio.select honours its total budget ----------------------
    rng = np.random.default_rng(0)
    n_rec, n_bits = 400, portfolio.N_AP
    recs = []
    for i in range(n_rec):
        recs.append({
            "ap_bits": np.sort(rng.choice(n_bits, size=18, replace=False)).astype(np.int64),
            "rule_bits": np.sort(rng.choice(2048, size=20, replace=False)).astype(np.int64),
            "inchikey": f"K{i}",
            "rxn": i % 9,
            "name": f"rxn:{i % 9}:{i}",
        })
    values = rng.normal(0, 1, n_rec)
    budget = 1.0
    started = time.time()
    try:
        portfolio.select(recs, values, 100, 0.9, 0.35, seconds=budget)
        elapsed = time.time() - started
        # Four swap loops at the full budget each would be ~4x over; allow
        # generous slack for the un-clocked seeds themselves.
        check("select respects its budget", elapsed < budget * 3.5,
              f"took {elapsed:.2f}s for a {budget}s budget")
    except Exception as exc:  # noqa: BLE001
        check("select ran", False, f"{type(exc).__name__}: {exc}")

    # ---- 4. non-finite rows never reach the uplift -------------------------
    cand = [dict(r) for r in recs[:200]]
    mean = rng.normal(0, 1, len(cand))
    sd = np.abs(rng.normal(1, 0.2, len(cand)))
    mean[3] = np.nan
    sd[7] = np.nan
    incumbents = [dict(r, y=float(v)) for r, v in zip(recs[:100], values[:100])]
    uplift, seats, stats = pacq.shadow_uplift(cand, mean, sd, incumbents, 0.9, 0.35)
    check("uplift is finite with NaN inputs present", np.isfinite(uplift).all(),
          f"{np.count_nonzero(~np.isfinite(uplift))} non-finite")

    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {', '.join(FAILURES)}")
        sys.exit(1)
    print("OK")


if __name__ == "__main__":
    main()
