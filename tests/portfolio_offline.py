"""Replay a finished run's portfolio writes offline, under alternative settings.

`portfolio.select` is deterministic given records, values and a budget it does
not exhaust, so re-running it on a saved run's scored.jsonl isolates the
selection stage from search noise completely: every arm sees the identical
260-290 measured molecules.  That matters because the search A/B's per-seed
noise (sd ~0.5) is five times the margin the contest needs, while this stage
can be measured exactly.

The replay mirrors `Miner.write_portfolio`: for each round it selects over the
molecules measured so far and keeps a write only when it beats the last one, so
the figure reported is the same quantity the validator scores (the ledger's
last_write.value).  The shipped arm is checked against the run's own recorded
value and entropy, which is what makes the replay trustworthy -- including the
featurisation, done here with the same two rdkit generators `chem.featurize`
uses rather than by importing chem, which pulls in nova_miner.

Runs on an idle machine on purpose.  `portfolio.select`'s matrix products take
every BLAS thread available, which on the pod competes with the miner under
test however it is niced.

    python3 -I portfolio_offline.py --runs <dir of run_id/arm/scored.jsonl>
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.rdFingerprintGenerator import GetAtomPairGenerator, GetMorganGenerator

RDLogger.DisableLog("rdApp.*")

# chem.py: the validator's own rule fingerprints (utils/molecules.py).
_MORGAN_RULE = GetMorganGenerator(radius=2, fpSize=2048)
_ATOM_PAIR = GetAtomPairGenerator(fpSize=2048)

ARMS = [
    ("shipped (m=0.002, nocap)", dict()),
    ("margin 0.001",             dict(margin=0.001)),
    ("margin 0.0005",            dict(margin=0.0005)),
    ("margin 0.0",               dict(margin=0.0)),
    ("rxn cap 0.40",             dict(rxn_soft_cap=0.40)),
    ("rxn cap 0.25",             dict(rxn_soft_cap=0.25)),
    ("cap 0.40 + m 0.0005",      dict(rxn_soft_cap=0.40, margin=0.0005)),
    ("max_swaps 2400",           dict(max_swaps=2400)),
]


def load_records(path):
    """Saved molecules, featurised with the generators chem.featurize uses."""
    recs, bad = [], 0
    for line in pathlib.Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        mol = Chem.MolFromSmiles(row["smiles"])
        if mol is None:
            bad += 1
            continue
        recs.append({
            "name": row["name"],
            "y": float(row["y"]),
            "rxn": int(row["rxn"]),
            "round": int(row["round"]),
            "inchikey": Chem.MolToInchiKey(mol),
            "rule_bits": np.fromiter(_MORGAN_RULE.GetFingerprint(mol).GetOnBits(), dtype=np.int16),
            "ap_bits": np.fromiter(_ATOM_PAIR.GetFingerprint(mol).GetOnBits(), dtype=np.int16),
        })
    return recs, bad


def replay(portfolio, recs, n_final, tan_max, ent_min, seconds, **kw):
    """-> (best value, its entropy, its names), under write_portfolio's own rules."""
    best_v, best_e, best_names = -float("inf"), None, None
    for r in sorted({rec["round"] for rec in recs}):
        prefix = [rec for rec in recs if rec["round"] <= r]
        if len(prefix) < n_final:
            continue
        values = [rec["y"] for rec in prefix]
        idx, entropy = portfolio.select(prefix, values, n_final, tan_max, ent_min,
                                        seconds=seconds, max_reserve=len(prefix), **kw)
        if idx is None:
            continue
        value = float(np.mean([values[i] for i in idx]))
        if value > best_v + 1e-12:            # the monotone rule write_portfolio applies
            best_v, best_e = value, entropy
            best_names = [prefix[i]["name"] for i in idx]
    return best_v, best_e, best_names


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tree", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--runs", required=True)
    ap.add_argument("--challenge", required=True)
    ap.add_argument("--seconds", type=float, default=120.0,
                    help="select budget; large enough that no arm is time-truncated")
    ap.add_argument("--exclude", default="",
                    help="comma-separated run_id/arm tags to skip (e.g. contaminated seeds)")
    args = ap.parse_args()

    sys.path.insert(0, os.path.abspath(args.tree))
    import portfolio

    cfg = json.load(open(args.challenge))["config"]
    n_final = int(cfg["num_molecules"])
    tan_max = float(cfg.get("tanimoto_max_threshold", 1.0))
    ent_min = float(cfg["entropy_min_threshold"])
    skip = {s for s in args.exclude.split(",") if s}
    print(f"n={n_final} tanimoto_max={tan_max} entropy_min={ent_min} "
          f"select_budget={args.seconds}s"
          + (f"  excluding {sorted(skip)}" if skip else "") + "\n")

    table: dict[str, list[float]] = {label: [] for label, _ in ARMS}
    for scored in sorted(pathlib.Path(args.runs).glob("*/*/scored.jsonl")):
        tag = f"{scored.parent.parent.name}/{scored.parent.name}"
        if tag in skip:
            print(f"{tag}: skipped\n")
            continue
        recs, bad = load_records(scored)
        ledger = scored.parent / "miner_ledger.json"
        rec_v = rec_e = None
        if ledger.is_file():
            w = json.loads(ledger.read_text())["last_write"]
            rec_v, rec_e = w["value"], w["entropy"]
        print(f"{tag}: {len(recs)} molecules" + (f" ({bad} unparseable)" if bad else "")
              + (f"; run recorded value={rec_v:.4f} entropy={rec_e:.4f}" if rec_v else ""))
        base = None
        for label, kw in ARMS:
            t = time.time()
            value, entropy, _names = replay(portfolio, recs, n_final, tan_max, ent_min,
                                            args.seconds, **kw)
            if base is None:
                base = value
                note = ""
                if rec_v is not None:
                    note = ("  <- reproduces the run" if abs(value - rec_v) < 0.02
                            else f"  <- REPLAY MISMATCH vs {rec_v:.4f}")
            else:
                note = ""
            table[label].append(value)
            print(f"    {label:24s} value={value:.4f} ({value - base:+.4f}) "
                  f"entropy={entropy:.4f} {time.time() - t:5.1f}s{note}")
        print()

    if not table[ARMS[0][0]]:
        print("no runs")
        return
    shipped = np.asarray(table[ARMS[0][0]], float)
    print(f"{'arm':24s} {'mean':>8s} {'vs shipped':>11s}  {'wins':>5s}  per-run delta")
    for label, _ in ARMS:
        vals = np.asarray(table[label], float)
        d = vals - shipped
        print(f"{label:24s} {vals.mean():8.4f} {d.mean():+11.4f}  "
              f"{int((d > 1e-9).sum())}/{len(d)}  " + " ".join(f"{x:+.3f}" for x in d))


if __name__ == "__main__":
    main()
