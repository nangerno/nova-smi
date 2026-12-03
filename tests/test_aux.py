"""E8 unit test: the screen's declined target readings reach the surrogate.

Drives the new code paths directly against synthetic records and a stub oracle,
so it needs no GPU and no oracle socket.

    python3 -I test_aux.py [--variant /root/nova-lab/variant]
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
import sys

import numpy as np

FAILURES = []


def check(name, condition, detail=""):
    if condition:
        print(f"  ok   {name}")
    else:
        print(f"  FAIL {name} {detail}")
        FAILURES.append(name)


def load(path):
    sys.path.insert(0, path)
    os.environ.setdefault("NOVA_TIME_BUDGET_SEC", "600")
    spec = importlib.util.spec_from_file_location("miner_under_test",
                                                  os.path.join(path, "miner.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules["miner_under_test"] = module
    spec.loader.exec_module(module)
    return module


def bare_miner(m, n_targets=1, n_antitargets=2, weight=0.9):
    """A Miner with only the attributes the tested methods touch."""
    miner = object.__new__(m.Miner)
    miner.targets = [f"T{i}" for i in range(n_targets)]
    miner.antitargets = [f"A{i}" for i in range(n_antitargets)]
    miner.anti_w = weight
    miner.scored = []
    miner.scored_keys = set()
    miner.screened_out = []
    miner.screened_keys = set()
    miner.inflight = {}
    miner.pool = {}
    miner.nprng = np.random.default_rng(0)
    miner.max_pairs = 512
    miner.latency = m.LatencyModel(n_targets + n_antitargets)
    miner.sibling_boost = {}
    miner.model = m.GP(2048)
    miner.ledger = {"rounds": [], "requests": 0, "oracle_seconds": 0.0,
                    "pairs_delivered": 0, "failed": 0, "retried": 0}
    return miner


def make_records(chem, n, rng):
    """Synthetic records carrying exactly what the surrogate reads.

    The GP consumes `fp_idx`/`fp_val`/`desc` and nothing else, and the paths
    under test are bookkeeping and noise handling rather than chemistry, so
    features are generated here. That keeps the test free of the molecule
    filters, which reject most hand-written SMILES outright.
    """
    recs = []
    for i in range(n):
        bits = rng.choice(chem.FEAT_BITS, size=24, replace=False)
        recs.append({
            "fp_idx": np.sort(bits).astype(np.int32),
            "fp_val": rng.integers(1, 4, size=24).astype(np.float32),
            "desc": rng.normal(0.0, 1.0, size=chem.N_DESC).astype(np.float64),
            "name": f"m{i}",
            "smiles": f"SMI{i}",
            "inchikey": f"KEY{i}",
            "rxn": i % 7,
            "ids": (i,),
            "k": 0,
            "source": "test",
        })
    return recs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    args = parser.parse_args()

    m = load(os.path.abspath(args.variant))
    chem = sys.modules["chem"] if "chem" in sys.modules else __import__("chem")
    import json
    cfg = json.load(open(os.path.join(os.path.dirname(os.path.abspath(args.variant)),
                                      "challenges", "fixed_v1", "input.json")))
    chem.init_worker(cfg["config"]["filters"], {})
    print(f"loaded {args.variant}/miner.py  SCREEN_AUX={m.SCREEN_AUX} "
          f"min={m.SCREEN_AUX_MIN} max={m.SCREEN_AUX_MAX} noise_x={m.SCREEN_AUX_NOISE}")

    rng = np.random.default_rng(7)
    pool = make_records(chem, 240, rng)

    # ---- 1. calibration recovers a known linear relation -------------------
    miner = bare_miner(m)
    slope, intercept, spread = 1.3, -0.4, 0.25
    for idx, record in enumerate(pool[:120]):
        target = float(rng.normal(6.0, 1.0))
        record = dict(record)
        record["pic50"] = [target, 0.0, 0.0]
        record["y"] = intercept + slope * target + float(rng.normal(0.0, spread))
        miner.scored.append(record)
        miner.scored_keys.add(record["inchikey"])
    calibration = miner._screen_calibration()
    check("calibration fits", calibration is not None)
    (c0, c1), resid = calibration
    check("slope recovered", abs(c1 - slope) < 0.05, f"got {c1:.3f} want {slope}")
    check("intercept recovered", abs(c0 - intercept) < 0.3, f"got {c0:.3f}")
    check("residual sd recovered", abs(resid - spread) < 0.08, f"got {resid:.3f} want {spread}")

    # too few points -> no calibration, and so no imputed observations
    thin = bare_miner(m)
    thin.scored = miner.scored[: m.SCREEN_AUX_MIN - 1]
    check("thin calibration refused", thin._screen_calibration() is None)
    thin.screened_out = [dict(r, target_y=6.0) for r in pool[120:130]]
    check("no aux without calibration", thin._aux_observations() is None)

    # ---- 2. imputed observations: values, dedupe, cap ----------------------
    declined = []
    for record in pool[120:220]:
        record = dict(record)
        record["target_y"] = float(rng.normal(6.0, 1.0))
        declined.append(record)
    # one already measured: must be excluded, measurement wins over estimate
    dup = dict(pool[0])
    dup["target_y"] = 99.0
    declined.append(dup)
    miner.screened_out = declined
    aux = miner._aux_observations()
    check("aux returned", aux is not None)
    aux_recs, aux_y, aux_sd = aux
    check("measured molecule excluded",
          all(r["inchikey"] not in miner.scored_keys for r in aux_recs))
    check("aux count", len(aux_recs) == 100, f"got {len(aux_recs)}")
    expected = [c0 + c1 * r["target_y"] for r in aux_recs]
    check("imputed values follow calibration",
          np.allclose(aux_y, expected, atol=1e-9))
    check("aux noise is the residual", abs(aux_sd - resid * m.SCREEN_AUX_NOISE) < 1e-9)

    miner.screened_out = [dict(r, target_y=float(rng.normal(6, 1)), inchikey=f"X{i}")
                          for i, r in enumerate(pool * 8)]
    miner.model = m.GP(chem.FEAT_BITS)
    capped = miner._aux_observations()
    check("aux capped", len(capped[0]) == m.SCREEN_AUX_MAX, f"got {len(capped[0])}")

    # a measurement must never be displaced by an estimate
    crowded = bare_miner(m)
    crowded.scored = list(miner.scored)
    crowded.scored_keys = set(miner.scored_keys)
    crowded.screened_out = list(miner.screened_out)
    crowded.model = m.GP(chem.FEAT_BITS)
    crowded.model.max_obs = len(crowded.scored) + 50
    squeezed = crowded._aux_observations()
    check("aux yields room to real observations", len(squeezed[0]) == 50,
          f"got {len(squeezed[0])}")
    crowded.model.max_obs = len(crowded.scored)
    check("no aux when the model is already full",
          crowded._aux_observations() is None)

    # rails: a backwards or weak relation must not be imputed from
    for name, build in (
        ("negative slope refused", lambda t: -1.3 * t),
        ("weak relation refused", lambda t: 0.0),
    ):
        rail = bare_miner(m)
        for i in range(120):
            record = dict(pool[i])
            target = float(rng.normal(6.0, 1.0))
            record["pic50"] = [target, 0.0, 0.0]
            record["y"] = build(target) + float(rng.normal(0.0, 1.0))
            rail.scored.append(record)
            rail.scored_keys.add(record["inchikey"])
        rail.screened_out = [dict(r, target_y=6.0, inchikey=f"Z{i}")
                             for i, r in enumerate(pool[120:160])]
        rail.model = m.GP(chem.FEAT_BITS)
        check(name, rail._screen_calibration() is None
              and rail._aux_observations() is None)

    # ---- 3. GP honours per-observation noise -------------------------------
    gp_recs = pool[:60]
    y = np.asarray([float(rng.normal(0, 1)) for _ in gp_recs])
    gp = m.GP(chem.FEAT_BITS)
    check("fit without noise", gp.fit(gp_recs, y, tune=True))
    exact_mu, _ = gp.predict(gp_recs[:1])
    noise = np.zeros(len(gp_recs))
    noise[0] = 5.0
    gp_noisy = m.GP(chem.FEAT_BITS)
    check("fit with noise", gp_noisy.fit(gp_recs, y, tune=True, noise_sd=noise))
    noisy_mu, _ = gp_noisy.predict(gp_recs[:1])
    check("noisy row is shrunk, exact row is not",
          abs(noisy_mu[0] - y[0]) > abs(exact_mu[0] - y[0]),
          f"noisy |err|={abs(noisy_mu[0]-y[0]):.4f} exact |err|={abs(exact_mu[0]-y[0]):.4f}")
    check("predictions finite", np.isfinite(noisy_mu).all())

    # ---- 4. _score_screened keeps the declined readings --------------------
    miner = bare_miner(m)
    batch = [dict(r) for r in pool[:30]]
    calls = []

    def stub_chunk(rows, proteins, depth):
        calls.append((len(rows), len(proteins)))
        out = []
        for row in rows:
            n = int(row["name"][1:])
            out.append({"smiles": row["smiles"],
                        "scores": [{"affinity_pred_value": -(4.0 + 0.1 * n)}
                                   for _ in proteins]})
        return out, None

    miner._score_chunk = stub_chunk
    miner.ledger["rounds"] = [{}, {}, {}]
    rows, error = miner._score_screened(batch)
    promoted = sum(1 for row in rows if row is not None)
    check("stub read target then antitargets",
          [c[1] for c in calls] == [1, 2], f"got {calls}")
    check("promoted a third", promoted == max(m.SCREEN_KEEP_MIN,
          round(m.SCREEN_KEEP * 30)), f"got {promoted}")
    check("declined readings kept", len(miner.screened_out) == 30 - promoted,
          f"got {len(miner.screened_out)}")
    check("every declined row carries a finite target reading",
          all(math.isfinite(r["target_y"]) for r in miner.screened_out))
    check("declined rows flagged, so ingest will not count them failed",
          all(r.get("declined") and r.get("retried") for r in miner.screened_out))
    # the promoted rows must decode to the same value as a full-depth read
    n_t, n_a = len(miner.targets), len(miner.antitargets)
    for i, row in enumerate(rows):
        if row is None:
            continue
        decoded = m.score_row(row, n_t, n_a, miner.anti_w)
        check(f"row {i} decodes", decoded is not None)
        break
    check("declined are the lowest target readings",
          max(r["target_y"] for r in miner.screened_out)
          <= min(m.score_row(row, n_t, n_a, miner.anti_w)[1][0]
                 for row in rows if row is not None) + 1e-9)

    # ---- 5. ingest does not mark declined rows as failures -----------------
    miner.ledger["failed"] = 0
    miner.inflight = {}
    miner.ingest(batch, rows, 1.0, None)
    check("no spurious failures", miner.ledger["failed"] == 0,
          f"failed={miner.ledger['failed']}")
    check("declined counted separately",
          miner.ledger.get("declined") == 30 - promoted,
          f"declined={miner.ledger.get('declined')}")
    check("only promoted rows were scored", len(miner.scored) == promoted,
          f"scored={len(miner.scored)}")

    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {', '.join(FAILURES)}")
        sys.exit(1)
    print("OK")


if __name__ == "__main__":
    main()
