"""Does the block-table build stop candidate generation, and does the lane bound stop it?

The miner shares one ProcessPoolExecutor between candidate generation and the
retrieval block-table build.  `BlockTable` submitted its 84 fingerprint chunks
with `pexec.map`, which is a comprehension over `submit`, and the pool's work
queue is FIFO -- so every generation job submitted after that call waits behind
the whole build.  `Miner.pump_generation` turns that from a slowdown into a
stop: it tops the queue up only while `len(gen_futs) < 2*workers`, and starved
futures never complete, so it stops submitting at all.

This replays that exact submit pattern against a real pool and runs the shipped
`retrieve._build_chunks` for the bounded arms.  Durations come from the pod's
own baseline seed-1 ledger (see --help for the arithmetic).  Task bodies sleep
instead of spinning: the miner sizes the pool at cpu_budget()-1, so one worker
slot is one core, and sleeping models an occupied slot exactly while letting a
4-core box stand in for the pod's 12.  Every arm is scaled by the same factor,
so reported figures are in real pod seconds.

Known limitation, found by running the real thing afterwards: the replay
predicts the *stall* well and the *cost* badly. Sleeping models an occupied
slot exactly for FIFO scheduling, but not the memory-bandwidth contention of
ten concurrent rdkit fingerprinting tasks running against live generation. The
replay put share 1.0 at an 11% later block table; on the pod it was +59%
(56.4 s -> 89.8 s). Treat the build_s column as a lower bound, and the reason
LANE_SHARE now defaults to 0.

    python3 -I test_starvation.py [--scale 0.25] [--variant /root/nova-smi]
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import threading
import time
import types
import warnings
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings("ignore", category=DeprecationWarning)

# ---- measured on the pod, baseline seed 1 (runs/b1800_s1/baseline) ----------
W = 10                  # miner.log: workers=10
CHUNKS = 84             # 1_665_181 blocks / retrieve.CHUNK (20_000)
FP_S = 6.72             # 56.43 s build wall x 10 workers / 84 chunks
ADD_PER_JOB = 67.5      # (products_valid - dup_inchikey) / (tuples / 120)
POOL_CAP = 60_000       # miner.POOL_CAP; _evict() drops to 0.7 x cap
BUILD_AT = 1.9          # Retriever built 1.9 s after the pool (t=9.2 -> 11.1)
ROUND2_AT = 71.5        # round 2 dispatched at t=80.7, i.e. 71.5 s after the pool
OBSERVED_ROUND2_POOL = 24_726
# Calibrated so the unbounded arm reproduces that observed round-2 pool size.
# Independent check: whole-run worker-seconds per job was 0.759, same order.
GEN_S = 0.436

SCALE = 0.25
FAILURES = []


def check(name, condition, detail=""):
    print(f"  {'ok  ' if condition else 'FAIL'} {name}{'' if condition else '  ' + detail}")
    if not condition:
        FAILURES.append(name)


def gen_job(_):
    """One chem.expand call over 120 tuples: occupies a slot, yields pool rows."""
    time.sleep(GEN_S * SCALE)
    return ADD_PER_JOB


def fp_job(_ids):
    """One retrieve.fp_chunk call over 20_000 blocks."""
    time.sleep(FP_S * SCALE)
    return ((), ())


def _stub_rdkit():
    """Let retrieve.py import where rdkit is absent; _build_chunks does not use it."""
    if "rdkit" in sys.modules:
        return
    rd = types.ModuleType("rdkit")
    chem = types.ModuleType("rdkit.Chem")
    gen = types.ModuleType("rdkit.Chem.rdFingerprintGenerator")
    log = types.ModuleType("rdkit.RDLogger")
    log.DisableLog = lambda *_a: None
    gen.GetMorganGenerator = lambda **_k: None
    chem.MolFromSmiles = lambda *_a: None
    chem.rdFingerprintGenerator = gen
    rd.Chem, rd.RDLogger = chem, log
    for name, mod in (("rdkit", rd), ("rdkit.Chem", chem), ("rdkit.RDLogger", log),
                      ("rdkit.Chem.rdFingerprintGenerator", gen)):
        sys.modules[name] = mod


def jitter_job(x):
    """Uneven chunk duration, so completion order differs from parts order."""
    time.sleep((x * 7919 % 13) / 400.0)
    return x


def check_order(retrieve):
    """The table's row order must stay a function of the seed, not of timing.

    _build_chunks gathers with wait(FIRST_COMPLETED), so returning results in
    completion order would make BlockTable.ids -- and therefore every RoleIndex
    row and every nearest() tie-break -- vary run to run at a fixed seed, which
    would break reproducibility and desynchronise a paired A/B.
    """
    saved, retrieve.fp_chunk = retrieve.fp_chunk, jitter_job
    parts = list(range(60))
    try:
        with ProcessPoolExecutor(6, mp_context=mp.get_context("fork")) as ex:
            runs = [retrieve._build_chunks(ex, parts, 4) for _ in range(3)]
    finally:
        retrieve.fp_chunk = saved
    check("build results keep parts order under uneven chunk durations",
          all(r == parts for r in runs), f"{runs[0][:12]}")


def run_arm(retrieve, label, lanes, run_s):
    """-> metrics for one arm, in real pod seconds."""
    pexec = ProcessPoolExecutor(W, mp_context=mp.get_context("fork"))
    list(pexec.map(int, range(W)))          # force the forks up front, as the miner does
    parts = [(i,) for i in range(CHUNKS)]
    build: dict = {}

    def build_thread():
        started = time.time()
        got = (list(pexec.map(retrieve.fp_chunk, parts)) if lanes == 0
               else retrieve._build_chunks(pexec, parts, lanes))
        build["chunks"] = len(got)
        build["s"] = time.time() - started

    t0 = time.time()
    futs, trace = [], []
    pool, jobs, launched = 0.0, 0, False
    last_done, longest_gap, gap_from = t0, 0.0, None
    stop = t0 + run_s * SCALE

    while time.time() < stop or "s" not in build:
        now = time.time()
        done = [f for f in futs if f.done()]
        futs = [f for f in futs if not f.done()]
        for f in done:
            pool += f.result()
            jobs += 1
            if pool > POOL_CAP:                       # miner._evict
                pool = 0.7 * POOL_CAP
        if done:
            if gap_from is not None:
                longest_gap = max(longest_gap, now - gap_from)
            last_done, gap_from = now, now
        elif gap_from is None:
            gap_from = now
        if pool < POOL_CAP:
            while len(futs) < 2 * W:                  # miner.pump_generation
                futs.append(pexec.submit(gen_job, 0))
        trace.append((now - t0, pool, jobs))
        if not launched and now - t0 >= BUILD_AT * SCALE:
            threading.Thread(target=build_thread, daemon=True).start()
            launched = True
        time.sleep(0.004)

    longest_gap = max(longest_gap, time.time() - last_done)
    pexec.shutdown(wait=False, cancel_futures=True)

    def at(t_real):
        want = t_real * SCALE
        best = trace[0]
        for row in trace:
            if row[0] <= want:
                best = row
            else:
                break
        return best

    b_start, b_end = BUILD_AT * SCALE, BUILD_AT * SCALE + build["s"]
    in_build = [j for t, _p, j in trace if b_start <= t <= b_end]
    return dict(label=label, lanes=lanes,
                build_s=build["s"] / SCALE,
                chunks=build["chunks"],
                pool_at_round2=at(ROUND2_AT)[1],
                jobs_in_build=(max(in_build) - min(in_build)) if in_build else 0,
                longest_gap_s=longest_gap / SCALE,
                final_pool=trace[-1][1], total_jobs=trace[-1][2])


def main():
    global SCALE
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--scale", type=float, default=0.25,
                    help="shrink every duration by this factor; ratios are exact")
    ap.add_argument("--run-s", type=float, default=90.0,
                    help="pod seconds of main loop to replay per arm")
    args = ap.parse_args()
    SCALE = args.scale
    sys.path.insert(0, os.path.abspath(args.variant))
    _stub_rdkit()
    import retrieve
    retrieve.fp_chunk = fp_job
    print(f"loaded {retrieve.__file__}  scale={SCALE}  workers={W}  "
          f"chunks={CHUNKS}x{FP_S}s  gen={GEN_S}s x {2 * W} in flight\n")

    check_order(retrieve)
    print()
    arms = [("unbounded pexec.map (shipped)", 0), ("lanes=10 (share 1.0)", 10),
            ("lanes=5  (share 0.5)", 5), ("lanes=2  (share 0.2)", 2)]
    rows = []
    for label, lanes in arms:
        row = run_arm(retrieve, label, lanes, args.run_s)
        rows.append(row)
        print(f"{label:32s} build={row['build_s']:6.1f}s  "
              f"pool@round2={row['pool_at_round2']:8.0f}  "
              f"genjobs_during_build={row['jobs_in_build']:5d}  "
              f"longest_gen_gap={row['longest_gap_s']:6.1f}s")

    base, l10, l5, l2 = rows
    print()
    check("every arm fingerprints all 84 chunks",
          all(r["chunks"] == CHUNKS for r in rows),
          f"{[r['chunks'] for r in rows]}")
    check("unbounded arm reproduces the observed round-2 pool within 15%",
          abs(base["pool_at_round2"] - OBSERVED_ROUND2_POOL) < 0.15 * OBSERVED_ROUND2_POOL,
          f"modelled {base['pool_at_round2']:.0f} vs observed {OBSERVED_ROUND2_POOL}")
    check("unbounded arm stalls generation for most of the build",
          base["longest_gap_s"] > 0.5 * base["build_s"],
          f"gap {base['longest_gap_s']:.1f}s of a {base['build_s']:.1f}s build")
    check("share 1.0 removes most of the stall",
          l10["longest_gap_s"] < 0.25 * base["longest_gap_s"],
          f"{l10['longest_gap_s']:.1f}s vs {base['longest_gap_s']:.1f}s")
    # A property of the replay, not a prediction about the miner: the pod
    # measured +59% for this arm. Kept so a change in the replay's own cost
    # model is visible, not as evidence the bound is cheap.
    check("share 1.0 costs little block-table delay IN THE REPLAY ONLY",
          l10["build_s"] < 1.25 * base["build_s"],
          f"{l10['build_s']:.1f}s vs {base['build_s']:.1f}s")
    # The pool saturates either way and the fingerprinting work is fixed, so by
    # the time the table is ready the same generation has run.  The bound moves
    # generation in time; it does not create any.  That is why a score A/B on
    # the 1800 s local harness cannot see this fix: round 2 is the only round
    # inside the stall window and it picks from the same pool in both arms.
    check("share 1.0 redistributes generation rather than adding any",
          abs(l10["pool_at_round2"] - base["pool_at_round2"]) < 0.1 * base["pool_at_round2"],
          f"{l10['pool_at_round2']:.0f} vs {base['pool_at_round2']:.0f}")
    check("a bigger early pool is bought only with block-table delay",
          l5["build_s"] > l10["build_s"] and l2["build_s"] > l5["build_s"]
          and l5["pool_at_round2"] > l10["pool_at_round2"]
          and l2["pool_at_round2"] > l5["pool_at_round2"],
          f"build {[round(r['build_s']) for r in rows[1:]]} "
          f"pool {[round(r['pool_at_round2']) for r in rows[1:]]}")

    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {', '.join(FAILURES)}")
        sys.exit(1)
    print("OK")


if __name__ == "__main__":
    main()
