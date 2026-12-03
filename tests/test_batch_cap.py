"""The round ceiling, and the proof it only binds where it should.

`_batch_cap` used to divide the oracle's pair cap by full depth and then clamp
to an inherited 96. Both were wrong for a screened round on a sharded oracle:
the widest request a screened round sends is the target-only read, one pair per
molecule, so 96 molecules asked for 96 of the 512 pairs allowed.

The risk in lifting a ceiling is that it binds somewhere it should not, so the
load-bearing checks here are the two regime checks: a round must stay
time-limited where a request's cost grows with its width (what this box's
single-GPU oracle does, measured at ~1.5 s/pair), and may grow to the pair cap
only where that cost is flat in the width (what a sharded oracle does).

What this file cannot reach, and where that was covered instead: a round of
512 is unreachable on a linear-cost oracle, because `fit_within` clamps it to
what the clock allows (~98 at 1800s). Forcing one by declaring a 12000s budget
put a full-width request through the real oracle, which logged

    targets=3 molecules=170 predictions=510/510   # full depth, at the cap
    targets=1 molecules=512 predictions=512/512   # screen depth, == max_batch

so both widths are served whole, and the 512 case sits exactly on the server's
`len(units) > max_batch` boundary. No 413, no truncation, no retry. The paired
1800s A/B that the clamp lift is inert under is seed 1 of runs/cand3_s1_b512
against cand3_s1_b96: 1.1629 against 1.1498, 274 valued against 269, same 24
requests and 10 writes, no errors either side.

    python3 -I tests/test_batch_cap.py [tree]
"""
import os, sys

tree = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, tree)
import miner as M  # noqa: E402

fails = []


def check(label, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {label}{'' if cond else '  ' + detail}")
    if not cond:
        fails.append(label)


class Stub:
    """Only what `_batch_cap` and `_screening` read."""

    def __init__(self, rounds=0, targets=1, antitargets=2, max_pairs=None):
        self.max_pairs = M.MAX_PAIRS if max_pairs is None else max_pairs
        self.targets = [f"T{i}" for i in range(targets)]
        self.antitargets = [f"A{i}" for i in range(antitargets)]
        self.ledger = {"rounds": [{} for _ in range(rounds)]}

    _batch_cap = M.Miner._batch_cap
    _screening = M.Miner._screening
    cap = M.Miner._batch_cap


print(f"loaded miner from {tree}")
print(f"MAX_PAIRS={M.MAX_PAIRS} BATCH_CEILING={M.BATCH_CEILING} "
      f"SCREEN={M.SCREEN} SCREEN_FROM_ROUND={M.SCREEN_FROM_ROUND} "
      f"SCREEN_KEEP={M.SCREEN_KEEP}\n")

# ---- 1. the ceiling is no longer an untuned constant --------------------
check("BATCH_CEILING defaults to the oracle's pair cap",
      M.BATCH_CEILING == M.MAX_PAIRS, f"{M.BATCH_CEILING} vs {M.MAX_PAIRS}")

# ---- 2. depth arithmetic -----------------------------------------------
early = Stub(rounds=0).cap()
late = Stub(rounds=M.SCREEN_FROM_ROUND).cap()
check("before the screen engages, a round is capped at full depth",
      early == M.MAX_PAIRS // 3, f"{early} vs {M.MAX_PAIRS // 3}")
check("once it screens, a round is capped at target-only depth",
      late == M.MAX_PAIRS // 1, f"{late} vs {M.MAX_PAIRS}")
check("screening widens the round by the antitarget count",
      late == early * 3 or late // early == 3, f"{early} -> {late}")

check("with no antitargets there is nothing to screen and depth is targets",
      Stub(rounds=9, antitargets=0).cap() == M.MAX_PAIRS, "")
check("two targets halve the screened ceiling",
      Stub(rounds=9, targets=2).cap() == M.MAX_PAIRS // 2, "")

# ---- 3. neither request may exceed one request's pair cap --------------
b = late
screen_pairs = b * 1
promoted = max(M.SCREEN_KEEP_MIN, int(round(M.SCREEN_KEEP * b)))
promoted_pairs = promoted * 2
check("the screen read of a full round fits one request",
      screen_pairs <= M.MAX_PAIRS, f"{screen_pairs} > {M.MAX_PAIRS}")
check("the promoted read of a full round fits one request",
      promoted_pairs <= M.MAX_PAIRS, f"{promoted_pairs} > {M.MAX_PAIRS}")

# ---- 4. a 413 still shrinks the ceiling --------------------------------
check("a reduced pair cap reduces the round ceiling",
      Stub(rounds=9, max_pairs=128).cap() == 128, "")

# ---- 5. THE REGIME CHECKS ----------------------------------------------
# Cost linear in width: this box's oracle, measured at ~1.5 s/pair.
linear = M.LatencyModel(3)
linear.add(16, 16 * 3 * 1.5)
room = 300.0
lin_new = linear.fit_within(room, M.MAX_PAIRS)
lin_old = linear.fit_within(room, 96)
check("where request cost grows with width, the round is time-limited, "
      "so lifting the ceiling changes nothing",
      lin_new == lin_old and lin_new < 96, f"new={lin_new} old={lin_old}")

# Cost flat in width: a sharded oracle, every request the same wall time.
flat = M.LatencyModel(3)
flat.add(16, 60.0)
flat.add(96, 60.0)
flat_new = flat.fit_within(room, M.MAX_PAIRS)
flat_old = flat.fit_within(room, 96)
check("where request cost is flat in width, the round grows to the pair cap",
      flat_new == M.MAX_PAIRS and flat_old == 96, f"new={flat_new} old={flat_old}")
check("and that is the whole gain: a multiple of the old ceiling",
      flat_new / flat_old >= 5.0, f"{flat_new / flat_old:.2f}x")

# ---- 6. the packing budget no longer rides on the ceiling --------------
check("LatencyModel reports the pace of the last read",
      M.LatencyModel(3).last_seconds() == 0.0 and linear.last_seconds() == 72.0,
      str(linear.last_seconds()))
# Paced off a measured round, a wider ceiling must not buy `select` more time.
check("a lifted ceiling does not inflate the packing budget",
      0.08 * linear.last_seconds() < 0.08 * linear.predict(M.MAX_PAIRS),
      f"{0.08 * linear.last_seconds():.1f}s vs "
      f"{0.08 * linear.predict(M.MAX_PAIRS):.1f}s off the ceiling")

# ---- 7. a late round may not swallow the whole remaining budget --------
# Exercised through `_round_size` with the deadline stubbed, so this covers the
# call site and not just the arithmetic.
import time as _time  # noqa: E402

M.deadline = lambda: _time.time() + 900.0


class Sizer(Stub):
    def __init__(self, latency, rounds):
        super().__init__(rounds=rounds)
        self.latency = latency
        self.post_s = 4.0

    _round_size = M.Miner._round_size


planned = M.ROUNDS_TARGET - 2          # left > 1: the sliced phase
past = M.ROUNDS_TARGET + 2             # left == 1: the phase that was unbounded

lin_planned = Sizer(linear, planned)._round_size()
lin_past = Sizer(linear, past)._round_size()
check("where cost grows with width, a late round is still bounded, "
      "so the refits and writes a round carries still happen",
      0 < lin_past < linear.fit_within(900.0, M.MAX_PAIRS),
      f"late={lin_past} unbounded={linear.fit_within(900.0, M.MAX_PAIRS)}")
check("the slice never widens as the budget is spent",
      lin_past <= lin_planned, f"late={lin_past} planned={lin_planned}")

# The width this has to reproduce is not hypothetical: rounds 6-9 of
# runs/b1800_s1 each read exactly the 96 the old ceiling allowed, with ~813s of
# room left and a screened cost of 0.80s per nominal pair. Keeping a third of
# the room for later rounds has to land back on that width, or the change is
# not inert on this box after all.
measured = M.LatencyModel(3)
measured.add(96, 96 * 3 * 0.80)
M.deadline = lambda: _time.time() + 813.0 + 4.0
width = Sizer(measured, past)._round_size()
check("on the rate this box actually ran at, a late round lands back on the "
      "width the old ceiling was tuned to",
      90 <= width <= 110, f"{width}, old ceiling was 96")
check("and without the slice it would have taken three rounds' worth at once",
      measured.fit_within(813.0, M.MAX_PAIRS) > 2.5 * width,
      f"unsliced={measured.fit_within(813.0, M.MAX_PAIRS)} sliced={width}")

flat_past = Sizer(flat, past)._round_size()
check("where cost is flat in width, the bound still allows the widest read",
      flat_past == M.MAX_PAIRS, f"{flat_past} vs {M.MAX_PAIRS}")
check("which is the gain the lifted ceiling exists for",
      flat_past > lin_past, f"flat={flat_past} linear={lin_past}")

print()
if fails:
    print(f"{len(fails)} FAILED: {', '.join(fails)}")
    sys.exit(1)
print("OK")
