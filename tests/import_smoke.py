"""Import-time integration check for the committed tree.

Does not need the oracle, so it is safe to run while a sweep holds the GPU.
Catches import-order and signature breakage across the whole module set; it
cannot catch anything that only shows up once a run is under way.
"""
import importlib, inspect, sys, time
tree = sys.argv[1]
sys.path.insert(0, tree)
mods = ["chem", "space", "model", "portfolio", "portfolio_acquisition",
        "submission_gate", "retrieve", "acquisition", "sweep", "miner"]
t0 = time.time()
loaded = {}
for name in mods:
    t = time.time()
    loaded[name] = importlib.import_module(name)
    print(f"  ok   import {name:24s} {time.time()-t:6.2f}s")
print(f"\nall {len(mods)} modules imported in {time.time()-t0:.2f}s from {tree}\n")

fails = []
def check(label, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {label}{'' if cond else '  ' + detail}")
    if not cond:
        fails.append(label)

p, r, m = loaded["portfolio"], loaded["retrieve"], loaded["miner"]

sig = inspect.signature(p._entropy_aware_seed)
check("_entropy_aware_seed takes stop_by", "stop_by" in sig.parameters, str(sig))
check("select passes stop_by to the entropy seed",
      "stop_by=stop_by" in inspect.getsource(p.select))
src = inspect.getsource(p._entropy_aware_seed)
check("entropy-seed pool cap is min(), not max()",
      "min(len(order), max_reserve + n)" in src)
check("entropy seed returns a 4-tuple on budget exhaustion",
      "return [], [], {}, []" in src)
check("retrieve exposes LANE_SHARE defaulting to 0 (bound off)",
      r.LANE_SHARE == 0.0, str(r.LANE_SHARE))
check("_build_chunks present", callable(getattr(r, "_build_chunks", None)))
check("role eviction no longer clears the neighbour cache",
      "self._nn.clear()" not in inspect.getsource(r.Retriever._role))
check("gate degrades per-rule rather than refusing every write",
      "nova_miner unavailable" not in inspect.getsource(loaded["submission_gate"]))
# Asserted unconditionally: a `hasattr` guard here would let a renamed class
# turn this check into a silent pass, which is the failure mode it exists for.
check("model.GP.fit accepts noise_sd",
      "noise_sd" in inspect.signature(loaded["model"].GP.fit).parameters)
check("miner writes portfolios only from measured records",
      "records = self.scored" in inspect.getsource(m.Miner.write_portfolio))
check("write_fallback bounds its select", "seconds=6.0" in inspect.getsource(m.Miner.write_fallback))
check("E8 aux knobs exported", all(hasattr(m, k) for k in
      ("SCREEN_AUX", "SCREEN_AUX_MIN", "SCREEN_AUX_MIN_R", "SCREEN_AUX_NOISE")))

print()
if fails:
    print(f"{len(fails)} FAILED: {', '.join(fails)}")
    sys.exit(1)
print("OK")
