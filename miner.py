"""Online Nesso selectivity search, generated and learned entirely in the sandbox.

Uniform initial chemistry, online GP acquisition, structural neighbourhood search,
and measured-score portfolio selection under the validator's exact validity rules.
"""
from __future__ import annotations

import os
import time

T_START = time.time()
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import json
import math
import multiprocessing as mp
import queue
import random
import sys
import threading
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import acquisition
import chem
import portfolio
import portfolio_acquisition
import retrieve
import sweep as sweep_mod
from model import GP
from space import Space, make_name
from nova_miner.utils.oracle import Oracle, OracleError, combine
from submission_gate import reject_reason

_CFG: dict | None = None
BUDGET = float(os.environ.get("NOVA_TIME_BUDGET_SEC", 3600))
SAFETY = 12.0
WORKDIR = os.environ.get("WORKDIR", HERE)
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/output")
MAX_PAIRS = 512
POOL_CAP = 60000
RESERVE_CAP = 6000
ELITES = 40
DIV_ELITE_SHARE = 0.25
EXPLORE_SHARE = 0.25
EXPLORE_FULL_UNTIL = 0.35
EXPLORE_OFF_AT = 0.60
EXPLORE_PER_RXN = 3
EXPLORE_MAX_PER_RXN = 60
PROBE_SEEDS = 4
PROBE_ROUNDS = 2
PROBE_LOCAL_SHARE = 0.30
LOCAL_START, LOCAL_RAMP, LOCAL_CAP = 0.25, 0.02, 0.70
# E3: lean harder on structural neighbours around elites once the retriever is warm.
RETRIEVE_SHARE = min(1.0, max(0.0, float(os.environ.get("NOVA_RETRIEVE", "0.75"))))
RETRIEVE_TRIES = 8
# E5: walk several block positions / neighbour ranks when single-slot retrieve is exhausted.
RETRIEVE_BEAM = 3
# E5f: E5b retrieve tempering + novelty only when greedy AP entropy is critically low.
RETRIEVE_SHARE_PREWRITE = min(1.0, max(0.0, float(os.environ.get("NOVA_RETRIEVE_PRE", "0.35"))))
LOCAL_CAP_PREWRITE = 0.45
ENTROPY_ACQ_SHARE = min(0.5, max(0.0, float(os.environ.get("NOVA_ENTROPY_SHARE", "0.22"))))
ENTROPY_STARVE_H = 0.305  # below this, value-greedy packs rarely repair to 0.35
# Keep the starvation response alive after the first write, for as long as the
# measured pool is actually starved. See Miner._entropy_starved.
STARVE_AFTER_WRITE = os.environ.get("NOVA_STARVE_AFTER_WRITE", "1") not in (
    "0", "false", "False", "no", "")
# Two-stage oracle reads. The target reading alone correlates ~0.81 with a
# molecule's final value, so paying for both antitargets before knowing the
# target affinity spends two thirds of the budget on molecules that will be
# discarded. Screen at target depth, promote the best fraction to full depth.
# Measured offline on epoch 20787 at equal pair budget, selected by this
# miner's own portfolio code and checked by the validator: keep=0.50 +0.107,
# keep=0.33 +0.132, keep=0.25 +0.133 on the submitted score.
SCREEN = os.environ.get("NOVA_SCREEN", "1") not in ("0", "false", "False", "no", "")
SCREEN_KEEP = min(1.0, max(0.05, float(os.environ.get("NOVA_SCREEN_KEEP", "0.33"))))
# Never promote so few that a round stops informing the surrogate.
SCREEN_KEEP_MIN = int(os.environ.get("NOVA_SCREEN_KEEP_MIN", "4"))
# The first rounds are the surrogate's only evidence; read them at full depth.
SCREEN_FROM_ROUND = int(os.environ.get("NOVA_SCREEN_FROM_ROUND", "2"))
SCREEN_MIN_BATCH = int(os.environ.get("NOVA_SCREEN_MIN_BATCH", "8"))
# E8: the screen measures the target for a whole batch and buys the antitargets
# only for the survivors, so two thirds of every batch leaves behind a real
# target reading that was being thrown away. Calibrate selectivity against the
# target reading on the molecules that have both, then refit on the rest as
# noisy observations. Restores the training signal the screen gives up -- the
# one cost the offline screen estimate could not see -- at no oracle cost.
SCREEN_AUX = os.environ.get("NOVA_SCREEN_AUX", "1") not in ("0", "false", "False", "no", "")
# Enough paired points that the slope is not fitted on a single round.
SCREEN_AUX_MIN = int(os.environ.get("NOVA_SCREEN_AUX_MIN", "40"))
# Cap the imputed block so an exact Cholesky stays affordable late in a run.
SCREEN_AUX_MAX = int(os.environ.get("NOVA_SCREEN_AUX_MAX", "1200"))
# Below this target-to-selectivity correlation the imputation is not trusted.
SCREEN_AUX_MIN_R = float(os.environ.get("NOVA_SCREEN_AUX_MIN_R", "0.3"))
# Scales the calibration residual into the per-observation noise. Above 1 trusts
# the imputed values less than the fit says; 0 would claim they are exact.
SCREEN_AUX_NOISE = max(0.1, float(os.environ.get("NOVA_SCREEN_AUX_NOISE", "1.0")))
RXN_TEMP = 0.50
# E5 shadow-uplift: oracle share for portfolio-feasible replacements (after first measured write).
PORTFOLIO_SHARE = min(0.45, max(0.0, float(os.environ.get("NOVA_PORTFOLIO_SHARE", "0.30"))))
# Blend Thompson draws with shadow portfolio uplift once a measured set exists.
SHADOW_BLEND = min(1.0, max(0.0, float(os.environ.get("NOVA_SHADOW_BLEND", "0.65"))))
# E6: probe the Oracle's latency with a small first request, then size rounds so
# the budget covers several of them. Request cost per prediction is flat in depth
# (measured: 24 and 144-pair requests cost the same per pair), so more, smaller
# rounds buy surrogate updates and earlier measured portfolios for no throughput.
PROBE_BATCH = max(4, int(os.environ.get("NOVA_PROBE_BATCH", 16)))
ROUNDS_TARGET = max(1, int(os.environ.get("NOVA_ROUNDS_TARGET", 6)))
# Molecules one round may carry, before `_batch_cap` applies the oracle's pair
# ceiling and `_round_size` applies the measured latency clamp. Defaults to the
# pair cap itself, which leaves the real limit to the two mechanisms that know
# the depth and the clock. The 96 this replaced was inherited untuned, and it
# bound every round: sized for an oracle whose cost is linear in pairs, where
# a wider request buys nothing, it is pure loss on a sharded one where the
# blueprint's own guidance is that "many pairs cost about as much as one".
BATCH_CEILING = max(1, int(os.environ.get("NOVA_BATCH", MAX_PAIRS)))
SEED = int(os.environ.get("NOVA_SEED", 0)) or int(T_START * 1000) % (2 ** 31)


def log(message: str) -> None:
    print(f"[{time.time() - T_START:7.1f}s] {message}", flush=True)


def deadline() -> float:
    return T_START + BUDGET - SAFETY


def cpu_budget() -> int:
    """Docker CPU quota can be smaller than the visible affinity mask."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 2
    try:
        with open("/sys/fs/cgroup/cpu.max") as handle:
            quota, period = handle.read().split()[:2]
        if quota != "max":
            n = min(n, max(1, int(float(quota) / float(period))))
    except (OSError, ValueError):
        pass
    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as handle:
            quota = int(handle.read())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as handle:
            period = int(handle.read())
        if quota > 0 and period > 0:
            n = min(n, max(1, quota // period))
    except (OSError, ValueError):
        pass
    return max(1, n)


def write_json_atomic(path: str, obj) -> bool:
    """A failed checkpoint never replaces the last fully validated result."""
    if _CFG is not None and os.path.basename(path) == "result.json":
        try:
            why = reject_reason(list(obj["molecules"]), _CFG)
        except Exception as exc:
            why = f"gate error {exc!r}"
        if why is not None:
            log(f"result withheld: {why}")
            return False
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".tmp", "w") as handle:
            json.dump(obj, handle, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(path + ".tmp", path)
        return True
    except (OSError, ValueError) as exc:
        log(f"write failed {path}: {exc}")
        return False


def score_row(row, n_targets: int, n_antitargets: int, weight: float):
    """(selectivity, per-protein pIC50) or None for an incomplete/nonfinite read.

    Check the raw affinity before clipping: infinity must never become a valid
    boundary pIC50. A failed antitarget is unavailable evidence, not selectivity.
    """
    if not isinstance(row, dict) or n_targets < 1 or not math.isfinite(weight):
        return None
    metrics = row.get("scores")
    if not isinstance(metrics, list) or len(metrics) != n_targets + n_antitargets:
        return None
    values = []
    for metric in metrics:
        if not isinstance(metric, dict):
            return None
        raw = metric.get("affinity_pred_value")
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
            return None
        value = combine(metric)
        if not math.isfinite(value):
            return None
        values.append(value)
    target = sum(values[:n_targets]) / n_targets
    anti = sum(values[n_targets:]) / n_antitargets if n_antitargets else 0.0
    result = target - weight * anti
    return (result, values) if math.isfinite(result) else None


class LatencyModel:
    """Request duration learned from this run, with pairs as the work unit."""

    def __init__(self, proteins: int):
        self.proteins = proteins
        self.obs = []

    def add(self, molecules: int, seconds: float) -> None:
        if molecules > 0 and seconds > 0 and math.isfinite(seconds):
            self.obs.append((molecules * self.proteins, seconds))

    def calibrated(self) -> bool:
        """True once a real response has been timed; before that `predict` is an allowance."""
        return bool(self.obs)

    def predict(self, molecules: int) -> float:
        if molecules <= 0:
            return 0.0
        if not self.obs:
            # A startup allowance, not an assumed model speed. Replaced after
            # the first response; the HTTP timeout also obeys the run deadline.
            return max(1.0, min(120.0, BUDGET * 0.10))
        pairs = molecules * self.proteins
        recent = self.obs[-8:]
        ns = np.asarray([n for n, _ in recent], float)
        ss = np.asarray([s for _, s in recent], float)
        if len(set(ns)) > 1:
            slope, intercept = np.polyfit(ns, ss, 1)
            estimate = max(0.0, intercept) + max(0.0, slope) * pairs
        else:
            estimate = float(np.median(ss / ns)) * pairs
        return max(0.01, float(estimate))

    def last_seconds(self) -> float:
        """Wall seconds the most recent read took, or 0 before the first.

        The pace a round sets, measured. Callers that want to spend a fraction
        of a round on something else cannot read that off the batch ceiling,
        which is a pair limit a slow oracle never reaches.
        """
        return float(self.obs[-1][1]) if self.obs else 0.0

    def fit_within(self, seconds: float, cap: int) -> int:
        lo, hi = 0, max(0, cap)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            # Champion headroom: stop earlier so the final write is not truncated.
            if 1.15 * self.predict(mid) <= seconds:
                lo = mid
            else:
                hi = mid - 1
        return lo


class Miner:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.n_final = int(cfg["num_molecules"])
        self.tan_max = float(cfg.get("tanimoto_max_threshold", 1.0))
        self.ent_min = float(cfg["entropy_min_threshold"])
        self.targets = list(cfg["target_sequences"])
        self.antitargets = list(cfg.get("antitarget_sequences") or [])
        self.anti_w = float(cfg["antitarget_weight"])
        if not self.targets or self.n_final < 1 or not math.isfinite(self.anti_w) or self.anti_w < 0:
            raise ValueError("invalid challenge target count, molecule count, or antitarget weight")
        self.rng = random.Random(SEED)
        self.nprng = np.random.default_rng(SEED)
        started = time.time()
        self.space = Space()
        self.rxns = [r for r in self.space.rxn_ids if all(self.space.pool_sizes(r))]
        allowed = cfg.get("allowed_reaction")
        if allowed is not None:
            self.rxns = [r for r in self.rxns if str(allowed) == f"rxn:{r}"]
        if not self.rxns:
            raise ValueError("challenge has no available allowed reaction")
        log(f"space: {len(self.rxns)} allowed reactions, {len(self.space.smiles)} blocks in {time.time()-started:.1f}s")
        self.oracle = Oracle(os.environ.get("ORACLE_SOCKET", "/run/oracle.sock"))
        self.max_pairs = MAX_PAIRS
        self.latency = LatencyModel(len(self.targets) + len(self.antitargets))
        self.model = GP(chem.FEAT_BITS)
        self.pool = {}
        self.keys_seen = set()
        self.scored = []
        self.scored_keys = set()
        # E8: molecules the screen declined, each carrying its target reading.
        self.screened_out = []
        self.screened_keys = set()
        self.inflight = {}
        self.elites = []
        self.probe_seeds = []
        self.rxn_weight = {r: 1.0 for r in self.rxns}
        self.ledger = dict(tuples=0, products_valid=0, dup_inchikey=0, requests=0, http_requests=0,
                           pairs_requested=0, pairs_delivered=0, failed=0, retried=0,
                           oracle_seconds=0.0, rounds=[], writes=0, fallback=False, errors=0, evicted=0)
        self.ledger["portfolio_acquisition"] = dict(gate_checks=0, gate_active=0, calls=0,
            proposed=0, rows_analyzed=0, feasible_candidates=0, gate_seconds=0.0,
            selection_seconds=0.0, shadow_calls=0)
        self.fitted_n = 0
        self.post_s = 5.0
        self.written_names = None
        self.written_value = -math.inf
        self.workers = max(1, min(cpu_budget() - 1, 24))
        if os.environ.get("NOVA_WORKERS"):
            self.workers = max(1, min(self.workers, int(os.environ["NOVA_WORKERS"])))
        chem.SPACE = self.space
        self.jobs_seen = set()
        self.ret_fail = dict(calls=0, ok=0, not_ready=0, no_nbrs=0, all_seen=0)
        # E5: (rxn, ids) keys whose alternate k-products should be scored next.
        self.sibling_boost = {}
        self.pexec = ProcessPoolExecutor(self.workers, mp_context=mp.get_context("fork"),
                                         initializer=chem.init_worker,
                                         initargs=(cfg["filters"], self.space.reactions))
        # Fork before any retrieval or Oracle thread starts.
        list(self.pexec.map(int, range(self.workers)))
        self.ret = None
        self.gen_futs = []
        self.sweeping = False
        self.coverage_floor = acquisition.CoverageFloor(self)
        self.seat_floor = acquisition.SeatFloor(self)
        self.block_sweep = sweep_mod.Sweep(self, self.space, self.nprng, T_START)
        log(f"ours_portfolio workers={self.workers} seed={SEED} pair_cap={self.max_pairs} "
            f"probe={PROBE_BATCH} rounds_target={ROUNDS_TARGET} "
            f"portfolio_share={PORTFOLIO_SHARE} shadow_blend={SHADOW_BLEND} "
            f"coverage_min={acquisition.COVERAGE_MIN} sweep_share={sweep_mod.SWEEP_SHARE}")

    def _tuple(self, rxn: int) -> list[int]:
        return [int(self.space.pool[m][self.nprng.integers(len(self.space.pool[m]))])
                for m in self.space.roles(rxn)]

    def _entropy_starved(self) -> bool:
        """True when greedy AP entropy is critically low (packs won't clear 0.35).

        Empirically: H≈0.24 cannot pack; H≈0.32 packs via swaps; H≈0.44 over-diversifies.
        Novelty fires only below ENTROPY_STARVE_H.

        A written portfolio used to end starvation on its own. It does not mean
        the measured pool became diverse: the selector reaches the 0.35 line by
        paying for entropy in value, so a write is evidence that entropy was
        expensive, not that it was plentiful. Measured on epoch 20787, the
        greedy leader entropy fell 0.361 -> 0.234 over the run while every write
        sat exactly on the line, and the submitted set gave up 0.296 of mean
        value against the pool's own top 100. Closing the gate at the first
        write (at 420s of 3600s) is what let that happen: it returns retrieval
        to 0.75, re-sharpens the reaction priors and drops AP-novelty, so the
        elites collapse onto a couple of reactions just when diversity is what
        the submission is short of. ENTROPY_STARVE_H still guards the other
        side, since nothing here fires once entropy is comfortable.

        Measured effect, 8 paired seeds on epoch 20787 (nova-lab/reports):
        the typical run gains little (median +0.037) but collapsed runs are
        largely prevented - on the seed where the gated build fell to 1.726
        this reaches 2.135. Read it as variance reduction, not as a higher
        expected score.
        """
        if self.written_names and not STARVE_AFTER_WRITE:
            return False
        if len(self.scored) < self.n_final:
            return False
        leader_H = portfolio_acquisition.greedy_entropy(self.scored, self.n_final, self.tan_max)
        return leader_H is None or leader_H < ENTROPY_STARVE_H

    def _job(self, n: int) -> list[tuple]:
        """Global exploration, local elite edits, and phase-2 block sweep."""
        jobs = []
        # Phase 2: enumerate neighbourhoods of entry (reaction, block) pairs.
        self.block_sweep.refresh()
        sweeping = self.block_sweep.ready()
        n_sweep = int(round(n * sweep_mod.SWEEP_SHARE)) if sweeping else 0
        if n_sweep > 0:
            for rxn, ids in self.block_sweep.tuples(n_sweep):
                jobs.append((rxn, ids, "sweep"))
        rest = max(0, n - len(jobs))

        starved = self._entropy_starved()
        local_cap = LOCAL_CAP_PREWRITE if starved else LOCAL_CAP
        # Phase 2: no pure global-random waste — remainder goes to elite/retrieve.
        if sweeping:
            local = rest
        else:
            local = int(rest * min(local_cap, LOCAL_START + LOCAL_RAMP * len(self.ledger["rounds"]))) if self.elites else 0
        weights = np.asarray([self.rxn_weight[r] for r in self.rxns], float)
        # When entropy-starved, flatten reaction priors so AP coverage spreads.
        mix = 0.35 if starved else 0.70
        weights = mix * weights / weights.sum() + (1.0 - mix) / len(weights)
        for _ in range(rest - local):
            rxn = self.rxns[int(self.nprng.choice(len(self.rxns), p=weights))]
            jobs.append((rxn, self._tuple(rxn), "global"))
        probes = self.probe_seeds
        n_probe = int(local * PROBE_LOCAL_SHARE) if probes and not sweeping else 0
        for i in range(local):
            elite = (probes[i % len(probes)] if i < n_probe else
                     self.elites[min(int(self.nprng.exponential(len(self.elites) / 3)), len(self.elites) - 1)])
            rxn, ids = elite["rxn"], list(elite["ids"])
            retrieve_p = RETRIEVE_SHARE_PREWRITE if starved else RETRIEVE_SHARE
            if self.ret is not None and self.rng.random() < retrieve_p:
                neighbour = self._retrieve(rxn, ids)
                if neighbour is not None:
                    jobs.append((rxn, neighbour, "retrieve"))
                    continue
            mates = [r for r in self.elites if r["rxn"] == rxn and r["ids"] != elite["ids"]]
            if mates and self.rng.random() >= 0.75:
                mate = self.rng.choice(mates)
                ids = [a if self.rng.random() < 0.5 else b for a, b in zip(ids, mate["ids"])]
                source = "cross"
            else:
                position = self.rng.randrange(len(ids))
                role = self.space.roles(rxn)[position]
                ids[position] = int(self.space.pool[role][self.nprng.integers(len(self.space.pool[role]))])
                source = "mutate"
            jobs.append((rxn, ids, source))
        return [(rxn, ids, [self.space.smiles[i] for i in ids],
                 [self.space.mask[i] for i in ids], source) for rxn, ids, source in jobs]

    def _retrieve(self, rxn: int, ids: list[int]):
        """E5: multi-position neighbour beam; prefer unseen tuples over re-rolling one slot."""
        roles = self.space.roles(rxn)
        self.ret_fail["calls"] += 1
        why = "not_ready"
        positions = list(range(len(ids)))
        self.rng.shuffle(positions)
        # Try every role position once, then deeper neighbour ranks on the first few.
        attempts = positions + positions[:RETRIEVE_BEAM]
        for attempt, position in enumerate(attempts):
            role = roles[position]
            neighbours = self.ret.nearest(role, ids[position])
            if not neighbours:
                why = "no_nbrs" if self.ret.ready(role) else "not_ready"
                continue
            why = "all_seen"
            top = neighbours[:retrieve.NN_K]
            # Early attempts: stochastic near-neighbours. Later: walk the ranked list.
            if attempt < len(positions):
                weights = 1.0 / (np.arange(len(top)) + 4.0)
                weights /= weights.sum()
                order = [int(top[int(self.nprng.choice(len(top), p=weights))]) for _ in range(RETRIEVE_TRIES)]
                order += [int(block) for block in top[:16]]
            else:
                order = [int(block) for block in top]
            for block in order:
                if block == ids[position]:
                    continue
                candidate = list(ids)
                candidate[position] = block
                key = (rxn, tuple(candidate))
                if key in self.jobs_seen:
                    continue
                if len(self.jobs_seen) > 600000:
                    self.jobs_seen.clear()
                self.jobs_seen.add(key)
                self.ret_fail["ok"] += 1
                return candidate
            # Two-site walk only after a measured portfolio exists; early on it
            # over-clusters atom-pair bits and blocks the first legal write.
            if (self.written_names and attempt < RETRIEVE_BEAM and len(ids) > 1 and top):
                other = positions[(positions.index(position) + 1) % len(positions)]
                other_nbrs = self.ret.nearest(roles[other], ids[other])
                if other_nbrs:
                    for b1 in top[:8]:
                        for b2 in other_nbrs[:8]:
                            if b1 == ids[position] and b2 == ids[other]:
                                continue
                            candidate = list(ids)
                            candidate[position] = int(b1)
                            candidate[other] = int(b2)
                            key = (rxn, tuple(candidate))
                            if key in self.jobs_seen:
                                continue
                            if len(self.jobs_seen) > 600000:
                                self.jobs_seen.clear()
                            self.jobs_seen.add(key)
                            self.ret_fail["ok"] += 1
                            return candidate
        self.ret_fail[why] += 1
        return None

    def pump_generation(self) -> None:
        done = [f for f in self.gen_futs if f.done()]
        self.gen_futs = [f for f in self.gen_futs if not f.done()]
        for future in done:
            try:
                records, stats = future.result()
            except Exception as exc:
                self.ledger["errors"] += 1
                log(f"generation job failed: {exc}")
                continue
            self.ledger["tuples"] += stats["tuples"]
            self.ledger["products"] = self.ledger.get("products", 0) + stats["products"]
            self.ledger["products_invalid"] = self.ledger.get("products_invalid", 0) + stats["invalid"]
            self.ledger["gen_errors"] = self.ledger.get("gen_errors", 0) + stats["errors"]
            for record in records:
                self.ledger["products_valid"] += 1
                if record["inchikey"] in self.keys_seen:
                    self.ledger["dup_inchikey"] += 1
                    continue
                record["name"] = make_name(record["rxn"], record["ids"], record["k"])
                self.keys_seen.add(record["inchikey"])
                self.pool[record["name"]] = record
        if len(self.pool) > POOL_CAP:
            self._evict()
        if len(self.pool) < POOL_CAP:
            while len(self.gen_futs) < 2 * self.workers:
                self.gen_futs.append(self.pexec.submit(chem.expand, self._job(120)))

    def _evict(self) -> None:
        records = list(self.pool.values())
        if self.model.trained:
            mean, _ = self.model.predict(records, with_std=False)
            order = np.argsort(mean)
        else:
            order = self.nprng.permutation(len(records))
        drop = order[:len(records) - int(POOL_CAP * 0.7)]
        for i in drop:
            self.pool.pop(records[i]["name"], None)
        self.ledger["evicted"] += len(drop)

    def choose_batch(self, n: int) -> list[dict]:
        candidates = list(self.pool.values())
        if not candidates or n <= 0:
            return []
        # E5: prioritize unscored k-isomers of recent high-y tuples (same reaction parents).
        if self.sibling_boost:
            boost, rest = [], []
            for record in candidates:
                key = (record["rxn"], tuple(record["ids"]))
                (boost if key in self.sibling_boost else rest).append(record)
            if boost:
                self.rng.shuffle(boost)
                candidates = boost + rest
        if not self.model.trained:
            by_rxn = {}
            for record in candidates:
                by_rxn.setdefault(record["rxn"], []).append(record)
            for records in by_rxn.values():
                self.rng.shuffle(records)
            keys = list(by_rxn)
            self.rng.shuffle(keys)
            picked = []
            while len(picked) < n and any(by_rxn.values()):
                for key in keys:
                    if by_rxn[key] and len(picked) < n:
                        picked.append(by_rxn[key].pop())
            return picked
        # Champion floors first (coverage phase 1, seat phase 2); each sizes off full n.
        head: list[dict] = []
        used: set[str] = set()
        floor_picks = []
        try:
            floor_picks.append(self.coverage_floor.pick(candidates, n, T_START, BUDGET))
        except Exception:
            self.ledger["errors"] += 1
            log("coverage floor failed:\n" + traceback.format_exc())
        try:
            floor_picks.append(self.seat_floor.pick(candidates, n))
        except Exception:
            self.ledger["errors"] += 1
            log("seat floor failed:\n" + traceback.format_exc())
        for floor_pick in floor_picks:
            for record in floor_pick:
                if record["name"] in used:
                    continue
                head.append(record)
                used.add(record["name"])
        candidates = [record for record in candidates if record["name"] not in used]
        need_after_floors = n - len(head)
        if need_after_floors <= 0 or not candidates:
            return head[:n]
        starved = self._entropy_starved()
        explore_frac = max(self._explore_share(), EXPLORE_SHARE) if starved else self._explore_share()
        explore = self._explore_picks(candidates, int(round(n * explore_frac)))
        used |= {record["name"] for record in explore}
        candidates = [record for record in candidates if record["name"] not in used]
        need = need_after_floors - len(explore)
        if need <= 0 or not candidates:
            return (head + explore)[:n]
        mean, _ = self.model.predict(candidates, with_std=False)
        top = np.argsort(-mean)[:3000]
        extra = self.nprng.choice(len(candidates), min(len(candidates), 800), replace=False)
        indices = np.unique(np.concatenate([top, extra]))
        subset = [candidates[i] for i in indices]
        mu, sd = self.model.predict(subset, with_std=True)
        progress = min(1.0, (time.time() - T_START) / BUDGET)
        scale = 1.0 - 0.6 * progress
        draws = mu + sd * self.nprng.standard_normal(len(subset)) * scale
        from rdkit import DataStructs
        # E5d: AP-novelty only while the measured pool is entropy-starved / unwritable.
        entropy_indices = []
        if starved and ENTROPY_ACQ_SHARE > 0:
            entropy_indices = self._entropy_novelty_picks(
                subset, mu, min(need, int(round(n * ENTROPY_ACQ_SHARE))))
        portfolio_indices = []
        shadow = None
        if PORTFOLIO_SHARE > 0 and self.written_names:
            lookup = {record["name"]: record for record in self.scored}
            incumbents = [lookup[name] for name in self.written_names if name in lookup]
            gate_started = time.time()
            leader_entropy = portfolio_acquisition.greedy_entropy(self.scored, self.n_final, self.tan_max)
            diagnostics = self.ledger.setdefault("portfolio_acquisition", dict(gate_checks=0,
                gate_active=0, calls=0, proposed=0, rows_analyzed=0, feasible_candidates=0,
                gate_seconds=0.0, selection_seconds=0.0, shadow_calls=0))
            diagnostics.setdefault("shadow_calls", 0)
            diagnostics["gate_checks"] += 1
            diagnostics["gate_seconds"] += time.time() - gate_started
            diagnostics["last_leader_entropy"] = leader_entropy
            diagnostics["gate_basis"] = "measured_greedy_identity_morgan"
            # E5: always compute shadow uplift vs the live measured portfolio when it exists.
            # Entropy-starved leaders still get an explicit EI seat allocation; otherwise
            # uplift re-ranks the Thompson remainder toward replaceable high-gain seats.
            if len(incumbents) == self.n_final:
                started = time.time()
                shadow, feasible_any, shadow_stats = portfolio_acquisition.shadow_uplift(
                    subset, mu, sd * scale, incumbents, self.tan_max, self.ent_min)
                diagnostics["shadow_calls"] = diagnostics.get("shadow_calls", 0) + 1
                diagnostics["feasible_candidates"] += shadow_stats.get("feasible", 0)
                diagnostics["last_shadow"] = dict(shadow_stats, seconds=time.time() - started)
                if leader_entropy is not None and leader_entropy <= self.ent_min + 0.002:
                    diagnostics["gate_active"] += 1
                share = PORTFOLIO_SHARE if (
                    leader_entropy is not None and leader_entropy <= self.ent_min + 0.002
                ) else max(0.15, PORTFOLIO_SHARE * 0.5)
                portfolio_indices, stats = portfolio_acquisition.pick(
                    subset, mu, sd * scale, incumbents,
                    min(need, int(round(n * share))), self.tan_max, self.ent_min,
                    self.nprng, random_indices=np.flatnonzero(np.isin(indices, extra)))
                elapsed = time.time() - started
                diagnostics["calls"] += 1
                diagnostics["proposed"] += len(portfolio_indices)
                diagnostics["rows_analyzed"] += stats["candidates"]
                diagnostics["feasible_candidates"] += stats["feasible"]
                diagnostics["selection_seconds"] += elapsed
                diagnostics["last"] = dict(stats, seconds=elapsed, leader_entropy=leader_entropy,
                                           shadow_feasible=int(feasible_any.sum()))
                log(f"portfolio acquisition selected={len(portfolio_indices)} "
                    f"candidates={stats['candidates']} feasible={stats['feasible']} "
                    f"shadow_feasible={int(feasible_any.sum())} "
                    f"leader_entropy={leader_entropy} seconds={elapsed:.3f}")
                # Rank remaining seats by blended shadow uplift + Thompson draws.
                if shadow is not None and SHADOW_BLEND > 0:
                    finite = np.isfinite(draws)
                    d = np.where(finite, draws, -np.inf)
                    # Normalize each score to [0,1] over finite rows so blend is scale-free.
                    d_finite = d[np.isfinite(d)]
                    s_finite = shadow[np.isfinite(d)]
                    if len(d_finite) > 1:
                        d0, d1 = float(d_finite.min()), float(d_finite.max())
                        s0, s1 = float(s_finite.min()), float(s_finite.max())
                        dn = (d - d0) / (d1 - d0 + 1e-12)
                        sn = (shadow - s0) / (s1 - s0 + 1e-12) if s1 > s0 else np.zeros_like(shadow)
                        # Sibling k-isomers of strong parents get a small additive bump.
                        bump = np.zeros(len(subset))
                        if self.sibling_boost:
                            for i, record in enumerate(subset):
                                if (record["rxn"], tuple(record["ids"])) in self.sibling_boost:
                                    bump[i] = 0.08
                        draws = (1.0 - SHADOW_BLEND) * dn + SHADOW_BLEND * sn + bump
        portfolio_set = set(portfolio_indices) | set(entropy_indices)
        picked = [subset[i] for i in portfolio_indices]
        fingerprints = [portfolio.rule_fp(record) for record in picked]
        for record in picked:
            record["acquisition"] = "portfolio_ei"
        for i in entropy_indices:
            if i in set(portfolio_indices):
                continue
            record = subset[i]
            fp = portfolio.rule_fp(record)
            if fingerprints and np.count_nonzero(
                    np.asarray(DataStructs.BulkTanimotoSimilarity(fp, fingerprints)) >= self.tan_max) >= 2:
                continue
            picked.append(record)
            record["acquisition"] = "entropy_novelty"
            fingerprints.append(fp)
        for j in np.argsort(-draws):
            if int(j) in portfolio_set:
                continue
            record = subset[j]
            fp = portfolio.rule_fp(record)
            if fingerprints and np.count_nonzero(
                    np.asarray(DataStructs.BulkTanimotoSimilarity(fp, fingerprints)) >= self.tan_max) >= 2:
                continue
            picked.append(record)
            record["acquisition"] = "shadow" if shadow is not None else "baseline"
            fingerprints.append(fp)
            if len(picked) >= need:
                break
        for record in explore:
            record["acquisition"] = "reaction_ucb"
        return (head + explore + picked)[:n]

    def _entropy_novelty_picks(self, candidates: list[dict], mean: np.ndarray, count: int) -> list[int]:
        """Indices into candidates that add rare atom-pair bits vs the scored set.

        Restricted to the top half by surrogate mean so novelty cannot flood the
        batch with low-value fillers once entropy is the only bottleneck.
        """
        if count <= 0 or not candidates or not self.scored:
            return []
        mean = np.asarray(mean, float)
        mu_cut = float(np.median(mean)) if len(mean) else 0.0
        counts = portfolio.ap_matrix(self.scored).sum(0).astype(np.float64)
        rarity = np.full(len(candidates), -np.inf)
        for i, record in enumerate(candidates):
            if not np.isfinite(mean[i]) or mean[i] < mu_cut:
                continue
            bits = record["ap_bits"]
            novelty = float(np.sum(1.0 / (1.0 + counts[bits]))) / max(len(bits), 1)
            rarity[i] = novelty * (1.0 + max(float(mean[i]), 0.0))
        order = np.argsort(-rarity)
        picked = []
        from rdkit import DataStructs
        fps = []
        for i in order:
            i = int(i)
            if not np.isfinite(rarity[i]):
                break
            fp = portfolio.rule_fp(candidates[i])
            if fps and max(DataStructs.BulkTanimotoSimilarity(fp, fps)) >= self.tan_max:
                continue
            picked.append(i)
            fps.append(fp)
            if len(picked) >= count:
                break
        return picked

    def _explore_share(self) -> float:
        progress = (time.time() - T_START) / BUDGET
        if progress <= EXPLORE_FULL_UNTIL:
            return EXPLORE_SHARE
        if progress >= EXPLORE_OFF_AT:
            return 0.0
        return EXPLORE_SHARE * (EXPLORE_OFF_AT - progress) / (EXPLORE_OFF_AT - EXPLORE_FULL_UNTIL)

    def _explore_picks(self, candidates: list[dict], count: int) -> list[dict]:
        if count <= 0 or len(self.ledger["rounds"]) < 2:
            return []
        counts = _count(record["rxn"] for record in self.scored)
        dominant = max(counts, key=counts.get) if counts else None
        under = {rxn for rxn in self.rxns if rxn != dominant and counts.get(rxn, 0) < EXPLORE_MAX_PER_RXN}
        pool = [record for record in candidates if record["rxn"] in under]
        if not pool:
            return []
        if len(pool) > 3000:
            pool = [pool[i] for i in self.nprng.choice(len(pool), 3000, replace=False)]
        mean, sd = self.model.predict(pool, with_std=True)
        picked, per_rxn = [], {}
        for j in np.argsort(-(mean + 2.0 * sd)):
            record = pool[j]
            if per_rxn.get(record["rxn"], 0) >= EXPLORE_PER_RXN:
                continue
            per_rxn[record["rxn"]] = per_rxn.get(record["rxn"], 0) + 1
            picked.append(record)
            if len(picked) >= count:
                break
        return picked

    def _score(self, batch):
        started = time.time()
        if self._screening(len(batch)):
            rows, error = self._score_screened(batch)
        else:
            rows, error = self._score_chunk(batch, self.targets + self.antitargets, 0)
        return rows, time.time() - started, error

    def _screening(self, n: int) -> bool:
        """Whether this batch is worth reading in two stages.

        Only with antitargets to defer, only once the surrogate has something
        to rank by, and only for batches big enough that a survivor fraction is
        still a useful number of molecules.
        """
        return (SCREEN and bool(self.antitargets)
                and len(self.ledger["rounds"]) >= SCREEN_FROM_ROUND
                and n >= SCREEN_MIN_BATCH)

    def _score_screened(self, batch):
        """Read the targets for everything, the antitargets only for survivors.

        A molecule's value needs every protein, so only survivors can be
        submitted. The trade is deliberate: one pair buys a reading that
        correlates ~0.81 with the final value, so screening n molecules and
        paying full depth for the best fraction puts more good molecules in the
        pool than reading n/1 at full depth, for the same number of pairs.

        Returns rows in the full-depth shape the caller already expects, with
        None for screened-out molecules, so nothing downstream changes.
        """
        n_t, n_a = len(self.targets), len(self.antitargets)
        first, error = self._score_chunk(batch, self.targets, 0)
        if first is None:
            return None, error

        # Rank by the target reading alone. A molecule whose target read failed
        # cannot be ranked and is dropped rather than promoted blind.
        ranked = []
        for i, row in enumerate(batch):
            got = first[i] if isinstance(first, list) and i < len(first) else None
            decoded = score_row(got, n_t, 0, self.anti_w)
            if decoded is None or (isinstance(got, dict)
                                   and got.get("smiles", row["smiles"]) != row["smiles"]):
                continue
            # Keep the oracle's own metric dicts, not the combined values: the
            # caller decodes the merged row with score_row, which needs them raw.
            ranked.append((decoded[0], i, list(got["scores"])))
        self.ledger["screened"] = self.ledger.get("screened", 0) + len(batch)
        if not ranked:
            return [None] * len(batch), error

        keep = max(SCREEN_KEEP_MIN, int(round(SCREEN_KEEP * len(ranked))))
        keep = min(keep, len(ranked))
        ranked.sort(key=lambda item: -item[0])
        survivors = ranked[:keep]
        self.ledger["screened_out"] = (self.ledger.get("screened_out", 0)
                                       + len(batch) - len(survivors))

        second, error2 = self._score_chunk([batch[i] for _, i, _ in survivors],
                                           self.antitargets, 0)
        error = error or error2
        rows = [None] * len(batch)
        for slot, (_, i, target_metrics) in enumerate(survivors):
            got = second[slot] if isinstance(second, list) and slot < len(second) else None
            metrics = got.get("scores") if isinstance(got, dict) else None
            if not isinstance(metrics, list) or len(metrics) != n_a:
                continue
            # Re-emit the full-depth row the caller decodes, target metrics
            # first, so score_row recomputes the value exactly as before.
            rows[i] = {"smiles": batch[i]["smiles"],
                       "scores": target_metrics + list(metrics)}
        # A molecule we chose not to pay for is not a failed read: taking it out
        # of the pool stops the caller queueing it for a retry. Its target
        # reading is kept (E8) -- it was measured, and the surrogate can use it.
        for value, i, _ in ranked[keep:]:
            record = batch[i]
            record["retried"] = True
            record["declined"] = True
            record["target_y"] = value
            key = record.get("inchikey")
            if SCREEN_AUX and key and key not in self.screened_keys:
                self.screened_keys.add(key)
                self.screened_out.append(record)
        log(f"screen: {len(batch)} read at depth {n_t}, {len(survivors)} promoted "
            f"to depth {n_t + n_a}")
        return rows, error

    def _score_chunk(self, batch, proteins, depth):
        if len(batch) > self._chunk_cap(proteins):
            rows, error, start = [], None, 0
            while start < len(batch):
                # A left-hand request can reduce the cap again. Recheck before
                # sending the remaining work, preserving every original slot.
                count = min(self._chunk_cap(proteins), len(batch) - start)
                part, problem = self._score_chunk(batch[start:start+count], proteins, depth)
                rows.extend(part if part is not None else [None] * count)
                error = error or problem
                start += count
            return rows, error
        error = None
        for attempt in range(2):
            room = deadline() - time.time() - self.post_s
            if room <= 1:
                return None, "deadline"
            self.oracle.timeout = min(900.0, room)
            self.ledger["http_requests"] += 1
            self.ledger["pairs_requested"] += len(batch) * len(proteins)
            try:
                rows = self.oracle.score(targets=proteins, smiles=[record["smiles"] for record in batch])
                if not isinstance(rows, list):
                    raise ValueError("Oracle results is not a list")
                # Preserve sub-request positions even for a truncated response.
                return rows[:len(batch)] + [None] * max(0, len(batch) - len(rows)), None
            except OracleError as exc:
                error = f"{exc.status}: {exc.detail}"
                if exc.status == 413 and len(batch) > 1 and depth < 8:
                    return self._halve(batch, proteins, depth, "413")
                if exc.status in (401, 409, 422):
                    break
            except (OSError, ValueError) as exc:
                error = f"{type(exc).__name__}: {exc}"
                if isinstance(exc, TimeoutError) and len(batch) > 1 and depth < 8:
                    return self._halve(batch, proteins, depth, "timeout")
            if attempt == 0:
                time.sleep(min(1.0, max(0.0, deadline() - time.time())))
        return None, error

    def _halve(self, batch, proteins, depth, why):
        half = max(1, len(batch) // 2)
        self.max_pairs = min(self.max_pairs, max(len(proteins), half * len(proteins)))
        log(f"Oracle {why}: reducing cap to {self.max_pairs} pairs")
        left, error_left = self._score_chunk(batch[:half], proteins, depth + 1)
        right, error_right = self._score_chunk(batch[half:], proteins, depth + 1)
        left = left if left is not None else [None] * half
        right = right if right is not None else [None] * (len(batch) - half)
        return left + right, error_left or error_right

    def ingest(self, batch, rows, seconds, error) -> None:
        self.ledger["requests"] += 1
        self.ledger["oracle_seconds"] += seconds
        got = 0
        new = []
        for i, record in enumerate(batch):
            self.inflight.pop(record["name"], None)
            self.pool.pop(record["name"], None)
            row = rows[i] if isinstance(rows, list) and i < len(rows) else None
            decoded = score_row(row, len(self.targets), len(self.antitargets), self.anti_w)
            if isinstance(row, dict) and row.get("smiles", record["smiles"]) != record["smiles"]:
                decoded = None
            if decoded is not None:
                value, pic50 = decoded
                if record["inchikey"] in self.scored_keys:
                    continue
                record["y"] = value
                record["pic50"] = pic50
                record["round"] = len(self.ledger["rounds"])
                self.scored_keys.add(record["inchikey"])
                self.scored.append(record)
                self.ledger["pairs_delivered"] += len(pic50)
                new.append(record)
                got += 1
            elif record.get("declined"):
                # Declined by the screen, not a failed read: counting these as
                # failures hid the real failure rate behind the screen's work.
                self.ledger["declined"] = self.ledger.get("declined", 0) + 1
            else:
                self.ledger["failed"] += 1
                if not record.get("retried"):
                    record["retried"] = True
                    self.ledger["retried"] += 1
                    self.pool[record["name"]] = record
        if got:
            self.latency.add(len(batch), seconds)
        # E5: after a strong measured hit, prefer other product isomers of the same tuple.
        if new and self.scored:
            threshold = float(np.quantile([record["y"] for record in self.scored], 0.85))
            for record in new:
                if record["y"] < threshold:
                    continue
                key = (record["rxn"], tuple(record["ids"]))
                self.sibling_boost[key] = record["y"]
            if len(self.sibling_boost) > 256:
                keep = sorted(self.sibling_boost.items(), key=lambda item: -item[1])[:128]
                self.sibling_boost = dict(keep)
        try:
            with open(os.path.join(OUTPUT_DIR, "scored.jsonl"), "a") as handle:
                for record in new:
                    payload = {key: record[key] for key in
                        ("name", "smiles", "y", "pic50", "round", "rxn", "k", "source")}
                    payload["acquisition"] = record.get("acquisition", "baseline")
                    handle.write(json.dumps(payload, allow_nan=False) + "\n")
        except OSError:
            pass
        best = max((record["y"] for record in self.scored), default=None)
        self.ledger["rounds"].append(dict(t=round(time.time() - T_START, 1), n=len(batch), got=got,
                                          seconds=round(seconds, 1), error=error, scored=len(self.scored),
                                          best=best, pool=len(self.pool)))
        log(f"round {len(self.ledger['rounds'])}: {got}/{len(batch)} in {seconds:.1f}s; "
            f"scored={len(self.scored)} best={best} pool={len(self.pool)}")

    def _screen_calibration(self):
        """Least squares selectivity ~ c0 + c1 * target reading, fitted on this run.

        Every fully measured molecule supplies both terms, so the relation is
        fitted from the run's own readings rather than assumed; the residual
        spread it leaves is what the imputed observations are given as noise.
        Returns ((c0, c1), residual sd) or None while the fit is too thin.
        """
        n_t = len(self.targets)
        xs, ys = [], []
        for record in self.scored:
            pic50 = record.get("pic50")
            if not isinstance(pic50, list) or len(pic50) < n_t:
                continue
            xs.append(sum(pic50[:n_t]) / n_t)
            ys.append(record["y"])
        if len(xs) < SCREEN_AUX_MIN:
            return None
        x = np.asarray(xs, dtype=np.float64)
        y = np.asarray(ys, dtype=np.float64)
        if not np.isfinite(x).all() or not np.isfinite(y).all() or x.std() < 1e-6:
            return None
        design = np.column_stack([np.ones(len(x)), x])
        try:
            coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        except np.linalg.LinAlgError:
            return None
        if not np.isfinite(coef).all():
            return None
        # Rails, not tuning. The promoted molecules are the top of each batch by
        # target reading, so the relation is fitted on a restricted range and
        # extrapolated below it. That is tolerable while the relation holds, and
        # actively misleading if it does not: a negative slope would rank the
        # declined molecules backwards, and a weak one would feed the surrogate
        # noise dressed as evidence. Either way, decline to impute.
        correlation = float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else 0.0
        if coef[1] <= 0.0 or not math.isfinite(correlation) or correlation < SCREEN_AUX_MIN_R:
            return None
        resid = y - design @ coef
        # Two parameters consumed; below that the residual sd is meaningless.
        dof = max(1, len(x) - 2)
        sd = float(math.sqrt(float(resid @ resid) / dof))
        if not math.isfinite(sd):
            return None
        return (float(coef[0]), float(coef[1])), sd

    def _aux_observations(self):
        """E8: the screen's declined molecules, as imputed noisy observations.

        A declined molecule has a measured target reading and no antitargets,
        so its selectivity is unknown but strongly constrained: on this run's
        own fit the target reading explains most of it. Handing those rows to
        the surrogate with the calibration residual as their noise gives it
        roughly three times the observations per round -- the screen reads a
        whole batch and promotes a third -- without buying a single extra pair.
        The imputed rows never reach `scored`, so the portfolio, the elites and
        the submitted set are still chosen from measured values only.
        """
        if not (SCREEN_AUX and self.screened_out):
            return None
        calibration = self._screen_calibration()
        if calibration is None:
            return None
        (c0, c1), resid_sd = calibration
        recs = [record for record in self.screened_out
                if record["inchikey"] not in self.scored_keys
                and math.isfinite(record.get("target_y", float("nan")))]
        if not recs:
            return None
        # A measurement must never be displaced by an estimate. The GP thins its
        # training set to `max_obs` without knowing which rows are imputed, so
        # the room left over after the real observations is the whole allowance.
        # This binds only on the validator, which reads an order of magnitude
        # more molecules than a local run and so fills `max_obs` with real ones.
        allowance = min(SCREEN_AUX_MAX, max(0, self.model.max_obs - len(self.scored)))
        if allowance <= 0:
            return None
        if len(recs) > allowance:
            # Mirror the GP's own thinning: keep the strongest half outright,
            # sample the rest, so the top of the space stays densely observed.
            order = sorted(range(len(recs)), key=lambda i: -recs[i]["target_y"])
            half = allowance // 2
            keep = set(order[:half])
            remainder = order[half:]
            extra = self.nprng.choice(len(remainder), allowance - half, replace=False)
            keep.update(remainder[i] for i in extra)
            recs = [recs[i] for i in sorted(keep)]
        ys = [c0 + c1 * record["target_y"] for record in recs]
        return recs, ys, max(resid_sd * SCREEN_AUX_NOISE, 1e-3)

    def refit(self) -> None:
        if len(self.scored) < 12 or len(self.scored) == self.fitted_n:
            return
        started = time.time()
        tune = len(self.ledger["rounds"]) % 3 == 1 or not self.model.trained
        recs = self.scored
        ys = [record["y"] for record in self.scored]
        noise = None
        aux = self._aux_observations()
        if aux is not None:
            aux_recs, aux_y, aux_sd = aux
            recs = self.scored + aux_recs
            ys = ys + aux_y
            noise = np.concatenate([np.zeros(len(self.scored)),
                                    np.full(len(aux_recs), aux_sd)])
            self.ledger["aux_observations"] = len(aux_recs)
            self.ledger["aux_noise_sd"] = round(aux_sd, 4)
        if not self.model.fit(recs, ys, tune=tune, noise_sd=noise):
            return
        self.fitted_n = len(self.scored)
        # Outcomes are deterministic within the serving environment; measured
        # values choose local parents and the final set. GP is acquisition only.
        order = np.argsort(-np.asarray([record["y"] for record in self.scored]))
        top = [self.scored[i] for i in order[:self.n_final]]
        counts = _count(record["rxn"] for record in top)
        dominant = max(counts, key=counts.get)
        diverse = int(ELITES * DIV_ELITE_SHARE)
        self.elites = [self.scored[i] for i in order[:ELITES - diverse]]
        chosen = {record["inchikey"] for record in self.elites}
        self.elites += [self.scored[i] for i in order if self.scored[i]["rxn"] != dominant
                        and self.scored[i]["inchikey"] not in chosen][:diverse]
        chosen = {record["inchikey"] for record in self.elites}
        self.elites += [self.scored[i] for i in order if self.scored[i]["inchikey"] not in chosen][:ELITES-len(self.elites)]
        by_rxn = {}
        for record in self.scored:
            by_rxn.setdefault(record["rxn"], []).append(record)
        seeds = []
        quantile = np.quantile([record["y"] for record in self.scored], 0.75)
        for rxn, records in by_rxn.items():
            if rxn == dominant or len(records) >= EXPLORE_MAX_PER_RXN:
                continue
            best = max(records, key=lambda record: record["y"])
            if len(self.ledger["rounds"]) - best["round"] <= PROBE_ROUNDS and best["y"] >= quantile:
                seeds.append(best)
        self.probe_seeds = sorted(seeds, key=lambda record: -record["y"])[:PROBE_SEEDS]
        all_values = np.asarray([record["y"] for record in self.scored])
        high = float(np.quantile(all_values, 0.9))
        scale = float(all_values.std()) or 1.0
        optimistic = []
        for rxn in self.rxns:
            values = sorted((record["y"] for record in by_rxn.get(rxn, [])), reverse=True)
            optimistic.append((float(np.mean(values[:3])) if values else high) + scale / math.sqrt(1 + len(values)))
        optimistic = np.asarray(optimistic)
        weights = np.exp((optimistic - optimistic.max()) / max(RXN_TEMP * scale, 1e-12))
        self.rxn_weight = {rxn: float(weight) for rxn, weight in zip(self.rxns, weights)}
        log(f"refit {len(self.scored)} observations in {time.time()-started:.1f}s; hyper={self.model.hyper}")

    def write_portfolio(self, final: bool = False) -> None:
        records = self.scored
        if len(records) < self.n_final:
            return
        values = [record["y"] for record in records]
        # 8% of what a round's reads actually took: packing must not outgrow
        # the reads it packs. Paced off a measurement rather than off
        # `_batch_cap`, which is now a pair ceiling and no longer the size of
        # any particular round.
        pace = self.latency.last_seconds() or self.latency.predict(self._batch_cap())
        budget = max(2.0, self.post_s if final else 0.08 * pace)
        # First measured write is worth a longer packing attempt.
        if self.written_names is None:
            budget = max(budget, 8.0 if final else 4.0)
        room = T_START + BUDGET - 4.0 - time.time()
        if room <= 0:
            return
        budget = min(budget, max(0.05, room * 0.5))
        indices, entropy = portfolio.select(records, values, self.n_final, self.tan_max, self.ent_min,
                                             seconds=budget, max_reserve=min(len(records), RESERVE_CAP))
        if indices is None:
            if len(self.ledger["rounds"]) % 5 == 0 or final:
                log(f"portfolio select failed scored={len(records)} "
                    f"(need entropy>{self.ent_min} under tanimoto<{self.tan_max})")
            return
        value = float(np.mean([values[i] for i in indices]))
        if value <= self.written_value + 1e-12:
            return
        names = [records[i]["name"] for i in indices]
        if write_json_atomic(os.path.join(OUTPUT_DIR, "result.json"), {"molecules": names}):
            self.written_names, self.written_value = names, value
            self.ledger["writes"] += 1
            self.ledger["last_write"] = dict(t=round(time.time()-T_START, 1), value=value,
                entropy=entropy, rxns=len({records[i]["rxn"] for i in indices}), measured=True)
            # Enter phase 2 immediately so seat floor + sweep activate without waiting
            # for the next generation job to call refresh.
            self.sweeping = True
            try:
                self.block_sweep.refresh()
            except Exception:
                self.ledger["errors"] += 1
                log("sweep refresh failed:\n" + traceback.format_exc())
            log(f"wrote measured portfolio mean={value:.4f} entropy={entropy:.4f}" + (" final" if final else ""))

    def write_fallback(self) -> bool:
        records = list(self.pool.values())
        if len(records) < 4 * self.n_final:
            return False
        # Bounded: this runs on the dispatch thread in the opening seconds, over
        # a pool that can hold tens of thousands of records, and an unbounded
        # entropy reseed there would hold up the first oracle round.
        indices, entropy = portfolio.select(records, self.nprng.random(len(records)), self.n_final,
                                             self.tan_max, self.ent_min, seconds=6.0)
        if indices is None:
            return False
        if write_json_atomic(os.path.join(OUTPUT_DIR, "result.json"),
                             {"molecules": [records[i]["name"] for i in indices]}):
            self.ledger["fallback"] = True
            log(f"wrote generated fallback entropy={entropy:.4f}")
            return True
        return False

    def dump_ledger(self) -> None:
        ledger = dict(self.ledger, scored=len(self.scored), pool=len(self.pool),
                      elapsed=round(time.time()-T_START, 1), workers=self.workers, seed=SEED,
                      hyper=list(self.model.hyper) if self.model.trained else None,
                      scored_rxn={str(k): v for k, v in _count(r["rxn"] for r in self.scored).items()},
                      sources=_count(record.get("source") for record in self.scored),
                      retrieve=dict(self.ret.stats) if self.ret is not None else None,
                      retrieve_calls=dict(self.ret_fail))
        write_json_atomic(os.path.join(OUTPUT_DIR, "miner_ledger.json"), ledger)

    def _batch_cap(self) -> int:
        """Molecules one round may carry.

        The oracle's ceiling is on (molecule, protein) pairs in a single
        request, so how many molecules it admits depends on the depth that
        request is read at. A screened round reads the targets for the whole
        batch and buys the antitargets only for the fraction it promotes, so
        its widest request is the target-only read -- one pair per molecule,
        not one per protein. Sizing every round by full depth left most of the
        permitted request unused: at one target and two antitargets it asked
        for 96 of the 512 pairs allowed.

        A ceiling, not a demand. `_score_chunk` still splits anything wider
        than one request and `_round_size` still clamps by measured latency, so
        where a request's cost grows with its width the round stays
        time-limited and this changes nothing. It binds only where that cost is
        flat in the width, which is the regime a sharded oracle is in.

        The promoted request is not the binding one: SCREEN_KEEP of a batch at
        antitarget depth is 0.66 pairs per molecule here against the screen's
        1.0, and `_score_chunk` would split it even if it were.
        """
        depth = len(self.targets) + len(self.antitargets)
        # Asked of a full-width batch: whether this round screens turns on the
        # round number and the antitargets, not on a size we have yet to pick.
        if self._screening(BATCH_CEILING):
            depth = max(1, len(self.targets))
        cap = max(1, self.max_pairs // max(1, depth))
        return min(cap, BATCH_CEILING)

    def _chunk_cap(self, proteins) -> int:
        """Molecules per HTTP request for a read at this depth.

        The oracle's own ceiling is on pairs, so a shallower read may carry
        more molecules. Splitting by the full-depth cap would be safe but would
        send three times as many requests as the screen needs.
        """
        return max(1, int(self.max_pairs // max(1, len(proteins))))

    def _round_size(self, after: float = 0.0) -> int:
        """E6: calibrate with a probe, then spread the budget over several rounds.

        With no latency observation the only estimate is a startup allowance that
        does not depend on the request size, so `fit_within` returns the whole
        batch cap: the first and largest request of the run is sent before any
        measurement exists, and nothing it carries was chosen by the surrogate,
        the retriever or the portfolio. A short probe buys that measurement for a
        fraction of the budget. After it, a round takes the remaining room
        divided by the rounds still wanted, so each one is picked with a fitted
        model and the measured portfolio is written (and improved) earlier.
        Where one full-cap request already fits in a slice -- a long budget or a
        fast oracle -- this is exactly the old sizing.
        """
        room = deadline() - time.time() - after - 1.5 * self.post_s
        cap = self._batch_cap()
        if not self.latency.calibrated():
            return min(cap, PROBE_BATCH, self.latency.fit_within(room, cap))
        # Keep room for the rounds ROUNDS_TARGET was chosen to give, and never
        # for fewer than three. Past the planned rounds the batch ceiling used
        # to be the only thing bounding a round's duration, and it bound it
        # tightly: rounds 6-9 of runs/b1800_s1 each read exactly the 96 the
        # ceiling allowed, where the clock would have allowed 294. Now that the
        # ceiling is the oracle's pair cap it bounds width and not time at all,
        # so without a slice one round would swallow the whole remaining
        # budget -- and a round is also the surrogate's refit and the write
        # cadence, so trading three refits for one wider read is a loss
        # wherever the read is not actually cheaper.
        #
        # Where request cost grows with width, slicing reproduces the width the
        # ceiling was tuned to: 813s of room at the 0.80s per nominal pair that
        # run screened at gives 98, against the old 96, so the change is inert
        # there. Where cost is flat in width, a third of the room still covers
        # the widest read, the clock stops binding, and the round grows to the
        # pair cap -- which is the whole point.
        left = max(3, ROUNDS_TARGET - len(self.ledger["rounds"]))
        # Never slice below a handful of molecules: a slice that cannot fill
        # one request would stop sending while the budget is still open.
        room = min(room, max(room / left, 4.0 * self.latency.predict(1)))
        return self.latency.fit_within(room, cap)

    def _driver(self) -> None:
        while True:
            batch = self.q_send.get()
            room = deadline() - time.time() - 1.5 * self.post_s
            count = min(len(batch), self._batch_cap(), self.latency.fit_within(room, len(batch)))
            if count <= 0:
                self.q_done.put(([], None, 0.0, "deadline", batch))
                continue
            batch, leftover = batch[:count], batch[count:]
            self.active = (batch, time.time())
            try:
                rows, seconds, error = self._score(batch)
            except Exception as exc:
                rows, seconds, error = None, time.time()-self.active[1], f"{type(exc).__name__}: {exc}"
            self.q_done.put((batch, rows, seconds, error, leftover))
            self.active = None

    def process_completed(self, fit: bool = True) -> None:
        """Drain responses already available, without waiting for an active call."""
        while True:
            try:
                batch, rows, seconds, error, leftover = self.q_done.get_nowait()
            except queue.Empty:
                break
            for record in leftover:
                self.inflight.pop(record["name"], None)
                self.pool[record["name"]] = record
            if not batch:
                continue
            self.ingest(batch, rows, seconds, error)
            started = time.time()
            # Publish measured improvements even if surrogate fitting fails.
            try:
                self.write_portfolio(final=not fit)
                if fit and time.time() + 1.5*self.post_s < deadline():
                    self.refit()
            except Exception:
                self.ledger["errors"] += 1
                log("post-round failure:\n" + traceback.format_exc())
            self.post_s = 0.7*self.post_s + 0.3*(time.time()-started)
            self.dump_ledger()

    def run(self) -> None:
        self.q_send = queue.Queue(maxsize=1)
        self.q_done = queue.Queue()
        self.active = None
        threading.Thread(target=self._driver, daemon=True).start()
        fallback_done, fallback_at, stop_sending = False, 0, False
        while time.time() < deadline():
            self.pump_generation()
            if not fallback_done and len(self.pool) >= max(4*self.n_final, fallback_at):
                fallback_done = self.write_fallback()
                fallback_at = len(self.pool) + self.n_final
            if self.ret is None and RETRIEVE_SHARE > 0 and len(self.pool) >= 4*self.n_final:
                self.ret = retrieve.Retriever(self.space, log, self.pexec)
            self.process_completed()
            active = self.active
            if not stop_sending and self.q_send.empty():
                if active is None:
                    ready, after = self.q_done.empty(), 0.0
                else:
                    expected = self.latency.predict(len(active[0]))
                    flown = time.time() - active[1]
                    after = max(0.0, expected - flown)
                    ready = flown > 0.5*expected or not self.model.trained
                if ready:
                    count = self._round_size(after)
                    if count <= 0:
                        # An active call can finish before its latency estimate.
                        # Reconsider the remaining budget after that response.
                        if active is None and self.q_done.empty():
                            stop_sending = True
                    elif len(self.pool) >= min(4*count, 400) or time.time()-T_START > 60:
                        try:
                            batch = self.choose_batch(count)[:count]
                        except Exception:
                            self.ledger["errors"] += 1
                            log("batch choice failed:\n" + traceback.format_exc())
                            batch = []
                        if batch:
                            for record in batch:
                                self.pool.pop(record["name"], None)
                                self.inflight[record["name"]] = record
                            self.q_send.put(batch)
            if stop_sending and not self.inflight and self.q_send.empty() and self.q_done.empty():
                break
            time.sleep(0.05)
        try:
            self.process_completed(fit=False)
            if time.time() + self.post_s < T_START + BUDGET - 4:
                self.write_portfolio(final=True)
        except Exception:
            log("final write failed:\n" + traceback.format_exc())
        self.dump_ledger()
        log(f"done: scored={len(self.scored)} requests={self.ledger['http_requests']}")


def _count(values):
    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def main() -> None:
    with open(os.path.join(WORKDIR, "input.json")) as handle:
        raw = json.load(handle)
    cfg = {**raw.get("config", {}), **raw.get("challenge", {})}
    global _CFG
    _CFG = cfg
    log(f"targets={len(cfg['target_sequences'])} antitargets={len(cfg.get('antitarget_sequences') or [])} budget={BUDGET:.0f}s")
    miner = Miner(cfg)
    try:
        miner.run()
    finally:
        try:
            for process in list(getattr(miner.pexec, "_processes", {}).values()):
                process.terminate()
        except Exception:
            pass
        os._exit(0)


if __name__ == "__main__":
    main()
