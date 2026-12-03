"""Choose the 100 molecules to submit, under the validator's whole-entry rules.

Rules (neurons/validator/validity.py): 100 distinct ids; every molecule passes
the filters (guaranteed upstream); no two share an InChIKey; no pair has
Morgan-r2-2048 Tanimoto >= tanimoto_max; atom-pair-2048 entropy > threshold.

The validator's entry score is the mean measured selectivity, so `values`
are finite target-minus-antitarget scores observed during this run.

Method: greedy by value under the Tanimoto/InChIKey rules; then single swaps
(member i out, candidate j in). For all (i, j) at once the entropy change is

  2048*dH[i,j] = R_j.g0 - A_i.g1 + (A_i * (g1 - g0)).R_j
  g0_b = h(c_b+1) - h(c_b),  g1_b = h(c_b) - h(c_b-1),  h(k) = binary entropy of k/n

(one matrix product), so a repair step picks the swap buying the most entropy
per unit of value lost, and an improvement step the swap buying the most value
while staying above the line. Entropy is the same formula as
nova_miner.utils.molecules.compute_fingerprint_entropy (tests/test_portfolio.py).
"""
from __future__ import annotations

import time

import numpy as np
from rdkit import DataStructs

N_AP = 2048


def _h(k: np.ndarray, n: int) -> np.ndarray:
    p = np.asarray(k, dtype=np.float64) / n
    out = np.zeros_like(p)
    m = (p > 0) & (p < 1)
    q = p[m]
    out[m] = -q * np.log2(q) - (1 - q) * np.log2(1 - q)
    return out


def entropy_from_counts(counts: np.ndarray, n: int) -> float:
    return float(_h(counts, n).mean())


def ap_matrix(recs) -> np.ndarray:
    M = np.zeros((len(recs), N_AP), dtype=np.float32)
    for i, r in enumerate(recs):
        M[i, r["ap_bits"]] = 1.0
    return M


def rule_fp(rec):
    fp = rec.get("_rule_fp")
    if fp is None:
        fp = DataStructs.ExplicitBitVect(2048)
        fp.SetBitsFromList([int(b) for b in rec["rule_bits"]])
        rec["_rule_fp"] = fp
    return fp


def _greedy_value_seed(recs, values, n, tanimoto_max, max_reserve, rxn_soft_cap):
    """Value-first feasible seed + reserve (optional soft per-reaction cap)."""
    order = np.argsort(-values)
    chosen, fps, keys = [], [], {}
    reserve, deferred = [], []
    rxn_counts = {}
    soft_limit = max(1, int(n * rxn_soft_cap))
    for i in order:
        i = int(i)
        r = recs[i]
        if len(chosen) < n:
            if r["inchikey"] in keys:
                continue
            fp = rule_fp(r)
            if fps and max(DataStructs.BulkTanimotoSimilarity(fp, fps)) >= tanimoto_max:
                reserve.append(i)
                continue
            rxn = r.get("rxn")
            if rxn is not None and rxn_counts.get(rxn, 0) >= soft_limit:
                deferred.append(i)
                continue
            keys[r["inchikey"]] = len(chosen)
            chosen.append(i)
            fps.append(fp)
            if rxn is not None:
                rxn_counts[rxn] = rxn_counts.get(rxn, 0) + 1
        else:
            reserve.append(i)
        if len(chosen) >= n and len(reserve) >= max_reserve:
            break
    for i in deferred:
        if len(chosen) >= n:
            if i not in reserve:
                reserve.append(i)
            continue
        r = recs[i]
        if r["inchikey"] in keys:
            continue
        fp = rule_fp(r)
        if fps and max(DataStructs.BulkTanimotoSimilarity(fp, fps)) >= tanimoto_max:
            reserve.append(i)
            continue
        keys[r["inchikey"]] = len(chosen)
        chosen.append(i)
        fps.append(fp)
    return chosen, fps, keys, reserve[:max_reserve]


def _entropy_aware_seed(recs, values, n, tanimoto_max, max_reserve, value_weight=0.15,
                        stop_by=None):
    """E5b: seed by AP-entropy gain (light value tie-break) so swaps can clear the line.

    Pure value-greedy often lands ~0.30 entropy on retrieve-heavy pools and then
    cannot repair with a short reserve. This builds a high-entropy scaffold first.

    Costly and therefore clocked: it scores the interim entropy of the growing
    set for every remaining candidate at every one of the n positions, which
    measured 6.0 s for 400 records. Unclocked it made `select`'s whole-call
    budget meaningless -- a 1 s budget took 17.4 s -- and `write_fallback`
    passes 6 s over a pool that can hold 60_000 records, on the dispatch thread
    in the opening seconds. Returning fewer than n chosen reads as "this seed
    did not work", which the caller already handles.
    """
    order = list(np.argsort(-values))
    # The head of the value order, not all of it: `max` here instead of `min`
    # made this cap inert, so a 60_000-record pool was scanned in full.
    pool_n = min(len(order), max_reserve + n)
    pool = order[:pool_n]
    chosen, fps, keys = [], [], {}
    counts = np.zeros(N_AP, dtype=np.float64)
    remaining = list(pool)
    v_max = float(np.max(values)) if len(values) else 1.0
    v_min = float(np.min(values)) if len(values) else 0.0
    v_span = max(v_max - v_min, 1e-9)
    while len(chosen) < n and remaining:
        if stop_by is not None and time.time() > stop_by:
            return [], [], {}, []                   # out of budget: not an admissible seed
        best_i, best_score, best_fp = None, -np.inf, None
        for idx, i in enumerate(remaining):
            r = recs[i]
            if r["inchikey"] in keys:
                continue
            fp = rule_fp(r)
            if fps and max(DataStructs.BulkTanimotoSimilarity(fp, fps)) >= tanimoto_max:
                continue
            trial = counts.copy()
            trial[r["ap_bits"]] += 1.0
            # Score interim entropy of the growing set (exact for current size).
            H = entropy_from_counts(trial, len(chosen) + 1)
            v_norm = (float(values[i]) - v_min) / v_span
            score = (1.0 - value_weight) * H + value_weight * v_norm
            if score > best_score:
                best_i, best_score, best_fp = idx, score, fp
        if best_i is None:
            break
        i = remaining.pop(best_i)
        keys[recs[i]["inchikey"]] = len(chosen)
        chosen.append(i)
        fps.append(best_fp)
        counts[recs[i]["ap_bits"]] += 1.0
    chosen_set = set(chosen)
    reserve = [i for i in order if i not in chosen_set][:max_reserve]
    return chosen, fps, keys, reserve


def select(recs, values, n: int, tanimoto_max: float, entropy_min: float,
           # E4: more single-swap improvement/repair steps for a higher legal mean.
           # E5b: entropy-aware reseed + margin backoff to gate line (entropy_min).
           margin: float = 0.002, max_reserve: int = 1500, max_swaps: int = 800,
           seconds: float = 0.0, rxn_soft_cap: float = 1.0):
    """-> (indices into recs, entropy) or (None, None) if no admissible set was found.

    `seconds` (>0) bounds the swap loop. If repairs cannot finish in that budget,
    return no portfolio and preserve the previous validated checkpoint."""
    values = np.asarray(values, dtype=np.float64)
    # `seconds` is the budget for this call, not for one swap loop. There are up
    # to four loops here (two margins x two seeds), and handing each the full
    # budget let a 3 s allowance spend 12 s of swaps plus an unbounded seed. The
    # caller sizes that allowance against the time left before the deadline, so
    # overrunning it is how the final write gets killed before it lands.
    stop_by = (time.time() + seconds) if seconds > 0 else None

    def left() -> float:
        """Budget still available, or 0.0 for 'unbounded' as before."""
        if stop_by is None:
            return 0.0
        return max(0.0, stop_by - time.time())

    # Prefer value-greedy + swaps (higher mean). Only fall back to entropy-aware
    # reseeding when that path cannot clear the entropy line. Then soften margin.
    margins = [margin]
    if margin > 0:
        margins.append(0.0)
    best = None
    for use_margin in margins:
        target = entropy_min + use_margin
        for use_entropy_seed in (False, True):
            if stop_by is not None and left() <= 0.0:
                return best if best is not None else (None, None)
            if use_entropy_seed:
                chosen, fps, keys, reserve = _entropy_aware_seed(
                    recs, values, n, tanimoto_max, max_reserve, stop_by=stop_by)
            else:
                chosen, fps, keys, reserve = _greedy_value_seed(
                    recs, values, n, tanimoto_max, max_reserve, rxn_soft_cap)
            if len(chosen) < n:
                if use_entropy_seed:
                    continue
                return None, None
            A = ap_matrix([recs[i] for i in chosen]).astype(np.float64)
            c = A.sum(0)
            H = entropy_from_counts(c, n)
            # Deep-copy mutable state; swaps mutate keys/fps/chosen in place.
            result = _swap_improve(
                recs, values, n, tanimoto_max,
                list(chosen), list(fps), dict(keys), list(reserve),
                A.copy(), c.copy(), H, target, max_swaps, left())
            if result[0] is not None:
                # Prefer stricter margin + value-greedy when available.
                if use_margin == margin and not use_entropy_seed:
                    return result
                if best is None:
                    best = result
                elif use_margin == margin and best is not None:
                    # Same margin: prefer higher mean.
                    mean_new = float(np.mean(values[result[0]]))
                    mean_old = float(np.mean(values[best[0]]))
                    if mean_new > mean_old:
                        best = result
                break  # next margin
    return best if best is not None else (None, None)


def _swap_improve(recs, values, n, tanimoto_max, chosen, fps, keys, reserve, A, c, H,
                  target, max_swaps, seconds):
    m = len(reserve)
    if m == 0:
        return (chosen, H) if H > target else (None, None)
    R = ap_matrix([recs[j] for j in reserve]).astype(np.float64)
    rfps = [rule_fp(recs[j]) for j in reserve]
    # conflict[j, i]: reserve j too similar to member i
    conflict = np.zeros((m, n), dtype=bool)
    for k, fp in enumerate(fps):
        conflict[:, k] = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, rfps)) >= tanimoto_max
    res_keys = [recs[j]["inchikey"] for j in reserve]
    vres = values[reserve]

    def feasible():
        ccount = conflict.sum(1)
        # swap (i, j) is Tanimoto-feasible iff j's only conflicts are with i
        ok = (ccount[None, :] - conflict.T) == 0                      # n x m
        dup = np.array([keys.get(k, -1) for k in res_keys])           # member sharing j's key
        has = dup >= 0
        ok[:, has] &= (np.arange(n)[:, None] == dup[None, has])
        return ok

    swaps = 0
    t_end = (time.time() + seconds) if seconds > 0 else None
    while swaps < max_swaps:
        if t_end is not None and time.time() > t_end:
            break
        vsel = values[chosen]
        g0 = _h(c + 1, n) - _h(c, n)
        g1 = _h(c, n) - _h(c - 1, n)
        dH = (R @ g0)[None, :] - (A @ g1)[:, None] + (A * (g1 - g0)) @ R.T
        dH /= N_AP
        ok = feasible()
        loss = vsel[:, None] - vres[None, :]
        if H <= target:
            cand = ok & (dH > 1e-12)
            if not cand.any():
                break
            better = cand & (loss <= 0)
            if better.any():
                score = np.where(better, dH, -np.inf)
            else:
                score = np.where(cand, dH / np.maximum(loss, 1e-9), -np.inf)
        else:
            cand = ok & (loss < -1e-12) & (H + dH > target)
            if not cand.any():
                break
            score = np.where(cand, -loss, -np.inf)
        i, j = np.unravel_index(int(np.argmax(score)), score.shape)
        # apply swap: member i <-> reserve j
        out_idx, in_idx = chosen[i], reserve[j]
        del keys[recs[out_idx]["inchikey"]]
        keys[res_keys[j]] = i
        c = c - A[i] + R[j]
        A[i], R[j] = R[j].copy(), A[i].copy()
        chosen[i], reserve[j] = in_idx, out_idx
        res_keys[j] = recs[out_idx]["inchikey"]
        vres[j] = values[out_idx]
        fps[i], rfps[j] = rfps[j], fps[i]
        # new member i's conflicts with every reserve item; reserve j (old member) vs members
        conflict[:, i] = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i], rfps)) >= tanimoto_max
        conflict[j, :] = np.asarray(DataStructs.BulkTanimotoSimilarity(rfps[j], fps)) >= tanimoto_max
        H = entropy_from_counts(c, n)
        swaps += 1
    if H <= target:
        return None, None
    return chosen, H
