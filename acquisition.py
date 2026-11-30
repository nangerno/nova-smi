"""Coverage and seat floors grafted from luckyra-v4 into nova-vco batches.

Floors run ahead of explore / shadow / Thompson so under-measured reactions
(and seat-starved reactions in phase 2) get an explicit share of each round.
"""
from __future__ import annotations

import os
import time

import numpy as np

COVERAGE_MIN = max(0, int(os.environ.get("NOVA_COVERAGE_MIN", 21)))
COVERAGE_SHARE = min(0.5, max(0.0, float(os.environ.get("NOVA_COVERAGE_SHARE", "0.30"))))
COVERAGE_PER_RXN = int(os.environ.get("NOVA_COVERAGE_PER_RXN", 3))
COVERAGE_OFF_AT = float(os.environ.get("NOVA_COVERAGE_OFF_AT", 0.35))
COVERAGE_DRY_ROUNDS = int(os.environ.get("NOVA_COVERAGE_DRY_ROUNDS", 8))

SEAT_SHARE = min(0.5, max(0.0, float(os.environ.get("NOVA_SEAT_SHARE", "0.25"))))
SEAT_FLOOR = float(os.environ.get("NOVA_SEAT_FLOOR", 0.75))
SEAT_MAX_PER_RXN = float(os.environ.get("NOVA_SEAT_MAX_PER_RXN", 0.4))


def _progress(t_start: float, budget: float) -> float:
    return min(1.0, max(0.0, (time.time() - t_start) / max(budget, 1e-9)))


def _split_quotas(n: int, shares: tuple[float, ...]) -> list[int]:
    if n <= 0 or not shares:
        return [0] * len(shares)
    raw = [n * s for s in shares]
    out = [int(x) for x in raw]
    rem = n - sum(out)
    order = sorted(range(len(raw)), key=lambda i: -(raw[i] - out[i]))
    for i in order[:rem]:
        out[i] += 1
    return out


class CoverageFloor:
    """Spend on reactions still short of COVERAGE_MIN readings (phase 1)."""

    name = "coverage"

    def __init__(self, miner):
        self.miner = miner
        self.dry: dict[int, int] = {}
        self.given_up: set[int] = set()
        led = miner.ledger.setdefault("coverage", dict(
            min=COVERAGE_MIN, share=COVERAGE_SHARE, per_rxn=COVERAGE_PER_RXN,
            active=0, picked=0, deficit=None, rxns=None, demand=0, quota=0,
            dry=0, given_up=[], met_at=None, boxed_out=False))
        self.led = led

    def deficit(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for r in self.miner.scored:
            counts[r["rxn"]] = counts.get(r["rxn"], 0) + 1
        return {r: COVERAGE_MIN - counts.get(r, 0) for r in self.miner.rxns
                if r not in self.given_up and counts.get(r, 0) < COVERAGE_MIN}

    def pick(self, cands: list[dict], full: int, t_start: float, budget: float) -> list[dict]:
        led = self.led
        if COVERAGE_MIN <= 0 or COVERAGE_SHARE <= 0 or full <= 0:
            return []
        if _progress(t_start, budget) >= COVERAGE_OFF_AT:
            if led["met_at"] is None and self.deficit():
                led["boxed_out"] = True
            return []
        short = self.deficit()
        led["deficit"], led["rxns"] = sum(short.values()), len(short)
        if not short:
            if led["met_at"] is None and led["active"]:
                led["met_at"] = round(time.time() - t_start, 1)
            return []

        by_rxn: dict[int, list[dict]] = {}
        for rec in cands:
            if rec["rxn"] in short:
                by_rxn.setdefault(rec["rxn"], []).append(rec)
        for rxn in short:
            if rxn in by_rxn:
                self.dry.pop(rxn, None)
                continue
            self.dry[rxn] = self.dry.get(rxn, 0) + 1
            if self.dry[rxn] >= COVERAGE_DRY_ROUNDS:
                self.given_up.add(rxn)
                led["given_up"].append(rxn)
        led["dry"] = len(self.dry)
        if not by_rxn:
            return []

        demand = sum(min(COVERAGE_PER_RXN, short[rxn]) for rxn in by_rxn)
        quota = min(demand, int(round(full * COVERAGE_SHARE)))
        led["demand"], led["quota"] = demand, quota
        if quota <= 0:
            return []

        model = self.miner.model
        ready: dict[int, list[dict]] = {}
        for rxn, recs in by_rxn.items():
            take = min(COVERAGE_PER_RXN, short[rxn])
            mu, _ = model.predict(recs, with_std=False)
            order = np.argsort(-mu)[:take]
            ready[rxn] = [recs[i] for i in order]

        keys = sorted(ready, key=lambda r: (-short[r], r))
        picked: list[dict] = []
        while len(picked) < quota and any(ready.values()):
            for rxn in keys:
                if ready[rxn] and len(picked) < quota:
                    rec = ready[rxn].pop(0)
                    rec["acquisition"] = self.name
                    picked.append(rec)
        led["active"] += 1
        led["picked"] += len(picked)
        return picked


class SeatFloor:
    """Top up seat-holding reactions that are under-read (phase 2 / sweeping)."""

    name = "seat"

    def __init__(self, miner):
        self.miner = miner
        self.dry: dict[int, int] = {}
        led = miner.ledger.setdefault("seat", dict(
            share=SEAT_SHARE, floor=SEAT_FLOOR, max_per_rxn=SEAT_MAX_PER_RXN,
            active=0, picked=0, short=None, demand=0, quota=0, dry=0,
            dry_rxns={}, by_rxn={}, phase1_skips=0, no_entry_skips=0))
        self.led = led

    def seats(self) -> dict[int, int]:
        out: dict[int, int] = {}
        for name in self.miner.written_names or ():
            try:
                rxn = int(name.split(":")[1])
            except (IndexError, ValueError):
                continue
            out[rxn] = out.get(rxn, 0) + 1
        return out

    def short(self) -> dict[int, float]:
        seats = self.seats()
        held = sum(seats.values())
        if not held:
            return {}
        counts: dict[int, int] = {}
        for r in self.miner.scored:
            if r["rxn"] in seats:
                counts[r["rxn"]] = counts.get(r["rxn"], 0) + 1
        total = sum(counts.values())
        if not total:
            return {}
        out = {}
        for rxn, n in seats.items():
            want = n / held
            if counts.get(rxn, 0) / total < SEAT_FLOOR * want:
                out[rxn] = want
        return out

    def pick(self, cands: list[dict], full: int) -> list[dict]:
        led = self.led
        if SEAT_SHARE <= 0 or full <= 0:
            return []
        if not self.miner.written_names:
            led["phase1_skips"] += 1
            return []
        short = self.short()
        led["short"] = len(short)
        if not short:
            return []

        cap = max(1, int(round(full * SEAT_MAX_PER_RXN)))
        by_rxn: dict[int, list[dict]] = {}
        for rec in cands:
            if rec["rxn"] in short:
                by_rxn.setdefault(rec["rxn"], []).append(rec)
        for rxn in short:
            if rxn in by_rxn:
                continue
            self.dry[rxn] = self.dry.get(rxn, 0) + 1
            led["dry_rxns"][str(rxn)] = self.dry[rxn]
        led["dry"] = sum(self.dry.values())
        if not by_rxn:
            return []

        want = {rxn: min(cap, max(1, int(round(full * short[rxn])))) for rxn in by_rxn}
        demand = sum(want.values())
        quota = min(demand, int(round(full * SEAT_SHARE)))
        led["demand"], led["quota"] = demand, quota
        if quota <= 0:
            return []

        keys = sorted(want, key=lambda r: (-want[r], r))
        alloc = _split_quotas(quota, tuple(want[r] / demand for r in keys))
        model = self.miner.model
        ready: dict[int, list[dict]] = {}
        for rxn in keys:
            recs = by_rxn[rxn]
            mu, _ = model.predict(recs, with_std=False)
            order = np.argsort(-mu)[:cap]
            ready[rxn] = [recs[i] for i in order]

        picked: list[dict] = []
        for rxn, k in zip(keys, alloc):
            picked += ready[rxn][:k]
            ready[rxn] = ready[rxn][k:]
        while len(picked) < quota and any(ready.values()):
            for rxn in keys:
                if ready[rxn] and len(picked) < quota:
                    picked.append(ready[rxn].pop(0))
        for rec in picked:
            rec["acquisition"] = self.name
            key = str(rec["rxn"])
            led["by_rxn"][key] = led["by_rxn"].get(key, 0) + 1
        led["active"] += 1
        led["picked"] += len(picked)
        return picked
