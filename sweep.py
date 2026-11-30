"""Phase-2 (reaction, block) sweep — adapted from luckyra-v4 for nova-vco."""
from __future__ import annotations

import math
import os
import time

SWEEP_SHARE = min(1.0, max(0.0, float(os.environ.get("NOVA_SWEEP_SHARE", 0.5))))
SWEEP_CAP = max(0, int(os.environ.get("NOVA_SWEEP_CAP", 20_000)))


def _key(pair: tuple[int, int]) -> str:
    return f"{pair[0]}:{pair[1]}"


def rank_pairs(miner) -> tuple[list[tuple[int, int]],
                               dict[tuple[int, int], int],
                               dict[tuple[int, int], float]]:
    names = miner.written_names or []
    if not names:
        return [], {}, {}
    scored = {r["name"]: r for r in miner.scored}
    seats: dict[tuple[int, int], int] = {}
    value: dict[tuple[int, int], float] = {}
    for name in names:
        rec = scored.get(name)
        if rec is None:
            try:
                parts = name.split(":")
                rxn = int(parts[1])
                ids = [int(x) for x in parts[2:] if not str(x).startswith("k")]
                y = 0.0
            except (IndexError, ValueError):
                continue
        else:
            rxn, ids, y = int(rec["rxn"]), rec["ids"], float(rec["y"])
        for block in dict.fromkeys(int(i) for i in ids):
            pair = (rxn, block)
            seats[pair] = seats.get(pair, 0) + 1
            value[pair] = value.get(pair, 0.0) + y
    order = sorted(seats, key=lambda p: (-seats[p], -value[p], p))
    return order, seats, value


def _coprime_step(n: int, rng) -> int:
    if n <= 2:
        return 1
    step = int(rng.integers(1, min(n, 1 << 62)))
    for _ in range(64):
        if math.gcd(step, n) == 1:
            return step
        step = step % (n - 1) + 1
    return 1


class SlotWalker:
    def __init__(self, space, rxn: int, pos: int, block: int, rng):
        roles = space.roles(rxn)
        self.rxn = rxn
        self.pos = pos
        self.block = block
        self.arity = len(roles)
        self.free = [i for i in range(self.arity) if i != pos]
        self.pools = [space.pool[roles[i]] for i in self.free]
        self.sizes = [len(p) for p in self.pools]
        self.total = 0 if not all(self.sizes) else math.prod(self.sizes)
        self.taken = 0
        self.index = int(rng.integers(min(self.total, 1 << 62))) if self.total else 0
        self.step = _coprime_step(self.total, rng)

    def next(self) -> list[int] | None:
        if self.taken >= self.total:
            return None
        i = self.index
        self.index = (i + self.step) % self.total
        self.taken += 1
        ids = [self.block] * self.arity
        for k, size in enumerate(self.sizes):
            i, rem = divmod(i, size)
            ids[self.free[k]] = int(self.pools[k][rem])
        return ids


class PairWalker:
    def __init__(self, space, rxn: int, block: int, rng):
        mask = space.mask.get(block, 0)
        self.rxn = rxn
        self.block = block
        self.pair = (rxn, block)
        self.slots = [SlotWalker(space, rxn, pos, block, rng)
                      for pos, role in enumerate(space.roles(rxn))
                      if role and (mask & role) == role]
        self.slots = [s for s in self.slots if s.total]
        self.live = list(self.slots)
        self.total = sum(s.total for s in self.slots)
        self.cursor = 0
        self.taken = 0
        self.exhausted = 0

    @property
    def done(self) -> bool:
        return not self.live

    def next(self) -> tuple[int, list[int]] | None:
        while self.live:
            i = self.cursor % len(self.live)
            slot = self.live[i]
            ids = slot.next()
            if ids is not None:
                self.cursor = i + 1
                self.taken += 1
                return slot.rxn, ids
            self.live.pop(i)
            self.exhausted += 1
            self.cursor = i
        return None


class Sweep:
    """Phase-2 head: enumerate neighbourhood of entry (reaction, block) pairs."""

    def __init__(self, miner, space, rng, t_start: float):
        self.miner = miner
        self.space = space
        self.rng = rng
        self.t_start = t_start
        self.walkers: dict[tuple[int, int], PairWalker] = {}
        self.retired: set[tuple[int, int]] = set()
        self.order: list[tuple[int, int]] = []
        self.seats: dict[tuple[int, int], int] = {}
        self.active: PairWalker | None = None
        self.stint = 0
        self.pass_no = 1
        self.paused: set[tuple[int, int]] = set()
        self.writes_seen = -1
        self.started = False
        self.said_dry = False
        self.stats = dict(share=SWEEP_SHARE, cap=SWEEP_CAP, entered=None, ranked=0,
                          tuples=0, active=None, active_rxn=None, active_block=None,
                          active_seats=0, active_taken=0, active_total=0,
                          active_slots=0, stint=0, pass_no=1, pairs_left=0,
                          pass_left=0, retired=[], parked=[], by_pair={}, dry=0)
        miner.ledger["sweep"] = self.stats

    def ready(self) -> bool:
        return self.active is not None

    def refresh(self) -> None:
        miner = self.miner
        if not miner.written_names:
            return
        writes = miner.ledger.get("writes", 0)
        if writes != self.writes_seen:
            self.writes_seen = writes
            self.order, self.seats, _ = rank_pairs(miner)
            self.stats["ranked"] = len(self.order)
            self.said_dry = False
        if not self.order:
            return
        if not self.started:
            self._announce()
        if self.active is not None and self.active.done:
            self._retire_active()
        elif self.active is not None and self.active.pair not in self.seats:
            self._park_active()
        if self.active is None:
            self._activate()

    def tuples(self, n: int) -> list[tuple[int, list[int]]]:
        out: list[tuple[int, list[int]]] = []
        while len(out) < n and self.active is not None:
            if SWEEP_CAP and self.stint >= SWEEP_CAP:
                self._pause_active()
                self._activate()
                continue
            got = self.active.next()
            if got is None:
                self._retire_active()
                self._activate()
                continue
            out.append(got)
            self.stint += 1
        if len(out) < n:
            self.stats["dry"] += n - len(out)
        self.stats["tuples"] += len(out)
        self._record_active()
        return out

    def _announce(self) -> None:
        self.started = True
        self.miner.sweeping = True
        self.stats["entered"] = round(time.time() - self.t_start, 1)

    def _set_active(self, walker: PairWalker | None) -> None:
        self.active = walker
        self.stint = 0
        self.stats["stint"] = 0
        self.stats["active"] = list(walker.pair) if walker is not None else None
        self.stats["active_rxn"] = walker.rxn if walker is not None else None
        self.stats["active_block"] = walker.block if walker is not None else None
        if walker is None:
            self.stats["active_seats"] = 0
            self.stats["active_taken"] = 0
            self.stats["active_total"] = 0
            self.stats["active_slots"] = 0

    def _activate(self) -> None:
        for attempt in (1, 2):
            for pair in self.order:
                if pair in self.retired or pair in self.paused:
                    continue
                walker = self.walkers.get(pair)
                if walker is None:
                    walker = PairWalker(self.space, pair[0], pair[1], self.rng)
                    self.walkers[pair] = walker
                if walker.done:
                    self._retire(pair)
                    continue
                self._set_active(walker)
                self.stats["active_seats"] = self.seats.get(pair, 0)
                self.stats["active_slots"] = len(walker.slots)
                self._count()
                return
            if attempt == 2 or not self._left():
                break
            self.pass_no += 1
            self.stats["pass_no"] = self.pass_no
            self.paused.clear()
        if self.active is None:
            self._set_active(None)
            self._count()
            self.said_dry = True

    def _pause_active(self) -> None:
        walker = self.active
        if walker is None:
            return
        self.paused.add(walker.pair)
        self._set_active(None)

    def _retire_active(self) -> None:
        walker = self.active
        self._set_active(None)
        if walker is not None:
            self._retire(walker.pair)

    def _left(self) -> int:
        return sum(1 for p in self.order if p not in self.retired)

    def _count(self) -> None:
        self.stats["pairs_left"] = self._left()
        self.stats["pass_left"] = sum(1 for p in self.order
                                      if p not in self.retired and p not in self.paused)

    def _retire(self, pair: tuple[int, int]) -> None:
        walker = self.walkers.get(pair)
        self.retired.add(pair)
        self.paused.discard(pair)
        self.stats["retired"].append(list(pair))
        self.stats["by_pair"][_key(pair)] = walker.taken if walker is not None else 0
        self._count()

    def _park_active(self) -> None:
        walker = self.active
        self._set_active(None)
        if walker is None:
            return
        if len(self.stats["parked"]) < 50:
            self.stats["parked"].append(list(walker.pair))

    def _record_active(self) -> None:
        walker = self.active
        if walker is None:
            return
        self.stats["active_taken"] = walker.taken
        self.stats["active_total"] = walker.total
        self.stats["stint"] = self.stint
        self.stats["by_pair"][_key(walker.pair)] = walker.taken
