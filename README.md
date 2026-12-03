# nova-sam-e5f (shadow-uplift)

Core upgrade over param-chain tip (E1b+E3+E4 / on-chain `nova-sam` @ 2.1932).

## Core idea

Optimize oracle acquisition for the **measured portfolio mean under validity**, not raw GP draws.

1. **Shadow uplift** — rank candidates by max feasible portfolio-seat EI once a measured 100-set exists; blend into Thompson batch selection.
2. **Entropy-aware packing** — if value-greedy cannot clear atom-pair entropy, reseed by AP entropy and soften the safety margin to the gate line.
3. **Retrieve beam** — multi-position neighbour walks; two-site beam only after the first legal write (avoids early AP clustering).
4. **Sibling-k boost** — prioritize unscored product isomers of strong hits.
5. **Starvation-gated novelty** — AP-bit novelty acquisition only if greedy entropy of the scored pool is critically low (`H < 0.305`).

Retains tip constants: `fit_within=1.05`, `RETRIEVE_SHARE=0.75`, `max_swaps=800`.

## Local A/B vs frozen champion (`nesso-selectivity-v2`)

| Run | Decision | Δ portfolio mean |
| --- | --- | --- |
| 600s seed 1 | variant_wins | **+0.062** |
| 600s seed 2 | variant_wins | **+0.197** |
| 3600s seed 1 | variant_wins | **+0.192** (1.437 vs 1.245) |

## Additions since E5f

All on by default; each can be switched off by environment variable.

6. **E6 probe + round sizing** — first request is a small probe (`NOVA_PROBE_BATCH=16`) to time the oracle, then the budget is spread over `NOVA_ROUNDS_TARGET=6` rounds so each is chosen with a fitted surrogate. Not A/B-tested against E5f.
7. **Entropy gate stays open after the first write** (`NOVA_STARVE_AFTER_WRITE=1`) — a written portfolio no longer ends the starvation response; it only ends when pool entropy is actually comfortable. nova-lab, 8 paired 3600s seeds on epoch 20787: mean 2.2036 vs 2.1522 (**+0.051**, median +0.037, not significant); mainly prevents collapsed runs (seed 6: 2.135 vs 1.727).
8. **Two-stage oracle reads** (`NOVA_SCREEN=1`, `NOVA_SCREEN_KEEP=0.33`) — from round 3 on, read the target for every molecule in a batch (≥8), then pay for the antitargets only on the top third by target reading (target alone correlates 0.81 with final value). ~0.56× the pairs per batch, so ~1.8× more molecules screened. Offline estimate at equal pair budget: **+0.10** (+0.13 uniform draw, +0.10 on a pre-enriched pool). Passes `nova-lab/lab/test_screen.py` against a stub oracle. **Not yet confirmed by a live paired run**; risk is that the surrogate trains on ~40% fewer valued molecules. Disable with `NOVA_SCREEN=0` to fall back to E6 + gate.
9. **Round sized by the oracle's pair cap** (`NOVA_BATCH` now defaults to `MAX_PAIRS`, was `96`) — `_batch_cap` divided the 512-pair per-request ceiling by *full* depth and then clamped to an inherited 96, so a screened round asked for 96 of the 512 pairs allowed; a screened round's widest request is the target-only read, one pair per molecule. The blueprint's own example miner sizes a request as `MAX_PREDICTIONS // len(proteins)`. A screened round goes from 32 promoted molecules to 169. `_round_size` now keeps room for ≥3 more rounds, because the ceiling had been the only bound on a round's *duration* (rounds 6–9 of `b1800_s1` each read exactly the 96 allowed where the clock allowed 294) and a round is also a refit and a write. Worth, by iid bootstrap over four runs' own measured value distributions, a median **+0.153** at 5.3× throughput from a validator-scale baseline (+0.114…+0.282; +0.108 at 3×), against a +0.104 bar. **Inert on this box by construction** — see the regime section above — so the local A/B checks only that it costs nothing.

## Oracle regime — why width-tuned constants measured here are wrong

The single most useful thing to know about this submission: **the box we tune
on and the box we are scored on put the oracle in opposite cost regimes**, and
anything tuned against request *width* is therefore measured in the wrong one.

| | this box | production |
| --- | --- | --- |
| deployment | 1× RTX 6000 Ada, 4 Nesso shards | hosted service behind `ORACLE_URL`, sharded |
| cost per request | **linear in pairs**: 1.45–1.56 s/pair measured at widths 3→48, GPU pegged at 100% even for one pair | **flat in pairs**: "requests are spread across the oracle's shards, so many pairs cost about as much as one — batch widely" (blueprint) |
| what is scarce | pairs | **requests** |
| molecules per 1800s | ~260 | ~10× that per the aux-allowance note in `_aux_observations` |

`oracle/server.py` already fans one request across every live shard, so four
shards on one GPU saturate and a wider request buys nothing here. That is why
`PROBE_BATCH`'s note records "24 and 144-pair requests cost the same per pair"
and why `NOVA_BATCH=96` looked harmless. In production the same clamp spent a
whole request on 19% of a permitted read.

Consequences worth keeping in mind:

- **A local A/B cannot see a width change's upside.** This box cannot produce a
  flat-cost request at any batch size. Width changes have to be argued on
  mechanism and checked locally only for *absence of cost*. `tests/test_batch_cap.py`
  is written that way: it asserts the behaviour in both regimes, by feeding
  `LatencyModel` observations of each shape.
- **A faster GPU buys measurement, not score.** Scoring happens on the hosted
  oracle, so our hardware never touches the submitted run. What more GPU buys
  is seeds per hour: the paired-seed difference sd is ≈0.49 against a +0.104
  bar, so ≈90 paired seeds are needed to resolve it, which is ~90 h of one GPU.
  The oracle already scales horizontally (`ORACLE_GPUS`, `ORACLE_SHARDS_PER_GPU`).
  Reproducing production's *flat* cost is a different matter and needs far more
  parallelism than a single box: flat up to 512 pairs means the pool absorbs
  512 units at once.
- **Request concurrency is the next lever, and is untaken.** `Oracle.score`
  opens a fresh connection per call with no shared state, the sandbox broker is
  a `ThreadingUnixStreamServer` with no rate limit or per-miner cap, and the
  validator runs sandboxes strictly one at a time, so oracle capacity during
  our own slot is ours and otherwise idles. Flat cost up to the 512-pair cap is
  itself evidence of spare parallelism — a saturated pool would show linear
  cost. We issue one request at a time (`oracle_seconds` is 99.4% of `elapsed`),
  so concurrency is the only way past 512 pairs in flight. Not implemented:
  the gain is unmeasurable here and a failed read costs the epoch.

## Entry

Validators run `python /workspace/miner.py` against `/workspace/input.json` → `/output/result.json`.
