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

## Entry

Validators run `python /workspace/miner.py` against `/workspace/input.json` → `/output/result.json`.
