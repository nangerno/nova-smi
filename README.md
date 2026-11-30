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

## Entry

Validators run `python /workspace/miner.py` against `/workspace/input.json` → `/output/result.json`.
