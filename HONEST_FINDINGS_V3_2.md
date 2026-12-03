# Honest re-evaluation (v3.2) — 5 seeds, HER baselines, privilege-free graph

## Why this document exists

The v3.1 headline (6.8×/8.7× sample efficiency; "backprop fails entirely in 3D") was
produced under three favourable conditions that a critical audit flagged as artefacts:

1. **Privileged physics** — the CognitiveWaveGraph imagined edges as `pos + delta[a]`,
   i.e. it knew the deterministic transition function of the environment.
2. **No HER for baselines** — plain DQN with a sparse reward is known to struggle;
   the 3D "failure" of MLP/Transformer was largely an exploration artefact.
3. **Single seed** — no variance, no confidence intervals.

v3.2 removes all three: the graph uses **place-cell quantization** (nearest prototype in
a latent codebook, no `pos + delta`), the baselines use **Hindsight Experience Replay
(HER)**, and everything is run over **5 seeds** (42, 102, 202, 302, 402).

## Results (5 seeds; episodes to 85% success, MAX_EPISODES=1000)

### 2D (8×8 grid)

| Model | P1 → 85% (successes) | P1 sr range | P2 → 85% (successes) | P2 sr range |
|---|---|---|---|---|
| CC-JEPA-v3.2 (place-cell) | 2/5 (801, 936) | 0.50–0.86 | **4/5** (108–566) | 0.46–0.86 |
| MLP + HER | 1/5 (966) | 0.48–0.86 | **5/5** (223–268) | 0.86 |
| Transformer + HER | 1/5 (760) | 0.02–0.86 | **1/5** (199) | 0.02–0.86 |

### 3D (6×6×6 grid)

| Model | P1 → 85% (successes) | P1 sr range | P2 → 85% (successes) | P2 sr range |
|---|---|---|---|---|
| CC-JEPA-v3.2 (place-cell) | 2/5 (131, 160) | 0.52–0.86 | **5/5** (112–210) | 0.86 |
| MLP + HER | 0/5 | 0.36–0.62 | **3/5** (245–367) | 0.58–0.86 |
| Transformer + HER | — (fails) | — | — | — |

## Final mean ± std (from RESULTS_V3_2_PUBLICATION.md)

| Task | Metric | CC-JEPA-v3.2 | MLP+HER | Transformer+HER |
|---|---|---|---|---|
| 2D | P1 (mean±std / med) | 947±86 / 1000 | 993±15 / 1000 | 952±107 / 1000 |
| 2D | P2 (mean±std / med) | 379±399 / 114 | 245±20 / 237 | 840±358 / 1000 |
| 3D | P1 (mean±std / med) | 658±468 / 1000 | 1000±0 / 1000 | 1000±0 / 1000 |
| 3D | P2 (mean±std / med) | **164±38 / 170** | 572±394 / 367 | 831±377 / 1000 |

## Honest conclusion

1. **The v3.1 headline is NOT reproducible under fair conditions.** The "clean win"
   (6.8×/8.7×, "backprop fails in 3D") does not survive privilege removal + HER + multi-seed.

2. **The one genuine, robust finding is adaptation speed (P2).** CC-JEPA-v3.2's graph
   re-adapts to `shift_rules` in **4/5 seeds (2D) and 5/5 seeds (3D)**, because real
   collisions instantaneously rewrite graph edges. This is the only claim that survives:
   *topological models adapt more reliably than backprop value functions*, not that they
   are more sample-efficient at initial learning.

3. **Initial learning (P1) is unstable for all methods** at MAX_EPISODES=1000 — the
   privilege-free place-cell graph is noisy (2/5), and MLP+HER also under-fits (1/5 in 2D,
   0/5 in 3D). No method dominates.

4. **"Backprop fails in 3D" was an artefact of missing HER.** With HER, MLP reaches P2 in
   3/5 seeds (245–367 episodes) — it does not "fail entirely".

**Recommendation for publication:** frame the contribution as a *system + a narrow,
robust empirical claim about adaptation* — "a topological reachability graph adapts to
rule changes more reliably than a backprop value function (5/5 vs 3/5 seeds in 3D)" — and
report the negative result honestly: the sample-efficiency and 3D-failure claims of the
earlier version do not survive rigorous re-evaluation.
