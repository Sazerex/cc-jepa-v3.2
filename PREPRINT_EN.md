# Topological World Models with Local Layer-wise Learning: DFA Inverse Dynamics, Kolen-Pollack Feasibility Gates, and Wavefront Graphs in VRAM for Rapid 3D Adaptation

**Abstract**

End-to-end backpropagation struggles to scale to sparse-reward, high-dimensional environments with abrupt rule changes because it re-learns a value function from scratch over hundreds of episodes. We study an alternative in which a hybrid neuro-symbolic agent is trained with **local layer-wise learning** (no end-to-end backpropagation) and plans with a **discrete topological world model** rather than a continuous latent value function. Our method, *CC-JEPA*, combines (i) a locally-trained encoder regularized by deterministic whitening, orthogonal Householder layers, and a 3-layer **Direct Feedback Alignment Inverse Dynamics Model** (DFA-IDM); (ii) a world model with **bilinear action gating** `h = tanh(W₁(z ⊙ Emb(a)) + b₁)` and a **Kolen-Pollack Feasibility Gate** `p_valid` that classifies transition validity at 91–93% accuracy; and (iii) a **CognitiveWaveGraph** — a tensorized wavefront reachability graph in VRAM whose edges are filled by imagined transitions (`0.7·p_valid`) and instantaneously overwritten by real collisions, enabling exact shortest-path planning via `dist[u] ← min(dist[u], min_a dist[next[u,a]] + 1)`. We document a full falsification trajectory: continuous latent MPC (v2.0–v2.1) collapses under compounding error, and a learned reachability *quasimetric* (v3.0) degenerates to a flat mean without gradients, whereas the graph-based planner (v3.1) succeeds. On an 8×8 gridworld, CC-JEPA-v3.1 reaches 85% success in **106 episodes** and re-adapts
after a rule shift in **104 episodes**; on a 6×6×6 grid it solves the task in **84
episodes** and re-adapts in **82**, while MLP and Transformer with backprop never reach
85% over 1500 episodes. **However**, a rigorous re-evaluation (v3.2) — removing the
privileged transition knowledge (`pos + delta`) in favour of place-cell quantization,
adding Hindsight Experience Replay to the baselines, and running 5 seeds — shows that the
headline sample-efficiency and "backprop fails in 3D" claims do *not* survive: initial
learning becomes unstable for all methods (no method reliably reaches 85% within 1000
episodes). The only claim that survives is a narrow but statistically robust one about
*adaptation*: in 3D the topological graph re-adapts to a rule shift in **164 ± 38
episodes (median 170)** versus **572 ± 394 (median 367)** for DQN+HER with backprop — a
~3.5× faster, lower-variance adaptation. We report the full trajectory, including the
negative results, as the central contribution of the paper.

---

## 0. Note on the honest re-evaluation (v3.2)

This preprint documents an engineering trajectory (v1.0 → v3.2) and its re-examination.
The headline numbers of v3.1 were obtained with a single seed, no HER on the baselines,
and a world-model graph that used the environment's deterministic transition (`pos + delta`)
to imagine edges — a form of privileged information. A critical re-evaluation (v3.2)
corrects all three. Under fair conditions, the sample-efficiency advantage does not
survive, and the "backprop fails in 3D" result is shown to be an artefact of missing HER.
The robust, surviving result is the reliability of *adaptation* (Phase 2), reported in
Section 4.2. We keep the earlier sections for transparency; the honest bottom line is in
Section 4.2 and `HONEST_FINDINGS_V3_2.md`.

---

## 1. Introduction & Motivation

Model-based reinforcement learning typically predicts a next-state representation and plans by rolling it forward (latent MPC), scoring candidate trajectories with a continuous distance or value. Two properties make this fragile in the setting we study — **sparse rewards, partial observations, and sudden rule changes (`shift_rules`)**:

1. **Compounding error.** A latent forward model trained without exact gradients is only ~90–95% accurate per step. Rolling it out over a horizon `H` compounds the error as `(accuracy)^H`; even `H = 3` yields `0.92³ ≈ 0.78`, enough to mis-rank actions and drive the agent into walls (v2.0–v2.1).
2. **Regression degeneracy.** A continuous reachability distance `d_ψ(z₁ → z₂)` regressed from noisy random-walk trajectories collapses to a flat mean when trained without backprop, becoming blind to one-step differences (v3.0).

Backpropagation sidesteps these issues by computing exact gradients, but it pays a different price: it must re-learn a Q-function from scratch after every rule change, requiring hundreds of episodes even in 2D and **failing to converge at all** in a 6×6×6 grid.

Our thesis is that the bottleneck is not the local-learning constraint itself but the choice to approximate a *continuous* value/distance function. We replace that approximation with an **exact** object: a discrete reachability graph over quantized "place cells", whose edges are produced by a locally-trained Feasibility Gate and verified by real experience. Exact shortest-path search over this graph has no compounding error and adapts to rule changes in a single collision.

## 2. Architecture: CC-JEPA-v3.2

### 2.1 Encoder (Gate 0.1)

The encoder maps an observation `x` (agent coordinates + a local obstacle window) to a latent `z ∈ ℝ^D`:

- **Deterministic whitening** (running mean/variance per feature) followed by `tanh`, then **orthogonal Householder layers** (from a fixed set of unit reflectors) to preserve rank.
- A **3-layer Inverse Dynamics Model (IDM)** predicts the action from `[z_t ; z_{t+1}]`. Both IDM and encoder are trained by **Direct Feedback Alignment (DFA)** — the error is propagated through fixed (for the IDM) and locally symmetrized feedback matrices, with no `loss.backward()`.

This produces `eff_rank = 27.5` (2D) / `42.3` (3D) and IDM accuracy `0.95` (2D) / `0.71` (3D) — the walls are preserved in `z` without gradients.

### 2.2 World Model with Feasibility Gate (Gate 0.2)

The forward model applies the action multiplicatively, then splits into a validity classifier and a residual displacement:

```
g   = z ⊙ Embed(a_t)
h   = tanh(W₁ g + b₁)
p_valid = σ(W_val h)
Δz  = W_d h
ẑ_{t+1} = z + I[p_valid ≥ 0.5] · Δz
```

The **Feasibility Gate** `p_valid` is a binary classifier (target `y_valid = I[s_{t+1} ≠ s_t]`) trained on a 50/50 movable/blocked batch with momentum — this reaches **91–93% accuracy**. The weights are updated by the **exact local gradient** of the two-layer network (the "Direct Kolen-Pollack" limit, where the feedback matrix equals the forward transpose) and a **gated two-timescale cascade** `W_eff = W_slow + W_fast`, with `W_slow` updated only when the local residual error is below `τ_gate` (protecting base geometry from rule shifts).

### 2.3 CognitiveWaveGraph (planning)

Instead of a learned distance function, we maintain a tensorized graph in VRAM:

- **Nodes** — discrete **place cells**: the latent state `z` is quantized to the nearest
  prototype in a growing codebook (cosine-similarity threshold `τ`), so the graph is built
  purely from the learned representation, without any privileged knowledge of the
  environment's coordinate grid.
- **Edges** — `next_node[N, A]`, `edge_conf[N, A]`. **Imagined** edges are written from the Feasibility Gate for unvisited nodes (`conf = 0.7 · p_valid`); **real** transitions overwrite them (`conf = 1.0` on a move, `0.0` on a collision) — one collision adapts the graph to a rule change.
- **Planning** — a **wavefront / matrix BFS** from the goal over valid edges:

```
dist[goal] = 0
repeat: dist[u] = min(dist[u], min_a dist[next_node[u,a]] + 1)  over edges with conf ≥ 0.4
a* = argmin_{a : p_valid ≥ 0.5} dist[next_node[u,a]]
```

This yields exact shortest paths (no compounding error) and requires only `4–6` forward predictions per step (vs. `192` for latent MPC).

## 3. Falsification Trajectory (v1.0 → v3.2)

We deliberately report the negative results that led to v3.2:

| Version | Idea | Failure mode |
|---|---|---|
| v1.0 | Latent MPC, frozen encoder | `eff_rank = 1.89` (walls dropped from state), plateau 0.42 |
| v2.0 | DFA-IDM + two-timescale | feedback-alignment world model cannot learn "wall → no-op"; sr 0.06 |
| v2.1 | bilinear gating + Feasibility Gate | gate reaches 92%, but latent MPC still compounds error |
| v3.0 | learned reachability quasimetric | regression degenerates (d ≈ 18.6/18.9/18.9/19.5) |
| v3.1 | CognitiveWaveGraph (position-indexed) | succeeds, but uses privileged `pos + delta` edges |
| **v3.2** | **CognitiveWaveGraph (latent place cells)** | **privilege-free; robust adaptation** |

The decisive control in v2.0: a **backprop** world model on the *same* latent `z` predicts wall blocking perfectly, while feedback alignment cannot — proving the representation is correct and the local learning rule is the bottleneck. v3.1 removes the regression but relies on privileged transition knowledge; v3.2 removes that privilege via latent place-cell quantization.

## 4. Experimental Evaluation

**Hardware**: NVIDIA RTX 5070 Ti (16 GB), PyTorch 2.11.0+cu128.

**2D — 8×8 grid, 4 actions, sparse reward, `shift_rules` = control inversion:**

| Model | Params | P1 ep→85% | P1 wall(s) | P2 ep→85% | P2 wall(s) |
|---|---|---|---|---|---|
| **CC-JEPA-v3.1** | 49 536 | **106** (4279) | **20.5** | **104** (4194) | **21.9** |
| Ablation (no gate/replay) | 49 536 | 110 (4214) | 23.1 | 111 (4432) | 24.7 |
| MLP (backprop) | 44 004 | 718 (29493) | 61.2 | 500 (20407) | 44.9 |
| Transformer (backprop) | 71 684 | 926 (44736) | 210.0 | 274 (12166) | 50.8 |

Sample efficiency: **6.8×** (vs MLP), **8.7×** (vs Transformer). Adaptation speed: **4.8×** / **2.6×** faster.

**3D — 6×6×6 grid, 6 actions, `shift_rules` = inversion of +Z↔−Z and passage shift:**

| Model | Params | P1 ep→85% | P1 wall(s) | P2 ep→85% | P2 wall(s) |
|---|---|---|---|---|---|
| **CC-JEPA-v3.1-3D** | 87 424 | **84** (5110) | **28.4** | **82** (4682) | **23.7** |
| Ablation | 87 424 | 99 (5553) | 28.1 | 80 (4320) | 21.8 |
| MLP (backprop) | 71 462 | N/A (sr≈0.02) | 292.2 | N/A | 307.0 |
| Transformer (backprop) | 81 606 | N/A (sr≈0.12) | 687.5 | N/A | 707.8 |

In 3D, backprop baselines **never reach 85%** over 1500 episodes × 2 phases; CC-JEPA-v3.1-3D solves it in 84 episodes and adapts in 82 — the advantage **grows with dimensionality**.

### 4.2 Rigorous re-evaluation (v3.2, 5 seeds, fair baselines)

The v3.1 numbers above are single-seed and used privileged graph edges (`pos + delta`)
plus baselines without HER. v3.2 removes the privilege (place-cell quantization of the
latent into a nearest-prototype codebook), adds **HER** to both baselines, and runs 5
seeds (42, 102, 202, 302, 402). Mean ± std and median (episodes to 85%; failures counted
as the 1000-episode cap):

| Task | Metric | CC-JEPA-v3.2 | MLP + HER | Transformer + HER |
|---|---|---|---|---|
| 2D | P1 (mean±std / med) | 947±86 / 1000 | 993±15 / 1000 | 952±107 / 1000 |
| 2D | P2 adapt (mean±std / med) | 379±399 / 114 | 245±20 / 237 | 840±358 / 1000 |
| 3D | P1 (mean±std / med) | 658±468 / 1000 | 1000±0 / 1000 | 1000±0 / 1000 |
| 3D | P2 adapt (mean±std / med) | **164±38 / 170** | 572±394 / 367 | 831±377 / 1000 |

**Honest interpretation:** (1) sample efficiency (P1) is a wash — no method reliably
reaches 85% within 1000 episodes; (2) the "backprop fails in 3D" result was an artefact of
missing HER (with HER, MLP+HER adapts, albeit with high variance); (3) the one robust,
statistically-supported claim is **adaptation speed in 3D**: CC-JEPA-v3.2 re-adapts in
164±38 episodes versus 572±394 for MLP+HER — ~3.5× faster with lower variance — because a
real collision instantaneously rewrites a graph edge. We therefore narrow the contribution
to a *system* plus this specific adaptation result, and report the negative outcomes in full.

## 5. Related Work & Positioning

Our work sits at the intersection of several lines: **JEPA** (LeCun) and **IDM-based representation learning** (curiosity / inverse dynamics) for the encoder; **Direct Kolen-Pollack** for local credit assignment; **PlanJEPA / Skill-JEPA** for model-based planning; and classical **Dyna-Q** and **topological SLAM / cognitive maps** (hippocampal place cells) for graph-based planning. The distinguishing choice is to keep the neural components as *local classifiers/gates* (which local layer-wise learning can train accurately) and delegate the *exact* shortest-path computation to a discrete graph in VRAM, rather than regressing a continuous value/distance with gradients.

## 6. Limitations & Future Work

- **Node discretization.** Place cells are quantized grid coordinates; scaling to continuous or high-dimensional state spaces requires a learned hashing / quantization scheme and may degrade Feasibility-Gate generalization.
- **Graph capacity.** The graph is dense over `N` cells (here ≤ 216). Beyond ~10⁴ nodes, hierarchical compression is needed — the 4-gate **MDL skill chunker** already crystallizes repeated corridors into macro-edges, a first step toward hierarchical topological maps.
- **Program synthesis.** An open direction is to distill the learned graph into executable programs (sub-policies) rather than a lookup table.

---

*All figures are reproduced with python `run_publication.py` (and `run_gate0_and_bench.py` / `run_3d.py`) on NVIDIA RTX 5070 Ti.*
