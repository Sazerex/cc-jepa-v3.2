# CC-JEPA v3.2 — Release & Reproduction Guide

Hybrid neuro-symbolic agent trained with **local layer-wise learning** (no end-to-end
backpropagation): DFA Inverse-Dynamics encoder + bilinear Kolen-Pollack Feasibility Gate +
**CognitiveWaveGraph** — a place-cell wavefront reachability graph in VRAM built from latent
quantization (no privileged transition knowledge). The robust, statistically-supported
result is **adaptation speed**: in 3D it re-adapts to a rule shift in 164±38 episodes vs
572±394 for DQN+HER with backpropagation.

## Requirements

- Python 3.10+
- PyTorch 2.x (CUDA build for GPU; e.g. `torch==2.11.0+cu128`)
- NVIDIA GPU with ≥ 8 GB VRAM (benchmarked on RTX 5070 Ti, 16 GB)
- `numpy`, `matplotlib` (only for the legacy `experiments/` scripts, not the bench)

Install:

```bash
pip install -r requirements.txt
```

## Reproduce all numbers

From the repository root (`D:\Прорыв`):

```bash
# Single-seed 2D gates + tournament — writes cc_jepa_bench/RESULTS_V3_1.md
python cc_jepa_bench/run_gate0_and_bench.py

# Single-seed 3D gates + tournament — writes cc_jepa_bench/RESULTS_V3_1_3D.md
python cc_jepa_bench/run_3d.py

# Rigorous 5-seed 2D+3D, HER baselines, mean±std — writes cc_jepa_bench/RESULTS_V3_2_PUBLICATION.md
python cc_jepa_bench/run_publication.py
```

Each gate-and-tournament run executes:

1. **Gate 0.1** — representation quality: `eff_rank >= 8` (2D) / `12` (3D) and DFA-IDM
   action-recovery accuracy `>= 0.85` on movable transitions.
2. **Gate 0.2** — world-model validity: Feasibility Gate `val_acc >= 0.90` and the
   CognitiveWaveGraph planner solving 3/3 diagnostic maps with obstacles.
3. **Main benchmark** — Phase 1 (reach 85%) then `shift_rules()` and Phase 2 (re-adapt).
   Compares `CC-JEPA-v3.2`, `MLP+HER`, and `Transformer+HER` on episodes, steps, wall-clock.

## Repository structure

```
cc_jepa_bench/
  env_gridworld.py         # vectorized 2D/3D GridWorld (fork(), shift_rules())
  core_cc_jepa.py          # Encoder(DFA-IDM), WorldModel(Feasibility Gate),
                           #   CognitiveWaveGraph (place cells), MDL chunker, CCJEPAAgentV2
  baselines.py             # Baseline_MLP + HER, Baseline_Transformer + HER, Ablation
  run_gate0_and_bench.py   # 2D gates + tournament + report
  run_3d.py                # 3D gates + tournament + report
  run_publication.py       # 5-seed 2D+3D with HER baselines (mean±std)
  RESULTS_*.md             # experiment logs (v2.0 → v3.2, 2D + 3D)
  publication/             # preprint, Habr article, RosPatent abstract, CITATION.cff
```

## Key results (5 seeds, mean±std; failures counted as the 1000-episode cap)

| Task | CC-JEPA-v3.2 | MLP+HER | Transformer+HER |
|---|---|---|---|
| 2D P1 → 85% (mean±std / med) | 947±86 / 1000 | 993±15 / 1000 | 952±107 / 1000 |
| 2D P2 → 85% (mean±std / med) | 379±399 / 114 | 245±20 / 237 | 840±358 / 1000 |
| 3D P1 → 85% (mean±std / med) | 658±468 / 1000 | 1000±0 / 1000 | 1000±0 / 1000 |
| 3D P2 → 85% (mean±std / med) | **164±38 / 170** | 572±394 / 367 | 831±377 / 1000 |

Honest bottom line: sample efficiency (P1) is a wash; the robust advantage is **adaptation
speed (P2)** — the topological graph re-adapts in 3D ~3.5× faster than DQN+HER with lower
variance. See `publication/HONEST_FINDINGS_V3_2.md`.

## Citation

See `CITATION.cff` (fill in the author name before publishing; GitHub→Zenodo will pick up
the metadata and issue a DOI automatically).
