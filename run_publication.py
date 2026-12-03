"""Публикационный многозапусковый прогон (5 seeds) — 2D и 3D, mean±std.

Сравнивает CC-JEPA-v3.2 (privilege-free place-cell graph) против честных базлайнов
с HER. Фиксирует статистически строгие цифры для препринта.
"""

from __future__ import annotations

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.baselines import AblationNoGateNoReplay, BaselineMLP, BaselineTransformer
from cc_jepa_bench.core_cc_jepa import CCJEPAAgentV2
from cc_jepa_bench.env_gridworld import GridWorld

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = [42, 102, 202, 302, 402]
D_LATENT = 96
SUCCESS_WINDOW = 50
TARGET = 0.85
MAX_EPISODES = 1000
EPS_DECAY = 0.995


def make_env(seed, spatial_dims):
    size = 8 if spatial_dims == 2 else 6
    return GridWorld(size=size, seed=seed, device=DEV, spatial_dims=spatial_dims)


def build_agent(name, env, seed):
    if name == "CC-JEPA-v3.2":
        return CCJEPAAgentV2(env, d=D_LATENT, seed=seed, train_interval=8, device=DEV)
    if name == "MLP+HER":
        return BaselineMLP(env, seed=seed, device=DEV)
    if name == "Transformer+HER":
        return BaselineTransformer(env, seed=seed, device=DEV)
    raise ValueError(name)


def run_phase(agent, env, max_episodes):
    successes = []
    env_steps = 0
    reached = None
    t0 = time.perf_counter()
    for ep in range(1, max_episodes + 1):
        eps = max(0.05, EPS_DECAY ** (ep - 1))
        pos = env.reset(1)
        goal = env.sample_goal(pos.reshape(1, env.dims), 1)
        agent.reset()
        done = False
        for _ in range(env.horizon):
            a = agent.act(pos, goal, eps)
            npos, r, done = env.step(pos, goal, a)
            agent.step_update(pos, goal, a, npos, r, done)
            pos = npos
            env_steps += 1
            if done:
                break
        agent.episode_end()
        successes.append(1.0 if done else 0.0)
        if reached is None and len(successes) >= SUCCESS_WINDOW:
            sr = sum(successes[-SUCCESS_WINDOW:]) / SUCCESS_WINDOW
            if sr >= TARGET:
                reached = ep
                break
    if DEV == "cuda":
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    final_sr = sum(successes[-SUCCESS_WINDOW:]) / SUCCESS_WINDOW if successes else 0.0
    return {"reached": reached, "steps": env_steps, "wall": wall, "sr": final_sr}


def stats(vals):
    t = torch.tensor([v if v is not None else MAX_EPISODES for v in vals], dtype=torch.float32)
    return t.mean().item(), t.std().item(), t.median().item()


def main():
    out_lines = ["# CC-JEPA-v3.2 — публикационный прогон (5 seeds, mean±std)",
                 f"- Железо: RTX 5070 Ti, PyTorch {torch.__version__}",
                 "- CC-JEPA-v3.2 = privilege-free place-cell graph (без pos+delta)",
                 "- Базлайны = DQN/Transformer с HER (Hindsight Experience Replay)", ""]
    for sd in [2, 3]:
        out_lines.append(f"## {sd}D ({8 if sd == 2 else 6}^ {sd} grid)")
        out_lines.append("| Модель | P1 эп->85% (mean±std / med) | P1 wall(s) | P2 эп->85% (mean±std / med) | P2 wall(s) |")
        out_lines.append("|---|---|---|---|---|")
        for name in ["CC-JEPA-v3.2", "MLP+HER", "Transformer+HER"]:
            p1_ep, p2_ep, p1_wall, p2_wall = [], [], [], []
            for seed in SEEDS:
                env = make_env(seed, sd)
                agent = build_agent(name, env, seed)
                p1 = run_phase(agent, env, MAX_EPISODES)
                env.shift_rules("invert")
                if hasattr(agent, "on_shift"):
                    agent.on_shift()
                p2 = run_phase(agent, env, MAX_EPISODES)
                p1_ep.append(p1["reached"])
                p1_wall.append(p1["wall"])
                p2_ep.append(p2["reached"])
                p2_wall.append(p2["wall"])
                print(f"[{sd}D {name} seed={seed}] p1_ep={p1['reached']} p1_sr={p1['sr']:.2f} "
                      f"p2_ep={p2['reached']} p2_sr={p2['sr']:.2f}", flush=True)
            m1, s1, med1 = stats(p1_ep)
            m2, s2, med2 = stats(p2_ep)
            w1 = sum(p1_wall) / len(p1_wall)
            w2 = sum(p2_wall) / len(p2_wall)
            out_lines.append(f"| {name} | {m1:.0f}±{s1:.0f} (med {med1:.0f}) | {w1:.1f} | "
                             f"{m2:.0f}±{s2:.0f} (med {med2:.0f}) | {w2:.1f} |")
        out_lines.append("")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "RESULTS_V3_2_PUBLICATION.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")
    print("\n" + "\n".join(out_lines))
    print(f"\nОтчёт: {out}")


if __name__ == "__main__":
    main()
