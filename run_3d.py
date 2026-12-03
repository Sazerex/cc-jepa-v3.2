"""Стенд №1 Этап Б — 3D (6x6x6) бенчмарк CC-JEPA-v3.1 против backprop."""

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
from cc_jepa_bench.env_gridworld import GridWorld, get_diagnostic_maps
from cc_jepa_bench.run_gate0_and_bench import run_phase, warmup_random

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
D_LATENT = 128
SUCCESS_WINDOW = 50
TARGET = 0.85
MAX_EPISODES_P1 = 1500
MAX_EPISODES_P2 = 1500
EPS_DECAY = 0.995
EFF_RANK_MIN = 12.0
IDM_ACC_MIN = 0.85
MSE_MAX = 0.5


def make_env():
    return GridWorld(size=6, seed=SEED, device=DEV, spatial_dims=3)


def build_agent(name, env):
    if name == "CC-JEPA-v3.1-3D":
        return CCJEPAAgentV2(env, d=D_LATENT, seed=SEED, train_interval=8, device=DEV)
    if name == "Ablation_NoGateNoReplay":
        return AblationNoGateNoReplay(env, d=D_LATENT, seed=SEED, train_interval=8, device=DEV)
    if name == "Baseline_MLP":
        return BaselineMLP(env, seed=SEED, device=DEV)
    if name == "Baseline_Transformer":
        return BaselineTransformer(env, seed=SEED, device=DEV)
    raise ValueError(name)


def gate01_3d(agent, env):
    warmup_random(agent, env, 6000)
    free = env.free_mask().nonzero(as_tuple=False).squeeze(-1)
    poss = env.idx_to_pos(free)
    Z = agent.encoder.forward(env.encode_state(poss))
    s = torch.linalg.svdvals(Z)
    total = s.sum() + 1e-8
    p = s / total
    eff_rank = float(torch.exp(-(p * torch.log(p + 1e-8)).sum()))
    correct = 0
    total_n = 0
    for _ in range(300):
        pos = env.reset(1)
        goal = env.sample_goal(pos.reshape(1, env.dims), 1)
        for _ in range(20):
            a = int(torch.randint(0, env.n_actions, (1,)).item())
            npos, r, done = env.step(pos, goal, a)
            if not bool((npos == pos).all()):
                zt = agent.encoder.forward(env.encode_state(pos))
                ztp1 = agent.encoder.forward(env.encode_state(npos))
                pred = int(agent.idm.forward(zt, ztp1).argmax().item())
                correct += int(pred == a)
                total_n += 1
            pos = npos
    acc = correct / max(total_n, 1)
    passed = eff_rank >= EFF_RANK_MIN and acc >= IDM_ACC_MIN
    return {"eff_rank": eff_rank, "idm_acc": acc, "pass": passed}


def test_path(agent, env, start, goal):
    pos = torch.tensor(start, device=DEV)
    gt = torch.tensor(goal, device=DEV)
    agent.reset()
    for t in range(env.horizon):
        a = agent.act(pos, gt, 0.0)
        npos, r, done = env.step(pos, gt, a)
        pos = npos
        if done:
            return True, t + 1
    return False, env.horizon


def gate02_3d(agent, env):
    maps = get_diagnostic_maps(3)
    for m in maps:
        env.set_walls(m["walls"])
        warmup_random(agent, env, 4000)
    base = env.base_walls.clone()
    env.set_walls(base)
    warmup_random(agent, env, 8000)

    zl, ztl, al, ml = [], [], [], []
    pos = env.reset(1)
    goal = env.sample_goal(pos.reshape(1, env.dims), 1)
    for _ in range(1500):
        a = int(torch.randint(0, env.n_actions, (1,)).item())
        npos, r, done = env.step(pos, goal, a)
        zl.append(agent.encoder.forward(env.encode_state(pos)).squeeze(0))
        ztl.append(agent.encoder.forward(env.encode_state(npos)).squeeze(0))
        al.append(a)
        ml.append(not bool((npos == pos).all()))
        pos = npos
        if done or _ % 96 == 95:
            pos = env.reset(1)
            goal = env.sample_goal(pos.reshape(1, env.dims), 1)
    z = torch.stack(zl)
    zt = torch.stack(ztl)
    a = torch.tensor(al, device=DEV)
    moved_true = torch.tensor(ml, device=DEV)
    p = agent.wm.predict_valid(z, a)
    val_acc = float(((p > 0.5) == moved_true).float().mean())
    mse = float((agent.wm.predict(z, a) - zt).pow(2).mean())

    mpc_ok = True
    details = []
    for i, m in enumerate(maps):
        env.set_walls(m["walls"])
        ok, steps = test_path(agent, env, m["start"], m["goal"])
        mpc_ok = mpc_ok and ok
        details.append((i, ok, steps))
    env.set_walls(base)
    passed = val_acc >= 0.90 and mse < MSE_MAX and mpc_ok
    return {"val_acc": val_acc, "mse": mse, "mpc_ok": mpc_ok, "details": details, "pass": passed}


AGENT_ORDER = ["CC-JEPA-v3.1-3D", "Ablation_NoGateNoReplay", "Baseline_MLP", "Baseline_Transformer"]


def main():
    print("=" * 78)
    print("ЭТАП Б — 3D BENCHMARK (6x6x6, 6 действий)")
    print("=" * 78)
    env = make_env()
    agent = CCJEPAAgentV2(env, d=D_LATENT, seed=SEED, train_interval=8, device=DEV)
    r1 = gate01_3d(agent, env)
    print(f"Gate 0.1: eff_rank={r1['eff_rank']:.2f} idm_acc={r1['idm_acc']:.3f} -> "
          f"{'PASS' if r1['pass'] else 'FAIL'}")

    env2 = make_env()
    agent2 = CCJEPAAgentV2(env2, d=D_LATENT, seed=SEED, train_interval=8, device=DEV)
    r2 = gate02_3d(agent2, env2)
    print(f"Gate 0.2: val_acc={r2['val_acc']:.3f} mse={r2['mse']:.3f} mpc_ok={r2['mpc_ok']} "
          f"details={r2['details']} -> {'PASS' if r2['pass'] else 'FAIL'}")

    results = {}
    for name in AGENT_ORDER:
        e = make_env()
        a = build_agent(name, e)
        print(f"\n--- {name} (params={a.param_count()}) ---")
        p1 = run_phase(a, e, MAX_EPISODES_P1, name + " p1")
        print(f"  P1: reached_ep={p1['reached_episode']} steps={p1['env_steps']} "
              f"wall={p1['wall']:.1f}s sr={p1['final_sr']:.3f}")
        e.shift_rules("invert")
        if hasattr(a, "on_shift"):
            a.on_shift()
        p2 = run_phase(a, e, MAX_EPISODES_P2, name + " p2")
        print(f"  P2: reached_ep={p2['reached_episode']} steps={p2['env_steps']} "
              f"wall={p2['wall']:.1f}s sr={p2['final_sr']:.3f}")
        results[name] = {
            "params": a.param_count(),
            "p1_ep": p1["reached_episode"], "p1_steps": p1["env_steps"], "p1_wall": round(p1["wall"], 2),
            "p2_ep": p2["reached_episode"], "p2_steps": p2["env_steps"], "p2_wall": round(p2["wall"], 2),
        }

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "RESULTS_V3_1_3D.md")
    lines = ["# Стенд №1 Этап Б (3D 6x6x6) — CC-JEPA-v3.1 vs backprop", "",
             f"- Железо: RTX 5070 Ti, PyTorch {torch.__version__}, device={DEV}",
             "- Среда: куб 6x6x6 (216 клеток), 6 действий (+X,-X,+Y,-Y,+Z,-Z), H=96",
             "- Наблюдение: 3D-координаты + локальный куб 3x3x3", "",
             "| Модель | Параметры | P1 эп->85% | P1 steps | P1 wall(s) | P2 эп->85% | P2 steps | P2 wall(s) |",
             "|---|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        p1e = r["p1_ep"] if r["p1_ep"] is not None else "N/A"
        p2e = r["p2_ep"] if r["p2_ep"] is not None else "N/A"
        lines.append(f"| {name} | {r['params']} | {p1e} | {r['p1_steps']} | {r['p1_wall']} | "
                     f"{p2e} | {r['p2_steps']} | {r['p2_wall']} |")
    lines += ["", "### Вывод", "- (заполняется после прогона)"]
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nОтчёт: {out}")


if __name__ == "__main__":
    main()
