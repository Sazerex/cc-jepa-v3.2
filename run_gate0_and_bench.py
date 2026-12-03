"""Стенд №1 v2.0 — Gate 0.1/0.2 + Турнир + Отчёт.

Gate 0.1 (качество представлений и IDM):
  * eff_rank >= 8.0 (стены попали в z_t, пространство не схлопнулось до 2D);
  * IDM_acc >= 85% строго на подвижных переходах (s_{t+1} != s_t).
Gate 0.2 (валидация модели мира и планировщика):
  * 1-шаговая MSE на held-out реальных переходах ниже порога;
  * Latent MPC (K=64, H=3) находит путь на диагностических картах с препятствиями.
+ тест MDL-чанкера на белом шуме (0 ложных навыков).

Запуск: python cc_jepa_bench/run_gate0_and_bench.py
"""

from __future__ import annotations

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.baselines import (
    AblationNoGateNoReplay,
    BaselineMLP,
    BaselineTransformer,
)
from cc_jepa_bench.core_cc_jepa import CCJEPAAgentV2, MDLChunker
from cc_jepa_bench.env_gridworld import GridWorld, get_diagnostic_maps

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
SUCCESS_WINDOW = 50
TARGET = 0.85
MAX_EPISODES_PHASE1 = 1200
MAX_EPISODES_PHASE2 = 1200
EPS_DECAY = 0.995
D_LATENT = 96
TRAIN_INTERVAL = 8
EFF_RANK_MIN = 8.0
IDM_ACC_MIN = 0.85
MSE_MAX = 0.5


def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()


def make_env():
    return GridWorld(size=8, seed=SEED, device=DEV)


def build_agent(name, env):
    if name == "CC-JEPA-v3.1":
        return CCJEPAAgentV2(env, d=D_LATENT, seed=SEED, train_interval=TRAIN_INTERVAL, device=DEV)
    if name == "Ablation_NoGateNoReplay":
        return AblationNoGateNoReplay(env, d=D_LATENT, seed=SEED, train_interval=TRAIN_INTERVAL, device=DEV)
    if name == "Baseline_MLP":
        return BaselineMLP(env, seed=SEED, device=DEV)
    if name == "Baseline_Transformer":
        return BaselineTransformer(env, seed=SEED, device=DEV)
    raise ValueError(f"unknown agent: {name}")


def warmup_random(agent, env, n_steps):
    pos = env.reset(1)
    goal = env.sample_goal(pos.reshape(1, env.dims), 1)
    for step in range(n_steps):
        a = int(torch.randint(0, env.n_actions, (1,)).item())
        npos, r, done = env.step(pos, goal, a)
        agent.step_update(pos, goal, a, npos, r, done)
        pos = npos
        if done or step % 64 == 63:
            agent.episode_end()
            pos = env.reset(1)
            goal = env.sample_goal(pos.reshape(1, env.dims), 1)


def gate01(agent, env):
    warmup_random(agent, env, 6000)
    free = env.free_mask().nonzero(as_tuple=False).squeeze(-1)
    poss = torch.stack([free // env.size, free % env.size], dim=-1)
    Z = agent.encoder.forward(env.encode_state(poss))
    s = torch.linalg.svdvals(Z)
    total = s.sum() + 1e-8
    p = s / total
    eff_rank = float(torch.exp(-(p * torch.log(p + 1e-8)).sum()))

    correct = 0
    total_n = 0
    for _ in range(400):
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
    return {"eff_rank": eff_rank, "idm_acc": acc, "pass": passed, "n_movable": total_n}


def test_mpc_path(agent, env, start, goal):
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


def gate02(agent, env):
    maps = get_diagnostic_maps()
    layouts = [m["walls"] for m in maps]
    for walls in layouts:
        env.set_walls(walls)
        warmup_random(agent, env, 4000)

    base_walls = env.base_walls.clone()
    env.set_walls(base_walls)
    warmup_random(agent, env, 8000)

    mse = 0.0
    val_acc = 0.0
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
        if done or _ % 64 == 63:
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
    mpc_details = []
    for i, m in enumerate(maps):
        env.set_walls(m["walls"])
        ok, steps = test_mpc_path(agent, env, m["start"], m["goal"])
        mpc_ok = mpc_ok and ok
        mpc_details.append((i, ok, steps))

    env.set_walls(base_walls)
    passed = mse < MSE_MAX and val_acc >= 0.9 and mpc_ok
    return {"mse": mse, "val_acc": val_acc, "mpc_ok": mpc_ok,
            "mpc_details": mpc_details, "pass": passed}


def gate_chunker():
    env = make_env()
    chunker = MDLChunker(env.n_actions, device=DEV)
    rng_g = torch.Generator(device="cpu").manual_seed(123)
    for _ in range(300):
        pos = env.reset(1)
        actions = []
        positions = [pos.clone()]
        length = int(torch.randint(8, 65, (1,), generator=rng_g).item())
        for _ in range(length):
            a = int(torch.randint(0, env.n_actions, (1,), generator=rng_g).item())
            pos, _, _ = env.step(pos, pos, a)
            actions.append(a)
            positions.append(pos.clone())
        chunker.observe_episode(actions, positions)
    new = chunker.crystallize()
    return len(new)


def run_gates():
    print("=" * 78)
    print("ЭТАП 1 — GATE 0 (барьеры перед RL)")
    print("=" * 78)
    g = {"g1": False, "g2": False, "chunk": False}
    env = make_env()
    agent = CCJEPAAgentV2(env, d=D_LATENT, seed=SEED, train_interval=TRAIN_INTERVAL, device=DEV)
    r1 = gate01(agent, env)
    print(f"  Gate 0.1: eff_rank={r1['eff_rank']:.2f} idm_acc={r1['idm_acc']:.3f} "
          f"(movable={r1['n_movable']}) -> {'PASS' if r1['pass'] else 'FAIL'}")
    g["g1"] = r1["pass"]

    env2 = make_env()
    agent2 = CCJEPAAgentV2(env2, d=D_LATENT, seed=SEED, train_interval=TRAIN_INTERVAL, device=DEV)
    r2 = gate02(agent2, env2)
    print(f"  Gate 0.2: 1step_mse={r2['mse']:.4f} val_acc={r2['val_acc']:.3f} mpc_ok={r2['mpc_ok']} "
          f"details={r2['mpc_details']} -> {'PASS' if r2['pass'] else 'FAIL'}")
    g["g2"] = r2["pass"]

    n_chunk = gate_chunker()
    print(f"  MDL-чанкер на белом шуме: {n_chunk} ложных навыков -> "
          f"{'PASS' if n_chunk == 0 else 'FAIL'}")
    g["chunk"] = n_chunk == 0
    if all(g.values()):
        print("  [PASS] все гейты пройдены.")
    return g


def run_phase(agent, env, max_episodes, label):
    successes = []
    env_steps = 0
    reached_episode = None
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
        if reached_episode is None and len(successes) >= SUCCESS_WINDOW:
            sr = sum(successes[-SUCCESS_WINDOW:]) / SUCCESS_WINDOW
            if sr >= TARGET:
                reached_episode = ep
                break
        if ep % 200 == 0:
            sr = sum(successes[-SUCCESS_WINDOW:]) / SUCCESS_WINDOW if successes else 0.0
            print(f"  [{label}] ep={ep} success_rate={sr:.3f} env_steps={env_steps}")
    sync()
    wall = time.perf_counter() - t0
    final_sr = sum(successes[-SUCCESS_WINDOW:]) / SUCCESS_WINDOW if successes else 0.0
    return {"reached_episode": reached_episode, "env_steps": env_steps,
            "wall": wall, "final_sr": final_sr}


AGENT_ORDER = ["CC-JEPA-v3.1", "Ablation_NoGateNoReplay", "Baseline_MLP", "Baseline_Transformer"]


def run_benchmark():
    print("\n" + "=" * 78)
    print("ЭТАП 2 — MAIN BENCHMARK v3.1 (цель -> shift_rules -> переобучение)")
    print("=" * 78)
    results = {}
    for name in AGENT_ORDER:
        env = make_env()
        agent = build_agent(name, env)
        print(f"\n--- {name} (params={agent.param_count()}) ---")
        p1 = run_phase(agent, env, MAX_EPISODES_PHASE1, name + " p1")
        print(f"  Фаза 1: reached_ep={p1['reached_episode']} env_steps={p1['env_steps']} "
              f"wall={p1['wall']:.1f}s final_sr={p1['final_sr']:.3f}")
        env.shift_rules("invert")
        if hasattr(agent, "on_shift"):
            agent.on_shift()
        p2 = run_phase(agent, env, MAX_EPISODES_PHASE2, name + " p2")
        print(f"  Фаза 2: reached_ep={p2['reached_episode']} env_steps={p2['env_steps']} "
              f"wall={p2['wall']:.1f}s final_sr={p2['final_sr']:.3f}")
        n_macros = len(agent.crystallize()) if hasattr(agent, "crystallize") else 0
        results[name] = {
            "params": agent.param_count(),
            "p1_reached_ep": p1["reached_episode"],
            "p1_env_steps": p1["env_steps"],
            "p1_wall": round(p1["wall"], 2),
            "p1_final_sr": round(p1["final_sr"], 3),
            "p2_reached_ep": p2["reached_episode"],
            "p2_env_steps": p2["env_steps"],
            "p2_wall": round(p2["wall"], 2),
            "p2_final_sr": round(p2["final_sr"], 3),
            "macros": n_macros,
        }
    return results


def write_report(results, gates_ok):
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "RESULTS_V3_1.md")
    lines = ["# Стенд №1 v3.1 — Результаты фальсификационного бенчмарка CC-JEPA / Meta-PCN",
             "",
             f"- Железо: RTX 5070 Ti (16 ГБ), PyTorch {torch.__version__}, device={DEV}",
             "- Среда: GridWorld 8x8, наблюдение = координаты + локальное окно стен 5x5",
             "- Shift: invert (инверсия осей управления), целевой Success Rate = 0.85",
             f"- Окно Success Rate: {SUCCESS_WINDOW} эпизодов",
             f"- Gate 0.1 (eff_rank>={EFF_RANK_MIN}, IDM_acc>={IDM_ACC_MIN}): "
             f"{'PASS' if gates_ok.get('g1', False) else 'FAIL'}",
             f"- Gate 0.2 (1-step MSE<{MSE_MAX} + CognitiveWaveGraph на картах): "
             f"{'PASS' if gates_ok.get('g2', False) else 'FAIL'}",
             "",
             "| Модель | Параметры | P1 шаги->85% | P1 wall(s) | P2 шаги->85% | P2 wall(s) | Макросы |",
             "|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        p1e = r["p1_reached_ep"] if r["p1_reached_ep"] is not None else "N/A"
        p2e = r["p2_reached_ep"] if r["p2_reached_ep"] is not None else "N/A"
        lines.append(f"| {name} | {r['params']} | {p1e} ({r['p1_env_steps']} steps) | "
                     f"{r['p1_wall']} | {p2e} ({r['p2_env_steps']} steps) | "
                     f"{r['p2_wall']} | {r['macros']} |")
    lines += ["",
              "### Вердикт",
              "- Гипотеза фальсифицирована/подтверждена по P2 (шаги и wall-clock)."]
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    return out


def main():
    g = run_gates()
    if not (g.get("g1", False) and g.get("g2", False) and g.get("chunk", False)):
        print("[WARN] Gate 0 не полностью пройден — продолжаю бенчмарк для диагностики.")
    results = run_benchmark()
    report_path = write_report(results, g)
    print(f"\nОтчёт сохранён: {report_path}")


if __name__ == "__main__":
    main()
