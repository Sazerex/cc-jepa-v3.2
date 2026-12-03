"""Честные конкуренты для Стенда №1 (v2.0).

  * Baseline_MLP          — goal-conditioned DQN на MLP (Adam + backprop);
  * Baseline_Transformer  — goal-conditioned DQN на causal Transformer (Adam + backprop);
  * Ablation_NoGateNoReplay — CC-JEPA v2.0 без вентиля W_slow и без Self-Replay
    (изолирует вклад двух защитных механизмов: гейта метапластичности и реплея).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from cc_jepa_bench.core_cc_jepa import CCJEPAAgentV2


class ReplayBuffer:
    def __init__(self, capacity: int = 10000):
        self.capacity = capacity
        self.s = []
        self.a = []
        self.r = []
        self.sn = []
        self.d = []

    def add(self, s, a, r, sn, done):
        self.s.append(s.detach().clone())
        self.a.append(int(a))
        self.r.append(float(r))
        self.sn.append(sn.detach().clone())
        self.d.append(float(done))
        if len(self.s) > self.capacity:
            self.s.pop(0)
            self.a.pop(0)
            self.r.pop(0)
            self.sn.pop(0)
            self.d.pop(0)

    def sample(self, batch_size: int, device: str):
        n = len(self.s)
        idx = torch.randint(0, n, (batch_size,), device="cpu").tolist()
        s = torch.stack([self.s[i] for i in idx]).to(device)
        a = torch.tensor([self.a[i] for i in idx], device=device)
        r = torch.tensor([self.r[i] for i in idx], device=device)
        sn = torch.stack([self.sn[i] for i in idx]).to(device)
        d = torch.tensor([self.d[i] for i in idx], device=device)
        return s, a, r, sn, d

    def __len__(self):
        return len(self.s)


class QMLP(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 176):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class CausalTransformerQ(nn.Module):
    def __init__(self, n_cells: int, n_actions: int, feat_dim: int = 5, d_model: int = 64,
                 n_layers: int = 2, nhead: int = 4, dim_ff: int = 128):
        super().__init__()
        self.n_cells = n_cells
        self.d_model = d_model
        self.embed = nn.Linear(feat_dim, d_model)
        self.pos = nn.Parameter(torch.randn(n_cells, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            batch_first=True, dropout=0.0, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, n_actions)

    def forward(self, cells):
        x = self.embed(cells) + self.pos.unsqueeze(0)
        mask = torch.triu(torch.ones(self.n_cells, self.n_cells, device=cells.device),
                          diagonal=1).bool()
        x = self.encoder(x, mask=mask)
        x = x.max(dim=1).values
        return self.head(x)


class BaselineMLP:
    name = "Baseline_MLP"

    def __init__(self, env, seed: int = 0, device: str = "cuda", lr: float = 1e-3,
                 gamma: float = 0.99, target_update: int = 200):
        self.env = env
        self.device = device
        self.gamma = gamma
        self.target_update = target_update
        torch.manual_seed(seed)
        self.q = QMLP(env.obs_dim, env.n_actions).to(device)
        self.q_target = QMLP(env.obs_dim, env.n_actions).to(device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buffer = ReplayBuffer()
        self._step = 0
        self._ep = []

    def _input(self, pos, goal):
        return self.env.encode_obs(pos, goal)

    def reset(self):
        self._ep = []

    def act(self, pos, goal, epsilon: float):
        if torch.rand(1).item() < epsilon:
            return int(torch.randint(0, self.env.n_actions, (1,)).item())
        s = self._input(pos, goal).unsqueeze(0)
        with torch.no_grad():
            q = self.q(s)
        return int(q.argmax(dim=-1).item())

    def step_update(self, pos, goal, action, next_pos, reward, done):
        s = self._input(pos, goal)
        sn = self._input(next_pos, goal)
        self.buffer.add(s.squeeze(0), action, reward, sn.squeeze(0), done)
        self._ep.append((pos.clone(), action, next_pos.clone(), done))
        self._step += 1
        if len(self.buffer) >= 1000 and self._step % 4 == 0:
            self._train()
        if self._step % self.target_update == 0:
            self.q_target.load_state_dict(self.q.state_dict())

    def episode_end(self):
        for i, (pos, action, next_pos, done) in enumerate(self._ep):
            if torch.rand(1).item() < 0.8:
                j = int(torch.randint(i, len(self._ep), (1,)).item())
                g = self._ep[j][0]
                r = 1.0 if bool((next_pos == g).all()) else 0.0
                d = r > 0.0
                s = self._input(pos, g)
                sn = self._input(next_pos, g)
                self.buffer.add(s.squeeze(0), action, r, sn.squeeze(0), d)
        self._ep = []

    def _train(self):
        s, a, r, sn, d = self.buffer.sample(64, self.device)
        with torch.no_grad():
            qn = self.q_target(sn).max(dim=-1).values
            target = r + self.gamma * qn * (1.0 - d)
        q = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        loss = F.mse_loss(q, target)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

    def param_count(self):
        return sum(p.numel() for p in self.q.parameters())


class BaselineTransformer(BaselineMLP):
    name = "Baseline_Transformer"

    def __init__(self, env, seed: int = 0, device: str = "cuda", lr: float = 1e-3,
                 gamma: float = 0.99, target_update: int = 200):
        self.env = env
        self.device = device
        self.gamma = gamma
        self.target_update = target_update
        torch.manual_seed(seed + 1)
        feat_dim = 3 + env.spatial_dims
        self.q = CausalTransformerQ(env.n_cells, env.n_actions, feat_dim=feat_dim).to(device)
        self.q_target = CausalTransformerQ(env.n_cells, env.n_actions, feat_dim=feat_dim).to(device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buffer = ReplayBuffer()
        self._step = 0
        self._ep = []

    def _input(self, pos, goal):
        if self.env.spatial_dims == 2:
            cells = torch.zeros(self.env.n_cells, 5, device=self.device)
            cells[int(pos[0]) * self.env.size + int(pos[1]), 0] = 1.0
            cells[int(goal[0]) * self.env.size + int(goal[1]), 1] = 1.0
            cells[:, 2] = self.env.walls.reshape(-1).float()
            rows = torch.arange(self.env.size, device=self.device).float()
            cols = torch.arange(self.env.size, device=self.device).float()
            cells[:, 3] = rows.repeat_interleave(self.env.size) / (self.env.size - 1)
            cells[:, 4] = cols.repeat(self.env.size) / (self.env.size - 1)
            return cells
        else:
            cells = torch.zeros(self.env.n_cells, 6, device=self.device)
            cells[int(self.env.pos_to_idx(pos)[0]), 0] = 1.0
            cells[int(self.env.pos_to_idx(goal)[0]), 1] = 1.0
            cells[:, 2] = self.env.walls.reshape(-1).float()
            s = self.env.size
            all_idx = torch.arange(self.env.n_cells, device=self.device)
            x = all_idx // (s * s)
            yz = all_idx % (s * s)
            y = yz // s
            z = yz % s
            cells[:, 3] = x.float() / (s - 1)
            cells[:, 4] = y.float() / (s - 1)
            cells[:, 5] = z.float() / (s - 1)
            return cells


class AblationNoGateNoReplay(CCJEPAAgentV2):
    name = "Ablation_NoGateNoReplay"

    def __init__(self, env, d: int = 96, seed: int = 0, train_interval: int = 8,
                 device: str = "cuda"):
        super().__init__(env, d=d, seed=seed, train_interval=train_interval,
                         device=device, self_replay=False, gated=False)
