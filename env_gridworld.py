"""Векторизованная среда GridWorld 2D/3D на PyTorch для Стенда №1.

spatial_dims=2: сетка 8x8, 4 действия, локальное окно стен 5x5.
spatial_dims=3: куб 6x6x6 (216 клеток), 6 действий (+X,-X,+Y,-Y,+Z,-Z),
локальный куб препятствий 3x3x3; горизонтальные перекрытия + вертикальные шахты.
shift_rules(): 2D — инверсия осей; 3D — инверсия +Z<->-Z и сдвиг проходов.
"""

from __future__ import annotations

import torch

LOCAL_OFFSETS_2D = [(dr, dc) for dr in range(-2, 3) for dc in range(-2, 3)]
LOCAL_OFFSETS_3D = [(dx, dy, dz) for dx in range(-1, 2) for dy in range(-1, 2) for dz in range(-1, 2)]


def get_diagnostic_maps(spatial_dims: int = 2):
    size = 8 if spatial_dims == 2 else 6
    maps = []
    if spatial_dims == 2:
        w1 = torch.zeros(size, size, dtype=torch.bool)
        for r in range(1, 6):
            w1[r, 4] = True
        for c in range(4, 7):
            w1[5, c] = True
        maps.append({"walls": w1, "start": (0, 0), "goal": (7, 7)})

        w2 = torch.zeros(size, size, dtype=torch.bool)
        for r in range(1, 6):
            w2[r, 2] = True
            w2[r, 6] = True
        for c in range(2, 7):
            w2[1, c] = True
        maps.append({"walls": w2, "start": (0, 0), "goal": (7, 7)})

        w3 = torch.zeros(size, size, dtype=torch.bool)
        for c in [0, 1, 2, 4, 5, 6, 7]:
            w3[2, c] = True
        for c in [0, 1, 3, 4, 5, 6, 7]:
            w3[5, c] = True
        maps.append({"walls": w3, "start": (0, 0), "goal": (7, 7)})
    else:
        w1 = torch.zeros(size, size, size, dtype=torch.bool)
        w1[2, 2, :] = True
        for z in range(size):
            gap = 0 if z % 2 == 0 else 5
            for x in range(size):
                if x != gap:
                    w1[x, 3, z] = True
        maps.append({"walls": w1, "start": (0, 0, 0), "goal": (5, 5, 5)})

        w2 = torch.zeros(size, size, size, dtype=torch.bool)
        for z in range(size):
            for x in range(1, 5):
                w2[x, 1, z] = True
                w2[x, 4, z] = True
        w2[:, 1, 0] = False
        w2[:, 4, 5] = False
        maps.append({"walls": w2, "start": (0, 0, 0), "goal": (5, 5, 5)})

        w3 = torch.zeros(size, size, size, dtype=torch.bool)
        for z in range(size):
            gap = 2
            for y in range(size):
                if y != gap:
                    w3[3, y, z] = True
        maps.append({"walls": w3, "start": (0, 0, 0), "goal": (5, 5, 5)})
    return maps


class GridWorld:
    def __init__(self, size: int = 8, seed: int = 0, device: str = "cuda",
                 spatial_dims: int = 2):
        self.spatial_dims = spatial_dims
        self.device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
        self.size = size if spatial_dims == 2 else 6
        self.n_actions = 4 if spatial_dims == 2 else 6
        if spatial_dims == 2:
            self.shape = (self.size, self.size)
            self.n_cells = self.size * self.size
            self.horizon = 64
            self.offsets = LOCAL_OFFSETS_2D
            self.state_dim = 2 + len(self.offsets)
            self.obs_dim = 4 + self.n_cells
            self._base_deltas = torch.tensor(
                [[-1, 0], [1, 0], [0, -1], [0, 1]], dtype=torch.long, device=self.device)
        else:
            self.shape = (self.size, self.size, self.size)
            self.n_cells = self.size ** 3
            self.horizon = 96
            self.offsets = LOCAL_OFFSETS_3D
            self.state_dim = 3 + len(self.offsets)
            self.obs_dim = 6 + self.n_cells
            self._base_deltas = torch.tensor(
                [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
                dtype=torch.long, device=self.device)
        self.dims = self._base_deltas.shape[1]
        self.deltas = self._base_deltas.clone()
        self.controls_inverted = False

        self.walls, self.ts_req, self.ts_mask = self._build_maze(seed)
        self.base_walls = self.walls.clone()
        self.base_ts_req = self.ts_req.clone()
        self.base_ts_mask = self.ts_mask.clone()
        self.local_lut = self._build_local_lut()

        self._g = torch.Generator(device=self.device).manual_seed(seed)

    def _build_maze(self, seed: int):
        if self.spatial_dims == 2:
            walls = torch.zeros(self.shape, dtype=torch.bool, device=self.device)
            for c in [0, 1, 2, 4, 5, 6, 7]:
                walls[2, c] = True
            for c in [0, 1, 3, 4, 5, 6, 7]:
                walls[5, c] = True
            ts_req = torch.full((self.size, self.size, 2), 99, dtype=torch.long, device=self.device)
            ts_mask = torch.zeros(self.size, self.size, dtype=torch.bool, device=self.device)
            ts_req[6, 4] = torch.tensor([0, 1], dtype=torch.long, device=self.device)
            ts_mask[6, 4] = True
        else:
            walls = torch.zeros(self.shape, dtype=torch.bool, device=self.device)
            walls[2, 2, :] = True
            for z in range(self.size):
                gap = 0 if z % 2 == 0 else 5
                for x in range(self.size):
                    if x != gap:
                        walls[x, 3, z] = True
            ts_req = torch.full((self.size, self.size, self.size, 3), 99,
                                dtype=torch.long, device=self.device)
            ts_mask = torch.zeros(self.shape, dtype=torch.bool, device=self.device)
        return walls, ts_req, ts_mask

    def pos_to_idx(self, pos):
        pos = pos.long().reshape(-1, self.dims)
        if self.spatial_dims == 2:
            return pos[:, 0] * self.size + pos[:, 1]
        return (pos[:, 0] * self.size + pos[:, 1]) * self.size + pos[:, 2]

    def idx_to_pos(self, idx):
        idx = idx.long()
        if self.spatial_dims == 2:
            return torch.stack([idx // self.size, idx % self.size], dim=-1)
        x = idx // (self.size * self.size)
        yz = idx % (self.size * self.size)
        return torch.stack([x, yz // self.size, yz % self.size], dim=-1)

    def _build_local_lut(self):
        lut = torch.zeros(self.n_cells, len(self.offsets), device=self.device)
        for p in range(self.n_cells):
            pos = self.idx_to_pos(torch.tensor([p], device=self.device))[0].cpu().tolist()
            for i, off in enumerate(self.offsets):
                npos = [pos[d] + off[d] for d in range(self.dims)]
                if all(0 <= npos[d] < self.size for d in range(self.dims)):
                    lut[p, i] = float(self.walls[tuple(npos)])
                else:
                    lut[p, i] = 1.0
        return lut

    def set_walls(self, walls, ts_req=None, ts_mask=None):
        self.walls = walls.to(torch.bool).to(self.device)
        self.base_walls = self.walls.clone()
        if ts_req is not None:
            self.ts_req = ts_req.to(self.device)
            self.base_ts_req = self.ts_req.clone()
        else:
            self.ts_req = torch.full((*self.shape, self.dims), 99, dtype=torch.long, device=self.device)
            self.base_ts_req = self.ts_req.clone()
        if ts_mask is not None:
            self.ts_mask = ts_mask.to(self.device)
            self.base_ts_mask = self.ts_mask.clone()
        else:
            self.ts_mask = torch.zeros(self.shape, dtype=torch.bool, device=self.device)
            self.base_ts_mask = self.ts_mask.clone()
        self.local_lut = self._build_local_lut()

    def free_mask(self):
        return ~self.walls.reshape(-1)

    def reset(self, batch: int = 1):
        free = self.free_mask().nonzero(as_tuple=False).squeeze(-1)
        idx = torch.randint(0, free.numel(), (batch,), generator=self._g, device=self.device)
        pos = free[idx]
        positions = self.idx_to_pos(pos)
        if batch == 1:
            return positions[0]
        return positions

    def sample_goal(self, start, batch: int = 1):
        free = self.free_mask().nonzero(as_tuple=False).squeeze(-1)
        goals = torch.empty((batch, self.dims), dtype=torch.long, device=self.device)
        for i in range(batch):
            while True:
                g = int(free[torch.randint(0, free.numel(), (1,), generator=self._g, device=self.device)].item())
                gp = self.idx_to_pos(torch.tensor([g], device=self.device))[0]
                if not bool((gp == start[i]).all()):
                    goals[i] = gp
                    break
        return goals[0] if batch == 1 else goals

    def encode_state(self, pos):
        pos = pos.float().reshape(-1, self.dims)
        b = pos.shape[0]
        o = torch.zeros(b, self.state_dim, device=self.device)
        for d in range(self.dims):
            o[:, d] = pos[:, d] / (self.size - 1)
        flat = self.pos_to_idx(pos).clamp(0, self.n_cells - 1)
        o[:, self.dims:self.dims + len(self.offsets)] = self.local_lut[flat]
        return o

    def encode_obs(self, pos, goal):
        pos = pos.float().reshape(-1, self.dims)
        goal = goal.float().reshape(-1, self.dims)
        b = pos.shape[0]
        o = torch.zeros(b, self.obs_dim, device=self.device)
        for d in range(self.dims):
            o[:, d] = pos[:, d] / (self.size - 1)
            o[:, self.dims + d] = goal[:, d] / (self.size - 1)
        o[:, 2 * self.dims:] = self.walls.reshape(1, -1).float()
        return o

    def _transition(self, pos, actions):
        pos = pos.long().reshape(-1, self.dims)
        if isinstance(actions, int):
            actions = torch.tensor([actions], dtype=torch.long, device=self.device)
            single = True
        else:
            actions = actions.long().reshape(-1)
            single = False
        B = actions.shape[0]
        if pos.shape[0] != B:
            pos = pos.expand(B, -1)
        delta = self.deltas[actions]
        npos = pos + delta
        in_bounds = torch.ones(B, dtype=torch.bool, device=self.device)
        for d in range(self.dims):
            in_bounds &= (npos[:, d] >= 0) & (npos[:, d] < self.size)
        flat = self.pos_to_idx(npos).clamp(0, self.n_cells - 1)
        hit_wall = torch.where(in_bounds, self.walls.reshape(-1)[flat],
                               torch.ones_like(in_bounds))
        blocked = hit_wall
        npos = torch.where(blocked.unsqueeze(1), pos, npos)
        if single:
            return npos[0]
        return npos

    def step(self, pos, goal, action):
        npos = self._transition(pos, action)
        reached = bool((npos == goal).all())
        reward = 1.0 if reached else 0.0
        return npos, reward, reached

    def fork(self, pos, goal, actions):
        npos = self._transition(pos, actions)
        reached = (npos == goal).all(dim=-1)
        reward = reached.float()
        return npos, reward, reached

    def shift_rules(self, mode: str = "invert"):
        if self.spatial_dims == 2:
            self.deltas = self.deltas[[1, 0, 3, 2]]
            self.controls_inverted = not self.controls_inverted
        else:
            self.deltas = self.deltas[[1, 0, 3, 2, 5, 4]]
            self.controls_inverted = not self.controls_inverted
            self.walls = torch.flip(self.walls, dims=[0])
            self.base_walls = self.walls.clone()
            self.local_lut = self._build_local_lut()
        return mode

    def reset_rules(self):
        self.deltas = self._base_deltas.clone()
        self.controls_inverted = False
        self.walls = self.base_walls.clone()
        self.local_lut = self._build_local_lut()
