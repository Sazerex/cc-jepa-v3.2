# CC-JEPA-v3.2 — публикационный прогон (5 seeds, mean±std)
- Железо: RTX 5070 Ti, PyTorch 2.11.0+cu128
- CC-JEPA-v3.2 = privilege-free place-cell graph (без pos+delta)
- Базлайны = DQN/Transformer с HER (Hindsight Experience Replay)

## 2D (8^ 2 grid)
| Модель | P1 эп->85% (mean±std / med) | P1 wall(s) | P2 эп->85% (mean±std / med) | P2 wall(s) |
|---|---|---|---|---|
| CC-JEPA-v3.2 | 947±86 (med 1000) | 377.5 | 379±399 (med 114) | 137.4 |
| MLP+HER | 993±15 (med 1000) | 99.5 | 245±20 (med 237) | 22.0 |
| Transformer+HER | 952±107 (med 1000) | 304.7 | 840±358 (med 1000) | 270.8 |

## 3D (6^ 3 grid)
| Модель | P1 эп->85% (mean±std / med) | P1 wall(s) | P2 эп->85% (mean±std / med) | P2 wall(s) |
|---|---|---|---|---|
| CC-JEPA-v3.2 | 658±468 (med 1000) | 426.2 | 164±38 (med 170) | 68.4 |
| MLP+HER | 1000±0 (med 1000) | 174.1 | 572±394 (med 367) | 110.5 |
| Transformer+HER | 1000±0 (med 1000) | 530.9 | 831±377 (med 1000) | 442.4 |

