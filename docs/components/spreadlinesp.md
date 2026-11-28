# spreadlinesp — egocentric spread lines

Visualizes egocentric dynamic influence over time (the SpreadLine layout).
Time flows left → right; each timestamp becomes a vertical bin of packed
circles. Circles **above** the ego line are senders (they contacted the ego);
circles **below** are receivers (the ego contacted them). Numbered badges mark
reappearing nodes hopping between bins.

![spreadlinesp ego](../examples/spreadlinesp_ego.svg)

??? example "Data for this example"

    ```python
    import random
    from datetime import datetime, timedelta

    random.seed(23)
    others = ["bob", "carol", "dave", "erin", "frank", "grace", "heidi"]
    base = datetime(2026, 4, 6)
    senders, receivers, timestamps = [], [], []
    for day in range(10):
        t = base + timedelta(days=day)
        for _ in range(random.randint(2, 6)):
            other = random.choice(others)
            sender, receiver = (other, "alice") if random.random() < 0.5 else ("alice", other)
            senders.append(sender)
            receivers.append(receiver)
            timestamps.append(t)
    ```

```python
# ten days of messages between alice and seven colleagues
df = pl.DataFrame({"src": senders, "dst": receivers, "ts": timestamps})

p2s.spreadlinesp(df, [("src", "dst")], ego="alice", time="ts", wxh=(520, 260))
```

## Key parameters

| Parameter | Forms | Notes |
|-----------|-------|-------|
| `relationships` | `[('from', 'to')]` | |
| `ego` | `'node'`, `{'node_a', 'node_b', ...}` | A set ego is collapsed into a single virtual ego. |
| `time` | `'field'`, `('field', TimeLinearTypeP)` | Bare field auto-resolves granularity; see [t-fields](../guides/t-fields.md). |
| `node_color` | default hash, `p2s.COLOR_BY_NODE_NAME`, `'#rrggbb'`, `{node: hex}`, `'field'` | |
| `count` | `p2s.ROW_COUNTp` (default), `'field'`, `('field', p2s.SETp)` | Controls the **within-bin sort order** of circles (by edge weight) — circle size is packing-determined. |
| `anno` | annotations | spreadlinesp supports an annotation layer. |
| `legend` | `True`, position string, dict | Auto-selected from the resolved color mode. |

Interactive variant: `p2s.spreadlinepi(...)`.

## Citation

The SpreadLine layout was developed by Yun-Hsin Kuo, Dongyu Liu, and
Kwan-Liu Ma. If you use `spreadlinesp` in published work, please cite:

> Y.-H. Kuo, D. Liu, and K.-L. Ma, "SpreadLine: Visualizing Egocentric Dynamic
> Influence," *IEEE Transactions on Visualization and Computer Graphics*
> (Proc. IEEE VIS 2024). [arXiv:2408.08992](https://arxiv.org/abs/2408.08992)
