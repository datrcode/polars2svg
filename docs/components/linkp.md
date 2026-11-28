# linkp — node-link graph / network

Each `relationships` pair contributes an edge and its endpoint nodes. Nodes
are placed by `pos=` (a networkx-style `{node: [x, y]}` dict) or given random
positions; layout classes like `TFDPLayout` (GPU-accelerated t-FDP) produce
`pos` dicts. Node and link size, color, opacity, shape, labels, convex hulls,
and shapely backgrounds are all configurable.

Requires the `[layouts]` extra: `pip install polars2svg[layouts]`.

![linkp network](../examples/linkp_network.svg)

??? example "Node positions for this example"

    ```python
    # Without pos= linkp places the nodes itself, differently on every run. These
    # positions came from networkx's spring_layout(seed=3), written out so the
    # image is reproducible.
    pos = {
        "api":    (-0.20470976906259764,  0.034561200368840146),
        "auth":   ( 0.04861417557191585,  0.1946691429375462),
        "db":     ( 0.21594245409998156, -0.04507497005807223),
        "cache":  ( 0.012148457333671621, -0.21488949559288792),
        "web":    (-0.5939392003284791,  -0.0161959801010045),
        "cdn":    (-0.8268421635443807,   0.15842175387689802),
        "worker": ( 0.6604041520901249,  -0.005137216210998843),
        "queue":  ( 1.0,                  0.016868893233501166),
        "mobile": (-0.5446773835185961,   0.23328422141011299),
        "report": ( 0.23305927735835896, -0.35650754986393557),
    }
    ```

```python
edges = [("api", "auth"), ("api", "db"), ("api", "cache"), ("auth", "db"),
         ("web", "api"), ("web", "cdn"), ("worker", "db"), ("worker", "queue"),
         ("queue", "worker"), ("cache", "db"), ("cdn", "web"), ("mobile", "api"),
         ("mobile", "cdn"), ("report", "db"), ("report", "cache")]
tier = {"web": "edge", "mobile": "edge", "cdn": "edge",
        "api": "service", "auth": "service", "worker": "service",
        "report": "service", "db": "data", "cache": "data", "queue": "data"}
df = pl.DataFrame({"src":  [a for a, _ in edges],
                   "dst":  [b for _, b in edges],
                   "tier": [tier[a] for a, _ in edges]})

p2s.linkp(df, [("src", "dst")], pos=pos, node_color="tier", color="tier",
          node_size="medium", draw_node_labels=True, wxh=(400, 360), legend=True)
```

## Key parameters

| Parameter | Forms | Notes |
|-----------|-------|-------|
| `relationships` | `[('from', 'to')]`, `[('from', 'to', 'predicate')]`, tuple fields | Tuple fields concatenate with `\|`. |
| `pos` | `{node: [x, y], ...}` | networkx-style; nodes absent from `pos` get random positions. |
| `color` | `'field'`, `'#rrggbb'`, `p2s.CROW_MAGNITUDEp` … | Applies to links and nodes; `node_color=` overrides for nodes. |
| `node_size`, `link_size` | `'small' / 'medium' / ... '`, `'vary'` | Fixed sizes by default. `'vary'` is proportional to `count=` from zero: a link twice the count is twice as wide, a node twice the count has twice the area. Link widths share one scale across every relationship. |
| `node_size_range`, `link_size_range` | `(floor, max)` | For `'vary'`: the largest count is drawn at `max`, and nothing is drawn below `floor`. Defaults `(0.3, 4)` radius and `(0.25, 4)` width. |
| `count` | `p2s.ROW_COUNTp`, `'field'`, … | **Only drives geometry once `node_size='vary'` / `link_size='vary'`** — at fixed sizes it has no visible effect (a one-time warning fires if set anyway). |
| `draw_node_labels` | `True` / `False` | Node labels; default `False`. `node_labels={value: display}` renames what is drawn; a list draws several lines per node — see [Multi-line node labels](#multi-line-node-labels). |
| `draw_link_labels` | `True` / `False` | Edge labels; default `False`. Read from the **third** element of a relationship tuple — `[('src', 'dst', 'predicate')]` — so a two-element `relationships` has nothing to draw. `link_labels={value: display}` renames them. |
| `background` | `{name: shape}` | Shapes drawn beneath the links in **world** coordinates, so they pan and zoom with the layout. A shape is shapely geometry, a `[(x, y), ...]` ring, an SVG path/circle string, or a `p2s.bgShape(...)` record carrying its own appearance. |
| `legend` | `True`, position string, dict | |

!!! warning "Renamed in 0.2.0"
    `linkp`'s `draw_labels=` is now `draw_node_labels=` — with edges labelable
    too, one flag could no longer say which channel it meant. Passing
    `draw_labels=` raises `TypeError` naming the replacement. The rename is
    linkp-only: `piep`, `histop`, `chordp` and `smallp` keep plain
    `draw_labels=`.

!!! note "count= vs CROW_* color"
    `CROW_MAGNITUDEp` / `CROW_STRETCHEDp` color by **raw row count**, not by
    `count=` — the two are independent by design. Details in
    [count= and color=](../guides/count-color.md).

## Multi-line node labels

With `draw_node_labels=True`, `node_labels=` can be a list, one element per line
under the node:

```python
df = pl.DataFrame({"sip":   ["10.0.0.1", "10.0.0.1", "10.0.0.2", "10.0.0.3"],
                   "dip":   ["8.8.8.8",  "1.1.1.1",  "8.8.8.8",  "10.0.0.1"],
                   "shost": ["alpha",    "alpha",    "beta",     "gamma"],
                   "proto": ["udp",      "tcp",      "udp",      "tcp"]})
notes = {"8.8.8.8": "public resolver\nqueried by two hosts"}

p2s.linkp(df, [("sip", "dip")], draw_node_labels=True, txt_h=8,
          node_labels=[p2s.labelLine(p2s.NODE_IDp, size=10),      # the node's name
                       ("sip", "shost"),                           # shost, where the node is the sip
                       p2s.labelLine([("sip", "proto"), ("dip", "proto")],
                                     name="proto", color=p2s.COLOR_BY_TEXT),
                       p2s.labelLine(notes, wrap=True)])
```

A line's source is one of these:

| Source | Line shows |
|--------|------------|
| `p2s.NODE_IDp` | The node's name. |
| `{node: str}` | The dict's value for that node. |
| `(node_column, label_column)` | `label_column` from the rows where the node appears in `node_column`. A column always has to say which node it describes. |
| `[(col, label), (col, label), ...]` | Several pairs merged into one line, e.g. a host that is the `sip` in some rows and the `dip` in others. |

Either column of a pair can be a tuple of columns: a tuple key matches a tuple
relationship endpoint, and a tuple label joins its values with `|`. A node with
several values shows the most common one followed by `(+n)` for the rest.

Wrap a source in `p2s.labelLine(source, name=, color=, size=, wrap=)` to set
options for that line. Every option defaults to inheriting:

| Option | Effect |
|--------|--------|
| `name='status'` | Shows `status=value`. |
| `color=` | `None` (the label colour), a `'#rrggbb'` string for the whole line, or `p2s.COLOR_BY_TEXT`, which gives each value the colour the colorizer gives that text, so one value is one colour on every node and render. The `name=` prefix and the `(+n)` suffix keep the label colour. |
| `size=` | Font size in pixels; defaults to `txt_h`, so a line names only its exception. |
| `wrap=True` | Wraps the line at `label_line_width` into at most `label_max_lines` rows, ending in an ellipsis when `label_ellipsis` is on. A newline in a value always starts a new row. |

Without `wrap`, a line is a single row cut with an ellipsis at `label_line_width`
(default `32` characters), and newlines in its value read as spaces.
`label_max_lines` (default `4`) caps each wrapped line separately. A bare dict
behaves exactly like `[p2s.labelLine(d, wrap=True)]`, so existing
`node_labels={...}` calls draw as they did before. Search and copy in `linkpi`
read the dict lines.

## Flow-field backgrounds

`FlowFieldBackground` reads the positions a `linkp` is already drawing, plus the
edge records behind them, and returns a `background=` dict showing which way traffic
moves. It is a background producer, not a layout — it moves no nodes:

??? example "Data for this example"

    ```python
    # the service graph and node positions from the first example on this page
    df = pl.DataFrame({"src": [a for a, _ in edges], "dst": [b for _, b in edges]})
    ```

```python
from polars2svg import FlowFieldBackground

ffb = FlowFieldBackground(df, [("src", "dst")], pos=pos, k_layers=2)
p2s.linkp(df, [("src", "dst")], pos, background=ffb.cells())
```

`k_layers=` is why it exists: a vector field holds one vector per point, so two
hosts talking both ways cancel to zero. Splitting the edges into K internally
coherent layers (2 by default — dominant flow, plus what fights it) and drawing one
field per layer keeps both directions visible. Every edge lands in exactly one
layer. Each cell carries its own appearance, so no `background_*` arguments
accompany it. Full signature in the [API reference](../api.md#backgrounds).

Interactive variant: `p2s.linkpi(lp)` wraps a built `linkp` into a full graph
editor — drag, wheel zoom, layout pickers, keyboard shortcuts, layout save/load,
and a selection-label overlay capped by `max_selection_labels=` (default `32`).
See [Interactivity](../guides/interactivity.md#selection-labels).
