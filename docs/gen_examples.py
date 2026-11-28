#!/usr/bin/env python
"""Every rendering the documentation shows, and the script that writes the SVG ones.

Two tables:

- EXAMPLES -- the docs site's images, docs/examples/*.svg. The site is built from
  these committed SVGs, so the GitHub Pages build does not need polars2svg
  installed. After a change that alters rendering, run this from the repo root
  and commit the changed SVGs:

      .venv/bin/python docs/gen_examples.py

- GALLERY -- the SVGs behind the README's gallery PNGs, docs/images/*.png. PyPI
  strips SVG from a README, so those are rasterized by docs/generate_images.py,
  which needs Chrome. Each PNG records svg_sha256() of the SVG it was made from,
  under PNG_SOURCE_KEY, so tests/test_docs.py can tell a stale PNG without a
  browser: it re-renders the SVG here and compares hashes.

Each make_* / gallery_* function draws exactly one image and returns its SVG; the
tables map the file name to the function. tests/test_docs.py renders every example again and
fails when a committed SVG no longer matches, and it checks that the code shown
beside each image on its component page makes the same calls as the function
that drew it. Keep the two in step: change a call here, change it on the page.

All data comes from fixed seeds and literal values, so a re-run reproduces the
same SVGs byte for byte. Every function seeds the global random module first, even
one whose data is all literals: some components draw the root <svg id> from it, so
an unseeded example would depend on whatever ran before it.
"""
import hashlib
import os
import random
from collections.abc import Callable
from datetime import datetime, timedelta

import polars as pl
from polars2svg import Polars2SVG

EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")

# The PNG text chunk that docs/generate_images.py writes the source SVG's hash into.
PNG_SOURCE_KEY = "polars2svg-source-svg-sha256"

p2s = Polars2SVG()


def svg_sha256(svg: str) -> str:
    """The hash a gallery PNG records for the SVG it was rasterized from."""
    return hashlib.sha256(svg.encode("utf-8")).hexdigest()


# The data helpers below are shared by an EXAMPLES function and a GALLERY function.
# Each seeds random itself, so every caller starts from the same state.

def _xyp_df() -> pl.DataFrame:
    random.seed(7)
    n = 120
    return pl.DataFrame({
        "x":     [random.gauss(0, 1) for _ in range(n)],
        "y":     [random.gauss(0, 1) for _ in range(n)],
        "group": [random.choice(["alpha", "beta", "gamma"]) for _ in range(n)],
    })


def make_xyp_scatter() -> str:
    df = _xyp_df()
    return p2s.xyp(df, "x", "y", color="group", dot_size=5, wxh=(400, 300), legend=True).svg


def make_histop_bars() -> str:
    random.seed(11)
    endpoints = ["/api/search", "/api/login", "/api/items", "/api/cart",
                 "/api/checkout", "/api/profile", "/static/js", "/static/css"]
    weights = [30, 14, 22, 9, 4, 7, 45, 38]
    rows = []
    for ep, w in zip(endpoints, weights):
        for _ in range(w):
            rows.append((ep, max(200, int(random.gauss(6000, 3000)))))
    df = pl.DataFrame({"endpoint": [r[0] for r in rows],
                       "bytes":    [r[1] for r in rows]})
    # bar length = byte volume, bar color = raw row count: the two encodings
    # are orthogonal (see the count=/color= guide)
    return p2s.histop(df, "endpoint", count="bytes", color=p2s.CROW_MAGNITUDEp,
                      wxh=(420, 220), legend=True).svg


def _timep_df() -> pl.DataFrame:
    random.seed(13)
    base = datetime(2026, 3, 2)  # a Monday
    dow_weight = [6, 5, 5, 6, 8, 3, 2]  # busier weekdays, quiet weekend
    ts = []
    for day in range(56):  # eight weeks
        t0 = base + timedelta(days=day)
        for _ in range(random.randint(0, dow_weight[t0.weekday()] * 3)):
            ts.append(t0 + timedelta(minutes=random.randint(0, 24 * 60 - 1)))
    return pl.DataFrame({"timestamp": ts})


def make_timep_linear() -> str:
    df = _timep_df()
    return p2s.timep(df, "timestamp", wxh=(420, 200)).svg


def make_timep_periodic() -> str:
    df = _timep_df()
    return p2s.timep(df, p2s.tField("timestamp", p2s.PT_DoWp), wxh=(420, 200)).svg


def make_piep_donut() -> str:
    random.seed(17)
    share = {"solar": 34, "wind": 27, "hydro": 18, "nuclear": 13, "gas": 8}
    df = pl.DataFrame({"source": [k for k, v in share.items() for _ in range(v)]})
    return p2s.piep(df, "source", style=p2s.DONUTp, draw_labels=True,
                    color="source", wxh=(320, 320)).svg


# Node positions for the linkp example. Without pos= linkp lays the graph out itself,
# and that layout is not reproducible between processes. These are the values
# nx.spring_layout(nx.Graph(edges), seed=3) returned (networkx 3.7), written out as
# literals so that the image does not move when networkx changes its layout code. The
# linkp page shows the same dict in its collapsed data block, and the README gallery's
# linkp_network.png uses it too.
LINKP_POS = {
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


def _linkp_df() -> pl.DataFrame:
    random.seed(19)
    edges = [
        ("api", "auth"), ("api", "db"), ("api", "cache"), ("auth", "db"),
        ("web", "api"), ("web", "cdn"), ("worker", "db"), ("worker", "queue"),
        ("queue", "worker"), ("cache", "db"), ("cdn", "web"), ("mobile", "api"),
        ("mobile", "cdn"), ("report", "db"), ("report", "cache"),
    ]
    tier = {
        "web": "edge", "mobile": "edge", "cdn": "edge", "api": "service",
        "auth": "service", "worker": "service", "report": "service",
        "db": "data", "cache": "data", "queue": "data",
    }
    return pl.DataFrame({
        "src":  [a for a, _ in edges],
        "dst":  [b for _, b in edges],
        "tier": [tier[a] for a, _ in edges],
    })


def make_linkp_network() -> str:
    df = _linkp_df()
    pos = LINKP_POS
    return p2s.linkp(df, [("src", "dst")], pos=pos, node_color="tier", color="tier",
                     node_size="medium", draw_node_labels=True, wxh=(400, 360),
                     legend=True).svg


def _chordp_df() -> pl.DataFrame:
    random.seed(31)
    flows = [
        ("North", "South", 8.0), ("North", "East", 5.0), ("North", "West", 3.0),
        ("South", "East", 6.0), ("South", "West", 4.0), ("East", "West", 7.0),
        ("West", "North", 5.0), ("East", "North", 2.0), ("South", "North", 4.0),
    ]
    return pl.DataFrame({
        "fm":     [a for a, _, _ in flows],
        "to":     [b for _, b, _ in flows],
        "weight": [w for _, _, w in flows],
    })


def make_chordp_flows() -> str:
    df = _chordp_df()
    return p2s.chordp(df, [("fm", "to")], count="weight", node_size="vary",
                      link_size="vary", color="fm",
                      node_color=p2s.COLOR_BY_NODE_NAME, wxh=(360, 360)).svg


def make_spreadlinesp_ego() -> str:
    random.seed(23)
    others = ["bob", "carol", "dave", "erin", "frank", "grace", "heidi"]
    base = datetime(2026, 4, 6)
    rows = []
    for day in range(10):
        t = base + timedelta(days=day)
        for _ in range(random.randint(2, 6)):
            other = random.choice(others)
            if random.random() < 0.5:
                rows.append((other, "alice", t))   # sender → ego
            else:
                rows.append(("alice", other, t))   # ego → receiver
    df = pl.DataFrame({
        "src": [r[0] for r in rows],
        "dst": [r[1] for r in rows],
        "ts":  [r[2] for r in rows],
    })
    return p2s.spreadlinesp(df, [("src", "dst")], ego="alice", time="ts",
                            wxh=(520, 260)).svg


def make_smallp_facets() -> str:
    random.seed(29)
    n = 400
    centers = {"north": (0, 0), "south": (2, 1), "east": (-1, 2), "west": (1, -2)}
    regions = [random.choice(list(centers)) for _ in range(n)]
    df = pl.DataFrame({
        "region": regions,
        "x": [random.gauss(centers[r][0], 0.8) for r in regions],
        "y": [random.gauss(centers[r][1], 0.8) for r in regions],
    })
    tmpl = p2s.xyp(x="x", y="y", dot_size=2, wxh=(190, 140),
                   sm_shared={p2s.SM_X, p2s.SM_Y})
    return p2s.smallp(df, tmpl, "region", wxh=(420, 340)).svg


EXAMPLES: dict[str, Callable[[], str]] = {
    "xyp_scatter.svg":      make_xyp_scatter,
    "histop_bars.svg":      make_histop_bars,
    "timep_linear.svg":     make_timep_linear,
    "timep_periodic.svg":   make_timep_periodic,
    "piep_donut.svg":       make_piep_donut,
    "linkp_network.svg":    make_linkp_network,
    "chordp_flows.svg":     make_chordp_flows,
    "spreadlinesp_ego.svg": make_spreadlinesp_ego,
    "smallp_facets.svg":    make_smallp_facets,
}


# README gallery: the same three charts as the docs examples, sized for a row of
# three and without legends.

def gallery_xyp_scatter() -> str:
    df = _xyp_df()
    return p2s.xyp(df, "x", "y", color="group", dot_size=5, wxh=(360, 300)).svg


def gallery_linkp_network() -> str:
    df = _linkp_df()
    return p2s.linkp(df, [("src", "dst")], pos=LINKP_POS, node_color="tier", color="tier",
                     node_size="medium", draw_node_labels=True, wxh=(360, 340)).svg


def gallery_chordp_flows() -> str:
    df = _chordp_df()
    return p2s.chordp(df, [("fm", "to")], count="weight", node_size="vary",
                      link_size="vary", color="fm",
                      node_color=p2s.COLOR_BY_NODE_NAME, wxh=(340, 340)).svg


GALLERY: dict[str, Callable[[], str]] = {
    "xyp_scatter.png":   gallery_xyp_scatter,
    "linkp_network.png": gallery_linkp_network,
    "chordp_flows.png":  gallery_chordp_flows,
}


def main() -> None:
    os.makedirs(EXAMPLES_DIR, exist_ok=True)
    failures = []
    for name, maker in EXAMPLES.items():
        try:
            svg = maker()
        except Exception as e:
            failures.append(name)
            print(f"FAILED {name}: {e!r}")
            continue
        path = os.path.join(EXAMPLES_DIR, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(svg)
        print(f"saved {path}")
    if failures:
        raise SystemExit(f"{len(failures)} example(s) failed: {failures}")


if __name__ == "__main__":
    main()
