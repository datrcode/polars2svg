# Changelog

All notable changes to **polars2svg** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- **linkp: `df_node` is replaced in one step at the end of a render.** It used to be
  rebuilt on the component in stages, so code that read it while a render was running on
  another thread could see a half-built table. linkpi renders on a worker thread when
  links are drawn as a flow map.
- **Docs site: four code samples raised `AttributeError`.** They called `XYpKwargs`,
  `FlowFieldBackground`, `assertOutputContract` and `checkOutputContract` as attributes
  of a `Polars2SVG` instance (`p2s.…`). Those are package-level names, and the pages
  now import them from `polars2svg`, as the README does. The xyp, smallp and chordp
  example images showed an older rendering and have been regenerated, and so has the
  README's chord-diagram image, which is also the one shown on PyPI.
- **xyp: the `line=` documentation now gives every default.** The docstring (and so
  `p2s.help('xyp', 'line')` and the API page) lists the options for a line's width, style,
  color and opacity, and now says which one is used when the spec names none: width `0.5`,
  solid, `LINECOLOR_GROUPBY` and fully opaque. It also says that a line's color comes from
  its own line fields and ignores `color=` unless the spec asks for `LINECOLOR_FIELD`, and
  shows where those settings go in the spec. Rendering is unchanged.

## [0.7.0] — 2026-11-28

### Added

- **linkp: a node label can have several lines.** `node_labels=` takes a list, one
  element per line: `p2s.NODE_IDp` (the node's name), a `{node: str}` dict, a
  `(node_column, label_column)` pair that reads the label from the rows where the node is
  that column, or a list of pairs merged into one line (a host that is a `sip` in some rows
  and a `dip` in others). Either column can be a tuple of columns: a tuple key matches a
  tuple relationship endpoint, and a tuple label joins its values with `|`. A node with
  several values shows the most common one and `(+n)` for the rest. `p2s.labelLine(source,
  name='status')` shows `status=value`. A column always has to say which node it describes.
  Each line is cut to `label_line_width` with an ellipsis, and `label_max_lines` does not
  apply to a list. Search and copy in linkpi read the dict lines. A dict on its own works as
  before.

- **linkpi: the subnet treemap works on a selection.** With nodes selected, `w` on
  `subnet treemap /24` or `/16` now groups just those nodes by subnet, inside the box they
  already span. The rest of the graph stays where it is. The grouped nodes fill the whole
  box, so pressing `w` again changes nothing. The cells become the background only when
  there is no background yet. An existing one is kept, even if it is switched off. A
  selection that spans no area (a single point or a straight line) is refused with a
  note. Before this, `w` with a selection did nothing.

- **linkp label lines: colour and size per line.** `p2s.labelLine(source, color=, size=)`.
  `color=` is `None` (the label colour), a `'#rrggbb'` string for the whole line, or
  `p2s.COLOR_BY_TEXT`, which gives a line the colour the colorizer gives its text, so one
  value is one colour on every node, layer and render. The `name=` prefix and the `(+n)`
  suffix do not change the colour. `size=` is the font size in pixels and defaults to
  `txt_h`, so a line names only its exception (`txt_h=6` with `size=10` on the node id).
  Each line is placed and clipped at its own size.

- **linkp label lines: `wrap=True` for a multi-row line.** `p2s.labelLine(source, wrap=True)`
  wraps that line at `label_line_width` into at most `label_max_lines` rows, ending in an
  ellipsis when `label_ellipsis` is on. A newline in a value always starts a new row, and
  blank paragraphs are dropped. The cap is per line, so `label_max_lines` now means what it
  does for a bare dict. Every row shares the line's `size=` and `color=`. Without `wrap`, a
  line is one row cut with an ellipsis, and its newlines read as spaces. A bare dict is
  exactly `[p2s.labelLine(d, wrap=True)]`.

### Changed

- **`count_fields=` accepts `p2s.ROW_COUNTp`.** The count row always offers rows (key
  `r`), so naming it in `count_fields=` on histopi, timepi, piepi or chordpi adds nothing.
  It used to raise a `TypeError`.

### Removed

- **`smallp(grid_mode=)`.** It was documented as arranging a two-field `category_by` as a
  grid, but nothing ever read it: the output was the same with or without it. Passing it
  now raises the standard unknown-keyword `TypeError`. A two-field `category_by` works as
  before, one panel per pair of values.

### Fixed

- **linkpi: settings no longer revert on the first push after a rebase.** After the
  stack control's rebase (`ctrl+shift+c`), or any `replaceStack()`, panel settings changed
  afterwards were lost on the next stack push. That covered timing marks, labels, arrows,
  and the size, shape and opacity pickers. Each reverted to its value at the time of the
  rebase.

- **`xyp(new_df, drawn_xyp)` draws `new_df` with `drawn_xyp`'s settings.** Passing a
  drawn xyp as the template together with a new frame raised `TypeError: Unknown
  argument @ index 0` when the frame was positional, whether the template was positional
  or `template=`. Only `df=new_df` and `drawn_xyp.render_with(new_df)` worked. Every
  form now works, as it already did on the other components. Passing two frames in one
  call still raises a `TypeError`, which now names the second frame instead of printing
  it.

- **A background label containing `<` or `&` no longer breaks the SVG.** The label was
  written into its `<text>` element unescaped, so `p2s.bgShape(shape, label='rho < 0.30')`,
  or a `background=` dict key shown as a label by `background_label_color`, made xyp and
  linkp output that no XML parser would read. It is escaped now, as every other text is. If
  you escaped labels yourself to work around this, stop: they would now show `&lt;`.

- **A time-of-day t-field on a `Date` column gets a clear error everywhere.**
  `tField('d', PT_Hp)`, or any other periodic level that reads the hour, minute or second,
  failed inside polars with "`hour` operation not supported for dtype `date`" when `d` is
  a `Date` column. That happened everywhere except timep's time axis: histop, xyp, smallp,
  piep, timep's `count=` and `color=`, and linkp's `time=`. Each now raises
  `InvalidSpecError` naming the level and the column, as timep already did.
  `tFieldAccepts()` answers `{pl.Datetime}` for those levels.

- **spreadlinesp: an `anno=` key names its bin like a `time_order=` value does.** Only a
  label string as `.ts_list` shows it used to match, so `anno={2: 'Event A'}` on an
  integer time column, and every `date` or `datetime` key, drew nothing and raised
  nothing. A key can now also be a value of the time column's type: it lands in the bin it
  falls in, and a naive `datetime` on a time-zone-aware column is local time. A key that
  names no drawn bin still draws nothing. `anno=` stays deprecated, and its warning no
  longer says keys must be label strings.

- **`smallp()`'s docstring lists every panel template.** `sm_template` was documented as
  `XYp | Timep | Histop`; piep, linkp, chordp and spreadlinesp work as panels too.

## [0.6.0] — 2026-10-29

### Added

- **linkpi: subnet treemap layouts for a graph of IP addresses.** `shift-w` now offers
  `subnet treemap /24` (`i`) and `subnet treemap /16` (`I`). Each lays the graph out as
  one treemap cell per subnet, sized by node count, with every node inside its own
  subnet's cell. Nodes that are not addresses share one `non-IPv4` cell. The cells become
  the layout's background, so the settings panel's background row shows them, and
  `background + labels` names each one by its CIDR. Nodes stacked at one position are
  still placed by their own addresses. The operations lay out the whole graph and do
  nothing while a selection is active, as `circle pack` does.

  They are offered only where they apply. With `linkpi(..., ip_layouts=None)`, the
  default, they appear when at least half of the graph's nodes are IPv4 addresses;
  `True` or `False` forces them on or off. A node counts as an address in the forms the
  subnet layouts already read: `10.0.0.5`, `10.0.0.5:443` or `10.0.0.5/24`.

- **linkpi: subnet regions that leave the layout alone.** Under the same `ip_layouts=`
  decision, `shift-b` offers `subnet regions /24` (`i`) and `subnet regions /16` (`I`).
  They outline each subnet around its nodes where they already are; no node moves, and
  no undo step is used. Like the other `shift-b` backgrounds, the regions stay through
  later layouts until cleared. The regions never overlap and together cover the layout.
  In a layout that does not group by subnet, a subnet's region comes in several pieces.
  Every piece is tinted in the subnet's colour, and only the largest carries the CIDR
  label. The same regions are available for a static linkp as
  `p2s.ipSubnetBackground(g, pos, subnet_mask=24)`, which returns a `background=` dict.

- **linkpi: colour nodes by subnet.** Under the same `ip_layouts=` decision, the `shift-d`
  algorithm picker offers `subnet /24` (`i`) and `subnet /16` (`I`). `d` colours each
  node by its own subnet, and `ctrl-d` restores the original colours, as with the
  community algorithms. A subnet's colour is the one its region gets under
  `subnet regions`, so the two can be shown together. Nodes stacked at one position
  still each take their own subnet's colour. `z` then selects a whole subnet.

- **Stack control: a shelf of named frames, frame deletion, and set operations.** Above
  the frame stack, `stack_controli` now draws a shelf of named frames that no push, pop,
  `c` collapse, `ctrl-shift-c` rebase or `replaceStack` touches. A filter in a view still
  cuts every frame above the one shown, so the shelf is where to keep a result.
  - `s` shelves the shown frame under a name typed into a small dialog. Enter keeps it,
    and Esc or a click cancels.
  - Clicking a shelf entry pushes it on top of the stack, or shows it if it is already on
    the stack.
  - ctrl / shift / ctrl-shift clicks on a frame or a shelf entry add it to the shown
    frame, subtract it, or intersect with it. The shown frame's duplicate rows are kept.
  - Pushes from the shelf and set-operation results go on top of the whole stack, so
    nothing above the shown frame is lost. A result that would change nothing, or would
    be empty, is refused.
  - Every frame except the shown one has a trashcan. A shelf entry asks for a second
    click before it is deleted. Deleting the base makes the next frame the base.
  - A frame from the shelf shows its name in its stack row, and a set-operation result
    shows the operator and its operand, such as `∩ scan 1`. A name too long for its row
    is cut off and shown whole on hover.
  - A status row under the MLX / CUDA indicators says why an action was refused. The
    shelf holds `max_shelf=` entries (default 4; 0 for no shelf).
  - From Python, the `panelize()` result has `pinFrame(name, df=None)` (with `df=None`
    it shelves the shown frame), `shelf()`, `unpinFrame(name)` and
    `onShelve(callback)`.

- **linkpi: a `forceatlas2` layout operation.** `shift-w` offers `forceatlas2` (`f`),
  NetworkX's ForceAtlas2 (Jacomy et al., 2014). It scales repulsion by node degree, so
  leaves settle next to their hub and hubs move outward with their leaves. It lays out
  the whole graph, unweighted, and does nothing while a selection is active. It costs
  about twice what `spring nx` does, at 21 s and 0.9 GB for 4,000 nodes, so it asks
  before running on more than 4,000. It appears only with NetworkX 3.4 or later.
- **`p2s.leafReattachLayout(g, core_layout)`** lays out a graph without its degree-1
  nodes and then puts them back around their parents. `core_layout` is any function
  from a graph to a `pos` dict, such as `networkx.spring_layout`. Each parent keeps a
  few stand-in leaves during the layout so that room is left for the real ones. A
  parent's leaves go in the gap between its edges that the stand-ins settled in, at half
  the median edge length. If that gap is too narrow for them, they form a sunflower disc
  in the same direction. An edge whose two ends are both leaves stays in the layout.

### Changed

- **linkpi's `spring nx` places leaves itself.** With no selection, `spring nx` now runs
  through `leafReattachLayout`. Spring alone pushed a degree-1 node out to the edge of
  the layout or piled it on its hub with the others. Now each hub's leaves sit in a
  compact fan or disc in the space spring left beside it. The iteration budget for large
  graphs counts the nodes spring lays out, so it no longer counts the leaves. With a
  selection, `spring nx` still moves only the selected nodes.
- **linkpi removes nodes up to 30x faster, and collapses edges up to 100x faster.** `x`
  (remove the selected nodes) took about 4 s on a netflow graph of 30,000 edges thinned
  to one row each by `ctrl-shift-x`; it now takes about 0.13 s. `f` and `F` gain the
  same way, most on a large base frame. `ctrl-shift-x` itself took about 2 s on a
  2-million-row frame and now takes under 0.05 s. The time went into
  `filterDataFrameByGraph()` and `collapseDataFrameEdgesToOneRow()`, which built a
  separate DataFrame for every edge. Each now works on the whole frame at once. The rows
  they keep are the same. `filterDataFrameByGraph()`'s rows now stay in their original
  order instead of being grouped by edge in an order that changed from run to run.
- **`stack_controli` needs more height for its shelf.** The minimum height now includes
  the shelf (about 60px at the default four entries) and a status row. A widget built at
  the old minimum raises a `ValueError` that names the fix: make it taller, or pass a
  smaller `max_shelf`, down to `max_shelf=0` for no shelf.
- **Stack control clicks now notify `onSelection` callbacks** when they show a different
  frame, as the documentation already said they did.
- **The minimum pillow is now 13.0** (was 12.3). 13.0 is the first release that fixes
  the 38 advisories published against pillow in October 2026 (PYSEC-2026-4326..4328,
  GHSA-78g4-xqwv-q3g8 and 34 CVEs). The lock also moves certifi to 2026.10.23 for
  PYSEC-2026-4320.
- **The lock moves tornado to 6.6** for CVE-2026-115927, CVE-2026-116577 and
  CVE-2026-116578, published against 6.5.10. tornado arrives through the `interactive`
  extra (panel and bokeh), so no requirement in `pyproject.toml` changes; a fresh install
  already resolves 6.6.
- **PNG export uses cairosvg.** `pip install polars2svg[export]` now installs
  `cairosvg>=2.9.1` in place of svglib, reportlab and rlPyCairo. cairosvg loads the
  cairo graphics library at run time: most Linux systems have it, macOS needs
  `brew install cairo`, and Windows needs a cairo runtime such as GTK's, where pycairo's
  Windows wheels used to bundle one. Without it, `save('.png')` raises an `ImportError`
  that says what to install. Linux no longer needs a compiler or cairo's headers to
  install the extra. SVG export is unchanged and needs none of this.
  - PNG text is drawn in the bundled Noto Sans, the face the layout is measured in. It
    was Helvetica.
  - An area the drawing leaves unpainted is transparent in the PNG, as a browser shows
    the SVG. It was white. Only spreadlinesp's letterbox margins are affected; every
    other component paints its own canvas.
  - The warning about `<textPath>` labels missing from a PNG is gone: cairosvg draws
    them.
- **linkp's curve link labels carry their `dy` on a `<tspan>` inside the `<textPath>`.**
  Browsers draw this exactly as before; cairosvg reads `dy` only there. Code that parses
  the label markup will find the offset on the `<tspan>`, not on the `<text>`.
- **linkp's `'vary'` sizes are proportional from zero, and nodes are sized by area.** A
  link with twice the count is twice as wide, and a node with twice the count has twice
  the area. The largest count gets the top of `link_size_range` / `node_size_range`, and
  the first value is a floor no link or node is drawn below. They were min-max: the
  smallest count went to the floor and the largest to the top, so links of 998, 999 and
  1000 rows ranged from 0.25 to 4 px, equal counts all drew at the floor, and node radius,
  not area, followed the count.
  - Link widths are one scale across every relationship. Each relationship had been
    scaled on its own.
  - A negative `count=` draws at the floor and logs a warning, as histop and timep do.
  - `count_range_shared=(lo, hi)` takes `hi` as the largest count; `lo` is unused.
  - Small multiples sharing `SM_COUNT` share the largest link and the largest node
    separately. One range over both had scaled every panel's links against node totals,
    drawing them thinner than their own counts called for.
- **chordp's `link_size='vary'` follows the same rule.** Chord width is proportional to
  `count=` from zero, the largest chord at the top of `link_size_range` and its first
  value a floor; a negative count draws at the floor and logs a warning. Under `SM_COUNT`
  the panels share the largest chord, where node totals had been in the range too.

### Deprecated

- **`spreadlinesp(anno=)`.** It will be removed when instance-level annotations replace
  it, and passing one now logs a warning. Until then it works as before: its keys must be
  bin labels as `.ts_list` shows them, so `anno={1: …}` on an integer time column draws
  nothing, where `anno={'1': …}` draws the line.

### Fixed

- **`save('.png')` draws translucent marks translucent.** Every `opacity` and
  `fill-opacity` was ignored, so xyp `opacity=`, linkp's node, link and hull opacity,
  background fills and piep's faded small-multiples base all came out solid. A known
  issue since 0.5.1.

- **`save('.png')` draws text at its full size.** Every label in a PNG was three
  quarters of its size, while the drawing around it was not. A known issue since 0.5.1.

- **`save('.png')` no longer stretches spreadlinesp.** A drawing whose `viewBox` has a
  different aspect ratio from its canvas was scaled unevenly, so every spreadlinesp node
  came out as an ellipse. It is now scaled uniformly and centred, as in a browser.

- **`chordp()` no longer hangs on a negative `count=`.** With the node order derived
  (no `order=` or `pos=`), any edge whose count summed below zero made `chordp()` run
  forever. An edge's negative count is now drawn as zero, for the node order and for
  `'vary'` sizes, and a warning names the edges, as histop and timep do.

- **`spreadlinesp(time_order=)`: dates and datetimes name their bins.** Each value was
  turned into a string and compared with the bin labels, and a Python datetime's string
  (`2024-01-01 00:00:00`) never matches a bin label (`2024-01-01 00:00:00.000000`). So
  a list of dates or datetimes matched no bin, and nothing was drawn, with no error. A
  value is now placed in the bin it falls in: `datetime(2024, 1, 3, 13)` names the
  2024-01-03 bin when the bins are days. On a time-zone-aware column, a datetime with no
  time zone is read as that column's local time. Values that fall in the same bin count
  once, where a repeated bin used to be drawn twice. Label strings, and ints, work as
  before.

- **WebGPU: a collapsed node is drawn as the outlined cloud, not a blank pill.** On the
  GPU path (`panelize(..., use_webgpu=True)`, `.webgpu()`), linkp drew a collapsed node
  as a 28×14 rounded rectangle with no outline. With linkp's default white fill, that
  was a white blob covering the edge ends with nothing drawn around it. It now draws the
  cloud icon's own shape, about 20×13 as in the SVG, outlined in the palette's ink at
  the SVG's width. spreadlinesp's ego clouds and their selection rings use the same
  shape, so a ring now follows the cloud instead of a box around it. The ego cloud's
  outline is now the ink the SVG draws rather than the axis gray. The
  `CLOUD_ICON_W` / `CLOUD_ICON_H` / `CLOUD_ICON_RX` constants in `p2s_displaylist` are
  gone; `cloudsToDL()` / `cloudIconToDL()` draw the cloud instead.

- **linkpi's `h` help now mentions regex search.** Typing a pattern between slashes in
  the `/` search box (`/^10\.0\./`) has always matched it as a regex: case-insensitive,
  against node names and labels, and with the same `+` / `-` / `&` prefixes as a
  substring search. The help only said "type substring", so nobody could find it.

### Known issues

- **`spreadlinesp(anno=)` matches a time bin only by its label.** Each key is compared
  with the bin's label as `.ts_list` shows it, so `anno={1: …}` on an integer time column
  draws nothing, where `{'1': …}` draws the line, and a `datetime` key matches no bin.
  `anno=` is deprecated and will be replaced by instance-level annotations rather than
  fixed. `time_order=`, which had the same limit, takes the time column's own values as
  of this release.

## [0.5.1] — 2026-10-11

### Added

- **`piep` small multiples: `sm_shared={SM_COUNT}` draws one base pie for every panel.**
  Each panel draws the same faded base pie and fills in its share of every slice. Each
  slice in the base is as large as the largest count it has in any panel, so that panel
  fills it and the others fill part of it. A pie's filled area is then proportional to
  its count, on one scale across the whole grid. With `smallp(include_all=True)` the
  "all" panel holds every largest count, so the base is all rows, the same base as
  `SM_PARTOFWHOLEp`. Combining `SM_COUNT` with `SM_PARTOFWHOLEp` raises `ValueError`,
  since each sets the base.

- **`piep(base_opacity=)`: how faded the base pie is behind a small-multiples panel.**
  Under `sm_shared={SM_PARTOFWHOLEp}` each panel draws the "all rows" pie faded and fills
  in its own share. The fade was fixed at 0.22. It is now this setting, from 0 to 1,
  defaulting to 0.22, so existing charts are unchanged.

### Changed

- **For contributors: every public keyword must be documented.** The check added in
  0.5.0 listed 41 keywords that `help()` could not find and allowed no new ones. That
  list is now empty, so the check is a plain rule.

- **`piep` small multiples: a donut fills its share by arc.** Under
  `sm_shared={SM_PARTOFWHOLEp}` a donut panel filled the whole sweep of each slice with a
  thinner ring, and a thinner ring understates its share. It now fills that share of the
  slice's arc at full ring thickness, so a quarter of the slice reads as a quarter. Pies
  (filled by area) and waffles (by cells) are unchanged.

- **`p2s.help('spreadlinesp', …)` documents its layout keywords.** `max_rings`,
  `time_order`, `anno`, `highlight_nodes` and the twelve geometry settings (circle
  radii and gaps, bin and channel sizes) had no entry `help()` could find. Each one now
  has an entry. The geometry entries note that their values are layout units, which
  the finished drawing is scaled to fit `wxh`. `anno=` keys and `time_order=` values are
  matched against a bin's label as `.ts_list` shows it, so `anno={1: …}` on an integer
  time column draws nothing and `{'1': …}` is needed. That is a known issue.

- **`p2s.help('linkp', …)` documents the flow-map and label settings.** The five
  `flowmap_*` settings for `link_shape='flowmap'` (how many flows to lay out, iterations,
  samples per flow, a time budget, and the backend) and the three node-label settings
  (`label_line_width`, `label_max_lines`, `label_ellipsis`) now have entries, as do
  `count_range_shared` and `color_stat_range_shared`, which `smallp` sets.

- **`p2s.help()` documents the remaining xyp, timep and chordp keywords.** These are
  xyp's `dot_size_supersample`, the `x_time_expand_perc` setting behind the interactive
  `e` key on xyp and timep, and chordp's `pos`, `render_skeleton` and two
  small-multiples ranges.

### Removed

- **Seven keywords that were accepted and never used.** On `spreadlinesp`: `x_ins`,
  `y_ins`, `node_labels`, `sm_shared`, `count_range_shared` and
  `color_stat_range_shared`. On `chordp`: `bounds_percent`. None of them changed the
  drawing. spreadlinesp draws at layout scale and fits the result to `wxh`, so it has
  no insets, and `smallp` does not take a spreadlinesp template. Passing one of them
  now raises `TypeError`, like any unknown keyword, instead of being silently ignored.
  Delete the argument; the picture is the same without it.

- **`piep(count_range=)` and `piep(count_range_shared=)`.** Neither changed the pie. They
  set a range that nothing drew from, and `sm_shared={SM_COUNT}` passed only that range
  on, so it did nothing either. Passing either keyword now raises `TypeError`.

### Fixed

- **`smallp(sketch_only=True)`: "Width Fit" and "Height Fit" give the size that fits
  every tile.** They were meant to give the `wxh` to pass so that every tile fits
  exactly. Instead they gave the size of the grid that your `wxh` already made, which
  is just your width or height minus the leftover. Now "Width Fit" is the width that
  holds every tile in the grid's rows, and "Height Fit" is the height that holds them
  in its columns. For example, 6 tiles of 128×143 with `wxh=(900, 500)` now give 256
  and 143, where they used to give 896 and 429.

- **`piep` small multiples: a slice a panel has no rows for keeps its colour.** Under
  `SM_PARTOFWHOLEp` a panel draws every slice's faded base, including slices it has no
  rows for. Those took one shared fallback colour, so they looked different from panel
  to panel and absent slices could share a colour. They now take the colour the slice
  has over all rows.

- **`piep` small multiples: `SM_COLOR` gives a value one colour in every panel.** With a
  spectrum `color=` (a magnitude, a stretched statistic or a row count), each panel
  coloured against its own range, so one value took a different colour in each panel.
  The range was shared only under `SM_COUNT`, which is about counts. It is now shared
  under `SM_COLOR`, as in every other component, and no longer under `SM_COUNT`.

- **Interactive views ignore a brush or node size the browser cannot have meant.** A
  page left open across an upgrade can send values the new version never offers. An
  out-of-range brush setting either picked the wrong brush with no sign of it or stopped
  the view responding; it now turns the brush off. An unknown node size made interactive
  `linkp` stop redrawing; it is now ignored and the current size kept. Values the
  views' own menus send behave exactly as before.

- **`linkp` draws a graph whose two endpoint columns have different types.** Linking a
  string column to an integer one (`[('host', 'port')]` with `port` an integer), or a
  tuple endpoint to an integer column, raised a `TypeError` while laying out, so the
  workaround was to cast both columns to one type. Such a graph now draws, with every node
  named as a string, as its labels already were: the string `'2'` and the integer `2` are
  one node. Graphs whose endpoints share a type are drawn exactly as before. Known issue in
  0.5.0; present since 0.1.0.

- **A graph with integer nodes can reload its saved positions.** `p2s.loadPositions()`
  returns string keys, since that is what JSON stores, and `linkp(..., pos=)` raised a
  `TypeError` when given them for integer nodes. The nodes now go back where they were
  saved. `loadPositions(filename, linkp)` also stopped warning that every node differs
  between the file and such a graph.

- **`histop` / `timep`: the legend names every colour a stacked bar draws.** A segment
  under 3 px is drawn as its bar's remainder, in `(other)`'s colour, but the legend
  listed `(other)` only when some value had been pooled into it. When none had, the
  remainder's colour went unnamed. The legend now lists `(other)` whenever a bar on the
  plot draws a remainder. Charts with no remainder on the plot, and charts whose legend
  already listed `(other)`, are drawn exactly as before. A known issue since 0.4.0.

- **`save('.png')` draws labels that follow a path.** `chordp` with
  `label_style='circular'` and `linkp` curve link labels were missing from a PNG, with
  a warning since 0.4.1, because the PNG renderer cannot draw text along a path. Each
  such label is now laid out letter by letter along its path before rendering, so it
  curves in the PNG as it does in the SVG. The warning remains only for a path the
  package cannot lay out, which nothing in the package emits. SVG output is unchanged.
  Known issue since 0.3.0.

- **Interactive `linkp` stops re-sending every node's hit-test outline after a
  selection.** The outline was rebuilt in arbitrary node order, so the same positions
  usually produced a different string, and the view sent all of it to the browser
  again on refreshes that moved nothing: a search, a selection arriving from a linked
  view, a link or node size change. Each node's outline is
  now built in a fixed order, so it is sent only when a node actually moves. What the
  view draws and which node a click hits are unchanged. This was also the cause of the
  intermittent `test_linkpi_search_parity` failure. The two earlier fixes for that
  failure addressed timing, which was not the cause.

### Known issues

- **`save('.png')` draws all text at three quarters of its size.** The PNG renderer
  converts a font's pixel size to points but keeps the canvas in pixels, so every label
  in a PNG is a quarter smaller than in the SVG, while the drawing around it is not. The
  SVG is correct.

- **`save('.png')` draws translucent marks opaque.** The PNG renderer ignores `opacity`
  and `fill-opacity`, so xyp `opacity=`, linkp's node, link and hull opacity, background
  fills and piep's faded small-multiples base all come out solid. The SVG is correct.

- **`spreadlinesp`: `anno=` and `time_order=` match a time bin only by its label.** Each
  key is compared with the bin's label as `.ts_list` shows it. `anno={1: …}` on an integer
  time column draws nothing, where `{'1': …}` draws the line. A `datetime` key matches no
  bin, and a `time_order=` list of `datetime` values matches none either, so no bin is
  drawn and no error is raised. Use the labels from `.ts_list`.

## [0.5.0] — 2026-10-10

### Added

- **Your selection comes back to Python.** The layout `panelize()` returns, and every
  interactive view, now has `selectedDataFrame()`: the rows the views are showing, with
  your input columns. That is the whole frame until you drag, pick or filter, then that
  subset. On `linkpi`, selected nodes narrow it to the rows with a selected node at either
  end. `onSelection(callback)` calls `callback(df)` after every change: a drag, a pop, a
  stack-control jump, a node selection. Brushing does not count, since it is only a
  preview. The callback can be a plain or an `async` function. If it raises, the error is
  logged and the view keeps working.

- **`histop` bins by a t-field.** `p2s.histop(df, p2s.tField('ts', p2s.PT_DoWp))` draws
  one bar per day of the week, as xyp, timep and smallp already allowed. It used to
  raise and point at `timep`. Bars are still ranked by count, which answers "which days
  are busiest"; `order=p2s.LABELp` puts them in time order. Labels read as times: `mon`,
  `13h`, `2026-01`, not `1`, `13` or a full timestamp. Inside a tuple bin the label reads
  `a|mon`. Any periodic or linear t-field works on a `Date` or `Datetime` column, and
  another column type is named in the error.

### Changed

- **`histop`: a t-field as `count=` counts its distinct values, and as `color=` colors
  by category.** A periodic t-field's values are integers (day of week 1-7, hour 0-23).
  So `count=p2s.tField('ts', p2s.PT_Hp)` used to add up hour numbers, and drew a bar of
  "2.3K" where 24 hours were possible. `color=` the same t-field drew a gradient over
  summed day numbers. Now `count=` gives the number of distinct hours per bar, and
  `color=` gives one color per day, with a legend reading `mon`..`sun` (or `2026-01` for
  a linear t-field). An explicit enum still wins: `count=(t-field, p2s.SCALARp)` sums,
  and `color=(t-field, p2s.CSTRETCHED_SUMp)` draws a colorbar.

- **Flow maps (`link_shape='flowmap'`, `ODFlowLayout`) lay out up to 10x faster, with
  the same result.** Almost all the time went into moving flows off nodes they do not
  connect to, and nearly all of that into attempts that failed, round after round. Two
  changes, neither of which moves a control point:
  - a flow with an unconnected node within clearance of one of its own endpoints can
    never be moved, since every curve passes through its endpoints. Such flows are
    recognised once, up front, instead of being searched for a clear position every
    round;
  - a candidate position is now rejected at the first point along its curve that is too
    close to a node, instead of after every point has been measured.

  Measured on 200 flows: 37 s to 3.5 s on the GPU and 42 s to 9.6 s without it.

### Removed

- **Unused middle-button state on `xypi`, `histopi`, `timepi`, `chordpi` and `piepi`.**
  The parameters `x0_middle`, `y0_middle`, `x1_middle`, `y1_middle`, `middle_op_finished`
  and `last_key` were never acted on: a middle press was recorded and its release never
  reported. A middle click on these views does nothing, as before. `linkpi`'s middle
  drag (pan) and middle click (reset view) are unchanged. Pan and reset will come to the
  other views with their zoom.

### Fixed

- **`panelize()` of interactive views keeps your data at the bottom of the stack.** Built
  from views (`p2s.panelize([[p2s.xypi(...), p2s.histopi(...)]])`, as in the README), the
  layout had no frame at its base: after a drag, popping back drew an empty view, and `q`
  and the time keys `u` / `e` raised an error. A layout with a static component first was
  unaffected.

- **`xyp` with a categorical axis is fast on large frames again.** 0.4.1 made the
  axis-label pass over every row 2.5x slower: `xyp(df, 'proto', 'dport')` on a 46M-row
  netflow took 0.55 s in 0.4.2, against 0.22 s in 0.4.0. The labels it draws are
  unchanged, including the 0.4.1 fix for which category labels a gridline two categories
  share.

- **`histop`'s selected records come back with your columns only.** With a t-field as
  `count=` or `color=`, the records from a search, a selection or a filter also carried
  the column histop derived (`ts|Hp`). Fed into another view using the same t-field, that
  column was taken for a real one and reported as shadowing it.

- **`histop` no longer fails when two parameters name the same t-field.**
  `count=` and `color=` the same t-field (or `color=` and `bin_by`) derived its column
  twice in one step, and Polars refused the duplicate name.

- **A t-field can be copied and pickled.** `copy.copy`, `copy.deepcopy` and `pickle`
  all raised `TypeError` on a `p2s.tField(...)`, and so did copying or pickling anything
  that held one, such as a dict of component settings. Each now gives back an equal
  t-field, with the same column and transform.

- **`xyp` draws its dots in the same order every time.** The same call used to draw the
  same dots in a different order on each render, so where dots overlapped, which one sat
  on top could change between identical calls, and `smallp` panels did the same. Dots
  sized by a column now draw largest first, so a small dot is not buried under a large
  one; dots of one size draw top to bottom, then left to right. Square (integer
  `dot_size=`) dots never overlap, so they look the same as before, but the SVG text no
  longer changes from render to render. The cost is a sort over the drawn pixels, so it
  grows with how many pixels are drawn rather than with the rows: 5-14 ms on a 46M-row
  netflow render of about a second, and 5-10 ms on a dense 4096x4096 canvas of 808,000
  dots.

- **Selecting by colour in `xypi` picks the dot you see on top.** When the click was
  equally near two dots, `filterByColorAtXY()` took whichever its sort happened to put
  first, which could be the dot underneath. It now takes the dot drawn last.

- **The mouse wheel no longer scrolls the notebook from inside an interactive view.**
  `smallpi`, `spreadlinepi` and the stack control let it through everywhere, and every
  other view let it through over its configuration panel and help. The wheel is now
  consumed anywhere in every interactive view. Only `linkpi` acts on it (zoom); on the
  others it does nothing.

### Known issues

- **`linkp` fails when its two endpoint columns have different types.** A string
  column linked to an integer one (`[('host', 'port')]` with `port` an integer) raises
  a `TypeError` while laying out. So does a tuple endpoint against an integer column.
  Cast both endpoints to one type, e.g. `pl.col('port').cast(pl.String)`. Present since
  0.1.0.

- **`save('.png')` still leaves out labels that follow a path.** It warns, but the
  labels are not drawn: `chordp` with `label_style='circular'` and `linkp` curve link
  labels. The SVG is correct. Carried from 0.3.0.

- **`histop` / `timep`: a bar's smallest segments can draw in the `(other)` colour
  with no `(other)` legend entry.** A segment under 3 px is drawn as the bar's
  remainder, in `(other)`'s colour. The legend lists `(other)` only when some value was
  pooled into it, so when none was, that sliver's colour is unnamed. Carried from 0.4.0.

## [0.4.2] — 2026-10-06

### Changed

- **Polars 2.0 is supported. The requirement is now `polars>=1.36`, with no upper
  bound.** 0.4.1 capped Polars below 2.0 because 2.0 changed every categorical color.
  With the color hash below no longer depending on Polars, the cap is lifted. The test
  suite passes unchanged on Polars 1.36 through 2.0.0. Nothing requires 2.0, so the
  1.36 floor stays and an existing 1.x install keeps working.

- **Categorical colors change once, and then stop depending on the Polars version.**
  Every color derived from a value (a category, a node name, a set element) used to
  come from Polars' own `hash()`, which Polars documents as free to change between
  releases. Polars 2.0 does change it, so every categorical chart would have recolored
  on upgrade. The hash is now blake2b over a canonical form of each value, which no
  Polars release can move. The cost is one recolor now: every hash-derived color differs
  from 0.4.1's. Colors no longer depend on the column's dtype either. An integer gets the
  same color at any width, and a Categorical or Enum value the same color as the
  string. `'10'` and `10` still get different colors, as before. Colors set with
  `setColorOverrides()` are unaffected. Coloring is also faster: each value is now
  hashed once per call, where the old expression evaluated the hash dozens of times.

- **README reorganized around who the package is for.** It now opens with what
  polars2svg is good at: consistent value-derived colors across views, independent
  `count=` and `color=`, linked brushing that includes the graph views, layouts from
  the literature, and plain-SVG output. A new "When something else fits better"
  section says plainly where another library is the better choice. Two runnable
  sections are new: a worked example on network-flow data, and "Network and flow
  views", which brings the `linkp` layouts and `link_shape='flowmap'` together in
  one place. The MLX/CUDA install material moved out of "Install" into its own
  "GPU-accelerated layouts" section, so the quickstart is no longer behind it. The
  requirements line now states the Polars range (≥ 1.36, 1.x and 2.x).

### Fixed

- **Spectrum and magnitude colors round to the nearest hex level instead of truncating.**
  A channel computed as 93.9999 drew as `5d` rather than `5e`, and floating-point noise
  decided which, so the end color of a spectrum could be one unit off. Colors from
  `CMAGNITUDE_*`, `CROW_*` and the other spectrum modes may differ from 0.4.1's by one
  unit in a channel, which is not visible.

- **`p2s.color()` no longer gives `-1.0` the color of `-1`.** The color cache was keyed
  by value, and Python counts `-1 == -1.0`, `1 == True` and `0 == False == 0.0` as the
  same key. So whichever of them was asked for first fixed the color of the others on
  that `Polars2SVG` instance, while a fresh instance gave each its own. The cache is now
  keyed the way the colors themselves are derived, so each value always gets its own
  color. Rendered charts were not affected, because a column holds one type.

- **`p2s.colors()` accepts a list of mixed types.** `p2s.colors([1, 'a'])` used to raise
  `TypeError`, because every uncached value went into one Polars column. The returned
  dict now follows the input order. It is still keyed by value, so `-1` and `-1.0` in
  one call share an entry, which holds the first one's color.

- **A hover tooltip no longer flickers while the pointer moves over its mark.** It used
  to vanish on any mouse movement, even one pixel within the same node, and reappear
  after the dwell delay. It now stays on screen until the pointer leaves the mark. While
  a tooltip is showing, mouse movement sends a lightweight check that asks only whether
  the pointer is still over the same records. If it is, the box stays. If not, the box
  clears at once, and the next mark's tooltip appears once the pointer rests. The check
  never renders anything, so in `icon` mode moving the pointer still costs no icon
  render.

### Known issues

- **`save('.png')` still leaves out labels that follow a path.** It warns, but the
  labels are not drawn: `chordp` with `label_style='circular'` and `linkp` curve link
  labels. The SVG is correct. Carried from 0.3.0.

- **`histop` / `timep`: a bar's smallest segments can draw in the `(other)` colour
  with no `(other)` legend entry.** A segment under 3 px is drawn as the bar's
  remainder, in `(other)`'s colour. The legend lists `(other)` only when some value was
  pooled into it, so when none was, that sliver's colour is unnamed. Carried from 0.4.0.

## [0.4.1] — 2026-10-04

### Added

- **`p2s.help(component, parameter)` prints one parameter's documentation.** The
  component docstrings are long (`xyp`'s is about 18,000 characters), so
  `p2s.help('xyp', 'x_distributions')` prints just the distributions section: every form
  the parameter takes and the explanation under it. A parameter in a list such as the
  render options prints only its own lines. `p2s.help('xyp')` prints the whole docstring,
  and a rendered component works in place of its name. `p2s.helpText(...)` returns the
  same text as a string. A misspelled component or parameter raises `ValueError` naming
  the close matches.

- **For contributors: three new consistency checks.**
  - **Dependency floors in CI:** a `dependency-floors` job installs every direct
    dependency, extras included, at its declared minimum on Python 3.12 and runs the
    suite. That is how the two floor fixes below were found.
  - **Parameter documentation:** a test lists the public keywords that have no entry
    `help()` can find (41 today, most of them on `spreadlinesp`). The list can only
    shrink: a new keyword without documentation fails the suite.
  - **The mypy ceiling:** a test reads the error ceiling from `tools/preflight.sh`,
    `ci.yml` and the per-module table, and fails when they differ. `ci.yml` had been left
    at 60 while the other two moved to 57.

### Changed

- **polars is capped below 2.0: the requirement is now `polars>=1.36,<2`.** polars
  2.0 is in release candidates (2.0.0rc2 since 2026-09-20). Against it, every
  categorical colour changes, and a few xyp renders stop being repeatable. The cap keeps
  a fresh install on polars 1.x until 2.0 is supported. It also excludes the release
  candidates. Releases up to 0.4.0 declare no upper bound, so pin `polars<2` yourself if
  you stay on one of them.

- **`timepi`: a timeline granularity falls back to auto on a frame too narrow for it.**
  A granularity chosen on the settings panel used to apply at every level of the
  drill-down stack, so `monthly` on a one-week frame drew a single bar.
  - **The rule:** a timeline level (`monthly`, `daily`, ...) now holds on a frame while it
    still draws at least 4 bars. Below that, the frame is drawn at the automatic level.
  - **The panel shows it:** the granularity row reads, for example,
    `quarterly (timeline) -> auto (daily)`.
  - **Your choice is kept:** going back up to a wider frame draws your level again.
  - **Cycles are unaffected:** a cycle (`day of week`, `hour`, ...) means the same at any
    zoom, so it applies everywhere as before.
  - **Also applies to a built-in level:** a view built with a timeline level, as in
    `p2s.timep(df, p2s.tField('ts', p2s.LT_Y_mp))`, falls back the same way.
  - **Tuning:** the threshold is `TimepRenderRows.min_timeline_bars`.

- **`save('.png')` warns when the PNG will be missing labels.** svglib cannot draw text
  that follows a path, so a PNG has always left those labels out and said nothing. It now
  raises a `UserWarning` giving how many labels are affected. It applies to `chordp` with
  `label_style='circular'` and to `linkp` curve link labels (`link_shape='curve'` with
  `draw_link_labels=True`). The SVG was always correct, and `.svg` output is unchanged.

### Fixed

- **`FlowFieldBackground`: which layer a flow lands in no longer depends on the numpy
  version.** When a flow scored exactly the same against two layers, the choice came down
  to the sign of rounding error, and numpy 1.x and 2.x round it differently. The same
  data could split into different layers on different installs. Scores within `1e-9`
  now count as tied, and a tie goes to the lowest-numbered layer, as documented. Some
  layered flow fields assign a flow to a different layer once, from this release on.

- **`import polars2svg` no longer crashes Python when mlx's CUDA backend has no GPU.**
  With `polars2svg[mlx-cuda]` or `[mlx-cuda13]` installed and no usable NVIDIA device,
  importing the package killed the interpreter outright (`Aborted (core dumped)`). Examples
  are a driver module missing after a kernel update, `CUDA_VISIBLE_DEVICES=""`, or a
  container started without `--gpus`. The package tried to import mlx twice, and mlx's
  CUDA build cannot survive a second attempt after a failed first one. It now imports mlx
  once. In that situation `TFDPLayout` is unavailable, with an error naming the likely
  cause, and flow maps lay out on NumPy. mlx's CUDA build cannot run on the CPU without a
  device, so there is no CPU fallback for it.

- **`xyp`: a categorical gridline label no longer depends on the order of the rows.**
  When an axis has more categories than pixels, two categories can share a gridline. If
  they also had the same number of rows, the label drawn there followed the input's row
  order, so sorting a frame differently could relabel its axis. Under polars 2.0 it
  changed between identical calls. The gridline now takes the category first in reading
  order: left to right on x, top to bottom on y. Axes with fewer categories than pixels
  are unaffected.

- **The `layouts` extra's `scipy` floor is `>=1.15`, not `>=1.13`.** On scipy 1.13 and
  1.14, `LandmarkMDSLayout` and `PivotMDSLayout` raised `ValueError: Buffer dtype
  mismatch, expected 'int' but got 'long'`. networkx builds the graph's sparse matrix with
  64-bit indices, and scipy's shortest-path routine accepts those only from 1.15.0. An
  install that resolved scipy 1.15 or newer, which is nearly all of them, was unaffected.

- **The `layouts` extra's `shapely` floor is `>=2.0.2`, not `>=2.0`.** shapely 2.0.0 and
  2.0.1 publish no Python 3.12 wheel, and 3.12 is this package's own floor, so an install
  that resolved to the lowest allowed shapely tried to compile it from source and failed.
  2.0.2 is the first release with a 3.12 wheel. Installs that resolve to the newest shapely,
  which is nearly all of them, are unaffected.

### Known issues

- **`save('.png')` still leaves out labels that follow a path.** It now warns (see
  Changed), but the labels are not drawn: `chordp` with `label_style='circular'` and
  `linkp` curve link labels. The SVG is correct. Carried from 0.3.0; earlier notes named
  only the `linkp` case.

- **`histop` / `timep`: a bar's smallest segments can draw in the `(other)` colour
  with no `(other)` legend entry.** A segment under 3 px is drawn as the bar's
  remainder, in `(other)`'s colour. The legend lists `(other)` only when some value was
  pooled into it, so when none was, that sliver's colour is unnamed. Carried from 0.4.0.

## [0.4.0] — 2026-10-02

### Added

- **`histopi`, `timepi`, `piepi`, `chordpi`: `count_fields=` names more fields for the
  count row.** On its own, the settings panel's count row offers only rows and the field
  the view was built with. A column's type can't tell a quantity (bytes) from an
  identifier (a port), so the row doesn't guess.
  - `count_fields=['bytes', 'pkts']` adds those fields to the row and its picker. It takes
    a single name, or `count=` specs such as `('user', p2s.SETp)`.
  - A view built on rows becomes switchable as soon as it has a field to switch to.
  - The boxplot style follows the chosen field: it's on offer only while that field is
    numeric.
  - A name that isn't a column fails at construction, with a suggestion.
  - `xypi`, which has no count row, refuses the keyword rather than ignore it.

- **`xyp`: `draw_grid=` hides the gridlines and keeps the axes.** `draw_context=False`
  could only drop the axes and the gridlines together.
  - `draw_grid=False` drops the lines inside the plot and the small labels drawn along
    them.
  - The plot outline, the two end labels and the axis name stay on each axis, and the
    plot's size and position don't change.
  - Default `True`. It has no effect with `draw_context=False`, since there are no
    gridlines to keep.
  - New golden `xyp_no_grid`, also in the golden-images notebook.

- **Interactive views: pressing a settings-panel row's key again cycles its value.**
  - The first press jumps to the row, as before. A second press moves the row to its
    next value, the same as `space`.
  - "Again" means the cursor is on the row because of that key. The panel opens on its
    first row, and that row's key pressed once only selects it.
  - Moving the cursor any other way (`a` / `shift-a` / the arrow keys / `j` / `k`)
    resets this; `space` and `Enter` do not.
  - This works in every view with the panel, including linkpi, and the `h` help says
    so.

- **`xyp`: `x_distributions=` / `y_distributions=` take `True` and a bare int.**
  - `True` means `p2s.ROW_COUNTp`: rows, with automatic bins.
  - `10` means `[p2s.ROW_COUNTp, 10]`: rows in 10 bins.
  - `False` means no distribution, the same as `None`.
  - Every existing form is unchanged.

- **`xyp`: `line_split_by=` splits lines by more fields without recolouring them.** Each
  line is split by the extra field(s) as well as its `line=` fields. Its colour still
  comes from the `line=` fields alone.
  - For example, `line='series', line_split_by='country'` draws one line per country and
    series, each in its series' colour.
  - It takes a column name or a list of them.
  - A null in a split field forms its own line.

- **`chordp`: `p2s.COLOR_BY_SRC_NODE` / `p2s.COLOR_BY_DST_NODE`.** `color=` with either
  one gives each link its source's (destination's) node colour, beside
  `node_color=p2s.COLOR_BY_NODE_NAME`. A string in `color=` now always names a column.

- **`timep.timeLevels()`: the time levels an interactive view can offer.** It lists
  the linear levels whose spine fits the plot, then the periodic levels whose cycle fits.
  - The room check is two pixels per bar, the budget the auto resolution already uses.
  - No level is finer than the data resolves, so there is nothing sub-day on a `Date`
    column or on midnight-only timestamps.
  - Every level draws at least two bars.
  - It is computed on the view's full frame by default, so every level it lists also
    fits every drill-down.

  `timepi`'s time-granularity row will offer exactly these levels, so a picker can never
  build a spine the plot has no room for. `PT_H_M_Sp` alone is 86,400 bins. The auto
  resolution now shares its budget and granularity cap with this method, and renders are
  unchanged.

- **`histop`: `order=p2s.LABELp` sorts the bars by their own values.** Before this,
  bars could only be sorted by a count or an aggregate, which is no help for ports
  (`order=p2s.LABELp, descending=False` gives 22, 80, 443, 8080).
  - Numbers sort as numbers and text alphabetically, and a missing value goes last
    either way.
  - `descending=` keeps its meaning for every key: its default is largest first, so
    pass `descending=False` to read A to Z.
  - It is an enum (new class `OrderKeyP`) rather than a string, because a string
    `order=` already names a field to sum. `label` is a real column name in netflow
    data, and `order='label'` still sums that column.

- **A dark palette, and a selectable palette generally** (PLANNING.md §7 **F5**, the
  dark-mode half). The framework's semantic color table was a dict literal with
  `#ffffff` baked into it, so every render was light. It now lives in
  `polars2svg/p2s_palettes.py` as two validated palettes, selected per instance:

  ```python
  p2s = Polars2SVG(palette='dark')      # at construction
  p2s.setPalette('light')               # or later
  p2s.setPalette('dark', {('background', 'default'): '#000000'})   # with overrides
  ```

  Like `set_defaults()` and `setColorOverrides()`, the palette is **instance-wide**:
  build a second `Polars2SVG()` for a second scheme. A `setColorOverrides()` entry
  outranks the palette and survives a switch -- it is an explicit instruction about one
  data value, not a default for chart furniture.

  **`'light'` is the default and renders byte-identically to before.** The 72 existing
  SVG goldens and 72 PNG goldens are unchanged, with one exception noted below.

  The dark values are solved rather than chosen: each reproduces the light palette's own
  WCAG contrast ratio against `#121212`, so the visual hierarchy carries over instead of
  being re-picked by eye. Two departures are deliberate -- `label/defaultfg` is `#e6e6e6`
  rather than white (21:1 is unreachable on `#121212`, which tops out at 18.7, and text
  at that end haloes), and the error/selection colors land brighter than their light
  counterparts because matching the ratio would have made attention colors quieter than
  the labels beside them.

  The **grayscale distribution ramp is now palette-aware**. It hardwired 0.0 -> `#cccccc`
  and 1.0 -> black; on a dark canvas that direction makes an empty bin the brightest mark
  in the plot, so dark inverts it (`#333333` up to white) rather than merely lightening.
  `light_gray=` still overrides the low end on either palette.

  The **Spectral spectrum and the hash-derived categoricals are unchanged.** Measured
  over 300 values, the hash colors carry a median contrast of 5.87 against `#121212`
  versus 3.19 against white, with sub-1.5:1 cases dropping from 8 to 2 -- they are
  already more legible on dark, and re-tuning them would have broken cross-palette
  comparison of the same data. Re-tuning the spectrum (whose pale middle steps do read
  inverted on dark) stays in F5 with the named-colormaps work.

  Also closed the literals that bypassed `colorTyped()` and would have stayed
  light-on-dark: node outlines in `linkp`, the context and direction colors in
  `spreadlinesp`, the circle-packing hull stroke, the background-label color in the
  interactive controller, and `DisplayList`'s `bg` at the two call sites that relied on
  its default. Four `direction/*` slots were added so `spreadlinesp`'s new/ending
  markers are palette-driven rather than hardcoded red/blue.

  **One behavior change:** `linkp`'s cloud icon is themed, which makes its `<defs>` body
  render-dependent, so `#cloud` is now scoped per render as `cloud_<rand_id>` -- the last
  unscoped id in the package, and what `TestLinkPCloudDefs` had instructed for exactly
  this case. Two figures on one page previously collided on the id harmlessly because the
  definition was a constant; themed, the first figure's outline color would have silently
  won for every later one. `tests/golden/linkp_collapsed_nodes.svg` is regenerated for
  the id alone -- no color in it moved.

- **The interactive overlays follow the palette too** (PLANNING.md §7 **F5**, DP7).
  The browser-side views built their overlays from literals, and `#000000` is **1.12:1**
  against the dark palette's `#121212` — so on a dark figure the rubber-band selection
  rectangle and the `#infostr` status line were not off-theme, they were *invisible*, and
  a drag gave no feedback about which set operation it was about to perform.

  Python now hands each view its colors through a `palette` param, read in JS by
  `p2sInk()` (`polars2svg/js/fragments/p2s_dom.js`). `Polars2SVG.interactivePalette()` is
  the channel — a small renamed subset (`ink`, `bg`, `hint`, `selection`, and a `setop`
  map) rather than the whole slot table, so the JS never has to know the framework's
  taxonomy.

  Five slots were added for it: `overlay/hint` and `setop/{replace,add,subtract,
  intersect}`, whose keys match `_resolve_set_op()` exactly so the two cannot drift.
  **Their light values are precisely what the JS hardcoded**, so every interactive view
  renders identically to before on the default palette.

  The drag-band assertions in the Playwright suite now resolve the expected color through
  the palette instead of pinning a literal, and a new `tests/interaction/test_dark_palette.py`
  renders a dark `linkpi` in a real browser and asserts the overlays are the dark values
  *and* are not the light fallbacks — the only thing that proves the Python and JS ends
  actually agree.

  Two deliberate exclusions, both commented at the site: `#allentitieslayer`'s fill is a
  hit-testing surface at 1% opacity, invisible on any palette; and the tooltip and
  config-panel boxes paint their own light surface, so they stay legible on a dark figure
  and are a separate, cosmetic pass still under F5.

  Also adds `TestFragmentHelpersAreInEveryBundleThatCallsThem` to `test_js_assets.py`.
  Nothing previously checked that a fragment-supplied helper is concatenated into the
  bundles that call it — the existing check catches an implicit global *write*, while a
  call to a never-bundled function is a *read* that passes every static check and fails
  only in the browser. It also pins the `typeof`-guard contract that makes `p2sGpuWrap`
  legitimately optional in the non-GPU bundles.

- **Per-element hover tooltips, on every interactive component** (PLANNING.md §7 **F1**).
  Resting the pointer over a mark says what is under it -- without a click, without arming
  a mode, and without changing selection, stack or any linked view. It is a **pure read**:
  nothing in the path reaches the `InteractionController`, so no peer view ever learns
  that a hover happened.

  Two renderings of the same hit:

  - **text** -- `N records` plus the fields the component is *already encoding* (`x`,
    `y`, `color`, `count`, `bin_by`, the relationship endpoints). The component knows
    those, so the default needs no configuration and is never wrong about relevance.
    Dumping the whole row is what it avoids; real analysis frames are wide. A field with
    more than three distinct values in the hit is summarised as `N distinct` rather than
    listed, and the box is capped at eight field lines.
  - **icon** -- a user-supplied component, re-rendered against the records under the
    cursor and embedded as SVG, so hovering a node in a `linkp` shows a 32x32 `xyp` of
    that node's traffic:

    ```python
    icon = p2s.xyp(df, 'ts', ('sip', 'dip'), wxh=(32, 32))
    view = p2s.linkpi(lp, icon=icon)
    ```

  **`icon=` is the third user of an existing contract, not a new one.** `stack_controli`
  has re-rendered any component per stack frame through `component.render_with(df)` since
  it was written, and `_prototyping`'s `neighborhood_icons.py` names that contract as the
  one it follows. Three consequences fall out of it: **sizing needs no new parameter**
  (the box is the icon's own `wxh`, read off the component you passed, and a non-positive
  one raises, exactly as `stack_controli` does); an icon is a **rendered component, not a
  live view**, so `p2s.xypi(...)` as an `icon=` raises with a message saying so; and
  `stack_controli`'s `id(df)` cache key does **not** transfer -- every hover produces a
  fresh dataframe, so `id()` reuse is the normal case here rather than the hazard its own
  comment warns about. The cache is keyed on the **hit identity** (the sorted row hashes),
  which is stable while the pointer rests on one mark and changes exactly when the content
  should.

  New view parameters, all on the *view* rather than the component: `tooltip=` (initial
  state, default `'off'`), `icon=`, `tooltip_fields=` (override the encoded-field default)
  and `tooltip_delay_ms=` (dwell before the request fires, default 200).

  Points worth keeping:

  - **The U7 sequence ticket is in from the start rather than rediscovered.** This is the
    brush's round trip with the result rendered in place, so it is the brush's race too: a
    hover that resolves slowly and lands after the pointer has moved on is the identical
    defect. `tooltip_seq` doubles as the ticket on both sides -- Python drops a stale
    `recordsAt()` result, and the browser drops a payload that was fresh when it was sent
    but is not any more.
  - **The dwell timer is load-bearing, not an optimisation.** In icon mode every request
    is a full component render, so firing one per `mousemove` would queue renders faster
    than they complete.
  - **Default off**, which is the cheaper default three measurable ways: no behaviour
    change in any existing notebook on upgrade, no hover round trips for anyone who has
    not asked for them, and no collision with the mouseover every browser test fires at
    mount (Playwright's cursor sits at viewport (0,0) and Panel lays the component flush
    into that corner). Default-on would have fired a tooltip request in every browser test
    in the suite.
  - **A gesture in progress suppresses it.** Nothing is being read while the pointer is
    dragging a band, a node or a layout shape, and a box following the cursor would cover
    the band.
  - **Scales are not shared across tooltips, and that is a decision.** Shared absolute
    axes would need the global extent over every *possible* hit, which means pre-rendering
    every possible tooltip; `smallp`'s `sm_shared` works only because smallp knows all of
    its panels up front and a tooltip never does. Two tooltips also cannot be on screen at
    once, so the comparison it would enable does not happen. Pin the axes on the icon
    instead -- `x_range=` / `y_range=` / `count_range=` -- and every `render_with()` clone
    inherits them, because a template clone is an exact snapshot of the template's
    resolved state.

- **The configuration panel is now on all six interactive components, not just `LINKPI`.**
  `a` opens it on `XYPI`, `HISTOPI`, `TIMEPI`, `CHORDPI` and `PIEPI` as well, with the
  same keys throughout (`a`/`shift-a` move the row cursor, a mnemonic jumps, `space` /
  `shift-space` cycle, `Enter` opens the row's picker, `esc` closes). The five generic
  views get two rows: **selection shape** and **tooltip**.

  On `LINKPI` the row is **appended**, between `node size` and `background`, rather than
  inserted: every existing row keeps its index, so `a` `space` still toggles arrows in two
  keystrokes. The rows above it are persistent visual-encoding settings and this one is an
  interaction mode, which is the same line `20260921_config_panel_design.md` §4 draws.

  `shift-F` is **not** absorbed the way LINKPI's twelve bindings were. That absorption
  paid for a keyspace that had run out; these five have most of the alphabet free, so both
  doors reach the one picker (CP3) and no binding is removed.

  The panel and the picker menu moved out of `p2s_linkpi.js` into
  `js/fragments/p2s_config_panel.js`, and the generic components' smaller picker -- one
  kind, no display strings, no guarded items, no `menu_x` -- moved onto the shared one,
  which is a strict superset of it. `p2s_interactivep.js` records the opposite call for
  `updateBrushCursor` and `myUpdateDragRect`, which stay duplicated: those had measurably
  diverged (44% and 88% similar), and this had not diverged at all because the generic
  half did not exist yet.

- **`linkpi`: `ctrl-shift-s` selects the sticky-labelled nodes.** This is the reverse of
  `s`: the sticky set replaces the selection, so a set of labelled nodes can be picked
  back up as a selection and sent to linked views. Only sticky nodes that are still
  visible at the current stack level are selected. Neither the sticky set nor the label
  mode changes. The operation only replaces, with none of the other selection keys'
  ctrl/shift set operations: plain, ctrl and shift already set, add to and remove from
  the sticky set, so no modifier is left for those. This chord had duplicated `shift-s`
  since the settings panel took over its old label-mode cycle (see the `ctrl-shift-s`
  entry below), so no function is lost. It is still guarded with `preventDefault` (on
  Windows and Linux it is Firefox's screenshot shortcut).

  The four `linkpi` parity goldens were re-recorded. The keyboard help gains one line
  (31 → 32), and the recorded parameter list picks up the `palette` parameter from the
  F5 overlay theming. That list is not compared, which is why it went stale without
  failing.

- **`xyp`: `x_order=` / `y_order=` accept `'reverse'` and `'count'`.** `'reverse'` is
  the default sort, descending. `'count'` puts the values with the most rows first, with
  ties in the default order. Like `'spectral'`, both need a categorical axis and raise
  `ValueError` on any other kind. **The default (`None`, an ascending sort) is
  unchanged**, so existing plots render as before. With a shared axis in small
  multiples (`sm_shared={SM_X}`), the order is computed once over all the data and
  applied to every tile, as for `'spectral'`, so tiles don't each reorder by their own
  counts.

  `XYp` also gains `axisIsCategorical(axis)`, `axisIsNumeric(axis)` and
  `axisIsPeriodicTime(axis)`. These are the rules validation already used, moved out of
  closures inside `__validateInput__` into methods, so the interactive panel offers
  exactly the settings the constructor accepts.

- **`xypi`: settings-panel rows that change the render.** The generic views' panel
  had two rows (selection shape, tooltip), neither of which touched the plot. xypi now
  has nine more. Each starts on the value read from the view's `xyp`, and **a panel
  left untouched renders the view exactly as built** (the overrides are empty, not an
  equivalent restatement):

  | key | row | values | live when |
  |---|---|---|---|
  | `d` | distributions (*what they measure*) | off / x / y / x+y | always |
  | `p` | placement | auto / inside / outside | distributions on |
  | `b` | bins | auto, auto /4, /2, x2, x4 | a distributed axis is not periodic time |
  | `e` | aspect | none / equal / geo | both axes numeric (a time axis is not) |
  | `o` | dot opacity | 10 … 100 (linkpi's list) | opacity is not a column |
  | `c` | color scale | magnitude / stretched | color is a magnitude/stretched mode |
  | `g` | legend | off / right / bottom / top / left | there is a color |
  | `x` / `y` | x order / y order | sorted / reverse / by count / spectral | the axis is categorical |

  How the rows behave:
  - **What the distributions measure is part of the row's label** (`distributions
    (rows)`, `distributions (bytes)`), not a separate read-only row. A greyed-out row
    already means "unavailable" on this panel.
  - **Turning on an axis that had no distribution** measures what the other axis
    measured, or row counts if neither had one.
  - **Bins are multiples of xyp's own auto count**, which is derived from the plot's
    pixel size, so every option is already scaled to the view. The auto count is read
    from a probe render at the same settings rather than recomputed from a copy of the
    formula.
  - **A value the view was built with that the list doesn't carry** (an explicit bin
    count, a list `x_order=`, opacity 0.37, a legend dict) appears as an extra `#` item
    showing that value, or `as built`, as linkpi's pickers already do.
  - **If a setting is refused** (the component raises), it is logged and the row snaps
    back, and the view is left as it was.
  - **Stack levels:** only the frame on screen is re-rendered. The cache is emptied, so
    every other stack level picks up the new settings when it is next shown.
  - Dot size was left out on purpose. xyp's `dot_size` switches render mode between an
    int (pixel squares) and a float (circles), and it also drives the auto-bin count
    and the distribution-placement heuristic. A size menu would silently flip modes.

  **The mechanism is shared, not specific to xypi**:
  - `polars2svg/interactive_render_rows.py` (new, fully typed, no Panel import)
    declares `RenderRow` / `RenderRowSet` and xyp's row set. Most rows are a
    `ParamRow`: one parameter, with a fixed value for each label. These need no
    override code of their own. The legend, colour-scale and opacity rows are shared
    builders that read their starting value from the template. Only xyp's
    distributions group has custom code.
  - **Each row's key comes from one table**, `RENDER_ROW_KEYS`, so a setting has the
    same key on every view that has it: legend is `g`, colour scale `c`, labels `l`, and
    so on. The table covers the rows planned for the other views too.
  - One test suite checks every row set:
    - An untouched panel overrides nothing.
    - Each row's key is its table entry.
    - Every setting reachable in two panel moves renders without logging a warning that
      the view as built does not also log.
  - `_InteractivePBase` gains a `render_settings` dict parameter, a
    `_render_rows_cls_` hook, and overrides passed through `render_with()`.
  - The panel fragment gains an optional `getValue` read hook, so linkpi is unchanged.
  - histopi, timepi, chordpi and piepi get a panel like this by declaring a row set;
    all four do now (the next four entries).
  - The generic views' `h` help no longer says the panel holds only the selection-shape
    and tooltip rows. It also points at the key each row shows in its `[ ]`, because the
    row keys differ from view to view.

- **`histopi`: settings-panel rows that change the render.** The histogram view gets
  seven rows, on the same mechanism and keys as `xypi`'s. A panel left untouched still
  renders the view exactly as built.

  | key | row | values | live when |
  |---|---|---|---|
  | `t` | style | bar / boxplot / boxplot+swarm | the count row holds a numeric field |
  | `m` | count | rows / the view's own field | the view was built with a field, and it is not a boxplot |
  | `r` | order | largest first / smallest first / sorted / reverse | always |
  | `l` | labels | off / on | always |
  | `d` | distribution | off / on | not a boxplot, and the plot has room for the strip |
  | `g` | legend | off / right / bottom / top / left | there is a color, and it is not a boxplot |
  | `c` | color scale | magnitude / stretched | the color is a magnitude/stretched mode, and it is not a boxplot |

  - **The boxplot styles link the rows, using histop's own rules.**
    - A boxplot needs a numeric count field. Without one, histop draws bars instead,
      with only a log warning. So the style row is live only while the count row holds
      a numeric field, and the count row is greyed out while a boxplot is chosen.
    - A boxplot draws no legend, strip or colour, so those rows are greyed out with it.
    - Two new public histop methods state the rules the rows use:
      `numericCountField(count)` and `distributionStripFits()`.
  - **`stacked` is not offered.** `STACKEDBARp` draws exactly what `BARCHARTp` draws,
    because a categorical colour stacks either one. A view built with it shows
    `stacked` as its as-built value.
  - **The order row sets `order=` and `descending=` together.**
    - `sorted` and `reverse` order the bins by their own values (`p2s.LABELp`). They are
      the words xypi uses for the same two orders.
    - An order the row doesn't include, such as a field, shows as its as-built value,
      e.g. `by bytes, ascending`.
  - **The count row offers only rows and the field the view was built with**, not every
    numeric column, because in netflow data a numeric column is as often an identifier
    (a port) as a quantity.

- **`piepi`: settings-panel rows that change the render.** Six rows, on the same
  mechanism and keys. A panel left untouched still renders the view exactly as built.

  | key | row | values | live when |
  |---|---|---|---|
  | `t` | style | pie / donut / waffle | always |
  | `m` | count | rows / the view's own field | the view was built with a field |
  | `r` | slice order | largest first / smallest first | always |
  | `l` | labels | off / on | not a waffle |
  | `g` | legend | off / right / bottom / top / left | the colour is categorical or a spectrum |
  | `c` | color scale | magnitude / stretched | the colour is a spectrum |

  - **The gates are piep's own rules, exposed as two new public methods:**
    `Piep.styleDrawsLabels(style)` and `Piep.colorMode()`.
    - A waffle draws no slice labels.
    - A fixed colour, or a list of them, draws no legend.
    - A magnitude enum on a text field is categorical to piep, which logs a warning to
      say so. It therefore has a legend but no scale to swap.
  - `start_angle`, `donut_ratio`, `waffle_n` and `min_slice_deg` are left out on purpose.
    They are fine-tuning, not settings to flip while exploring.

- **`chordpi`: settings-panel rows that change the render.** Eleven rows, plus a twelfth
  when `node_color=` holds a magnitude/stretched mode. They use the same mechanism and
  keys, and linkpi's keys wherever linkpi has the same row. A panel left untouched still
  renders the view exactly as built.

  | key | row | values | live when |
  |---|---|---|---|
  | `h` | link shape | line / curve / bundled | always |
  | `u` | bundle strength | 0.5 / 0.85 / 1.0 | links are bundled |
  | `n` | node size | fixed / vary | always |
  | `z` | link size | none / nil / small / medium / large / vary | always |
  | `f` | node opacity | 10 … 100 | node opacity is not a column |
  | `o` | link opacity | 10 … 100 | link opacity is not a column |
  | `l` | labels | off / on | always |
  | `v` | label style | radial / circular | labels are on |
  | `m` | count | rows / the view's own field | the view was built with a field, and a size is `vary` |
  | `g` | legend | off / right / bottom / top / left | the link or node colour is data-driven |
  | `c` | color scale | magnitude / stretched | the link colour is a magnitude/stretched mode |
  | `C` | node color scale | magnitude / stretched | present only when `node_color=` holds such a mode |

  - **Node size offers only fixed / vary, not linkpi's six names.** chordp draws every
    size name except `'vary'` the same way, so four of those six values would have
    changed nothing. Link sizes do differ, so the link-size row keeps linkpi's list, where
    `none` hides the links.
  - **Count only has an effect through a `'vary'` size.** A re-render keeps the view's
    node order, which is what holds the nodes still on a drill-down, so changing
    `count=` cannot re-derive that order. The count row is therefore live only while a
    size row is on `vary`.
  - **The legend row can be live for a view coloured only by node.** chordp's legend
    shows the link colour when that is data-driven, and otherwise the node colour. A new
    public method, `ChP.colorIsLegendable()`, states that rule. The shared legend row
    now accepts a component's own version of this check.
  - **There is no order row.** chordp orders nodes only by its leaf walk or by an
    explicit list. `pos=` is preserved through every row change.

- **`timepi`: settings-panel rows that change the render, with time granularity first.**
  Five rows, on the same mechanism and keys. A panel left untouched still renders the
  view exactly as built.

  | key | row | values | live when |
  |---|---|---|---|
  | `q` | granularity | auto / the levels `Timep.timeLevels()` lists | there is a level besides auto |
  | `t` | style | bar / boxplot / boxplot+swarm | the count row holds a numeric field |
  | `m` | count | rows / the view's own field | the view was built with a field, and it is not a boxplot |
  | `g` | legend | off / right / bottom / top / left | there is a color, and it is not a boxplot |
  | `c` | color scale | magnitude / stretched | a magnitude/stretched color, and it is not a boxplot |

  - **Granularity offers `auto`, meaning the view's own resolution frame by frame, plus
    the levels timep lists as safe:**
    - linear levels whose spine fits the plot, then periodic levels whose cycle fits;
    - each no finer than the data resolves, and each drawing at least two bars;
    - all computed on the full frame.

    An explicit level becomes `time=p2s.tField(column, level)` and applies at every
    level of the stack, and every level it offers fits every drill-down. Choosing `auto`
    on a view built with a level hands the choice back to timep.
  - **Each level has a fixed key**, whichever levels a view offers: lower case for
    linear (`d` daily, `h` hourly, ...) and upper case for periodic (`W` day of week, `H`
    hour, ...). Levels use the names timep prints under the axis, from one shared table.
  - **On a periodic level the time-expand keys (`e`, `u`) do nothing**, because a cycle
    has no timeframe to widen. On an explicit linear level they expand by whole bins of
    that level.
  - Style, count, legend and colour scale follow histopi's rules. They are gated by
    timep's own new `numericCountField()`, because a boxplot needs a numeric count field
    and draws no legend and no colour.

- **`linkpi`: choosing a community-detection algorithm (`shift-d`, and a settings-panel
  row).** `d` runs the selected algorithm, `shift-d` opens a picker that only selects
  one, and `ctrl-d` still clears the colours. This is the same pattern as `b` /
  `shift-b` / `ctrl-b` for the background producer. The panel gains a
  `[d] community detection` row after `background producer`. The default is `louvain`,
  so an untouched view behaves as before. The choices:

  | label | what it is |
  |---|---|
  | `louvain` | resolution 1.0, the old behaviour |
  | `louvain (coarse)` / `louvain (fine)` | resolution 0.5 / 2.0: fewer, larger or more, smaller communities |
  | `label propagation` | networkx `fast_label_propagation_communities`, the fastest |
  | `greedy modularity` | Clauset-Newman-Moore; **asks before running above 8,000 nodes** |
  | `connected components` | not community detection, but often the first split wanted on a netflow graph |

  Everything is seeded where the algorithm is randomised, so pressing `d` twice gives
  the same colours. Each algorithm has its own confirmation key, so confirming greedy
  modularity is not carried over to another algorithm.

  The threshold comes from timings measured today on Barabasi-Albert and powerlaw-cluster
  graphs, n = 500 to 8,000 (recorded in `interactive_treatments.py`):
  - Louvain at every resolution stays under 1.0 s at n = 8,000.
  - Label propagation stays under 0.1 s.
  - Greedy modularity roughly quadruples with each doubling and reached 11.6 s at
    n = 8,000. It gets `GREEDY_MODULARITY` (`confirm_above=8000`); the rest keep
    `COMMUNITY_DETECTION`.

  Three algorithms were left out on purpose:
  - **Leiden:** networkx 3.6 only forwards it to other backends, so without
    igraph/leidenalg it raises `NotImplementedError`.
  - **k-clique:** its communities overlap, and one colour per node cannot show that.
  - **Girvan-Newman:** too slow to be interactive at any useful size.

  Other changes:
  - `apply_community_detection()` takes an optional algorithm label, and raises
    `ValueError` on an unknown one instead of silently running Louvain.
  - It is now annotated, so `interactive_controller`'s unannotated-function ceiling drops
    from 141 to 140.
  - The keyboard help gains a `shift-d` line. The four `linkpi` parity goldens were
    re-recorded for that line (32 → 33) and the new `community_algorithm` parameter;
    nothing else in them changed.

- **Tooltips abbreviate magnitudes, and only magnitudes.** The record count and a
  field's `N distinct` count use `unitize()` at 4 characters (`45.6M records`,
  `2.02K records`, `1.5K distinct`). Field values are abbreviated only when the field
  comes from a **measure** encoding and the column is numeric:
  - measure encodings are `count=` (timepi, histopi, piep, chordp, linkp), `dot_size=`
    (xyp) and linkp's `link_size=`, declared per view as `_tooltip_measure_encodings_`
    (linkpi has its own `_tooltipMeasures_`);
  - x, y, color, bin_by and relationships are left exactly as they are, because in
    netflow data they are as often identifiers as quantities, and port 8080 shown as
    `8.08K` is wrong, not just terse.

  `tooltip_fields=` chooses which fields are *shown*. Whether a shown field counts as a
  magnitude still depends on the encodings.

- **A configuration panel for `LINKPI`, on the `a` key**
  (`20260921_config_panel_design.md`, CP1-CP12). Nine rows -- arrows, timing marks,
  timing-mark spacing, labels, link shape, link size, link opacity, node size,
  background -- each showing what the view is *currently* doing, and each editable in
  place. `a` opens it and advances the row cursor, `shift-a` retreats, a row's mnemonic
  jumps straight to it, `space` cycles that row's value forward, `shift-space` backward,
  `Enter` opens the row's existing full picker, `esc` closes.

  **It is `info_str` made editable and given room, not a key-saving measure.** That
  framing is load-bearing: "free up keys" leads to a menu -- a thing you open, use and
  close -- while "a state display" leads to a thing you leave open while you work, which
  is what makes it worth building. The success criterion is whether you can glance at it
  and know how the view is drawn.

  **Twelve bindings are absorbed, and three left-hand bare keys come back.** `a`,
  `shift-a`, `ctrl-a`, `b`, `l`, `shift-l`, `ctrl-l`, `shift-o`, `ctrl-o`, `shift-p`,
  `ctrl-p` and `ctrl-shift-s` are gone; the free bare-letter set goes from `{i m o p}`
  -- all right-hand, so the standing "shortcuts stay left-hand because the right hand is
  on the mouse" rule could no longer be satisfied by any new binding -- to six including
  `b` and `l`. ctrl-a, ctrl-l, ctrl-o and ctrl-p are not merely unbound but
  **unguarded**: with no handler behind them there is nothing to `preventDefault`, so
  select-all, the address bar, Open File and Print go back to the browser.

  Points worth keeping:

  - **A row IS a menu kind**, so `space` cycles exactly the list `Enter` shows in full,
    from the one place the picker already reads. Absorbing the pickers is therefore a new
    entry point rather than a rewrite, and the interaction grades by how much you know:
    `space` if you know what you want, `shift-space` if you overshot, `Enter` if you do
    not know the options. Four kinds that had no picker -- arrows, timing marks, labels,
    background display -- gained one, so they work the same way.
  - **The commit is debounced ~300ms; it is not issued on every `space`.** This is the
    objection that would have broken the feature. The pickers navigate without rendering
    and commit once on `Enter`; a live panel renders every intermediate state, so cycling
    link shape `line -> curve -> flowmap -> off` would render **flowmap on the way past**
    -- a force layout whose cost grows faster than linearly on a netflow-scale graph.
    Debounced rather than Enter-to-commit, because tapping space and watching the graph is
    the interaction that makes the panel worth having.
  - **No walk-away auto-commit (`menuArmTimer`'s 2.5s) applies.** The pickers are
    transient-modal and the panel is persistent; one that committed and closed itself
    while you looked at the graph would be a bug. An explicit `esc` does flush, because
    closing inside the 300ms window is a normal thing to do.
  - **`shift` reverses, never `ctrl`** -- U2's lesson, *"the base key was never the
    problem, needing a ctrl chord for a variant was"*. The four `ctrl-a/l/o/p`
    reverse-cycles disappear into `shift-space`.
  - **Rows have prerequisites, and an unmet one greys the row *and* makes the cursor skip
    it.** Timing marks need a time field (they *are* the LinkP's `time=`), spacing needs
    the marks on, and the background row needs a layout-produced background. Greying
    alone would leave `space` silently doing nothing, which reads as the panel being
    broken rather than the setting being unavailable.
  - **Arrows and timing marks are two rows, not the one 4-state `a` cycle they replace.**
    That cycle flipped exactly one of the two per step, so reaching a given combination
    cost up to three presses; two rows reach any of the four in one.
  - **Modal for v1.** Non-modal -- only the panel's keys captured, everything else
    falling through -- is more useful, but re-opens the keyspace conflict the panel
    exists to close. Revisit only if modality proves annoying in use.
  - **Layout mode and layout operation did NOT become rows.** They are persistent
    selections, but they are inputs to an action (`g` / `w`) rather than descriptions of
    how the render is drawn, which is the line the panel draws. `shift-g` / `shift-w` are
    unchanged.

### Changed

- **`xyp`: automatic distribution bins on whole-number axes no longer leave gaps.** The
  automatic bin count is taken from the plot's pixel width. On an axis of whole numbers that
  gave bins a fractional number of integers wide, so some held none and others two, and a
  smooth distribution drew as a comb of spikes. `books_read_per_year` in the
  millionaire-habits survey put 27 values into 82 bins, 55 of them empty.
  - Every bin now holds a whole number of integers: one per bin when they fit, otherwise the
    fewest per bin that do.
  - Each bar is drawn under the values it counts: a bin of the integers a..b spans a−½ to
    b+½ of the axis, so the two end bars are half bars.
  - This applies to integer columns, float columns holding only whole numbers (a count
    read from CSV), and categorical axes (one bar per category when they fit).
  - Explicit bin counts and fractional data are unchanged. Periodic time axes keep their
    existing one-bar-per-unit bins.
  - The `distributions` golden was regenerated; its data is whole numbers.
  - **New: `p2s.DISTRIBUTION_AUTOBINp` with a count aims the automatic bins at that count**,
    e.g. `x_distributions=['books', p2s.DISTRIBUTION_AUTOBINp, 40]`. On a whole-number axis
    the bins still hold whole integers each. On a periodic axis they stay one per unit,
    and on fractional data you get that many bins. A count on its own still means that
    many equal-width bins. The pair used to be accepted and the count silently ignored.
  - **`xypi`'s bins row keeps this.** `auto x2` / `auto /4` scale the automatic bins
    through the pair above, rather than passing a bare count that brought the gaps back. On
    an axis already at one integer per bin, `auto x2` and `auto x4` stay there, since
    anything finer would leave bins empty.

- **`xyp`: the axis end labels are the axis label colour, not blue and red.** The min
  label was blue and the max red in both palettes. That suggests a low/high meaning the
  labels don't carry, so both now take the axis label colour (`#404040` light, `#c1c1c1`
  dark). The `('axis', 'min')` / `('axis', 'max')` colour slots remain, so
  `setColorOverrides()` can still pick the ends out.
  - 21 SVG goldens (and their PNGs) were regenerated: xyp, legend, smallp and the dark
    palette.
  - Every changed line differs from the old one only in that colour.

- **`histopi`, `timepi`, `piepi`: the selection-shape choice is gone.** Rectangle versus
  oval matters only where marks spread freely in two dimensions. These three views select
  bars and slices, which a rectangle already does. They lose:
  - the settings panel's `selection shape` row, so the panel opens on `tooltip`;
  - the `F` picker and its help line;
  - the oval drag: a drag is always a rectangle.

  `xypi`, `chordpi` and `linkpi` keep all of it. A new per-view `has_select_shape` param
  says which views are which. The `histopi` and `timepi` interaction parity goldens were
  re-recorded for this and nothing else: every diff is in `#keyboardhelp` (one line fewer,
  the panel line no longer names selection shape), plus the new param in the watch list.

- **`timepi`: each granularity is marked `(timeline)` or `(cycle)`.** The only
  difference between the two month levels was `monthly` versus `month`. The row and its
  picker now read, for example, `monthly (timeline)` and `month (cycle)`: the first runs
  Jan 2024, Feb 2024, …, the second folds every January into one bar. The label under
  the plot is unchanged.

- **`xypi`: distribution placement and bins are now set separately for x and y.** The
  single `placement` and `bins` rows each became two:
  - `x placement` (`p`) and `y placement` (`P`);
  - `x bins` (`b`) and `y bins` (`B`).

  A long time axis and a short numeric axis rarely want the same settings. Each row is
  live only while its axis has a distribution, and a bins row also needs the axis to be
  binnable (not periodic time). A placement the template named now shows as `inside` or
  `outside`, not `as built`.

- **Every "column not found" error now suggests the column you probably meant.**
  - `smallp(df, tmpl, 'country')` on a frame with `country_name` used to say "Unknown
    argument type: <class 'str'>". It now says `category_by='country' names a column the
    DataFrame does not have: 'country' -- did you mean 'country_name' or 'country_code'?`
  - The xyp, histop, piep, timep, linkp, chordp and spreadlinesp messages end the same
    way.
  - Suggestions rank the same name in another case first, then a column the name is part
    of, then close spellings (at most three). When nothing is close, a frame of a dozen
    columns or fewer is listed instead. Internal `__name__` columns are never suggested.
  - smallp now checks `category_by=` and `order=` given by keyword up front, instead of
    failing inside polars.
  - histop takes no t-field. `histop(df, p2s.tField('ts', p2s.PT_Hp))` said `bin_by field
    "ts|Hp" not found`, with no suggestion, since the column `ts` is there. It now says
    the field is a t-field and names the timep call that counts by it:
    `p2s.timep(df, p2s.tField('ts', p2s.PT_Hp))`.

- **`xyp`: a distribution spec that cannot mean anything is rejected, with a message that
  names the parameter.** Before, these failed with an unrelated error (`'int' object is
  not iterable`, a `ZeroDivisionError`, polars not finding the internal column
  `__xdists__`) or were silently accepted. Each message ends with what a spec may hold.
  Now rejected:
  - a spec with nothing to measure (`[10]`, a bare colour or placement);
  - `p2s.ROW_COUNTp` together with a column, which is ambiguous (the column used to be
    ignored);
  - a bin count below 1, or a bool as the bin count;
  - a height outside (0, 1];
  - a setting that is not a distribution setting.

  The docstring now also says that a top-level tuple is the same as a list. It used to
  claim a tuple meant one multi-field measure, which is spelled `[('c1', 'c2')]`.

- **Graph components: an enum a colour parameter does not accept is refused by name**
  (`node_color=p2s.COLOR_BY_SRC_NODE is not a constant node_color accepts`), rather than
  as an "unsupported type".

- **`linkpi`: picking a background producer no longer runs it — `b` does.** The
  producer picker used to run whatever you committed, which made it the only picker that
  acted instead of selecting. It now works like shift-w / `w` and shift-g / `g`: **shift-b
  selects**, **`b` runs** the selected producer (pressing it again recomputes the
  background, e.g. after moving nodes), and **ctrl-b clears** the background, whether it
  came from a producer or from a layout. The picker's `clear background` entry is gone,
  and so is `background_op_seq`, the counter that made re-picking the same producer run
  it again. The producers are reordered, and the first one is now the default:
  `neighborhood (spatial)`, `flow field (streamlines)`, `flow field (2 layers)`,
  `flow field (3 layers)`. The run happens off the event loop and the refresh on it,
  which the old commit path did not do. Esc still cancels only layouts, not a
  running producer.

- **`linkpi`: ctrl-d clears community colors; shift-d is unbound.** This matches ctrl-b,
  so ctrl clears in both places. Shift-d is being kept free for a future picker of
  community-detection algorithms.

- **`linkpi`: the settings panel gains three rows for the action keys**: `[g] layout
  shape`, `[w] layout operation` and `[f] background producer`. They go between
  `tooltip` and `background`, so `background` stays last (the backward-wrap test relies
  on that). Each row reuses its picker's menu, so shift-g / shift-w / shift-b and the
  panel write the same param. The producer row uses `f` because `b` is taken by the
  display row, and `k` would have been unreachable: the panel treats `j`/`k` as
  cursor keys before it looks at row letters.

- **"Appearance panel" is now the "settings panel"** in every view: the header
  (`settings:`), the help text, and the README. The name no longer fit once the panel
  also held action settings.

- **`linkpi` degree key `0` now means 100 and up.** It used to select degrees from 100
  up to (but not including) 10,000, so a hub with 10,000 or more neighbors could not be
  selected at all.

- **`linkpi`'s `h` help was rewritten** from 45 lines to 31. Shift/ctrl variants now sit
  on their key's line. Two tags defined once at the top replace the explanation that
  used to be repeated: `[[p(cs)^2]]` for the selection modifiers (plain replaces, ctrl
  adds, shift removes, ctrl-shift intersects) and `[[selected matters]]` for commands
  that act on the selection if there is one and on everything otherwise. Row letters and
  picker navigation are no longer listed, because the panel and pickers show their own.
  **The seven parity goldens were re-recorded for this help text and the panel rename,
  and nothing else changed.** Every diff was in `#keyboardhelp` and the `#svgparent`
  text that starts with it. The only param-side change is that `background_op_seq` is
  gone from the four `linkpi` watch lists.

- **The seven interaction parity goldens were re-recorded**, for two DOM additions and a
  help-text change and nothing else. Every view gains a `#tooltip` group; the five generic
  views also gain `#configpanel`; and the `h` overlay gains the panel's lines. **The param
  side is byte-identical** -- zero write differences, zero write-count differences and zero
  gesture differences across all ten goldens -- which is the parity oracle saying that
  nothing crossing into Python changed. That is also the empirical form of the default-off
  argument: with the tooltip off, a hover issues no round trip at all.

- **`info_str` is shorter: `N Selected | layout_mode | layout_operation`.** The label
  mode and the background state moved into the configuration panel and came out of the
  status line with it. Layout mode and operation stay, because they did *not* become
  panel rows -- dropping them too would have left them with no on-screen display at all.

- **`ctrl-shift-s` no longer cycles the label mode** -- that is the panel's `labels` row.
  The chord still reaches the sticky-label handler, where it now takes the `shift`
  branch and removes the selection from the sticky set, exactly as `shift-s` does. Called
  out rather than left to be discovered: an absorbed binding that quietly starts doing
  something *else* is worse than one that stops working.
  *(Superseded: the chord now selects the sticky-labelled nodes -- see Added.)*

- **Re-recorded the four `linkpi` parity goldens** (`linkpi`, `linkpi_menu`,
  `linkpi_search`, `linkpi_wheel_multiplicity`). The diffs are the intended change and
  nothing else: the new `#configpanel` element (so `#svgparent` gains a child), the
  shorter `#infostr`, the rewritten keyboard help, and the five new params. The wheel
  golden's `write_counts` are untouched, which is the invariant that file exists for.

  `linkpi_menu`'s gesture also changed, from `ctrl-l` to `shift-w`. `ctrl-l` opened the
  link-size picker and the panel absorbed that entry point, so the old gesture now falls
  through the binding chain and opens nothing -- it would have been tracing the absence
  of a menu. `shift-w` reaches the same state machine through a door that still exists.

  A JS-only overlay is structurally invisible to these goldens -- the digest is taken
  after a gesture settles, which is why `#selbox` and `#drag_rect` went uncovered for as
  long as they existed. The panel is that shape, so its tests were written rather than
  inherited: `tests/interaction/test_config_panel.py`.

- **`LINKPI` / `LINKPI_GPU` ported to `JSComponent`. The migration is complete —
  no view in the package derives from `ReactiveHTML` any more** (PLANNING.md W1).
  The largest contract by a wide margin: 26 scripts, ~37 KB of JavaScript, a
  12.5 KB `myOnKeyDown` with ~50 bindings, and four layout-preview shapes.

  The handler bodies were converted mechanically rather than retyped, because at
  that size a transcription slip is the likeliest way to break something no test
  covers. Element names are unchanged for the same reason — every id'd node
  becomes a closure `const` of exactly that name — which is why `svgparent` is the
  root's name here where the smaller modules say `root`.

  With the last view ported, the scaffolding goes too: **`p2s_reactive_base.py` is
  deleted** (`P2SReactiveHTML` existed only to re-seed child params past Panel's
  HTML sanitizer, and the ESM path has neither), along with `_withGpuScripts_`,
  `_GPU_RENDER_JS_` and `_GPU_PAYLOAD_JS_`. `ReactiveHTML` is still imported for
  one `isinstance` in `panelize()`, which accepts third-party views through the
  `panelWrapper()` extension point.

- **`_WS_PAYLOAD_INFLATION_` collapses back to a single rate, 1.25.** The two-rate
  scheme existed only because a half-migrated layout held both kinds of view.
  Re-measured now that every view is ESM, on a 60k-row `xypi`: `mod_inner`
  1,139,906 B → document 1,430,387 B, **1.25×**, with no `data:image/svg+xml`
  copy anywhere. It was 2.5× under `ReactiveHTML`, which shipped the SVG twice.

- **The five generic components ported to `JSComponent`.** `TIMEPI`, `HISTOPI`,
  `XYPI`, `CHORDPI`, `PIEPI` and their `*_GPU` subclasses — ten classes, and the
  largest contract so far at 19 scripts and ~16 KB of JavaScript. **`LINKPI` is
  the only view left on `ReactiveHTML`.** All three generic parity goldens pass
  unchanged.

  `interactive_controller.py` loses 468 lines. Five near-identical template and
  script pairs become **one** shared ESM module: what was substituted into each
  class's own copy — the root `<svg>`'s id and the pre-laid-out keyboard-help
  overlay — is read from the new `svg_parent_id` / `kbd_help_svg` params at render
  time instead. `_bindInteractivePText_`, `_bindInteractivePScripts_` and
  `_bindInteractivePGpuScripts_` go with them.

  `myOnMouseWheel` is **not** carried over. It was unreachable: no `onwheel`
  attribute bound it, no param shared its name, and nothing called
  `self.myOnMouseWheel()`. The wheel has always been handled by the non-passive
  listener `render` attaches to `#screen`, which is ported as-is.

- **The generic components' selection-shape picker now has a highlight test.**
  `test_F_opens_the_selection_shape_picker` read the menu's *text*, which an
  off-by-one highlight does not change, and the parity goldens cannot see it
  either — the DOM digest records `#pickermenu`'s tag, child count and text, and a
  misplaced highlight changes none of the three. A mutation shifting every
  highlight down one row passed the entire suite. LINKPI has had this covered all
  along; these components share the row geometry but not the tests.

- **`SLPI` / `SLPI_GPU` and `STACKCONTROLI` ported to `JSComponent`.** Three of
  the five interactive contracts are now on the ESM API; `_InteractivePBase`
  (the five generic components) and `LINKPI` remain. Both parity goldens pass
  unchanged and no interaction test needed an edit.

  The two shared fragments carried over as designed — `p2s_dom.js` unchanged,
  `p2s_gpu_mount.js` picking up `SLPI_GPU` with no edit at all, which is the
  first evidence that the `*_GPU` scaffold generalises rather than having been
  fitted to SMALLPI.

  Two per-contract details worth recording:

  - `STACKCONTROLI`'s keyboard-help overlay was a module constant concatenated
    into `_template`. An ESM module has no markup to concatenate it into, so it
    travels as a new `kbd_help_svg` param. Same bytes on the wire (the template
    shipped per view too), and the markup stays out of the JavaScript.
  - `SLPI`'s rubber band is deliberately **not** shared with LINKPI's yet.
    LINKPI draws an oval as well as a rect and parks the band off-canvas when
    idle; the generic components encode a different set of modifier states.
    Phase 4/5 decides whether a common implementation actually falls out, rather
    than forcing one now.

- **`#drag_rect`, SLPI's selection rubber band, now has tests** — the same gap
  `#selbox` had on SMALLPI, and for the same reason: `InteractivePage.drag_rect()`
  reads `#drag`, which is LINKPI's element, so nothing in the suite had ever
  looked at SLPI's. Covers geometry in both drag directions, clearing on release,
  and the stroke colour that encodes the set-operation.

  The colour tests deliberately take no focus first. LINKPI's band colours come
  from `data.ctrlkey`, which only its `myOnKeyDown` sets, so a modifier pressed
  while focus is elsewhere never reaches the band — that path is where the two
  dead colours of **U8** hid. SLPI reads `event.shiftKey` / `event.ctrlKey`
  straight off the mouse event, so its colours are correct without focus, and
  that difference is now asserted rather than assumed. Mutation-tested: a
  reconstruction of the exact U8 typo (`shftkey`) is caught.

- **`SMALLPI` / `SMALLPI_GPU` are the first views on Panel's 2nd-generation (ESM)
  component API.** `_template` and `_scripts` are gone; the browser half is
  `polars2svg/js/p2s_smallpi.js` plus two shared fragments. Behaviour is
  unchanged — the parity golden recorded from the `ReactiveHTML` implementation
  passes against the port untouched, and **none of the 234 pre-existing
  interaction tests needed an edit**, which was the gate condition.

  Three things simply stop existing, rather than being reimplemented:

  - `P2SReactiveHTML._init_params()`. `mod_inner` goes through the constructor
    like any other param now. It could not before: bound as a content
    `${mod_inner}` it was a Panel *child*, and `_init_params()` both dropped
    children from the initial data model and ran plain string params through
    panel's HTML sanitizer, which strips an SVG to nothing. The ESM path has
    neither. (`P2SReactiveHTML` stays for the four contracts not yet ported.)
  - The subtree rebuild. With no `Child` params, `render()` runs once per mount,
    so the scripts' defensive `state` re-seeding became plain initialisation.
  - The six jinja GPU head/tail constants and `_withGpuScripts_`, replaced by one
    `if (model.use_webgpu)` branch in `js/fragments/p2s_gpu_mount.js`. The
    subclass split is unchanged, so an SVG view still ships none of the ~14 KB
    runtime.

  **Measured on the wire** (60k-row render, panel 1.9.2 / bokeh 3.9.0), which was
  the open question the spike existed to answer:

  | view | mod_inner | document | per byte of SVG |
  | --- | --- | --- | --- |
  | `SMALLPI` (ESM) | 768,249 B | 947,649 B | **1.23×** |
  | `XYPI` (ReactiveHTML) | 1,139,912 B | 2,913,305 B | **2.56×** |

  An ESM view has no child, so the base64 `data:image/svg+xml` copy is gone and
  the SVG ships once. The cost is a fixed **+3,059 bytes per view** (the ESM
  module is larger than the template plus script table it replaces), which a
  render of more than ~2.4 KB of SVG already repays.

  `_warnOversizePanelPayload_` therefore charges each view its own rate —
  `_WS_PAYLOAD_INFLATION_` 2.5 for `ReactiveHTML`, 1.25 for ESM, conservative for
  anything unrecognised. A flat rate would have warned at half the real limit for
  ported views, and every layout holds both kinds until the migration finishes.

- **`#selbox`, SMALLPI's selection rubber band, now has tests.** It had none: it
  is browser-only state, and it only exists *during* a drag, so the parity
  goldens cannot see it either — they digest the DOM after the gesture, by which
  time `myOnMouseUp` has hidden it. A mutant that never drew the box passed the
  goldens and the entire suite. Two mid-drag assertions cover appearance,
  min/abs geometry in both drag directions, and clearing on release.

- **Groundwork for the `ReactiveHTML` → `JSComponent` migration (PLANNING.md W1),
  with no change to what any component does.** Phase 1 of the plan: build the
  seams the port needs and record what the components do *before* anything moves.

  - **New `polars2svg/p2s_esm.py` and `polars2svg/js/`.** The project's
    JavaScript is moving out of Python string literals into real `.js` files,
    which ruff/mypy/bandit cannot see but an editor can. `p2s_esm.esm(*names)`
    concatenates fragments into one ES module. **Concatenation rather than
    `import`**, because `ReactiveESM._render_esm()` only emits a *URL* for a
    file-valued `_esm` when it is the class's `_bundle_path` *and* a real server
    session exists — otherwise it inlines the text into a blob URL, which has no
    base for a relative specifier. A sibling `import` would therefore work under
    `panel serve` and fail in a notebook, which is the primary target. `panel
    compile` is the supported alternative and needs node + esbuild.
  - **`P2S_GPU_JS` is the first asset moved**, from a 362-line raw string in
    `p2s_webgpu_runtime.py` to `js/fragments/p2s_gpu_runtime.js` — byte-identical,
    verified against the previous revision. One copy now feeds both the Panel
    views and `standalone_html()`, which is why fragments must stay `export`-free.
  - **New `tests/view_js_utils.py`**, the seam between ~45 assertions and however
    a view carries its JavaScript. `component_js`, `component_script`,
    `component_markup`, `component_node_ids`, `named_scripts` and `has_script`
    read `_scripts`/`_template` today and an `_esm` module after a port, so each
    assertion site changed once, now, rather than during the port.
    `component_script` brace-matches a named function out of an ESM module so
    that an assertion *about* `menuCommit` cannot pass on text that happens to
    live in `myOnKeyDown`.
  - **New `tests/interaction/test_param_trace_parity.py` and
    `tests/interaction/parity/*.json`** — 10 recordings of what each of the five
    contracts does. Every JS→Python hop in this codebase is a param write plus a
    `param.watch`, so a gesture's param writes are its observable behaviour;
    the DOM digest beside them covers the picker menu, brush cursor, search
    buffer and selection labels, which never cross into Python. Because each
    contract cuts over in place there is no second implementation to diff against
    at port time, so these files are the only durable statement of the
    "before". **They are recorded once and must not be re-recorded to make a port
    pass.**
  - `panelize()` now accepts `panel.custom.ReactiveESM` alongside `ReactiveHTML`,
    so porting a view is a change to that view alone.
  - `tests/interaction/interaction_harness.py` resolves the interaction root by
    bare id *or* Panel's per-model suffix. `ReactiveHTML` rewrites `id="svgparent"`
    to `id="svgparent-p1015"`; an ESM view emits it bare, and `suffix` then
    resolves to `''`, which leaves every other lookup in the harness correct
    without a branch.

### Deprecated

- **`chordp`: `color='src'` / `color='dst'` are deprecated** in favour of
  `p2s.COLOR_BY_SRC_NODE` / `p2s.COLOR_BY_DST_NODE`. They still work, drawing the same
  thing, when the frame has no column of that name, and warn once. A column named `src` or
  `dst` is the field, as before.

### Fixed

- **`chordp`, `linkp`, `spreadlinesp`: leaving out `relationships=` names the problem.**
  It used to fail with `TypeError: 'NoneType' object is not iterable`, from inside the
  loop that expands tuple endpoints. It now raises the same `ValueError` an empty list
  already did: `…relationships must be specified`. This closes the 0.3.0 known issue,
  which named only chordp; linkp and spreadlinesp failed the same way.

- **`xyp`: several distribution fields draw their outlines in the order you name them.**
  - With `x_distributions=['a', 'b']` (or a `y_distributions=` of several fields), each
    field's outline is drawn over the ones before it, so `['b', 'a']` puts `a` on top.
  - The order used to come from a Python `set` of the fields' colours and from a sort that
    tied on every bin. That sort doesn't keep tied rows in order. So the same call could
    stack the outlines either way, and the SVG differed from one render to the next. It
    showed up as an occasional failure of a test comparing two identical renders.
  - `df_x_distribution` / `df_y_distribution` now come out in the same order every time,
    and carry a `__xdists_order__` / `__ydists_order__` column holding each colour's rank.

- **`histop`: a null bin with `color=` set draws its bar, and reads `(null)`.**
  - A coloured (stacked) histop dropped the null bin's segments, leaving an empty row
    where the bar should be. Bins were matched with polars' default, under which a null
    never equals a null. The stacked-bar joins now match nulls; timep's vertical stack
    gets the same fix.
  - A null bin, slice or legend entry is now labelled `(null)`, as linkp labels a null
    node. It read `None`, which is also how a real text value `"None"` reads. The
    millionaire-habits survey's `tax_planning_behavior` has both (26,833 `"None"`, 11,447
    null), and drew two bars labelled `None`.
  - A `/` search for the null bin is now `/null`.

- **Interactive views: the `h` keyboard help lines up and is no longer cut off.**
  - SVG drops a text line's leading spaces, so in xypi, histopi, timepi, chordpi and
    piepi every indented `..` row rendered one character left of the rows above it.
    linkpi already avoided this; all six views now share one help builder that keeps
    every space.
  - The indented rows' labels are now padded by code, not by hand. `in the panel ...`
    had been one character wider than the rows under it.
  - xypi's `shift-e` / `ctrl-e` time keys are now indented rows instead of widening the
    key column.
  - The help (~790px) was clipped to the view, so on a 160px piepi most of every line was
    lost. It now extends past the view's edge while the view has focus, the same way the
    settings panel does.
  - The help text is now escaped (linkpi's says `&intersect`).
  - `stack_controli`'s help uses the same builder. Its `ctrl+shift+c` key cell was wider
    than `h` and `c`; `ctrl-shift-c` is now an indented row under `c`. The
    `stack_controli` parity golden was re-recorded for the new help text.

- **`histop`: the bars no longer touch the distribution strip, and a drag selects only
  drawn bars.**
  - The bars were allowed to end exactly on the strip's top edge. When bins were cut off,
    the "+N more" indicator under the last bar landed on the strip.
  - The bars now stop 3px above the strip, and the indicator clears it too.
  - Separately, `recordsAt()`, `filterByRectangle()` and `filterByOval()` checked which
    bars fit against the whole canvas height, not the space above a bottom legend. A
    drag over the bars could then select bins that were never drawn.
  - The render and all three hit tests now share one rule. Across 1,200 sizes and legend
    placements, 214 renders had touched the strip and 353 drags had reached undrawn bins.

- **`xyp`: two or more distribution fields counted every row once per field.** With
  `x_distributions=['a', 'b']` over a single x and y, xyp copied every row once per field.
  The distributions need those copies, but everything else read them as well:
  - dots: a row-count colour of 2 read as 4, and dot-size sums doubled;
  - lines: each line was drawn twice;
  - hit-testing: `recordsAt()` and the drag filters returned each record twice, so
    brushing and tooltips saw duplicates;
  - the other axis: `y_distributions=p2s.ROW_COUNTp` (or one field) counted each row
    twice.

  The extra copies are now dropped once the distributions are computed. Each field's bars
  are unchanged, and two x columns still make two sets of dots.

- **`smallp`: xyp lines in the Remainder and "All" panels ran across categories.** A
  panel that holds several categories chained every category's points into one line per
  `line=` value. The line zig-zagged between categories and read as a filled area. smallp
  now passes its category field(s) to the panels as `line_split_by=`, so a mixed panel
  draws one line per category in the colours the categories' own panels use.
  - Single-category panels are unchanged.
  - A list or dict `category_by` names no column, so its mixed panels still merge.

- **`xyp`: a time-zone-aware datetime column raised `SchemaError`.** Any column with a
  zone could not be plotted at all, including one parsed with `%z`. It is now drawn as
  wall-clock time in its own zone, so a `UTC` column is labelled in UTC and an
  `America/New_York` column in New York time. To see another zone, `convert_time_zone()`
  the column before plotting. Also fixed:
  - `x_range=` / `y_range=` accept aware bounds; each is converted into the axis
    column's zone.
  - The interactive time keys (`u` / `e`) work on an aware column.
  - `recordsAt()` still returns the rows with their zone intact.

- **`smallp`: an xyp's shared colour or size scale (`sm_shared={SM_COLOR}` /
  `{SM_COUNT}`) was stretched by a hidden render of the whole frame.** Where categories
  overlap on a pixel, the scale ran up to their combined value, which no panel draws, so
  every panel read paler (or its dots smaller) than it should. smallp also rendered its
  template once more on the whole frame for nothing; it now renders only its panels.

- **`spreadlinesp`: a highlighted node packed into a cloud showed nothing**, so a
  selection arriving from a linked view vanished in a dense bin. The cloud's pill now
  takes a highlighted circle's emphasis: the wider ring when some of its members are
  highlighted, the ring and the near-opaque fill when all are.

- **`histop` / `timep`: a negative `count=` is drawn as zero, and says so.** A bin
  whose count sums below zero is clamped to zero, with a one-time warning naming the
  component, the count field and the bins. It used to draw as zero silently, and only
  for simple bars. In a stacked bar a negative segment ran the bar past the end of its
  axis (histop) or knocked the stack off its baseline (timep); each segment is now
  clamped on its own. A negative bin now sorts as zero under the default `order=`.

- **`histop` / `timep`: a stacked bar whose segments summed to zero wrote `NaN` into
  the SVG.**

- **`histop` / `timep`: a stacked bar could end in two "misc" segments.** One was the
  `'(other)'` pool, the other an unlabelled block, in the default colour, of the segments
  too thin to draw. They are now one segment, in `'(other)'`'s colour, at the end of the
  bar.

- **`histop` / `timep`: a colour value could be named in the legend and drawn nowhere.**
  Values were pooled into `'(other)'` against the canvas size, not the plot. A value
  just wide enough for the canvas was then too thin for a plot narrowed by a legend or
  axis labels. Pooling is now checked against the plot the bars are drawn on.

- **`histop` / `timep`: stacked-bar segments were written at full float precision**
  (`x="45.698630136986296"`). They are now written to 0.1 px like simple bars, and
  adjacent segments still meet exactly. **This changes the SVG text of every stacked
  bar, not its appearance.**

- **`xyp`: a null in the colour, size, opacity, distribution or line field removed the
  whole row.** A row with a perfectly good x and y lost its dot, its category on a
  categorical axis, and its share of the axis extents. Now only a null x or y drops a
  row:
  - a null colour draws in the default colour;
  - a null size or opacity draws at xyp's default (radius 1, opaque);
  - a null in a distribution field adds nothing;
  - a null line field keeps the dot but joins no line.

  **This changes renders whose extra fields have nulls.** A categorical legend no longer
  crashes when the colour field holds a null, which that change would otherwise have
  exposed.

- **`xyp`: a periodic time axis on a narrow plot drew no labels at all.** When even the
  coarsest labelling did not fit -- a whole cycle at 128 px left 9 of the 17 periodic
  types with bare axes -- nothing was drawn. The axis now keeps every k-th of that
  labelling's main labels, spaced to fit: a year of months at 64 px reads jan, apr, jul,
  oct.

- **`xyp`: a line whose width or opacity follows the mean of a field did not match the
  dots it joins.** It was scaled against its own range of values, and the dots against
  theirs, so one value drew at one size as a dot and another as a line. The line now uses
  the dots' range.

- **`xyp`: under `color=(field, p2s.CSETp)`, a pixel holding several categories took the
  colour of a category named "-1".** It now takes the default colour.

- **`xyp`: some periodic axes drew a gridline twice.** At 00:00 and 12:00 on the widest
  `PT_H_M_Sp` zoom, and on every month's first day at the closest `PT_m_dp` and
  `PT_m_d_Hp` zoom, a tick sat on top of the major line and showed as a stub.

- **`spreadlinesp`: a null timestamp crashed the render.** One row with no time raised
  `TypeError` while the time bins were sorted. That row is now left out, so the picture
  is the one deleting it would give. Nulls also no longer count as a time of day when
  choosing the level, so midnight-only data stays daily.

- **`timep`: a time-of-day level on a `Date` column failed with polars' own error.** For
  example, `('d', p2s.PT_Hp)` failed with "`hour` operation not supported for dtype
  `date`", and `('d', p2s.LT_Y_m_d_Hp)` with a `date_range` error. It now raises
  `InvalidSpecError` naming the level and the column. This covers all 17 levels that
  read an hour, minute or second.

- **`timep`: a level too fine for the plot drew a blank chart, silently.** For example,
  `PT_H_M_Sp` at 512 px lays 86,400 bars under a pixel wide each. It now warns, naming
  the level, the number of bars and the plot width.

- **`timep`: a linear boxplot's swarm was never capped.** `swarm_max_pts` was applied per
  distinct timestamp rather than per bin, so a monthly bin could draw 183 dots against a
  cap of 50. It now caps each bin, as histop and periodic timep always did.

- **`linkp`: with a colour scale on both the links and the nodes, the legend's range took
  in the node values.** For example, a legend of link row counts titled "rows" ran from
  1 to 32 because 32 was a node's sum, and a `smallp` sharing colours (`SM_COLOR`) spread
  the links over the same wrong range. The scale now belongs to the links, which the
  legend describes. The nodes still spread over their own range.

- **`linkp`, `chordp`, `spreadlinesp`: a misspelt colour field is now an error.** Before:
  - in `linkp` and `chordp`, a `color=` naming no column drew everything in the default
    colour;
  - in `spreadlinesp`, a `node_color=` naming no column coloured every node by its name;
  - in `linkp` and `chordp`, a misspelt field inside a tuple spec such as
    `('categroy', p2s.CSETp)` failed inside polars with an error naming neither the
    parameter nor the spec.

  Each now raises a `ValueError` that names both. `chordp` still accepts `color='src'`
  and `'dst'` when no column has that name.

- **Interactive views: a modifier released as the mouse button came up was often
  lost.** Letting go of the key at that moment is the natural way to do it, but each
  operation was read from the modifier keys after a round trip to Python, and the
  release had already cleared them by then. So:
  - in `linkpi`, a ctrl-, shift- or ctrl-shift-drag replaced the selection instead of
    adding, subtracting or intersecting;
  - in `linkpi`, a shift-click on a selected node did not deselect it, and a ctrl- or
    shift-click on an unselected node did not add or remove it;
  - in every other interactive view (`xypi`, `histopi`, `timepi`, `piepi`, `chordpi`,
    …), a shift-drag kept the records in the box instead of removing them.

  The release now waits until the operation has been applied. The drag band's colour
  was right throughout, so it named an operation that then did not happen.

- **`chordp`: a `node_color=` that depends on the data drew every node the default
  colour.** This covered all of them:
  - a text or numeric field;
  - `(field, p2s.CSETp)`;
  - the `CMAGNITUDE_*` and `CSTRETCHED_*` statistics;
  - `CSET_MAGNITUDEp` and `CSET_STRETCHEDp`;
  - `CROW_MAGNITUDEp` and `CROW_STRETCHEDp`.

  A legend still drew those categories or that colour scale, so it described colours
  the ring did not show. In `chordpi`, the node-colour-scale setting changed nothing.
  Each node is now coloured from its rows, as `linkp` colours it: every row that names
  the node at either end.
  - **Text field or `CSETp`:** a node whose rows hold one category takes that
    category's colour.
  - **Statistic:** a node's colour comes from the statistic over its rows.

  If the links also carry a colour scale, the legend's range stays theirs.

- **`chordp`: `color='src'` and `color='dst'` did nothing.** Each link now takes its
  source's (or destination's) node colour, as documented. A frame with a column named
  `src` or `dst` still colours by that column, as before. The `chordp` docstring also
  said `node_color=None` colours nodes by name. It draws them in the default data colour,
  and the docstring now says so.

- **`xyp`: a datetime axis that did not start at midnight labelled its gridlines with the
  wrong times.** Every gridline was placed as if the axis started at midnight. On an axis
  running 06:00 to 18:00, "06:00" was drawn where 12:00 is. On a 09:30 to 11:00 axis,
  every label was shifted 9½ hours, off the plot, so the axis showed no times at all. The
  gridlines also ran on to the end of the last day, past the plot. A check meant for
  `Date` columns caught datetimes too, because `datetime` is a subclass of `date`. Axes
  whose data started at exactly midnight were unaffected, which is why this went unseen.

- **`xyp`: axis labels were cut off at the canvas edge.** On a categorical y axis the top
  category's label was drawn with its text above the canvas, so only its bottom 2 px
  showed. It now sits one text height inside the plot. And a time label whose gridline
  is too close to the canvas edge for its text is now left off, rather than drawn cut in
  half: for example "2026" on a 96 px wide years axis.

- **`histop`: bins with equal counts came out in a different order on every render.**
  Bars were sorted by count alone, and bins that tied were left in the order polars'
  unordered, multithreaded `group_by` produced. Three bins of two rows each came out in
  all six possible orders over thirty identical calls, so re-running a cell or
  re-rendering a `histopi` view reshuffled them. Ties now sort by the bin's own value,
  A to Z, with a missing value last. That is the same order `order=p2s.LABELp` uses.

- **`timep`: a null timestamp changed the time granularity.** The check for how finely
  the data resolves time counts distinct hours, minutes and seconds, and it counted a
  null as one more. So midnight-only data with a single null row looked sub-daily and
  was drawn in hourly bins, with 192 gridlines where there should have been two daily
  bars. `timeLevels()` counted bars the same way and offered a yearly level for two days
  of data, the null making the "second bar". A null timestamp now draws, and offers,
  exactly what deleting its row does.

- **`xyp`: an empty or all-NaN plot printed "None" at both ends of both axes.** An axis
  with no rows now leaves its end labels blank.

- **`xyp`: an axis with no range was labelled from the rows the other axis's range
  kept.** Rows outside a range are dropped, but the axis without one still spans all the
  data, and its dots are placed on that span. Its labels and grid lines were read from
  the rows that survived instead. So on data where `value` rises through a year,
  `y_range=(150, 199)` kept September to December and relabelled a January-to-December x
  axis as September to December, while the dots stayed where January to December put
  them. It affected date, datetime, periodic (t-field) and categorical axes. Numeric
  axes were already labelled from the drawn window.

- **`xyp`: passing any range switched a `Date` axis to datetime labels.** This happened
  even with a range equal to the data's own extent. The ends showed datetimes and the
  middle showed the span ("20y") instead of the column name. A midnight bound on a
  `Date` axis is now labelled as a date. A bound with a time of day keeps it, because
  the window really does start part way through that day.

- **`xyp`: periodic time axes drew wrong and overlapping labels.**
  - On `PT_H_Mp`, at its finest zoom, every quarter hour was labelled "30", so 10:15 and
    10:45 both read as 10:30.
  - On `PT_DoW_H_Mp`, hour 0's label was printed over the weekday name.
  - On `PT_d_H_Mp`, hour 0's label was printed over the day number. At its finest zoom,
    minute 0's label was also printed over every hour's.

  The same code draws a periodic y axis, so it is fixed too. The tests for these axes
  used to reach each label case at random and assert nothing. They now render every case
  of every periodic enum and check each label against the calendar time at the pixel
  where it is drawn.

- **The settings panel and its pickers were cut off on small views.** Both are drawn
  inside the view's root `<svg>`, which clips to the view, and both are sized to their
  text rather than to the view. At the components' default sizes the panel is wider than
  `histopi` (128 px), `piepi` (160 px) and `linkpi` (256 px). `xypi`'s render rows made it
  wider than `xypi` (256 px) too, and cut off their value column. A picker opened from the
  panel is drawn to the panel's right, so on those views it started outside the view and
  could not be seen at all. In a grid there was a second problem: the next view in the
  layout painted over whatever did get out.

  Now, while the panel or a picker is open **and the view has focus**, the overlays may
  extend past the view, and the view is raised above its neighbours:
  - Moving the pointer onto another view gives that view focus. The first view's panel
    stays open but is clipped back to its own box, and it comes back in full when you
    return.
  - Nothing else extends past the view. The views park some elements outside their own
    area, such as the hidden keyboard help at `x = -1000` and the idle drag band at
    `(-10, -10)`. So the clip area becomes the view plus the two overlays' boxes, rather
    than being removed.
  - The change is in the shared `js/fragments/p2s_config_panel.js`, so `linkpi` gets it
    too.

  Every browser fixture was 400×300, which is why nothing caught this. The new
  `tests/interaction/test_panel_overhang.py` runs on a `default_size_grid` fixture: all six
  views at their default sizes, in two rows. `InteractivePage.overlay_is_on_top()` checks
  that an overlay is the topmost element at its corners and centre. The `h` keyboard help
  has the same defect and is not fixed here. It is 790 px wide on the generic views, so
  it is still clipped on all of them.

- **`xyp` accepted `aspect=` on a periodic time axis, and could then crash.** A
  `p2s.tField(col, PT_*)` axis (day of week, hour, ...) passed the "numeric axes" check,
  because the column it derives is an integer. A linear time axis or a raw datetime
  column was already refused.
  - Usually the result was a meaningless ratio, such as days of the week against bytes.
  - When the frame covered a single period, `aspect='equal'` padded the axis to
    fractional bounds, and labelling it raised `KeyError: 0.5`.

  The axis now counts as temporal: `aspect=` raises the same `ValueError` as for any
  other time axis, and `axisIsNumeric()` returns False. That also greys out `xypi`'s
  aspect row on such an axis, instead of offering values that could only fail. The new
  render-row test suite found this the first time it ran.

- **`chordp` warned that `count=` had no effect on every re-render.** `render_with()`
  copies the template's node order, which is what keeps the nodes still when a
  `chordpi` drills down. It also copied it in a way that looked pinned. So with `count=`
  set and fixed sizes, every re-render logged "count= is set but has no visible effect
  ... with order= or pos= supplied", even though the caller had supplied neither, and
  `count=` had in fact shaped that order.
  - chordp now records whether the order came from the caller (`order=` or `pos=`) or
    was derived from the data, and a clone inherits that along with the order.
  - The warning fires only for an order the caller pinned, whether on the template or
    in the `render_with()` call itself.
  - The rendered output is unchanged.

- **The interactive tooltip dropped the time field of a view built on a `p2s.tField`.**
  A t-field is a `str` whose own value (`'ts|DoWp'`) is not a column, so the tooltip found
  no column to name. It now names the t-field's column. This matters more now that
  timepi's granularity row sets `time=` to exactly such a field.

- **timep's axis called `PT_m_dp` "day of month".** That level is the month and day
  (366 bars), and `PT_dp` is the day of the month. It now reads "month / day", and
  `PT_m_d_Hp` reads "month / day / hour" to match. The names live in one table, which
  timepi's granularity picker uses too (`Timep.timeLevelName()`).

- **`histop` ignored `order=` whenever its bars stacked or were boxplots.** Both paths
  sorted by their count, whatever `order=` said, and gave no warning. A categorical
  `color=` makes every bar chart stacked, so `order='bytes'` did nothing on any coloured
  histogram. `order=` is now the sort key on every path.

  The default is unchanged: `p2s.ROW_COUNTp` still sorts by what the bars show, a
  stacked bar's total or a boxplot's row count. `descending=` was already honoured
  everywhere. No golden image moved, since the one golden with `order=` has no colour.

- **`unitizeInt()` dropped digits and added a spurious `.0`.** This is the K/M/B/T/Q formatter
  behind xyp's axis end labels, legend values and `stack_control`'s row count. It
  stopped adding decimal places as soon as one more place left the string unchanged, so
  `2_024` came out `2.0K` and every digit after a zero was lost. `round(x, 0)` also returns a
  float, so whole numbers got a trailing `.0` (`443.0`, `20.0 Rows`), and small values
  collapsed (`0.000123` became `0.0`). It is now a pure function, `unitize()` in
  `p2s_text_mixin.py`, which `unitizeInt` calls:
  - `num_of_digits` is still the character budget, decimal point included:
    `1_231` → `1.231K`, and `45_612_314` → `45.6M` at 4.
  - Trailing zeros are dropped: `2K`, `443`.
  - A value that rounds up to 1000 moves to the next unit: `999_999` → `1M`.
  - Values below one keep their significant digits.

  Visible effect: whole-number labels lose the `.0`. The `test_xyp_label` pins change to
  match: `100.0M` → `100.2M` (a lost digit restored) and `-124.0K` → `-124K`.

  21 SVG goldens were regenerated (xyp, legend, smallp and their dark variants), with
  their PNGs. The text changes are all `N.0` → `N` (178 of them). The attribute changes
  come from the narrower labels: axis titles are centred between the shorter end labels,
  and the legend colorbar gets back the width that `0.0` took. The `xypi` and
  `stack_controli` parity goldens were re-recorded for the same label text. `histopi`
  and `timepi` changed only by the uncompared `palette` entry in the recorded parameter
  list (see the `ctrl-shift-s` entry).

  `unitizeInt_extendUntilDifferent()` still uses `round()` and can still print `1.0K`
  next to `1.001K`. It is used only when both xyp end labels would otherwise print the
  same, and it is left for a separate change.

- **`tests/view_js_utils.py`'s source scanner mis-read any JS file containing a URL.**
  `test_js_assets.py` stripped comments and string literals with a *sequence* of regexes,
  so in `'http://www.w3.org/2000/svg'` the `//` pass ran first and ate to the end of the
  line -- taking the closing quote and the statement's `;` with it, and leaving everything
  after it parsed in the wrong state. The visible effect was that the first declarator of
  the following line went unrecorded, so `TestNoImplicitGlobals` would report a correctly
  declared name as an implicit global. Both copies of the stripper are now one
  `view_js_utils.strip_noise()`, single-pass, which cannot make that mistake because a
  `//` inside a string is already inside a string when it is reached.

- **`has_focus` now survives a re-render.** `ReactiveHTML`'s `render` script
  re-ran on every subtree rebuild and reset `data.has_focus` to false, so a component
  stopped believing it had focus each time its plot redrew. That is the defect
  `InteractivePage.press_at()` exists for, and documents: "a second keystroke after an
  operation that re-rendered is silently swallowed unless the mouse is moved back over
  the plot first". An ESM `render` runs once per mount, so the reset is plain
  initialisation now and the flag tracks the pointer as it always should have.

  Found by the parity oracle, not by reasoning, and only on the Linux CI runner: five
  corpora — `linkpi`, `linkpi_wheel_multiplicity`, `xypi`, `histopi`, `timepi` — lost
  `('has_focus', True, 1)` from their first gesture there and nowhere else. Playwright's
  cursor sits at viewport `(0, 0)` until something moves it, and Panel lays the component
  flush into that corner (measured: the root's box is `(0, 0, 400, 300)`), so that
  browser dispatches a mouseover at mount. Under `ReactiveHTML` the next rebuild wiped
  the resulting true; under ESM it survives, which makes the first hover's
  `model.has_focus = true` a no-op that param never reports. For four of those corpora
  that single write was the whole of the first gesture.

  `InteractivePage.park_pointer()` moves the pointer clear of the component before the
  first gesture, so the transition is a real one on every platform. **The goldens are
  unchanged** — which is the point. Re-recording would have baked one browser's layout
  into the oracle, and a macOS recording would have failed on Linux all over again.

- **`myUpdateDragRect` assigned four undeclared variables.** `x`, `y`, `w`
  and `h` were written without `var`. A `_scripts` body ran as a sloppy-mode
  function, so those became implicit globals and worked; **an ES module is strict
  mode automatically**, where the same assignment throws `ReferenceError`. Ported
  verbatim it took out all five of LINKPI's rubber-band tests and nothing else —
  the failure is silent until that exact handler runs.

  `node --check` does not catch it (a runtime error, not a syntax one) and no
  linter in this project reads JavaScript, so `TestNoImplicitGlobals` now checks
  every assignment in every module against the names declared around it. It was
  the only instance in ~58 KB of ported JavaScript.

- **`p2sGpuWrap` overwrote the root's `style` attribute** instead of
  appending to it. Only LINKPI noticed — it is the one root carrying a style of
  its own (`user-select:none`), which the GPU variant would have silently dropped.

- **The parity recorder could miss a gesture's param writes.**
  `ParityTrace.gesture()` stopped watching after `wait_until_idle()`, which returns
  as soon as the controller lock looks free — and a keystroke whose Python
  operation has not *yet* acquired the lock leaves it trivially free. The writes
  then landed after the watcher was removed, going missing from the recording or
  being attributed to the next gesture.

  This was the `test_linkpi_search_parity` flake, seen in roughly one whole-suite
  run in three and never in isolation. An earlier fix addressed a different,
  inferred cause (a keystroke dropped under load) and did not stop it. The
  recorder now waits for the write stream itself to go quiet, which is the general
  form — it waits for whatever the gesture set off rather than for a proxy. The
  committed goldens pass unchanged under the fix, so it closes a race without
  changing what is recorded.

- **Harness lookups were not scoped to their component.** Panel's per-model
  id suffix used to make `#mod` unique across a page; ported components emit bare
  ids, so the stack control beside its plot gives two `#mod` elements. Playwright
  pierces shadow roots, so a page-level locator matches both — reported as a
  strict-mode violation, which was the good case. The bad case was
  `wait_for_mod_change()`, which resolved the id document-wide and could poll the
  wrong component indefinitely. Every inner-id lookup now goes through
  `self.root.locator(...)`.

- **`panelize()`'s WebSocket payload guard measured the wrong thing and could
  never fire.** `_estimate_panel_payload_bytes_()` summed each view's
  `_template`, which was correct while the SVG was baked into the template by
  the per-call `type('XYZ', (ReactiveHTML,), {...})` class factory. The
  2026-09-13 static-class rework moved the plot into the `mod_inner` param and
  the guard did not follow, so it had been returning a **constant** ever since —
  3,041 bytes for an `xypi` whether the render was 4.7 KB or 1.17 MB. The whole
  point of the guard is to warn before Bokeh truncates the protocol message and
  the browser reports `SyntaxError: Unexpected end of JSON input`; it had been
  silent for every render that could actually cross the limit.

  It now sums the view's **param values** rather than a named few, so a payload
  param added later is counted without touching the function — that is the
  failure mode being fixed, not just the symptom. Measured on a 20k-row `xypi`
  (panel 1.9.2 / bokeh 3.9.0): estimate 3,041 → 395,419 bytes, against a real
  serialized document of 1,049,112 bytes. The inflated estimate now lands within
  2–6% of the real document at sizes that matter.

  `_WS_PAYLOAD_INFLATION_` goes 1.1 → 2.5, because the SVG turns out to ride in
  the document **twice**: once raw in `data.mod_inner` (462,935 B once JSON-
  escaped) and once again at `children[...].text` as a base64 `data:image/svg+xml`
  URI (527,199 B), which is what the ReactiveHTML *child* mechanism does with a
  string param bound between tags. One SVG therefore costs ~2.5× its raw size on
  the wire.

  The warning also now reports the **shipped** size rather than the raw one. It
  had always compared the inflated figure but printed the uninflated one — only
  10% off at the old constant, but at 2.5× it read as a contradiction
  (`~15.3 MB, at/over the ... limit of 20.0 MB`).

  New `TestPayloadEstimateTracksTheDocument` checks the estimate against a really
  serialized Bokeh document. Every existing test asserted the estimator against
  fakes the test had built itself, which is why a guard that returned a constant
  looked correct for five days.

- **`SECURITY.md` claimed the supported release line was `0.2.x`.** It was not
  updated for 0.3.0 and so went two releases stale, telling anyone who read the
  policy that the version they were running was unsupported. The file ships in
  the sdist, so the wrong text travelled with the package. Now `0.3.x`.

### Known issues

- **`save('.png')` silently drops `<textPath>` elements.** A `linkp` drawn with
  `link_shape='curve'` and `draw_link_labels=True` rasterizes without its edge labels,
  with no warning: svglib has no `textPath` handling. The SVG itself is correct, and
  `link_shape='line'` is unaffected because it rotates real `<text>`. Curve link labels
  are the only `<textPath>` the package emits. Carried from 0.3.0.

- **`histop` / `timep`: a bar's smallest segments can draw in the `(other)` colour
  with no `(other)` legend entry.** A segment under 3 px is drawn as the bar's
  remainder, in `(other)`'s colour. The legend lists `(other)` only when some value was
  pooled into it, so when none was, that sliver's colour is unnamed.

## [0.3.1] — 2026-09-18

### Changed

- **SVG fragment columns are concatenated inside Polars, not in Python.** Every
  component builds its elements with `pl.concat_str` already, but the finished
  `__svg__` column was collapsed with `''.join(df['__svg__'])` — which walks the
  Series from Python and materializes one `str` object per element before the
  join begins. On an 800k-element `xyp` render that single line was **62% of the
  total render time** (807,744 `Series.__iter__` calls in the profile). The new
  `Polars2SVG.polarsJoinSVG(df, col='__svg__')` does the concatenation natively
  with `str.join('')` and hands back one `str`.

  Applied at six sites: the three `colorize*Bars*` returns in
  `p2s_render_mixin.py`, both `__renderSVG__` branches in `xyp.py`, and
  `DisplayList._df_to_op_()` (which additionally dropped a `.to_list()`).
  `linkp.__renderLinks__()` had a second Python-side hot spot — a `set()` union
  across relationships followed by `sorted()` over hundreds of thousands of edge
  strings — and now accumulates per-relationship Series and finishes with
  `pl.concat(...).unique().sort()`.

  Measured on `darwin-arm64-apple-m5-max-nomlx`, median of 5:

  | workload | before | after | |
  | --- | ---: | ---: | ---: |
  | `xyp`, 1M rows, 4096² canvas (807k elements) | 77.5 ms | 53.0 ms | 1.46× |
  | `xyp`, 1M rows, 1024² canvas (216k elements) | 31.3 ms | 24.5 ms | 1.28× |
  | `linkp`, 1M rows, 20k nodes | 642.3 ms | 271.1 ms | 2.37× |
  | `histop`, 1M rows (control) | 5.5 ms | 6.5 ms | unchanged |

  Output is byte-identical — the golden suite is the proof, and `histop` is in
  the table as the control: components whose output is bounded by bins rather
  than rows have nothing to gain and do not move.

  Two behaviours worth knowing:

  - `str.join('')` **skips nulls** where `''.join(series)` raises `TypeError`.
    Strictly more forgiving, so no working caller changes, but a null in an
    `__svg__` column is now silently dropped instead of failing loudly.
  - The dedup in `linkp` relies on Polars sorting strings by UTF-8 bytes and
    Python by code point agreeing. UTF-8 is order-preserving so they do; it is
    asserted rather than assumed (non-ASCII node labels included).

### Added

- **A high-element-count perf workload (`xyp_dense`).** The existing `xyp`
  baseline feeds 1M rows but emits only **24,240 elements** — `a` is
  `integers(0, 101)`, so x collapses to 101 columns — and `linkp`'s 100 nodes
  yield ~0.5 MB of SVG. Those workloads measure row-ingest cost; element-emit
  cost scales independently and was invisible to them, which is why the 1.46×
  above does not appear in the committed timings. `xyp_dense` renders continuous
  coordinates onto a 4096² canvas so the element count, not the row count, sets
  the work.

### Fixed

- **The declared `polars` floor was wrong: `>=1.25` became `>=1.36`.** The
  package advertised a minimum it had never been run against, and the suite does
  not pass anywhere near it — stepping polars across releases with every other
  core dependency held at its declared floor gives **95 failures at 1.25–1.33**
  (115 at 1.29), **6 at 1.35.2**, and **0 from 1.36.1 onward**.

  The dominant cause, 45 tests, is that `xyp` passes
  `dt.total_seconds(fractional=True)` when it builds a temporal axis, and that
  keyword does not exist below polars 1.35 — so on a resolver that honoured the
  old floor, **every dated or datetime `xyp` render raised `TypeError`** instead
  of the install being refused. Below 1.33 there were also 23 golden mismatches,
  meaning output *differed* rather than merely erroring.

  Nothing caught it because `uv.lock` pins a recent polars and every CI job and
  local interpreter resolves through the lock, so the declared floor was never
  exercised. It was also unfalsifiable by construction: the suite's shared-frame
  helper casts ISO strings inside the `pl.DataFrame` constructor, which below
  1.36 fails at collection — the suite could not be run at the floor it declared.

  1.36 is the measured minimum, not a guess with headroom, and it is also the
  first release carrying `explode(empty_as_null=)`. Users already on a modern
  polars are unaffected; anyone pinned below 1.36 now gets a resolver refusal at
  install time rather than a `TypeError` at render time.

- **`linkp` selection filtering is explicit about `explode(empty_as_null=)`.**
  `__filterNodesBySelection__()` called `explode('__nm__')` with the default,
  which polars 2.0 flips from `True` to `False`. Both settings produce the same
  rows here — the `is_in()` filter that follows drops nulls and empty lists
  alike — so this is forward compatibility rather than a behaviour change, and
  it was the only polars-2.0 deprecation anywhere in library code.

- **An undirected graph from `createNetworkXGraph()` now carries both directions
  of a bidirectional pair.** The method groups by the *directed* `(fm, to)` pair
  and called `add_edge()` once per group; on an `nx.Graph` `(a, b)` and `(b, a)`
  are the same edge, and `add_edge()` **replaces** the attributes of an edge that
  already exists. An undirected edge therefore kept one direction's count rather
  than the sum of both — and because `group_by()` is unordered and multithreaded,
  which direction survived changed from process to process. On a VAST 2013
  netflow subset 1,634 of 4,208 ordered pairs were bidirectional, and one pair
  scored 708 in one run and 1 in the next.

  Weights now accumulate onto an existing edge: `weight` is the total `count=`
  over every row that produced the edge. A three-part relationship was losing
  counts the same way, since grouping by the attribute splits one pair across a
  group per attribute value; those are summed too, and the attribute keeps the
  lowest-sorted group's value — the grouped frame is now sorted, so "first" is
  well defined instead of a coin flip, and non-numeric values cannot be merged.
  `use_digraph=True` is unaffected: the two directions are separate edges and
  keep separate weights.

  One caveat, now documented on the method: for an `n_unique`-style `count=` the
  sum double-counts a value appearing in more than one of the merged groups.
  `ROW_COUNTp` and numeric sums are exact.

  The wrong numbers reached everything weight-sensitive —
  `neighborhoodLayout(mode='graph')` hands `weight` to Louvain,
  `ipSubnetForceDirectedLayout` accumulates it, and any `count=`-driven link
  thickness renders it — so communities, layouts and pictures moved run to run
  for what looked like algorithm instability.

- **`ipSubnetTreeMapLayout()` returns the same layout in every process.** Nodes
  are bucketed into a `set` per subnet and `rectangularLayout()` places them in
  iteration order. Python seeds string hashing per interpreter, so every node
  landed somewhere different in every process: the same 60-node graph gave three
  different position hashes under `PYTHONHASHSEED=0`, `1` and `2`. Each bucket is
  now sorted before being laid out, in the `collapse=True` branch as well. The
  group ordering was already deterministic, and `ipSubnetForceDirectedLayout` was
  never affected.

  Anything treating a layout as a fixed input — rendered-SVG baselines, cached
  position files, A/B comparisons of routing quality — was silently comparing
  different pictures.

### Known issues

- **`save('.png')` silently drops `<textPath>` elements.** A `linkp` drawn with
  `link_shape='curve'` and `draw_link_labels=True` rasterizes without its edge
  labels — svglib has no `textPath` handling, and there is no warning. The SVG
  itself is correct, and `link_shape='line'` is unaffected because it rotates
  real `<text>`. Curve link labels are the only `<textPath>` the package emits.
- **`chordp(df=…)` with no relationships raises `TypeError: 'NoneType' object is
  not iterable`** instead of a named `InvalidSpecError` the way every
  neighbouring validation path does.

## [0.3.0] — 2026-09-16

### Security

- **Three supported deployment profiles, two of them enforced.** `SECURITY.md`
  used to state that polars2svg assumes one trusted person in one process, and
  that nothing in the code enforced it. That was honest and it was not enough — a
  documented assumption is a disclaimer, not a control. The **Deployment Model**
  section is now **Supported Deployment Profiles**: *Notebook* (unchanged),
  *Profile A — Appliance* (a server renders from untrusted data and embeds the
  output in a page others view), and *Profile B — Interactive, multi-user*, which
  is now **explicitly out of scope**. Each profile states what is enforced, by
  which mechanism, and which test proves it.

- **Added: an output contract for Profile A (`polars2svg.svg_contract`).** New
  public API — `checkOutputContract(svg)` returns every violation,
  `assertOutputContract(svg)` raises — implementing an **allow-list** over the
  rendered document: only the 16 elements and 44 attributes the components
  actually emit, every `href`/`url()` a same-document fragment, no event-handler
  attributes, no `javascript:`/`vbscript:`/`data:` scheme, no DOCTYPE. An
  appliance calls it on what it is about to serve. The same-document rule covers
  `<style>` text as well as attributes — every `url()` in a stylesheet is
  range-checked like an attribute value, quoted or bare — with the CSS
  constructs that fetch without naming a `url()` (`@import`, `expression()`,
  `image-set()`) refused by name. It reports and never rewrites:
  it is a gate, not a sanitizer, and rendering does not invoke it. `tile()` is
  outside the profile by construction — it embeds foreign SVG verbatim, which is
  the component.

- **Added: an injection corpus and conformance suite** (`tests/injection_corpus.py`,
  `tests/test_profile_conformance.py`). 27 hostile payloads — attribute breakout
  in both quote flavours, pre-encoded and numeric entities, bare `&`,
  CDATA/comment/DOCTYPE escapes, `javascript:`/`data:` URLs, CSS
  `@import`/`expression()`, id-position breakouts, a bidi override, a 4 KB label —
  driven through all 20 untrusted-text surfaces across every component, plus the
  whole golden corpus, and asserted **structurally** against the contract rather
  than by substring. This replaces a single `<script>alert(1)</script>` payload
  checked with `assertNotIn`, which passes unchanged against
  `<img src=x onerror=…>`.

  **No escaping changed, because none was missing.** All 540 hostile renders
  conform today. That is a measured result rather than an assumption: with the
  escaper deliberately disabled, 15 of 15 text-bearing surfaces fail the contract
  across four violation kinds, so the suite is known to be capable of failing. The
  suite also proves its own corpus is not vacuous (a render that silently dropped
  the label would otherwise pass trivially — five cases did exactly that while
  being written), self-tests the checker against hand-written violating documents,
  and ratchets component coverage so a new component cannot ship without cases.
  It also pins the one property an excluded component still owes you: `tile()`
  makes no promise about foreign SVG, but the contract is not blind to it —
  markup embedded through `svg_list` is reported like any other violation, so
  gating on `assertOutputContract()` covers a tiled render too.


- **PNG export cannot be used to read local files, and that is now a tested
  property rather than an accident.** `tile()` embeds foreign SVG verbatim (that
  is the component), and svglib — the rasterizer behind `savePNG()` /
  `save('*.png')` — resolves `xlink:href` on `<image>` and `<use>` against the
  source *path* of the document it parsed. Rasterizing from a file path would
  therefore turn an external reference in a tiled child SVG into a local file
  read, with the file's contents composited into the exported PNG.
  `svgToPNGBytes()` has always passed a stream instead of a path, which leaves
  svglib no base path to resolve against and makes it decline the reference
  outright, so no released version is affected — relative, absolute, `..`
  traversal, bare `href`, `file://` and external `<use>` spellings are all inert,
  on every svglib the `[export]` extra admits. What was missing was any record
  that the stream is load-bearing: `polars2svg/export.py` now says so at the call
  site, and `tests/test_export_save.py::TestRasterizeDoesNotReadLocalFiles` pins
  all seven vectors end to end (with a `data:`-URI positive control, so the checks
  cannot pass vacuously) plus a direct assertion that svglib is handed a stream.
  Behaviour is unchanged; the invariant is no longer one ordinary refactor away
  from silently breaking.

### Fixed

- **`NOTICE` ships in the wheel.** `license-files` named only `LICENSE`, so the
  wheel -- the redistribution most users actually receive -- carried no `NOTICE`.
  Apache-2.0 §4(d) requires a redistributed work to carry that file's contents,
  and it also holds the bundled third-party attributions: the Noto Sans subset
  (SIL OFL 1.1) and the ColorBrewer Spectral palette, whose licence requires
  attribution. README's "License / Notices" section already pointed readers at a
  file the wheel did not contain. Both files now land in `dist-info/licenses/`.
  The sdist was unaffected -- it always carried `NOTICE`.

- **Every public name is now an explicit re-export.** polars2svg ships
  `py.typed`, and under the typing spec a name imported into a module is
  *private* unless it is re-exported explicitly. `polars2svg/__init__.py` used
  the implicit `from .x import Y` form throughout, which made
  `from polars2svg import Polars2SVG` an **error** under pyright/Pylance
  (`reportPrivateImportUsage`, its default mode -- what VS Code runs) and under
  `mypy --strict` -- and the first names to break were the `<Component>Kwargs`
  TypedDicts, which exist only so callers can type-check their own kwargs dicts.
  The imports now use the `Y as Y` idiom; a checked consumer importing the
  documented public surface goes from 7 errors to 0 under both checkers.
  `od_flow_layout.mx`, which `stack_control` and the test suite read as the
  canonical "is mlx available" probe, is bound by assignment for the same reason.
  Runtime behaviour is unchanged, including the absence of the optional-extra
  names (`TFDPLayout`, the MDS layouts, `NCPLayout`, `ChPKwargs`) when their
  extra is not installed.

- **PNG goldens could not see what they were meant to catch.** The bitmap golden
  check compared a render against its stored PNG with a single RMS tolerance of
  5.0, chosen to absorb anti-aliasing variation. It also absorbed goldens that had
  simply gone *stale*, and nothing distinguished the two cases. Fourteen goldens
  drifted that way: they were regenerated here (2026-08-05 font pinning, 2026-08-07
  coordinate rounding) and never ported downstream, so the downstream copy went on
  rendering the **new** output against the **old** bitmaps and reported green --
  one file at RMS 3.37, having quietly spent 67% of the budget that was supposed to
  be there for anti-aliasing. Nothing reported it, because
  `tools/diff_tests_prod.sh` excluded `tests/golden_png/` from its content diff
  (PNG bytes are genuinely noisy) and checked only that the filenames matched,
  which they did.

  The two questions a golden answers are now two thresholds:

  - `tolerance` (still 5.0) -- **a visual regression.** The render no longer looks
    like the golden.
  - `drift_tolerance` (**0.0**) -- **a stale golden.** Visually indistinguishable
    from the golden but no longer identical to it, which means the stored file
    predates a rendering change. Reported separately, because it is a different
    problem with a different fix, and because letting it pass is what let the
    fourteen accumulate.

  `0.0` is not a tuned threshold. On the platform that generated them, with the
  rasterizer that generated them, rasterization is deterministic and a current
  golden re-renders bit-identically -- all 72 measure exactly 0.0. Set
  `P2S_PNG_GOLDEN_DRIFT` to triage a rasterizer upgrade (which drifts every golden
  at once, a legible signal rather than a mystery); pass `drift_tolerance=` to opt
  a single call site out.

- **`tools/diff_tests_prod.sh` now compares the PNG goldens as images, not as
  filenames.** New `tools/compare_png_goldens.py` diffs two `golden_png/`
  directories by RMS -- the same metric the test uses -- so encoder and metadata
  noise scores 0.0 and stays quiet while a genuinely different image is named as
  `DRIFTED`. Presence is still checked in both directions, and still matters on its
  own (a missing golden fails its test). The comparison logic is a function, not
  shell, so it is unit-tested.

- **Removed an orphan golden, `tests/golden_png/_tmp_test_color_none.png`.** A
  leftover temp artifact committed 2026-07-14 that no test ever referenced. An
  unreferenced golden is not harmless: the mirror check treated it as a file that
  must exist in both repos, so it was kept in sync forever while proving nothing.

- **An x-axis spanning years before 1000 raised `ValueError` on Linux while rendering
  fine on macOS.** The time-axis grid rounds the axis start down to the step it is about
  to draw, and it did that by formatting the date with the step's own strftime pattern
  (`'%Y-01-01 00:00:00'` for a yearly grid) and parsing the result back. `%Y` is
  zero-padded by macOS's strftime and not by glibc's, while strptime's `%Y` matches
  exactly four digits on both -- so `datetime(284, 1, 1)` survived the round-trip on one
  platform and raised `time data '284-01-01 00:00:00' does not match format` on the
  other. Pre-1000 dates are ordinary input for any historical series, so the platform
  rather than the data decided whether a plot rendered.

  Truncation is now arithmetic (`datetime.replace()` off a table keyed by the same
  patterns, which stay as the steps' identifiers) and never goes through text. Verified
  identical to the old round-trip across 27,000 (date, step) pairs with four-digit years,
  which is the range where the old code worked; the goldens are unchanged.

  It had been invisible for two reasons worth recording. Every local run is macOS, where
  the bug does not exist -- the Linux clean-room job is the only place it could appear.
  And the dataframe that reached it comes from an unseeded generator whose years span
  1-2500, made deterministic-but-order-dependent by a `random.seed()` call leaking out of
  an unrelated test file: which data any later test received depended on how many values
  the tests before it drew. Those seeds are now private `random.Random` instances (same
  seeds, same sequences, no reach outside their own module), so a test's input no longer
  depends on which other tests ran first.

### Added

- **Selected nodes show their complete labels, in the browser, without
  re-rendering the graph.** Selecting one or more nodes in a `linkpi` view now
  draws each one's full label centred underneath it, word-wrapped over as many
  lines as it takes -- the feature the original java racetrack had in
  `RTGraphPanel.drawSelectedEntities`. Unlike a rendered node label, which stops at
  `label_max_lines` and ellipsizes, a selection label is never cropped: the same
  `_wrap_label_` is called with an unlimited line count and no ellipsis.

  It is capped, at 32 selected nodes by default (`max_selection_labels` on the
  view). Past the cap nothing is labeled at all and `info_str` says
  `(labels capped)` -- all-or-nothing, as the java original was at 100. A lasso
  around half the graph is not a request to read anything.

  **Nothing re-renders.** `LinkP.__createSelectedLabels__()` returns label
  geometry -- position, wrapped lines, and each block's measured width -- and the
  view carries it in a new `selection_labels` param that rides the very same
  refresh which already rebuilds `selectionpath`, so a selection change costs one
  extra object in a message that was being sent anyway, and the link-node render is
  neither re-run nor invalidated. Every selection path in the controller (drag,
  invert, expand, search, the degree keys) feeds it with no further plumbing.

  Three details are deliberate. The payload is a `param.Dict` and not a string of
  SVG, because a string param is run through panel's HTML sanitizer -- which
  strips SVG to nothing -- and the child path that exempts `mod_inner` from it
  re-renders the subtree and destroys every JS-only variable in the view
  (**U5**). The browser builds the elements, so each line reaches the DOM as
  `textContent` and a node name can never become markup. And the overlay is SVG in
  both render modes, including WebGPU, where there is no per-node DOM to hang a
  label on at all.

  Two behaviours differ from the rendered node labels, both on purpose: a node the
  `node_labels=` dict does not name keeps its own name here rather than going
  unlabeled (the overlay exists to answer "what did I just select"), and several
  entities collapsed onto one screen pixel get one summarizing `"n nodes"` label
  rather than the name of whichever sorted first. Labels also track a drag of the
  selection, and are culled off-canvas exactly as the rendered ones are.

- **`tests/test_png_golden_integrity.py`** -- guards on the golden mechanism
  itself rather than on any one render: that the drift threshold stays strictly
  tighter than the visual one (their collapse *is* the bug above), that a golden
  differing by less than the visual tolerance is reported as stale and not as a
  visual regression, that `UPDATE_GOLDEN=1` still clears it, that no stored golden
  is unreferenced and no referenced golden is missing, and that the cross-repo
  comparator detects drift, presence gaps and size mismatches. Being about the
  harness rather than about pixels, these run everywhere -- including the Linux CI
  that skips every actual PNG-RMS comparison.

- **`tests/interaction/` -- the interactive JavaScript now executes under test.**
  Roughly 3,800 lines of JS live as Python strings inside the `type()` class
  factories in `interactive_controller.py`, and until now nothing ran any of it:
  the three tests that "covered" it were substring matches against the source
  string, which pass just as happily if the JS has a syntax error, if the branch
  is unreachable behind an earlier `else if`, or if the handler was never wired to
  the element. The Python keyboard tests set the *output* of the JS keydown handler
  (`key_op_finished`) and called the consumer, so focus handling, the
  `preventDefault` guards, modifier capture and the websocket round-trip were all
  bypassed. The 29 JS-only `state.*` variables -- the menu state machine, the
  drag-select rectangle, the `/` search buffer, the brush cursor -- cross into
  Python at no point and were verified by reading them.

  A Playwright harness (`interaction_harness.py`) now serves a real `panelize()`d
  component and drives Chromium against it. Assertions are at the DOM layer by
  design: the bug class this exists to catch is *handler fires, does nothing,
  reports success*, which a test reading controller state can only catch if it
  already knows the answer, and which a test counting rendered selection marks
  catches as a plain mismatch. The validation case presses `z` over a node of an
  integer-id graph and asserts the same-coloured nodes **draw** as selected; two of
  the nine `preventDefault` guards execute for the first time, asserting both halves
  (the browser default suppressed *and* the handler still fired).

  **Opt-in, so nothing about a normal run changes.** `pytest tests/` skips the 11
  tests and is no slower; `--interaction` (or `P2S_INTERACTION=1`) runs them in
  ~3.1s. Playwright is deliberately not in the `dev` dependency group -- it is the
  first Node dependency in the repo -- so it installs only when asked:

  ```sh
  uv pip install --python "$PWD/.venv/bin/python" pytest-playwright
  ./.venv/bin/python -m playwright install chromium
  ./.venv/bin/python -m pytest tests/interaction --interaction -q
  ```

  Five runtime behaviours had to be discovered by running a browser, each of which
  fails *silently* -- an empty selector or a timeout, never an error. Bokeh refuses
  the websocket from `127.0.0.1` (it allows only the `localhost` origin it
  advertises, and the component then never renders). The component sits three open
  shadow roots deep, which Playwright locators pierce but `document.querySelector`
  does not. Panel suffixes every template id per model, so `#svgparent` matches
  nothing and the real id is `svgparent-p1015`. `myOnKeyDown` opens with
  `event.stopPropagation()`, so a `preventDefault` probe on an ancestor records
  nothing and looks like a focus failure. And Panel rebuilds the whole subtree on
  every re-render, detaching any handle held across an operation *and dropping
  keyboard focus* -- which fails intermittently rather than consistently, since an
  update landing just before the swap is still visible on the stale node.

  A sixth belongs to the suite rather than the browser: Playwright's *sync* API runs
  its asyncio loop in the calling thread and pytest-playwright's fixture is
  session-scoped, so once a browser test has run, every later `asyncio.run()` in the
  session raises *"cannot be called from a running event loop"*. `tests/interaction`
  sorts before `tests/test_*.py`, so the default order was the broken one -- the
  first `pytest tests/ --interaction` was 167 failed / 3177 passed. The browser
  tests are now moved to the end of the run, and that same command is 3336 passed /
  35 skipped.

  A seventh is the one that would have made the suite untrustworthy rather than
  merely broken: `myOnMouseOver` gives the SVG keyboard focus, but that handler runs
  *after* Playwright's `mouse.move()` returns, so a keystroke issued in the gap lands
  on whatever had focus before and the component never sees it. It is invisible on an
  idle machine and fatal on a busy one -- 18 consecutive clean runs, then 3 failures
  in 4 once the machine was under load. Hovering now waits for focus; 8 of 8 clean
  under a deliberate 10-way CPU load afterwards.

  All seven are written down in the harness module docstring, in
  `tests/interaction/conftest.py` and in PLANNING.md 2.1, because each is a trap for
  the next test as much as it was for the first.

  **The suite is now 110 tests** covering the nine `preventDefault` guards, the
  picker-menu state machine, `/` search mode, the radius brush, and the primary
  effects of the key bindings (PLANNING.md 2.1 phase 2; mouse gestures and the
  generic `_interactivep` components remain). It found four defects in the
  interaction layer, **three of which no Python test could ever have caught** --
  written up as U3, U4 and U5 in PLANNING.md, and each pinned by a test asserting the
  current wrong behaviour so that a fix turns it red:

  - **A released modifier races the handler** (U3). `myOnKeyUp` clears
    `data.ctrlkey` unconditionally, so a tapped ctrl-c can reach Python with the
    modifier already gone and run the unmodified branch -- **zooming the view instead
    of copying to the clipboard**, silently. Every binding that reads
    `self.ctrlkey` / `self.shiftkey` is exposed.
  - **No `setAnimation()` message is ever visible** (U4). The template's
    `<animate dur="2s">` has no `begin`, so it runs on the SVG document timeline and
    is *already finished* when Panel re-inserts it; it fires `endEvent` after 84ms and
    the handler wipes the message before a frame is drawn. "3 communities", "copied 3
    to the clipboard", the confirm-gate prompts -- none of them have ever been seen.
    It compounds with D4: a keystroke arriving mid-operation is deliberately dropped,
    and the "busy -- ignored" notice explaining that is one of the messages that never
    renders.
  - **A one-off re-render 2.05s after load destroys all JS-only UI state** (U5), the
    downstream half of U4. Open a picker menu in the first two seconds, take a moment
    to read it, and it vanishes without applying anything.

  Three harness lessons are encoded rather than left to each test: a keystroke must
  wait for the controller to be idle or D4 drops it; "idle" means the lock stays free
  *and* the render stops changing, because a stack operation gives the lock back and
  then takes it again; and `bounding_box()` returns None mid-rebuild, so hovering has
  to wait for a real layout box.

  **The suite is now 170 tests**, covering LINKPI and the generic
  `xyp`/`timep`/`histop` components in SVG mode: LINKPI's nine `preventDefault`
  guards, the eight-menu picker state machine, `/` search, the radius brush, the key
  bindings, the mouse gestures (rubber band, moves, layout gestures, wheel and
  middle-drag), the generic components' shared handler and per-kind brush sequences,
  and the cross-component brush fan-out.

  **The suite reached its last surfaces at 201 tests**: `SMALLPI`, `SLPI`/`spreadlinepi`
  and the stack control (which contributes three more `preventDefault` sites), the
  context-menu guard, and -- for the first time in the project -- the **GPU render
  path**, where no shader had ever executed under test (PLANNING.md V2). Components are
  served through `panelize(..., use_webgpu=True)` and asserted to compile and draw,
  with one test checking that ink lands where the SVG renderer independently puts it.
  Two environment facts made that possible and are written down where the next person
  will need them: Playwright's default `chromium-headless-shell` has no WebGPU adapter
  (the full `chromium` channel does), and `navigator.gpu` is absent outside a secure
  context, so probing on `about:blank` reports "no WebGPU" on a browser that has it.

  **208 tests, and the open items are closed bar two.** `f`/`F` are covered — they
  needed fixtures built around what makes them do anything at all (`f` refills an edge
  whose rows were thinned while the edge stayed visible; `F` pulls back a node removed
  while a neighbour remained), since on an ordinary frame both correctly do nothing.
  All three of V2's specific visual claims were taken up: the link-label `<textPath>`
  approximation holds (each label's ink is oriented within a few degrees of its edge's
  chord, across three deliberately distinct angles), `spreadlinesp`'s nodes are painted
  where the SVG renderer computes them, and the viewBox mapping the GPU applies is
  pinned by contradiction against the wrong one.

  Two things surfaced along the way that are worth knowing rather than fixing.
  **svglib does not implement `<textPath>`**, so the SVG twin of a labelled link plot
  rasterises with no labels at all — link labels have never been covered by an image
  test in either renderer, the PNG-RMS goldens included. And **dash-phase continuity
  remains unasserted**: the discriminating test is whether the polyline's vertices are
  inked (a per-segment reset inks all of them), but neither counting dashes nor
  rasterising the SVG as a reference gives a trustworthy oracle — svglib and Chromium
  disagree about dash rendering far more than the two phase behaviours differ from each
  other. What ships is the weaker claim that the dashed path draws, and draws broken;
  PLANNING.md V2 records what a real assertion needs.

  Only that, and the Linux ctrl-key audit, remain; the latter needs a non-macOS host by
  definition.

  Of the defects the suite found, **U1, U8 and the `label_only` crash are fixed**.
  U3, U6 and U7 are open decisions rather than oversights. **U4/U5 were attempted and
  are not the simple fix they appear to be**: the feedback message is demonstrably
  painted into the DOM and then cleared 3-4ms later, and that clear survives removing
  the `endEvent` handler, giving the `<animate>` an explicit `begin`, *and* removing the
  template binding entirely -- with no JS writing the param, the empty value still
  arrives from the client. It is Panel's own reconciliation of script-written DOM, not
  anything in this template; PLANNING.md U4 records the measurements so the next attempt
  does not repeat them.

  Three more defects surfaced, none of them reachable from Python:

  - **The `g` / `y` layout gestures are hold-to-arm, but the on-screen help says
    press-then-drag** (U6). Following the help runs a *rubber-band selection* where a
    layout was asked for -- the nodes do not move and the selection quietly changes.
  - **Brush results are applied in completion order, not issue order** (U7). Two moves
    in quick succession put two broadcasts in flight; measured directly, a single move
    produced `brushUpdate(2 records)` followed by a `brushClear` belonging to an
    *earlier* pointer position, wiping it. Linked views are left showing the wrong
    records.
  - **The drag band's shift colours are dead code** (U8) -- `myUpdateDragRect` tests
    `data.shftkey`, and the param is `shiftkey`. A shift-drag (subtract) draws the
    black no-modifier band and shift-ctrl (intersect) draws the green ctrl band, so
    the only cue about which set-operation is about to run says the wrong one. The
    operations themselves are correct, which is why nothing else noticed.

- **`tests/test_readme.py` -- README.md is now executable documentation.** It was
  the project's highest-traffic artifact and the only one with no test behind it,
  which is how it came to carry five defects at once (see *Fixed*). Every fenced
  Python block on the page is executed in document order in a shared namespace
  -- so the page is checked as a reader actually works through it, not as isolated
  fragments -- and every `p2s.<name>` / `polars2svg.<name>` it mentions must
  resolve, **including names that appear only in prose**, which is where three of
  the five defects lived. Relative links, anchor links, hosted image paths and
  documented `pip install polars2svg[...]` extras are resolved too.

  Two details carry most of the value. The counter-example block is asserted to
  keep *failing*: if anyone ever adds a `display_svg`, the anti-hallucination
  section silently becomes the wrong answer to a question people arrive with, and
  this test fires first. And asset paths are resolved against **the repo the test
  runs in** -- README.md is ported byte-identical to production while `docs/` is
  deliberately excluded from the port, so a path that resolves in `_dev` can still
  404 on PyPI. That check is expected to be red in production until the three
  gallery images are committed there.

- **Typed keyword arguments: `p2s.xyp(...)` and friends now catch a misspelled
  parameter before the call runs.** Every component takes `**kwargs` validated at
  runtime against `_VALID_KWARGS`, which meant a downstream user got a correct
  return type and *nothing at all* for the ~30 parameters that actually matter --
  no completion, no checking. Each factory method is now typed
  `**kwargs: Unpack[<Component>Kwargs]` ([PEP 692], available on the `>=3.12`
  floor), covering **269 parameters across the nine components**:

  ```python
  p2s.xyp(df, x='a', y='b', dot_sze=6)
  # error: Unexpected keyword argument "dot_sze" for "xyp"; did you mean "dot_size"?
  ```

  The nine TypedDicts (`XYpKwargs`, `LinkPKwargs`, `ChPKwargs`, `HistopKwargs`,
  `TimepKwargs`, `SpreadLinesPKwargs`, `PiepKwargs`, `SmallpKwargs`, `TileKwargs`)
  are exported from the package root so callers can annotate their own dicts:

  ```python
  opts: p2s.XYpKwargs = {'dot_size': 6, 'wxh': (400, 300)}
  p2s.xyp(df, x='a', y='b', **opts)
  ```

  `ChPKwargs` sits behind the same optional-extra guard as `ChP` itself, since
  chordp imports scipy at module level.

  **Value types are evidence-based, not guessed.** 77 of the 269 carry a precise
  type; the rest are `Any` because they are data-drivable (a literal *or* a column
  name *or* a `(field, enum)` spec) and a narrower guess would reject valid calls.
  Each precise type was confirmed against how the test suite actually calls it,
  which vetoed 15 that a reading of the defaults would have gotten wrong -- most
  usefully `legend` (defaults to `False`, but also takes `'top'` and a dict) and
  `wxh` (defaults to a tuple, but also takes a list, and an int on histop/smallp).
  Positional `*args` stays `Any`: it dispatches on argument *type*, not position.

  A parameter now appears in four places -- `_VALID_KWARGS`, `_defaults_`, the
  class declaration block, and the `Kwargs` TypedDict -- and all four are
  test-enforced against each other, so drift fails the suite rather than shipping.

  [PEP 692]: https://peps.python.org/pep-0692/

- **`tile(svg_list, ...)`** — composes already-rendered SVGs into one document: any
  component, any SVG string, or another `tile()`, mixed freely. It is the only method on
  `Polars2SVG` that takes renderings rather than a DataFrame, and it is the counterpart to
  `smallp` — small multiples faceting *one* template over a field, `tile` arranging
  *different* components side by side. Ported from rtsvg, where the strip (`tile`), its
  `horz=False` column and the grid (`table`) took two methods and two parameters; here
  `per_row=` alone says which one you get.

  | Parameter | Meaning |
  |---|---|
  | `per_row=None` *(default)* | a single row — every tile side by side |
  | `per_row=<n>` | a grid, filled row by row, `n` tiles per row (last row may be short) |
  | `per_row=1` | a single column — every tile stacked |
  | `spacer=0` *(default)* | that much separation both horizontally and vertically |
  | `spacer=(h, v)` | separate horizontal / vertical gaps; a one-row layout has no vertical gaps to draw, and `per_row=1` no horizontal ones |
  | `wxh=None` *(default)* | the canvas is exactly as large as the tiling |
  | `wxh=(w, h)` | scale the whole tiling to fit that canvas — uniformly and centered, so nothing is cropped or distorted; one side may be `None` to follow the aspect ratio |
  | `bg_color=None` *(default)* | canvas color (the framework background); shows through the spacer gaps and any viewport margin |

  Tiles are top-aligned within their row and rows are left-aligned, so a row is as tall as
  its tallest tile and the canvas as wide as its widest row. Sizes are read from each
  child's root `<svg>` tag, so a component whose rendered size differs from the `wxh` it
  was asked for (`smallp`) still measures correctly. The rendered size is `.wxh_actual`;
  the unscaled size of the tiling itself is `.content_wxh`.

  The `wxh=` viewport is emitted as a `translate`/`scale` transform rather than a nested
  `viewBox`: svglib — the rasterizer behind `save('.png')` — does not honor a `viewBox` on
  a nested `<svg>`, and scaled each axis independently, so a tiling that looked right in a
  browser exported distorted and clipped.

- **`xyp(aspect=...)`** — locks the ratio between the two axis scales, for data whose shape
  does not match the width/height ratio of the component. Geospatial (longitude/latitude)
  scatters were the motivating case: with each axis independently stretched to fill its own
  pixel extent, a map on a component that is not shaped like its extent comes out distorted.

  | Value | Meaning |
  |---|---|
  | `None` (default) | unchanged — each axis independently fills its own pixel extent |
  | `'equal'` | one world unit is the same length on both axes |
  | `'geo'` | x is degrees longitude, y is degrees latitude — a degree of longitude is given `cos(latitude)` as many pixels |
  | *number* | pixels-per-y-unit / pixels-per-x-unit, matching matplotlib's `set_aspect()` |

  The ratio is pinned by **widening** the over-magnified axis about its center, so the plot
  gains empty margin rather than losing data. `x_range`/`y_range` become a floor for the
  visible window rather than a ceiling, and rows that the widening brings into view are
  drawn instead of leaving a band that is inside the frame but empty by construction.

  `'geo'` is a plate carrée centered on the data, not a reprojection: it is the usual
  good-enough correction for a regional extent and will not stay true across a latitude span
  wide enough for the curvature to matter.

  Requires numeric x and y axes — a categorical axis draws its grid lines from the category
  count and the temporal renderers work in world-unit datetimes, so neither would follow a
  widened window; both raise rather than render a plot whose dots and grid lines disagree.

- **README section on the fabricated `display_svg` snippet.** Search results and
  AI-generated answers circulate a `from polars2svg import display_svg` /
  `display_svg(df)` sample that has never been API in any released version. The name
  looks borrowed from `IPython.display.display_svg`, which takes SVG data rather than a
  DataFrame, and its premise — render a DataFrame as a table — has no entry point to
  map onto, since every component encodes named fields into a chart. The Quickstart now
  names the snippet, says plainly that it does not work and why, and points at
  `Polars2SVG()` plus a component call, so there is correct indexable text competing
  with the invented version.

### Removed

- **The operation-feedback overlay is gone.** `setAnimation()` announced sixteen things
  -- stack pushes, community counts, clipboard results, a progress note before slow work
  -- through an SVG overlay that **never displayed**, and had not for as long as the code
  existed. Measured: the message was painted into the DOM and cleared 3-4ms later, and
  the clear survived every attempt to prevent it (removing the `endEvent` handler, giving
  the `<animate>` an explicit `begin`, removing the template binding). With no JS writing
  the param and no binding, the empty value still arrived from the client -- it was
  Panel's own reconciliation of script-written DOM. Removing the feature cost nothing
  that worked.

  Gone: the `animation_inner` param, `setAnimation` / `setAnimationAsync`, the
  `_pending_animation_` queue, the `<animate>` / `#opanimation` block, and the `note=`
  progress indicator on `_run_offloop_`.

  **One message was load-bearing and was kept.** The confirm gate's refusal is a prompt,
  not a notice -- an operation over its size threshold declines and asks to be repeated
  to confirm -- and all three callers return without refreshing, so a refusal used to
  produce *nothing at all* on screen and the gesture was undiscoverable. It now goes to
  the info line, which demonstrably renders, keeping the worker-thread deferral the old
  queue had (two of the gate's three paths run off-loop, and params are written only on
  the event loop).

  Now silent, all of which were already invisible: the "busy -- ignored" notice when a
  keystroke is dropped mid-operation, the progress note before a slow layout, and the
  stack / community / arrow status lines.

  Note this did **not** stop the component re-rendering itself once a couple of seconds
  after load -- that still happens with the overlay entirely gone, so the param write
  seen just before it was a correlate rather than its cause.

### Changed

- **Every interactive Panel view is a static class; nothing is built with
  `type()` per call any more.** `xypi` / `histopi` / `timepi` / `chordpi` /
  `piepi` / `linkpi` / `smallpi` / `spreadlinepi` / `stack_controli` each
  construct one compiled `ReactiveHTML` subclass at import instead of a fresh one
  per view. Same classes, same names (`XYPI`, `LINKPI`, …), same rendered
  template — verified byte-for-byte across 33 component/size/render-mode
  combinations — and the same DOM ids, so nothing downstream moves.

  The comment this was built on was wrong: a `ReactiveHTML` subclass does *not*
  fix its width and height at class-compile time. `_template` is re-rendered per
  instance by `ReactiveHTML._get_template()`, which runs it through jinja2 with
  every param of that instance in the context, so `{{ svg_w }}` resolves per
  view. What genuinely needed the dynamic class was narrower and is now handled
  by `P2SReactiveHTML._init_params()` (`polars2svg/p2s_reactive_base.py`):
  `mod_inner` is a `${…}` binding *between* tags, which makes it a ReactiveHTML
  **child**, and `_init_params()` drops children from the data model it builds —
  so `data.mod_inner` starts at the param's **class** default while every later
  write goes through raw. Baking the plot into that class default is what
  `type()` bought; seeding the data model with the instance's own child values
  buys the same thing without a class per view. The value has to arrive raw:
  ordinary string params go through Panel's HTML sanitizer, which strips an SVG
  to nothing (3663 bytes to 104 on a measured `xyp` render). `tests/
  test_reactive_first_paint.py` locks all of it down — it fails on a blank or
  sanitized first frame, and on a class built per call.

  Consequences worth knowing:

  - Each `type()` call permanently registered a bokeh `DataModel`
    (`LINKPI1`, `LINKPI2`, …) that was never reclaimed, so a long notebook
    session leaked one model class per view. Constructing views now adds none.
  - The templates and JS are plain static text rather than f-strings. All 157
    escaped braces (`{{`/`}}`) that the f-strings forced on the JS are gone —
    the `{{ … }}` that remain are jinja interpolations in the templates, not
    escapes — so `_template`/`_scripts` read as the SVG and JS they are, and
    could be moved to real `.svg`/`.js` files without further change.
  - What used to be baked into a per-view class is now a param the template or
    the JS reads: size (`svg_w`/`svg_h`), render mode (`use_webgpu`), LINKPI's
    picker menus (`menu_items`), and the generic components' optional key
    bindings (`has_z_key`/`has_search`/`has_time_keys`/`brush_seq`).
  - `_INTERACTIVEP_CONFIG_` is now derived from the five classes rather than
    driving them, so the table and the classes cannot drift apart.
  - **WebGPU is a subclass, so an SVG view's payload is unchanged.** Each
    component that supports it gains a `*_GPU` variant (`XYPI_GPU`, `LINKPI_GPU`,
    `SLPI_GPU`, …) carrying the canvas wrapper, the `P2S_GPU_JS` runtime and the
    `gpu_payload`/`gpu_error` params; the SVG class carries none of them. The
    factory picks the class from `use_webgpu=`. That keeps 14.8 KB of JS off
    every SVG view — an 88% cut in script payload for `smallpi`/`spreadlinepi`
    and 48% for the rest — and restores the original property that an SVG view
    has no GPU params at all.
  - `panelize()` decided what a view broadcasts from `type(view).__name__ in
    ('LINKPI', 'SLPI')`. A subclass does not match that, which would have
    silently dropped selection and position linking for the WebGPU variants, so
    the decision moved to inherited `_broadcasts_selection_` /
    `_broadcasts_positions_` class flags.


- **The enumerations moved out of `Polars2SVG` into `polars2svg/p2s_enums.py`, and
  the 42-member `RenderEnumsP` grab-bag became thirteen named classes.** Member
  names are unchanged — `p2s.BARCHARTp`, `p2s.SM_COLOR`, `p2s.ROW_COUNTp` and the
  other 89 reach callers exactly as before, and `p2s.ColorTypeP` /
  `Polars2SVG.ColorTypeP` still resolve — so no calling code changes.

  Nesting the enums inside `Polars2SVG` put them *downstream of every mixin* in the
  import graph: a mixin could not name the type of an enum it reads off `self`, so
  its host-attribute declarations said `Any` and the boundary went unchecked. The
  new module imports nothing from the package, so every mixin can import it. That
  removed **41** `Any` declarations across `P2STimeMixin`, `P2SLegendMixin`,
  `P2SGraphMixin` and `P2SRenderMixin`, and let the time and legend mixins reference
  the classes directly instead of routing through the host.

  `RenderEnumsP` held thirteen unrelated decisions in one enum, which is why the
  code carried hand-written subsets of it (`_width_enums_`, `_style_enums_`,
  `_color_enums_`, `_opacity_enums_` in `xyp`, plus `distribution_types` /
  `line_types` built member-by-member in `__init__`). Those subsets *were* the
  classes; they are now `RowCountP`, `DistributionPlacementP`, `DistributionScaleP`,
  `LineWidthP`, `LineStyleP`, `LineColorP`, `LineOpacityP`, `SmallMultipleP`,
  `BarStyleP`, `SelectShapeP`, `NodeColorP`, `PieStyleP` and `OrderBucketP`, and
  each hand-written set collapsed to `set(<class>)`.

  Every enum derives from a **member-less `P2SEnum` base**, so the two `isinstance()`
  dispatch sites in `xyp` that sorted positional arguments by "is this a render
  enum" keep working — they now test against `RenderEnum`, a union alias that means
  exactly what `RenderEnumsP` used to. Enum values restart at 1 in each class;
  nothing reads `.value` and members of different Enum classes never compare equal,
  so the reuse is safe. `TestEnumRegistry` in `tests/test_typing_surface.py` holds
  `ENUM_CLASSES`, `RENDER_ENUM_CLASSES` and the `RenderEnum` alias in step, and
  checks that no two classes claim the same member name.

  The one API-visible removal is the `RenderEnumsP` **class** itself (`p2s.RenderEnumsP`);
  its 42 members are untouched.

- **Eleven `Any` annotations replaced with real enum types.** The time mixin's four
  enum-taking methods (`polarsOperationForEnum`, `humanReadablePeriodicTimeDelta`,
  `timePeriodicRange`, `timePeriodicHumanReadable`), the three linear-granularity
  resolvers that return one (`SpreadLinesP.__dataGranularityCap__` /
  `__autoResolveLinearEnum__`, `Timep.__autoResolveLinearEnum2__`), and the four
  colour-mode parameters (`XYp.__legendDefaultTitle__`,
  `XYp.__determineColoringMode__`, `P2SLegendMixin.legendKind` /
  `legendModeIsStretched`, the last two as `ColorTypeP | None`).

  Each was verified by **reading the function**, not from the runtime trace alone:
  the trace proposed `P2SGraphMixin.__graphCountAggExpr__(count)` as pure-enum, but
  it also handles `str` and `tuple` on branches the tests never take, so it stays
  `Any`. Package-wide `Any` annotation sites: **830 → 778**.

- **`recordsAt(shape=)` is typed on all six components** — `SelectShapeP | None`
  on `ChP`, `Histop`, `LinkP`, `Piep`, `Timep` and `XYp`. This is a **public**
  method, and the contract was already written down three ways: each
  implementation defaults `None` to its own shape, raises `ValueError` on any
  other, and says so in its docstring. Typing it moves a wrong `p2s.SELECT_*` from
  a runtime error to a call-site one. The runtime check stays — the type says "a
  selection shape", the component still decides which shapes it supports, so
  `ChP.recordsAt(xy, shape=p2s.SELECT_VERTICALp)` still raises.

  Two more from the same pass: `TField.transform` / `TField.__new__(transform)`
  (`TimeLinearTypeP | TimePeriodicTypeP` — the guard on the line below the
  signature proves it) and `XYp.__buildColorOps__(_color_mode_)`
  (`ColorTypeP | None`). Package-wide `Any` annotation sites: **778 → 769**.

- **The `count=` / `color=` spec unions are named types, and `style=` is typed.**
  `p2s_enums.py` now also carries `CountSpec`, `ColorSpec` and
  `ResolvedColorSpec`, transcribed from the aggregation rule in
  `parameter_conventions.md`.

  These parameters resisted typing because they looked like one contract and are
  really **two**. `color=` as the user passes it may be an enum, a dict, a tuple
  or `None`; by the time a render helper sees it, `__parseInput__` has resolved it
  to a column name and it is never any of those. Annotating both with one union
  fails to type-check — `colorizeOrder()` appends its `color` to a list of column
  names — which is what `ResolvedColorSpec` exists to say. With the two separated,
  `colorizeBar(count)`, `colorizeOrder(count, color)`, `__colorModeInfo__(spec)`
  and `__validateColorSpec__(spec)` all type cleanly.

  `style=` became typable as a side effect of splitting `RenderEnumsP`: `histop`
  and `timep` validate against exactly `set(BarStyleP)` and `piep` against
  `set(PieStyleP)`, so the class *is* the valid set. Both the `_defaults_`
  declaration and the `<Component>Kwargs` entry are now `BarStyleP` / `PieStyleP`
  for all three, and the hand-written `_valid_styles_` literals collapsed to
  `set(<class>)`. This is the first **user-facing** parameter to come off `Any`:
  `p2s.piep(df, bin_by='c', style=p.BARCHARTp)` is now a type error at the call
  site as well as a `ValueError` at runtime.

  Package-wide `Any` annotation sites: **769 → 758**.

  The other 144 `Any` entries in the Kwargs TypedDicts stay as they are. `style`
  was safe because its validator enumerates the whole valid set; `color=`,
  `count=`, `order=` and `time=` have no such enumeration, a trace cannot prove a
  union over them complete, and too narrow a type there rejects valid *user* code.

  The rest of the enum-bearing `Any` parameters are deliberately left alone. Four
  are genuinely polymorphic (`_copy_mutable_containers_`, `isHexColor`,
  `HexColorStringMeta.__instancecheck__`, `XYp.__assertHashableSpecItem__`) and
  narrowing them would be wrong. The remaining ten are the `count=` / `color=`
  spec union (`colorizeBar`, `colorizeOrder`, `__colorModeInfo__`,
  `__validateColorSpec__`, `__isEnum__`, ...); they are internal, so a too-narrow
  guess there costs valid user code and buys a checker nothing.

- **BREAKING — `Polars2SVG()` is no longer a singleton.** Every call used to return one
  cached instance, so `set_defaults()` / `reset_defaults()` / `setColorOverrides()`
  reached every figure in the process. `__new__` no longer caches: each call builds an
  independent instance carrying its own `_global_defaults`, `_component_defaults`,
  `to_color_lu` and `color_overrides_lu`.

  *"Configure once and every figure follows"* still holds — it is now scoped to the
  instance rather than to the process. Configure a `Polars2SVG` once and everything you
  render **from that instance** shares the style; build a second instance when you want a
  second style, or a second user's session, that the first cannot reach. The common
  pattern is unaffected, because it already named the instance it configured:

  ```python
  p2s = Polars2SVG()
  p2s.set_defaults(txt_h=14)
  p2s.xyp(df, 'x', 'y')        # follows p2s's configuration, as before
  ```

  What changes is code that *re-derived* the instance instead of holding onto it — a
  second `Polars2SVG()` in another cell or another module now starts unconfigured rather
  than inheriting. Constructing a component directly (`XYp(df, ...)`) likewise gets a
  fresh, unconfigured instance; pass `p2s=` to hand it a configured one. Nothing inside
  the package re-derives an instance any more: the nine direct-construction fallbacks are
  the only `Polars2SVG()` calls left in the package, and
  `tests/test_instance_plumbing.py` fails if a tenth appears — an instance built inside a
  render path has nobody's configuration, and the resulting figure gives no sign of it.

  Follow-on removals, all of which existed only to make one shared object behave:
  `_instance_`, the `_init_complete_` early return and the `hasattr` guards around the
  mutable stores (`__init__` now runs exactly once per object, because there is exactly
  one `__init__` per object); and `tests/conftest.py`'s autouse fixture, which cleared
  the shared `color_overrides_lu` between tests to stop `setColorOverrides()` in one test
  from poisoning later ones. That isolation is structural now. `tests/test_singleton_init.py`
  becomes `tests/test_instance_init.py` and pins the inverse contract: instances are
  independent, none of the mutable stores is shared by reference, and the one thing they
  *do* share — the module-global `polars2svg_logger` — stays clean across them.

- **A component now renders against the instance that built it, not against whatever
  `Polars2SVG()` returns.** Every component constructor opened with
  `self.p2s = polars2svg.Polars2SVG()` — it reached the framework by *re-constructing*
  it, so the instance whose `_global_defaults`, `_component_defaults` and
  `color_overrides_lu` a render resolved against was "whichever one this process has"
  rather than "the one whose factory method I was called on". That is invisible while
  the singleton stands, and silently wrong the moment it does not: with the cache
  disabled, `p2s.set_defaults(...)` and `p2s.setColorOverrides(...)` stopped reaching
  any render at all — 49 tests, none of them with a visible symptom beyond a figure
  that quietly ignored its configuration.

  Each factory method now hands the component its own instance (`XYp(*args, p2s=self,
  **kwargs)`), and the component-level clone helpers — `render_with()` /
  `renderSmallMultiples()`, which construct their class directly and so have no factory
  frame to inherit from — pass `self.p2s` at 18 sites. `p2s=` is keyword-only and
  deliberately outside `_VALID_KWARGS`, so it stays out of `_COMPONENT_KWARGS_` and
  `set_defaults('xyp', p2s=…)` remains the error it should be. Constructing a component
  directly (`XYp(df, ...)`, the documented alternative to `p2s.xyp(df, ...)`) passes no
  instance and falls back to the shared one, so that path is unchanged.

  **This step changed no behaviour on its own** — with the singleton still in place
  every instance was the same object, and the suite was identical at 3337 passed. What it
  changed is what the singleton was *load-bearing for*: with the cache disabled the suite
  went from 49 failures to 3, and those three were the tests asserting the singleton
  itself. That is what made removing it (the entry above) a small change rather than "a
  change to every component's `__init__`" — which is exactly how **A2** in `PLANNING.md`
  had it blocked.

  Two details the change had to settle rather than inherit:

  - **`p2s` joins `_TEMPLATE_CLONE_SKIP_`.** `_clone_template_state()` copies every
    attribute of the template's `__dict__` onto the clone, and `p2s` was one of them —
    so a clone built by one instance from another's template would have its freshly
    passed instance silently replaced by the template's owner. The handle is the clone's
    wiring, not resolved render state, so it is skipped for the same reason
    `timing_metrics` and `t_start` are.
  - **The `linkpi` widget takes its instance from the component it wraps**
    (`self.rt_self = _linkp_.p2s`) instead of constructing one.

  `tests/test_instance_plumbing.py` pins the channel. Its instances bypass the
  `__new__` cache on purpose: while the singleton stands every instance is the same
  object, so a test that builds one the normal way cannot tell "passed down correctly"
  apart from "happened to be the same object anyway".

- **The keyboard help now describes the layout gestures correctly.** `g` and `y` are
  hold-to-arm -- `myOnKeyUp` clears the arming on release -- but the help read "layout
  upon next mouse drag", which describes press-then-drag. Following it ran a rubber-band
  selection where a layout was asked for. The behaviour is intended (holding a
  left-hand key while the right hand drags is the same idiom as shift/ctrl); the text
  now reads "hold and drag to lay out" and "hold and drag for a line layout".

- **`SECURITY.md` now states the deployment the threat model assumes.** The
  document drew its line between row *data* (untrusted, escaped) and caller
  *configuration* (trusted, not sanitized), which is the right line for one person
  in a notebook and says nothing about how many people share the process. A new
  **Deployment Model** section names that third axis: one trusted person, one
  process. It records that the interactive views' Panel parameters synchronise in
  both directions with no notion of a user behind them, so a client that can write
  them can do whatever the keyboard can; that `Polars2SVG()` is a process-wide
  singleton, so `set_defaults()` / `setColorOverrides()` reach every render in the
  process rather than one session's; and that the interactive bounds (regex, stack
  depth, confirm gate, payload warning) are **cost** bounds, not trust boundaries.
  Two entries join the trusted-configuration list — the values the widgets
  synchronise back from the browser, and `tile()`'s `svg_list`, which is embedded
  verbatim by design — and serving several mutually untrusting users from one
  process is now an explicit non-goal. No behaviour changes; this is the policy
  catching up with what the code has always done.

  *Superseded later in this same unreleased cycle:* the singleton was removed (see
  above), and **Deployment Model** has been replaced by **Supported Deployment
  Profiles**, which states what each profile *enforces* rather than what it
  assumes. The entry is kept because the reasoning that produced it still holds —
  what changed is that a documented assumption was not enough.

- **The typing migration is finished: strict mypy is the package-wide floor and no
  error code is disabled.** The strict-promotion backlog (PLANNING.md §11) is empty —
  the last **11 modules and 67 errors** are cleared — so `[tool.mypy]` drops the
  seven-code `disable_error_code` list, moves `disallow_untyped_defs` /
  `disallow_incomplete_defs` / `check_untyped_defs` up into the global block, and
  reduces `[[tool.mypy.overrides]]` to the single `interactive_controller` exemption.
  `uvx mypy polars2svg` now means what it says. It previously passed with
  `attr-defined`, `var-annotated`, `assignment`, `has-type`, `misc`, `dict-item` and
  `return-value` switched off for every unpromoted module — the categories that catch
  a typo'd attribute, a wrong assignment and a wrong return — which is a green that
  reports on the checks that were left running rather than on the code.

  Two thirds of the 67 were mechanical: empty containers that needed an annotation
  (`X = {}` → `X: dict = {}`, 19 of them) and int-inferred locals that later hold a
  float (14). The rest were per-site, and four are worth reading as findings rather
  than as config work:

  - **`xyp.__toScreen__()` returns `None` on a zero-width axis range, and not every
    caller knew.** The linear renderer's `__line__` already guarded it
    (`if _offset_ is None: return`); the periodic-time renderer's did not, and its
    `__distanceBetweenLines__` computed `abs(None - None)`. Both degenerate paths
    raised `TypeError`. They now skip the line and report zero spacing respectively,
    the latter falling through to the coarsest tick granularity.
  - **`chordp._kmeans_()` initialised its cluster accumulator to `{}` and replaced it
    with a list of lists on the first iteration.** At `iterations <= 0` the trailing
    `assign[i]` indexed the dict and raised `KeyError`; it is now seeded with the
    empty clusters it means and typed `list`.
  - **`spreadlinesp`'s connector shim forwarded `*args, **kwargs` into a call that
    already passes `dl=`.** All three call sites pass four positional coordinates, so
    nothing collided at runtime, but the signature admitted it could. `_connect_` now
    takes the four coordinates it actually accepts.
  - **`isHexColor()` is now a `TypeGuard[str]`.** `isinstance(x, HexColorString)` is a
    metaclass predicate over strings, not a base-class test, so a checker narrowed the
    value to `HexColorString` and then refused to return it where `str` was declared.
    The two `spreadlinesp` sites that needed narrowing call the predicate directly;
    the other 24 `isinstance(…, HexColorString)` sites are unchanged and can adopt it
    as they need to.

  Three `p2s_graph_mixin` layouts that return `(pos, extra)` when asked
  (`ipSubnetTreeMapLayout`, `ipSubnetForceDirectedLayout`, `neighborhoodLayout`) are
  annotated `-> dict | tuple`, matching `hyperTreeDonutLayout`, which already was; and
  six helpers that could return `None` (`__shapelyToSVGPath__` on xyp and linkp,
  `linkp.nodeColor`, `piep.__fitLabel__`, `xyp.__timeColumn__`,
  `p2s_geometry_mixin`'s two intersection helpers) say so. `TestRatchetConfigConsistency`
  was rewritten for the inverted config — it now asserts that strict checking is
  global, that nothing is disabled tree-wide, and that the relaxed set is exactly
  `PERMANENTLY_RELAXED` — and `TestAnnotationSanity`'s Optional-return check learned
  two more real None paths (a one-argument `.get()`, and `best = None` … `return best`)
  that it had been reporting as annotation artifacts.

- **`render_with()` and `legendInfoColorbar()` now return their real types, not `Any`.**
  All seven components' `render_with()` returns a new instance of that component and was
  annotated `-> Any`, which silently switched checking off for everything downstream of
  `p2s.xyp(df, ...).render_with(df2)`. Now `-> 'XYp'` and so on, so a typo on the result is
  caught at the call site. `P2SLegendMixin.legendInfoColorbar()` was the same shape and now
  returns `LegendInfo`.

- **Typed 14 component parameters from their own documented vocabularies.** The factory
  docstrings already spell out what several parameters accept; the `Kwargs` TypedDicts said
  `Any` anyway. Applied where the documentation and the suite's actual usage agree:

  | Parameter | Was | Now |
  |---|---|---|
  | `background_label_color`, `background_stroke` (xyp, linkp) | `Any` | `str \| dict \| None` |
  | `background_opacity`, `background_stroke_w` (xyp, linkp) | `Any` | `float \| dict \| None` |
  | `spectral_similarity` (xyp), `link_shape` (linkp), `skeleton_algorithm` (chordp) | `Any` | `str` |
  | `link_size` (linkp) | `Any` | `str \| float \| None` |
  | `bundle_rings` (chordp) | `Any` | `int` |
  | `donut_ratio` (piep) | `Any` | `float` |

  Every documented form was checked to still pass — and to still *run*; three that a reading
  of the docstring alone would have gotten wrong were caught by that check:

  - **`background_stroke_w` — the two documents disagree.** The class docstring says
    `1.0 | {key: float, ...}`; the `_defaults_` comment says `None / number / dict`. The
    union (`float | dict | None`) is what shipped.
  - **`smallp(sm_template=...)` — the docstring is stale.** It lists `XYp | Timep | Histop`,
    but *seven* components implement `renderSmallMultiples()`. Typing it as documented would
    have rejected working code, so it stays `Any`.
  - **`histop(bin_by=)` / `timep(time=)` were false positives** — the "vocabulary" is prose
    containing a slash ("can be specified as a string / i.e., not a keyword argument").

  Bare `Any` is now 799 of 3,906 annotations (20.5%), from 967 (24.8%) when the review
  started. What remains is either correct (mixin host attributes, `*args`/`**kwargs`, the
  genuinely data-drivable `color=`/`count=`/`dot_size=`) or blocked behind guard work
  recorded in `PLANNING.md`.

- **Narrowed 114 component attribute declarations from `Any` to their real types.**
  A review of the finished migration flagged the `Any` count — 967 bare `Any`, 24.8% of
  all annotations — as higher than it should be. Most of the component class declarations
  turned out to be lazy rather than principled: they were generated in bulk keyed on
  "initialised to `None`", and the whole batch got one type.

  Instrumenting the suite to record what is actually assigned gave a clean single type
  (plus `None`) for most of them — `df_orig: pl.DataFrame | None`,
  `template: 'XYp | None'`, `legend_info: LegendInfo | None`,
  `_gpu_dl_: DisplayList | None`, `_gpu_payload_: dict | None`. 114 were applied, keeping
  only those that cost **zero** new checker errors. Bare `Any` is down to 823 (21.1%).

  It also **removed four errors from the strict-promotion backlog** (PLANNING.md §11,
  71 → 67) and cleared one module out of it entirely: once the components declared
  `_color_stat_min_`/`_max_` and `_legend_stat_min_`/`_max_` as `float | None`, the
  conflict with `P2SComponentColorMixin` — which had been *inferring* `float` for them
  from an assignment while its own guards test them against `None` — became visible. They
  are now declared in the mixin that owns the concept.

  What deliberately stayed `Any`: **`df` on every component**, where `pl.DataFrame | None`
  is the true type but produced 137 errors on its own (every unguarded `self.df.…` in the
  render paths — the §11 T4 cascade in concentrated form); `Piep._fixed_color_`, which is
  assigned a `HexColorString` that no checker can see as a `str` until the T5 virtual-class
  item is fixed; and the genuinely data-drivable parameters (`color=`, `count=`,
  `dot_size=`), which accept a literal *or* a column name *or* a `(field, enum)` tuple by
  design.

- **Phase 3 is complete: wave E, and the whole package is annotated.**
  `spreadlinepi`, `stack_control` and `p2s_interactive_mixin` — 53 functions, all
  three promoted to the strict ratchet. **43 of 44 modules are at zero unannotated
  functions**, and every one of them is strictly checked: the ratchet now covers
  29 modules, up from 3 when the migration started.

  Overall coverage is **86.5%** (926 of 1,071 functions) — **100% of everything
  outside `interactive_controller.py`**, which is now *permanently relaxed* by
  decision rather than left pending. It builds its widget classes at runtime with
  `type('LINKPI', (ReactiveHTML,), {...})` and keeps its state in Panel/param
  descriptors, so there is nothing static to check; it also sits behind the
  `interactive` extra and is invisible to the public typed surface. Annotating it
  would mean a wall of `Any` and `type: ignore` for no checkable benefit. Its
  ceiling still applies, so it cannot get worse, and new code in it is still
  expected to be typed. `TestPermanentlyRelaxedModule` keeps that decision
  bounded and visible, and asserts every *other* module reached zero.

  The migration's arc, for the record: 4.9% annotated and 2,423 errors under an
  exploratory `check_untyped_defs` run at the start; 88 errors now, none of them
  `attr-defined`.

- **Phase 3 wave D: the eight render components.** `xyp`, `linkp`, `chordp`,
  `spreadlinesp`, `piep`, `timep`, `histop`, `smallp` — 396 functions, the largest
  wave and the one the golden-image tests cover. Annotation coverage is now
  **81.5%** (873 of 1,071 functions) with **40 of 44 modules at zero**; `histop`,
  `timep` and `smallp` joined the strict ratchet (26 modules).

  Most of wave D's 203 initial errors traced to one root, and it was the same one
  phase 1 solved for `setattr`-assigned parameters: **120 attributes across the
  eight components are initialised to `None` in `__init__` and filled during
  render**, so a checker infers `... | None` and flags every later use. Declaring
  them cleared 152 errors. Among them were `SpreadLinesP`'s `vx0/vy0/vx1/vy1`,
  the unguarded-`None` arithmetic left open since phase 1.

  `xyp`, `linkp`, `chordp`, `piep` and `spreadlinesp` are fully annotated but not
  yet promoted — 19 strict errors between them, mostly return types that need
  widening plus the caller guards widening then demands. That work is deliberately
  left rather than half-applied: it changes `None`-handling in the render paths.

- **Phase 3 wave C: the core class and the layout algorithms.** `polars2svg.py`,
  `ncp_layout`, `flow_field_background`, `od_flow_layout` and
  `udist_scatterplots_via_sectors_tile_opt` — 163 functions. All five were
  promoted to the strict ratchet, which now covers **23 of 44 modules**; overall
  annotation coverage is **44.5%** (477 of 1,071 functions), with 32 modules at
  zero unannotated.

  Wave C exposed a third blind spot in trace-seeded annotation, and this one had
  already shipped in waves A and B: **a parameter the tests only ever pass `None`
  to comes back annotated `None`**, which is not a type — nothing but `None` can
  be passed. 29 parameters across nine modules were affected. All are now `Any`,
  and a fourth invariant in `TestAnnotationSanity` rejects the annotation outright.

- **Phase 3 (waves A and B) of the typing migration: 259 functions annotated,
  annotation coverage 4.9% -> 29.3%.** The twelve leaf modules (wave A, 61
  functions) and the ten mixins (wave B, 198) are now fully annotated -- 27 of
  44 modules are at zero unannotated functions, and the strict `[[tool.mypy.overrides]]`
  ratchet grew from 3 modules to 18.

  Annotations were **seeded from a runtime trace of the test suite** rather than
  guessed: a profile hook recorded the actual argument and return types of every
  call into the target modules across all 3,108 tests. That is evidence, not
  inference, but it has two blind spots, and both produced wrong annotations that
  a type checker could not have caught:

  - **It never sees a branch the tests do not take.** `optimalInscriptionCircle()`
    and `__approximateInscribedCircle__()` came back as `-> None` while both
    actually return tuples.
  - **`sys.setprofile` reports a return of `None` when a call leaves via an
    exception**, so a function whose failure paths all `raise` looks Optional.
    `_svgRootWxh_()` came back `-> tuple | None` though every failure path raises.

  Three new whole-package invariants in `tests/test_typing_surface.py::TestAnnotationSanity`
  close both blind spots permanently, checking the annotations against the AST
  rather than against usage: a parameter defaulting to `None` must be Optional; a
  function returning Optional must have a path that yields `None`; a function
  annotated `-> None` must not return a value. The first caught 11 wrong
  annotations (8 of them pre-existing, from before this migration).

- **Phase 1 of the typing migration: the whole dynamic attribute surface is now
  declared, and `attr-defined` is at zero.** Under an exploratory
  `check_untyped_defs` run the package reported 2,423 errors, 1,825 of them
  "has no attribute" from just 261 distinct names. Those came from three
  setattr()-driven surfaces, all now carrying class-level declaration blocks:

  | Surface | Declarations | Errors cleared |
  |---|---:|---:|
  | `Polars2SVG` enum members (phase 1a) | 92 | 636 |
  | Component parameters from `_defaults_` (phase 1b) | 197 | 907 |
  | Mixin host attributes + `__slots__`/`__dict__` records (phase 1c) | 111 | 324 |

  2,423 -> 556 errors (-77%), with **no `attr-defined` left anywhere**. Every
  block is bare annotations, so nothing exists at runtime and no instance state
  is shadowed -- a test asserts that for each one.

  Component parameter types are deliberately conservative: `Any` wherever a
  parameter is data-drivable (accepts a literal *or* a column name), which the
  generator detected by looking for `isinstance(self.X, ...)` dispatch in the
  code. Mixin host attributes are `Any` throughout, since a mixin genuinely does
  not know its host's concrete types. Precise caller-facing parameter types are
  phase 2's `Unpack[TypedDict]` work, which is where they belong.

  New guards in `tests/test_typing_surface.py`: `TestComponentAttrDeclarations`
  closes the triangle with the existing `assertParamSpecMatches()` runtime check
  (`_VALID_KWARGS` == `_defaults_` == declarations), and
  `TestEnumMemberDeclarations` does the same for the enum block.

- **Type annotations are now required on new code, reversing the previous policy.**
  `pyproject.toml` used to state that the internals were dynamically typed on purpose
  and that annotating them would be "boiling the ocean for no downstream benefit". An
  audit measured that claim: 4.9% of the package's 1,071 functions were fully annotated,
  but ~72% of everything mypy reports came from three *undeclared dynamic attribute
  surfaces* -- not from missing signatures. Declaring an attribute surface is cheap, so
  the annotation work is tractable after all and is now underway module by module.

  The first of those surfaces is done: the 92 enum members that `Polars2SVG.__init__`
  flattens onto the instance with `setattr()` loops are now declared in a class-level
  annotation block, which removed 631 spurious "has no attribute" errors. They are bare
  annotations, so nothing changes at runtime -- no class attribute is created and no
  instance state is shadowed.

  Two one-way ratchets keep it moving: `[[tool.mypy.overrides]]` holds finished modules
  to `disallow_untyped_defs` with every relaxed error code re-enabled (`laguerre_voronoi`,
  `layout_budget`, `layout_protocol` to start), and `TestAnnotationCoverageRatchet` caps
  the unannotated-function count per module so adding an untyped function fails the suite.
  `index` and `func-returns-value` were dropped from `disable_error_code` after measuring
  zero occurrences of either. See CONTRIBUTING.md for the workflow.

- **Golden coverage for `draw_link_labels=`, which previously had none.** Two new goldens --
  `linkp_link_labels_curve` (`<textPath>` along the drawn Bezier) and `linkp_link_labels_line`
  (text rotated onto the chord) -- cover the two placement mechanisms and the bidirectional
  pair whose labels sit on opposite sides of one shared baseline. `normalize_svg()` now
  tokenizes the random half of LinkP's `p2sll{id}_{n}` `<textPath>` path ids, without which an
  exact-string golden for the curve case could not be stable; no existing golden contains
  them, so none moved.

  Known limitation this surfaced: **svglib implements no `<textPath>`**, so curve-shaped link
  labels do not appear in `save('.png')` / `savePNG()` output (the SVG is correct, and
  `link_shape='line'` labels rasterize normally).

- **Internal refactor, no behavior change: one cloud-icon definition, not three.** The
  collapsed-node cloud `<defs>` block was three hand-maintained copies of the same 644-byte
  literal -- one in `linkp` (`#cloud`) and two in `spreadlinesp` (`#cloud` and the unstroked
  `#cloud_outline`). They now come from `cloudIconDef(id, stroke)` beside the existing
  `CLOUD_ICON_*` metrics in `p2s_displaylist`, which reproduces all three byte for byte, so
  no golden moved. The attribution (SVGRepo / Ankush Syal, CC-BY) travels with the constant
  instead of being repeated per copy.

- **`LinkP` no longer emits geometry that falls entirely outside the canvas.** Links, nodes,
  node labels, link labels (with the `<textPath>` `<defs>` path each one needs) and timing
  marks are rejected before string assembly when their bounding box misses the viewport.
  A render that fits on the canvas is byte-identical to before; a zoomed one is a fraction
  of its former size:

  | fixture (1024x768, 120 nodes / 600 edges) | before | after | |
  |---|---:|---:|---:|
  | curve, 1x | 212,188 | 212,188 | *identical* |
  | curve, 10x | 226,400 | 84,120 | -62.8% |
  | curve, 100x | 236,808 | 58,475 | -75.3% |
  | curve, 10,000x | 256,457 | 63,022 | -75.4% |
  | line, 100x | 139,855 | 10,831 | -92.3% |

  This is the size problem rounding cannot touch. Zoom moves a coordinate's bytes from the
  fractional tail into the integer part -- the widest token in that fixture grows from
  `1003.03` to `-4906591.73` -- so a fractional-digit rounder recovers less and less exactly
  as the file gets worse, while the elements carrying those magnitudes are overwhelmingly
  the ones nobody can see. Dropping the element removes the token instead of shortening it.

  Only *wholly* outside is dropped. An element that straddles the boundary is emitted whole,
  and the bounds are conservative in every direction: a cubic is bounded by the convex hull
  of its control points (so a curve that bows back into view survives both endpoints being
  off-canvas), a node by its radius and stroke, a collapsed node by the cloud glyph's own
  box, and a label by its measured ink -- a node label whose *baseline* sits below the canvas
  still has glyphs rising into it, and is kept.

  Nothing about selection changes. `recordsAt()`, `entitiesAtPoint()`, `overlappingEntities()`
  and `__moveSelectedEntities__()` hit-test the `__sx__`/`__sy__` screen columns and never the
  emitted string, and `df`, `df_link` and `df_node` still carry every row, so an off-canvas
  node is still selectable at its screen position and comes back the moment the view moves.
  The GPU display list is built from those same retained tables; the two label lists it does
  draw from (`_node_label_info_`, `_link_label_info_`) and the timing-mark mirror are culled
  in step with the SVG, so the two renderings of a view agree.

  No existing golden changes — they all fit on their canvas, and a render that fits is
  byte-identical. `linkp_off_canvas_cull` is new, and is the one that pins a zoomed render:
  a node culled while its edges still cross the frame, and a label whose glyphs no longer
  reach back into view.

- **`LinkP` emits the cloud `<defs>` block only when a node actually collapses** — 808 bytes
  off every ordinary linkp render, or 41% of a small one. Only collapsed nodes draw
  `<use href="#cloud">`, but the 808-byte icon definition was written into every render
  regardless; the nine linkp goldens all carried it and none referenced it.

  Whether a cloud exists is a property of the *current render*, not of the instance:
  collapsing is decided by grouping on screen coordinates, so a graph that collapses at one
  zoom separates at another. The condition is therefore evaluated in `__renderSVG__` on every
  render — an interactive zoom moves the block in and out — and `<defs>` itself survives for
  the `<textPath>` link-label paths, which are an independent payload.

  The icon's `d=` constant is also pre-rounded from 5 fractional digits to 2 (a further 151
  bytes; ~0.03px at the icon's scale), in `LinkP` and in both of `SpreadLinesP`'s copies.
  Ten linkp goldens change; `linkp_collapsed_nodes` is new and is the one that keeps the
  block, so the "cloud present" path stays covered.

### Fixed

- **`linkpi`'s regex search budget now stops a match that is already running, not just
  the one after it.** The `/.../` search box compiles a browser-supplied pattern, and the
  two bounds added for it -- `regex_max_pattern` (512 characters) and
  `regex_match_budget` (2.0 s) -- were both checked *between* subjects. That left the
  case they were written for only half-covered: one catastrophic pattern against one long
  subject still wedged the kernel, because `re.search()` is a single C call and the
  deadline was never consulted while it ran. The claim that carried it -- backtracking is
  exponential in the length of the subject, and node names are short -- was an assumption
  about somebody's dataframe. `SECURITY.md` lists node labels supplied via `node_labels=`
  as untrusted data, so a long subject is the expected case, not a contrived one.

  The engine turns out to be interruptible: CPython's `sre` polls signals every few
  thousand backtracking steps, so a one-shot POSIX interval timer (`_regexHardStop_`)
  raises straight out of the middle of a wedged match. The between-subjects check stays
  as the soft stop and still fires first; the timer is what a match reaches only by
  failing to return. Measured on CPython 3.13: `(a+)+$` against 200 characters returns in
  2.25 s (budget plus grace) instead of never.

  Where the timer cannot be armed -- Windows has no `setitimer`, signal handlers are
  main-thread only, and an alarm already pending belongs to someone else -- patterns whose
  structure permits super-linear backtracking are refused up front instead
  (`_patternRisksBacktracking_`), since starting a match nothing in the process can stop
  is the one option that has no recovery. That screen is deliberately conservative and
  applies *only* on that path: wherever the timer arms, every pattern still runs. It is
  checked against a corpus of realistic search-box patterns (`^srv-\d+$`, `(cat|dog)+`,
  `[A-Z]{3}\d{2}`, `a+b+c+`, …), none of which it refuses, and it reads the flags rather
  than the pattern alone -- `(ab|AB)+` is disjoint until `ignore_case=True`, which is what
  the search box passes.

  **Which of the two is live is the deployment's choice, not the library's, and the rule
  is not the obvious one.** `applySearchOp` is a coroutine, so param hands it to Panel's
  async executor rather than its thread pool -- `config.nthreads` does *not* move it off
  the main thread in a served session, because a coroutine only reaches that pool through
  an explicit `schedule='thread'` that no `ReactiveHTML` call site uses. A live session
  schedules it on the document's IOLoop, where the hard stop arms; a notebook with
  `nthreads` set, or `pn.serve(threaded=True)`, runs it off the main thread, where the
  screen takes over; Windows is always the screen. The practical difference is visible to
  a user, since the screen refuses some patterns the timer would simply have run.
  `_last_regex_guard_` now records which one bounded the last search (`'hard-stop'` or
  `'screen'`) on *every* search rather than only refused ones, so a deployment can read
  the answer instead of deriving it from somebody's threading model. The browser
  interaction suite asserts it -- the only place the question can be put to real Panel.

  A worker thread is **not** the escape hatch it looks like, and the measurement is worth
  recording: a catastrophic `re.search()` on a worker let the main thread tick once in
  2.2 s. The engine holds the GIL for the whole match, so abandoning the thread does not
  merely burn a core -- the kernel stays blocked anyway, which is the symptom being fixed.

- **spreadlinesp scopes the SVG ids it emits, so two figures on one page no longer
  collide.** Every other component mixes a per-render random integer into every id it
  writes (`xyp_<rand>`, `plotClip-<rand>`, `p2sll<rand>_<n>`, …), precisely because a
  finished SVG is normally embedded beside other figures and they then share one DOM.
  spreadlinesp did not: its cloud `<defs>` went out as `#cloud` / `#cloud_outline` and
  its per-bin selection clip as `#ccl_<bin>`. They are emitted only by the ego-set
  render -- a set-valued `ego=` with `highlight_nodes=` covering part of it -- which is
  why the golden set, all of which passes a scalar `ego=`, never showed it.

  `#ccl_<bin>` was the one that changed a render rather than only invalidating the
  markup. The `<defs>` bodies are fixed strings, so a duplicate `#cloud` resolves to an
  identical definition and still draws correctly; the clip rect, by contrast, is placed
  from *that figure's own layout*. `url(#ccl_0)` resolves to the first match in document
  order, so the second spreadlinesp on a page had its partial-selection rings clipped by
  the first figure's window -- and the window is 20px tall, so two figures of different
  heights clip to disjoint bands and the second figure's rings vanish entirely rather
  than draw wrong. The ids are now `cloud_<rand>`, `cloud_outline_<rand>` and
  `ccl_<rand>_<bin>`; the random integer was already being generated and passed into
  `__renderSVG__`, and simply never used. Rendering of a single figure is unchanged.

  linkp's `#cloud` is deliberately left bare: it has the inert form of the problem,
  and the reason is now pinned rather than assumed. `TestLinkPCloudDefs.
  test_the_cloud_def_is_invariant` asserts the `<defs>` body is byte-identical across
  renders (dark palette, `node_color=`, `node_opacity=`) and equal to `cloudIconDef()`
  verbatim, so two linkps on a page collide on an id that resolves to the same
  definition either way. The per-node color rides on the `<use>`'s `fill=`, which
  inherits into the def; the definition itself never moves.

  That invariance is load-bearing, and one plausible change breaks it: the def
  hardcodes `stroke="#000000"`, so the cloud outline stays black against a dark
  palette. Theming it would make the definition render-dependent, at which point the
  duplicate id stops being cosmetic — first match in document order wins, so figure
  one's definition would silently apply to every later figure. The test fails with the
  offset and the two differing strokes, and says to scope the id.

- **`warn once` is once per process again, not once per `Polars2SVG` instance.** The
  `OnceFilter` on the shared `polars2svg_logger` is stripped and reinstalled by every
  `__init__`, and the replacement started with an empty `seen_messages` — so any second
  instance re-opened every deprecation message the first had already emitted. It never
  showed while `Polars2SVG()` returned one cached object and components constructed
  their own (the guard at the top of `__init__` returned before reaching the logger),
  but it made the dedupe a property of the cache rather than of the process. The
  filter now carries the seen set over from the instance it replaces, which also
  survives a module reload.

- **A tapped ctrl-binding ran the unmodified branch.** `myOnKeyUp` writes
  `data.ctrlkey = event.ctrlKey` unconditionally, so releasing Control set it back to
  false -- and `applyKeyOp` runs asynchronously behind a lock, so it frequently read
  the post-keyup value. A tapped ctrl-c zoomed the view instead of copying: the wrong
  operation, silently. A human usually still holds the key when the server catches up,
  which is why it went unnoticed, but a keystroke queued behind a slow layout would
  not. `myOnKeyUp` now holds the modifiers while an operation is in flight,
  clearing them only once `key_op_finished` is empty -- Python empties it when the
  operation is done, so the next keyup resumes normally. Applies to LINKPI and the
  generic `xyp`/`timep`/`histop`/`chordp`/`piep` wrapper alike. (A first attempt used a
  separate keydown snapshot param; it worked in the browser and broke 10 Python tests,
  because the synchronous helpers are a documented non-browser entry point and set
  `ctrlkey` directly. One source of truth, fixed at the point it was being cleared, is
  both smaller and more honest.)

- **The brush cleared itself the moment the pointer reached a node.** `myOnMouseOut`
  was bound to three *sibling* hit layers that cover one another, so moving from the
  plot background onto a node fired mouseout on the layer being left -- which the
  handler read as "the mouse left the component". Brushing a node destroyed the brush;
  the same path also committed an open picker menu. It now returns early when
  `event.relatedTarget` is still inside the component (a null one, meaning the pointer
  left the window, is still a real leave).

  Alongside it, brush results are no longer applied in completion order. `_doBrushAt`
  runs outside the controller lock, so two moves in quick succession had two broadcasts
  in flight and the slower one won -- measured, a single move produced
  `brushUpdate(2 records)` followed by a `brushClear` belonging to an earlier position.
  Each op now takes a ticket and only the newest may broadcast, in all three components
  that brush, with the leave handlers bumping the ticket so a straggler cannot re-brush
  a component the pointer has left.

- **The drag band named the wrong set-operation.** `myUpdateDragRect` tested
  `data.shftkey`; the param is `shiftkey`, so the misspelling read undefined and both
  shift branches were dead code. A shift-drag (subtract) drew the black no-modifier
  band instead of red, and shift-ctrl (intersect) drew the green ctrl band instead of
  blue -- so the only cue about which of the four set-operations a release would
  perform actively pointed at the wrong one. The operations themselves were always
  correct, because `myOnMouseUp` reads `event.shiftKey` off the event; nothing but a
  browser could have caught it. `tests/interaction/test_mouse_gestures.py` now asserts
  all four band colours, and the two shift cases fail against the unfixed tree.

- **LINKPI let the browser context menu interrupt a ctrl-drag selection.** On macOS
  ctrl+click *is* the secondary click, so holding ctrl to add to a rectangular
  selection raised the browser popup mid-drag and lost the drag. The header TODO
  recorded a previous fix that "did not hold"; the browser suite showed why it looked
  that way -- the fix had gone in on the generic `_interactivep` components and been
  missed on LINKPI, the component with by far the most dragging in it. LINKPI now
  installs the same `contextmenu` listener. `tests/interaction/test_context_menu.py`
  asserts the guard on all four component families, and its LINKPI case fails against
  the unfixed tree.

- **`labelOnly()` crashed the render on a graph with integer node ids.**
  `__renderNodes__` filtered `pl.col('__first__').is_in(self.label_only)`, but
  `__first__` holds the *stringified* node name while a selection carries the
  original ids -- so on an integer-id graph polars raised
  `InvalidOperationError: 'is_in' cannot check for List(Int64) values in String data`
  and `renderSVG()` died. In the interactive controller that took the whole widget
  down: the exception escaped through `applyKeyOp` into the Panel callback, so
  pressing ctrl-s (sticky labels) simply stopped the component updating, with nothing
  in the browser to say why.

  Same root as the `nodeColor()` / `nodesWithColor()` `str()` fallbacks a few hundred
  lines away, and the fix matches their shape. It was the one uncast `is_in` in
  `linkp.py` -- the two others there, and the equivalents in `chordp.py` and
  `spreadlinesp.py`, already cast.

  Found by the new browser suite and reduced to a two-line repro with no browser in
  it; the regression test lives in `tests/test_linkp_labels.py`, where it belongs.


- **Ctrl-C in `linkpi` took the widget down on any kernel without a clipboard.**
  `pyperclip.copy()` reaches the clipboard of the machine the *kernel* runs on,
  which is the user's own machine only when the notebook is local. On a headless
  host -- a remote JupyterHub is the ordinary case, not an exotic one -- there is no
  copy mechanism and it raises `PyperclipException` from inside an async `param`
  watcher, where Panel logs the traceback and leaves the widget wedged with
  `key_op_finished` still set. The copy now degrades instead: the canvas says the
  clipboard is unavailable and the selected names go to `polars2svg_logger` at
  WARNING, so the thing the user actually asked for is still recoverable. Node
  names are also stringified on the way out, which the previous `'\n'.join()` would
  have raised on for the integer-node case the rest of `linkpi` supports.

- **A regex typed into `linkpi`'s search box could hang the session.** The `/.../`
  form compiles a browser-supplied pattern and runs it against every node;
  `re.error` was caught, but catastrophic backtracking is not an error -- `(a+)+$`
  simply never returns, and it takes the asyncio event loop with it, so the widget
  stops repainting and every other keystroke queues behind it. Two bounds now
  apply: patterns over `regex_max_pattern` characters (512) are refused, and the
  scan as a whole runs under `regex_match_budget` seconds (2.0). The deadline is
  checked **between subjects** rather than around a match, because `re.search()`
  cannot be interrupted once it has started -- which bounds the reachable case,
  since backtracking blows up with the length of the subject and node names are
  short. Both stops return the matches found so far and say so in the info line,
  rather than returning nothing.

- **The dataframe stacks grew without a bound.** `x` / `ctrl-shift-x` / `f` / `F`
  each push a level per keystroke, every level retains a whole DataFrame (plus, in
  `linkpi`, a rendered `LinkP` and a networkx graph), and nothing above ever popped
  them -- an afternoon of filtering was an unbounded retention of every intermediate
  frame. Both `InteractionController` and `linkpi` now refuse past
  `max_stack_depth` (64) and say so. Refusing the *new* level is the only available
  shape: `max_undo_levels` can roll its oldest entry off, but `dfs[0]` is the
  unfiltered base that every widening works against and that `popStack` calls TOP.
  `display()`'s replay of the shared MVC stack is exempt (`enforce_limit=False`) --
  that stack is authoritative, its levels already exist, and since the replay loop
  *advances by calling* `pushStack`, a refusal inside it would never terminate.
  `apply_push_selected()` / `apply_collapse_edges()` / `_refilter_union_()` now
  return whether the push happened rather than an unconditional `True`.

- **The interactive histogram's "None" bar could be neither selected nor filtered
  out.** A null in the `bin_by` column is a bin like any other -- polars' `group_by`
  gives it its own group, and histop draws it as a normal bar labelled `None` -- but
  every one of histop's bin-to-record paths resolved the selection through a join on
  the bin column, and polars joins treat null as *unequal to itself* by default. So
  the inner join returned zero rows and the anti join removed none of them: in
  `histopi` the bar swallowed drag selections, brushed nothing, ignored `/none`, and
  survived every attempt to filter it out -- the two failure directions the user
  sees are one missing `nulls_equal=True`. `filterByRectangle()`, `filterByOval()`,
  `filterBySubstring()` and `recordsAt()` (both the bar and the distribution-strip
  branch) now share one `__recordsForBins__()` helper, so the null-aware join and
  the internal-column cleanup they each repeated live in a single place. Also
  covered: numeric bin columns, and tuple `bin_by`, where `pl.concat_str` nulls the
  whole `__bin__` value if any field is null.

- **The interactive pie/donut/waffle's "None" slice, same root cause plus a second
  defect underneath it.** `Piep.__binsForBins__()` needed the same
  `nulls_equal=True`, but fixing only that would have left click and brush dead on
  the "None" slice while a *drag* across it worked: `__binAtAngleDist__()` and
  `__binAtWaffleXY__()` returned `None` to mean "no slice under this pixel" -- the
  same value as the null bin itself -- and every caller resolved the ambiguity in
  favour of "miss", while the drag path reads `s['bin']` straight off the slice
  list and so never asked. The two hit-testers now return a `_NO_BIN_` sentinel,
  which is what makes the null slice expressible at all. A null bin folded into the
  synthetic `(other)` slice is reachable through it as well.

  An audit of the remaining components found the same shape of bug in two more, both
  now fixed below (chordp, smallp). xyp, timep and linkp are clear -- they join on
  `__p2s_index__` or on computed pixel/time bins, never on a user value, and linkp's
  `null_nodes=True` already materializes nulls as real string node names for exactly
  this reason.

- **chordp deleted rows that a null endpoint had nothing to do with, and could not
  be built at all with one.** Three defects over the same idea, which chordp had
  already committed to and then not carried through: a chord needs two endpoints, so
  a row missing one is not in the diagram -- `__calculateOrder__` has always built
  its node set with `drop_nulls()`.

  1. **Construction raised `TypeError`.** `df_edge_weights` was built with a plain
     `group_by`, which keeps a null group, so `None` reached `leafWalkFromEdges`'
     `sorted(node_set)` and raised
     *"'<' not supported between instances of 'str' and 'NoneType'"*. Only an
     explicit `order=` got past it. Edges now drop when either endpoint is missing,
     so the weights agree with the node set. A frame with null endpoints renders
     **byte-identically** to the same frame with those rows deleted.
  2. **Selection lost rows.** `is_in()` yields *null* for a null endpoint, Kleene
     logic carried it through the `&`/`|` chain, and `filter()` drops a null mask
     row -- as does the complement, since `~null` is null. So `remove_records=True`
     deleted every null-endpoint row from **both** halves: on a 5-row frame,
     select-all returned 3 and remove-all returned 0, and the interactive stack then
     held the truncated frame. The mask is `fill_null(False)` now, so select and
     remove partition the frame for every query.
  3. **A three-part relationship crashed every selection method.** `(fm, to, weight)`
     is accepted at construction, but `recordsAt()`, `filterByRectangle()` and
     `filterByOval()` all unpacked it as a pair and raised *"too many values to
     unpack"* -- a hard failure on the first drag in `chordpi`. They index the
     relationship instead of unpacking it.

  All three now go through one `__maskForNodes__()` helper.  `recordsAt()` keeps its
  *either*-endpoint contract, where the rectangle and oval are the *both*-endpoint
  one, so a row with one null endpoint is still brushable through the endpoint it
  has; that difference is deliberate and is now asserted.

- **smallp's "None" facet was a permanently empty tile, and its rows fell out of the
  remainder as well.** The quietest of the four, because everything *looked* right:
  a null `category_by` value gets its own group from `group_by`, so the tile was
  created, laid out and labelled `None` like any other -- but `__filterForKey__()`
  populated it with `pl.col(c) == key[0]`, and comparing to `None` yields null for
  every row, which `filter()` then drops. polars had been saying so on every render
  (*"Comparisons with None always result in null. Consider using `.is_null()`"*).
  The multi-column form did not get that far: a key holding a null types its struct
  literal as `Null`, so `is_in` raised `InvalidOperationError`.

  The remainder tile had the same defect from the other side. It was built as
  `~col.is_in(visible)`, and since `is_in` yields null for a null value and `~null`
  is null, rows with a null category were dropped from the remainder too -- present
  in the frame and drawn in **no tile at all**, which is why the empty facet was easy
  to read as "there is nothing there".

  Both paths go through a new `__predicateForKey__()` built on `eq_missing()`: null
  equals itself and the result is never null, so the `&`/`|`/`~` over it stay total.
  Tested as a coverage invariant -- every row lands in exactly one tile, its own
  facet or the remainder, at every canvas size -- rather than against one expected
  layout.

- **A null in a *color* field crashed timep, and an all-null one crashed histop too.**
  The tail of the same sweep, on the axis the four fixes above did not touch: not
  selection, but whether the component can be built at all.

  `Timep.__computeAggregates2__()` ordered its stacked-bar categories with a plain
  `sorted()`, which compares `None` against the other values --
  *"'<' not supported between instances of 'NoneType' and 'str'"* -- so a stacked
  timep whose color field held a single null could not be constructed. (Same shape as
  the chordp crash above, and the last `sorted()` over user values in the package that
  was not already guarded.) It sorts on `(v is None, v)` now: nulls last, and the
  non-null order bit-for-bit what it was. Worth noting for whoever reads this next:
  `_color_categories_` is assigned at three places in timep and **read nowhere** in the
  package, the tests, or the notebooks -- the crash was in computing a value nothing
  consumes, and deleting it is probably the better fix.

  Underneath that, `p2s_render_mixin`'s rank join built its lookup frame by inferring
  the dtype from the category list, and a list that is entirely null infers as `Null`,
  which cannot be a join key against `String` or `Int64`
  (*"datatypes of join keys don't match"*). Both **timep and histop** -- everything
  going through `colorizeBar()` / `colorizeAllBarsVertical()` / `colorizeAllBarsHorizontal()`
  -- therefore failed to render a frame whose color column was all null, for both
  dtypes. The lookup now pins the column's dtype from the frame it joins against, and
  the join takes `nulls_equal=True` so a declared null category gets its declared rank
  instead of falling through to the bucket meant for unmentioned values. Every golden
  stayed green, which is the evidence that the change is inert without nulls.

- **README.md documented an interactive API that raised `TypeError` if you
  followed it, and four smaller claims that were never true.** The page carries a
  section rebutting a hallucinated `from polars2svg import display_svg` snippet
  that circulates in search results -- while asserting, in prose no code block
  demonstrated, that the interactive variants "share the same signatures" as the
  static components. They do not: `p2s.xypi(df, "x", "y")` raises
  `TypeError: xypi() takes 2 positional arguments but 4 were given`, because
  `xypi` wraps an already-rendered component rather than a DataFrame. That section
  now names the seven variants that exist (there is no `spreadlinespi`, which the
  old "etc." over an eight-row table implied), shows the real
  `p2s.panelize([[xi, hi]])` composition, and is self-contained so it works when
  reached through the page's own `#components` anchor. Also fixed: three hero
  images that 404 from the public repo and therefore from the PyPI project page;
  `polars2svg.gpu_backend()` recommended for diagnosing the broken-Linux MLX
  install, without noting that its import guard makes it *absent* in exactly that
  case; a maintainer script named at a path that exists in only one of the two
  repos; a missing `[mlx-cuda13]` line; and `ROW_COUNTp`/`SETp` written bare in
  the `count=` table though both are instance attributes.

- **histop cropped its bin labels at half the bar's width.** The per-bin label is
  drawn inside the plot at the left edge, so the whole bar row is available to it,
  but `_lbl_max_w_` was `self._plot_w_ * 0.5` -- half the row was thrown away and
  names with ample room came out as `'cinderell...'`.  The budget is now the full
  plot width less a 2px pad on each side.  Because `cropText()` overhangs the width
  it is given by the ellipsis it appends, the fit test and the crop take different
  budgets: the untruncated label is measured against the whole span, and only when
  it does not fit is it cropped against the span less the ellipsis -- so a cropped
  label lands inside the plot border instead of over it, and a label that fits the
  row is never truncated.  No golden changed (none carried a cropped label), so two
  tests in `test_histop_basic.py` now cover both halves.

- **A tuple relationship endpoint rendered fine on its own but broke the moment it
  was interactive.** `p2s.linkp(df, [(('module','class'),'param')])` drew correctly,
  then `panelize()` raised `ColumnNotFoundError: unable to find column "__fm0__"`.
  A tuple endpoint is expanded into a synthetic `'|'`-joined `__fm{i}__` column and
  the component rewrites its own `relationships` to name it — but that column exists
  only on the private render frame (`linkp.df`), never on `df_orig`. `linkpi()` built
  its graph, and stocked `ln_params`, from `df_orig` paired with the *rewritten*
  spec. The pristine spec was already being saved as `relationships_orig` and simply
  had no reader; it does now, on both the graph build and every stack operation
  (`pushStack`, `replaceBaseDataframe`, edge filter / collapse / unfilter). Node
  names still line up because `createNetworkXGraph()` joins with the same separator.
  All-string relationships were never affected, which is why this went unnoticed.
- **`_extractNodes_()` returned an empty set for a tuple endpoint** — no exception,
  just every node looking absent, which reads downstream as "nothing is visible". It
  now joins tuple endpoints the way the graph does before matching.
- **`render_with()` was broken for a tuple endpoint on linkp, chordp and
  spreadlinesp**, independently of `panelize()`: a template clone inherited the
  template's already-rewritten `relationships`, whose endpoints are plain
  `'__fm0__'` strings by then, so re-running the expansion was a no-op and the
  clone's fresh frame never got the column — `field "__fm0__" not found in
  DataFrame`. Clones now re-expand from the pristine spec (an explicit
  `relationships=` override still wins).
- **`spreadlinepi`'s `'x'` (filter out selection) had the same pairing error** in
  `_filter_out_nodes()`: rewritten relationships against `_spread_.df_orig`. It also
  leaked the scratch join column into the pushed frame; the frame is now returned
  with the caller's columns.
- **Four `ChP.__validateInput__()` errors identified themselves as `LinkP`.**
- **`stack_control.sketchHtml()` was annotated `-> str` but returns
  `self.mod_inner or None`** — and `None` is the documented "defer to
  `_repr_svg_()`" signal in the `SketchRepresentable` protocol.
- **The runtime-built widget classes hid their own `self`.** `stack_control` and
  `spreadlinepi` define the methods of their `type()`-constructed classes as
  module-level functions, where `self` is an ordinary parameter; 18 of them were
  unannotated and invisible to a per-method coverage count.
- **`render_with(df, **overrides)` could not take `Unpack[<Component>Kwargs]`** —
  PEP 692 rejects a `**kwargs` TypedDict that repeats a named parameter, and `df`
  is both. It stays `Any`, with a comment saying why.
- **`Polars2SVG._apply_defaults()` typed its mapping as `dict`**, which a
  `TypedDict` is not assignable to — the same phase-2 incompatibility already
  fixed in `assignKwargOverrides()`. Now `Mapping[str, Any]`.
- **`webgpu()` returns `None` when the component has no display list** but was
  annotated `-> dict` on all eight components.
- **`xyp.__constructOrderColumns__()` computed `_is_dict_` and then branched on
  it** in three places, which no checker can narrow through; now an inline
  `isinstance`, and the now-unused variable is gone.
- **`udist_scatterplots_via_sectors_tile_opt` built and discarded a tuple per
  statement in 21 places** (`_lu_['a0'].append(x), _lu_['a0u'].append(y)`), inside
  the per-sector loops; `od_flow_layout` had one more in its flow-indexing loop.
  Rewritten with `;`.
- **`ncp_layout._stage2_crossing_edge()` returns `None` when no edges cross** but
  was annotated `-> tuple`.
- **`Polars2SVG.assignKwargOverrides()` / `assignKwargsWithDefaults()` typed their
  mapping as `dict`**, which a `TypedDict` is not assignable to — the phase-2
  `Unpack` work made components pass exactly that. Now `Mapping[str, Any]`.
- **Eleven parameters annotated non-optional while defaulting to `None`** --
  `chordp` (2), `p2s_graph_mixin` (3), `tfdp_layout` (2), `circle_packer`,
  `interactive_controller`, `p2s_interactive_mixin`, `p2s_legend_mixin`,
  `p2s_render_mixin`. Eight predate this migration.
- **`p2s_graph_mixin.rectangularLayout()` used `isinstance(nodes, list) == False`**
  in three places; rewritten as `not isinstance(...)`, which reads better and lets
  a checker narrow the type.
- **`circle_packer` held a tuple expression used to sequence two statements**
  (`seen.add(next), seen.add(prev)`), building and discarding a tuple per iteration
  of the pack loop.
- **`_svgRootWxh_()`, `optimalInscriptionCircle()`, `__approximateInscribedCircle__()`
  and `Tile.gatherMetrics()` had return types contradicted by their own code** --
  see the trace blind spots above.
- **`chordp` / `piep` small-multiple kwargs dicts.** `_kwargs_` is a heterogeneous
  dispatch dict seeded with `sm_shared` (a `set`), which pinned its value type and
  made every later `_kwargs_['...'] = <list/tuple>` an error. Now annotated
  `dict[str, Any]`, and `renderSmallMultiples()` is annotated with it.
- **`chordp` `node_gap` is a float, not an int.** Its default is the literal `2`,
  but the ring layout assigns `0.0` to it when the nodes do not fit.
- **`circle_packer`'s host reference was typed `object`.** It calls
  `overlappingCirclesIntersections()`, `circlesOverlap()` and three other geometry
  helpers on `rt_self`, so `object` was too narrow to be true.

- **`layout_budget.Budget` attribute types.** `stopped_at`, `note`, `_t0_` and `_total_`
  were initialized to `None` with no annotation, so a checker inferred their type as
  `None` and every later assignment in `start()`/`_stop_()` was an error. Now annotated
  `Optional[...]`.
- **`laguerre_voronoi` suppression that suppressed nothing.** The quadtree insert loop
  carried `# type: ignore[union-attr]` on a line whose actual error code is `attr-defined`
  (mypy narrows `self.children` to exactly `None` inside the enclosing `is None` test, and
  `_subdivide()` reassigning it is invisible), so the ignore covered nothing. The code list
  now matches. No runtime assert was added -- that line is the insert hot loop.

  Both were found by promoting those modules into the typing ratchet, which is what the
  promotion step is for.

- **A label map is no longer mistakable for the flag that turns labels on.** `node_labels=`
  supplies the `{name: display_str}` map; `draw_node_labels=` turns the labels on. One prefix
  apart, so the value meant for the flag lands on the map -- and a bool there failed in
  whichever way the parameter happened to be consumed: stored and never read with the draw
  flag off, or `object of type 'bool' has no len()` from the middle of the render with it on.
  Neither names the parameter, and neither names the fix. linkp had been catching exactly
  this for `link_labels=` since edge labels landed; the guard simply never reached the
  parameters beside it.

  That guard now lives in one place -- `Polars2SVG.rejectBoolParam()` -- and covers
  `node_labels=`, `link_labels=` and `label_only=` on linkp and `node_labels=` /
  `label_only=` on chordp, which had the identical defect and failed just as deep
  (`'bool' object has no attribute 'items'`). It raises at parse time with a message naming
  the flag to use instead. Bool only, deliberately: these parameters accept several shapes
  each, so this catches the one wrong value that is a predictable confusion rather than a
  typo -- the same line `normalizeWxh()` already draws between a bool and the other ints.

  This is a behavior change: code passing `node_labels=True` today renders no labels and now
  raises instead. That is the point -- it is how the mistake went unnoticed. The linkp
  special-character test in `test_edge_case_inputs.py` made exactly it, rendered zero `<text>`
  elements, and asserted nothing about labels for as long as it existed, hiding the entity
  escaping bug above. `tests/test_label_param_flag_confusion.py` covers every label map and
  filter on both components, and checks that the shapes they really accept still work.

  spreadlinesp also declares `node_labels=`, and it has a *different* defect -- the parameter
  is never read at all, bool or not -- so it is deliberately left alone here.

- **XML escaping has one door, and it is the last step.** Escaping was spelled five
  different ways -- `svgText()` in the text mixin, the same standard-library call inline in
  `chordp` and `spreadlinesp`, two hand-rolled `.replace()` chains in `linkp` (one each
  way), and nothing in the interactive chrome, whose strings are its own. Nothing tied them
  together, and the convention broke where two of them met: `linkp` escaped the node-label
  column and *then* cut the escaped string by character count. `_wrap_label_()` breaks at
  `label_line_width` characters and the ellipsis path slices the last line, so a `&` or `<`
  landing near a cut split its entity down the middle --
  `<tspan ...>aaaaaaaaa&</tspan><tspan ...>amp;bbbbb</tspan>` -- which is not well-formed
  XML. Browsers tolerate it through `innerHTML`, so it read as display corruption rather
  than script execution, but a strict consumer rejects the whole document: `save('.png')`
  and any `<img>` tag. At the default `label_line_width=32` it took a label longer than 32
  characters with a special character at the wrong offset; at narrower widths, much less.

  There is now one function, `p2s_text_mixin.svgEscape()` (with `svgUnescape()` for the
  parse-back direction), reachable as a module import or as a `self.p2s` method, and one
  rule stated in its header: **escape last**. Everything that measures, crops, wraps,
  truncates or slices works on the raw string; the escape happens immediately before the
  text is interpolated into markup. Every call site in the package now goes through it,
  including `p2s_displaylist.svgToDisplayList()` and the WebGPU error overlay.

  Two things fall out of the ordering fix. `linkp`'s node-label wrap now breaks at
  `label_line_width` characters *of the label*, not of its escaped spelling, so a label
  containing `&` wraps where a caller asking for 10 characters per line would expect rather
  than five characters early; and off-canvas culling, which measured `textLength()` on the
  escaped string, no longer charges five characters for a `&` that draws as one -- the same
  correction applies to link labels. `_node_label_info_`, which feeds the glyph atlas, now
  carries the raw label, so the GPU path no longer has to un-escape what the SVG path just
  escaped. No golden changed.

  `tests/test_svg_escaping.py` covers all of it: the door's own contract, the wrap and
  ellipsis paths swept across every offset a special character can occupy, a round-trip
  check through every component that puts row data into markup (`histop`, `piep`, `xyp`,
  `chordp`, `linkp` node/link labels and legend, `spreadlinesp`, `smallp`), and a source
  scan that fails if a sixth escaping mechanism appears. The test meant to be watching this,
  `test_edge_case_inputs.py::test_linkp_labels_special_chars`, passed `node_labels=` (the
  `{name: display}` map) where it meant `draw_node_labels=`, rendered zero `<text>` elements
  and so asserted nothing about labels; it now names the flag and asserts the label text.

- **`LinkP` curve geometry no longer overflows Int32 at high zoom.** Screen coordinates are
  `Int32`, and `__curveControlPointColumns__` squared the endpoint deltas in that dtype to
  get the chord length. Past ~46,341 pixels of separation -- routine once a `view_window`
  magnifies the layout -- the square wraps: negative, and `sqrt()` returns NaN that rides
  into the Bezier control points and out into `d="M ... C NaN NaN NaN NaN ..."`, which no
  renderer draws; or positive, and the curve is silently bowed to a wrong length. On the
  §3 fixture at 100x, 196 of 587 edges had NaN control points, and a 557,200px chord
  measured 35,133px. `__arrowColumns__` had the same defect on the `line` branch, where
  both terms are `Int32`. Both now lift to `Float64` before squaring, exactly as
  `__segmentDistSqExpr__` already did deliberately. No effect on an unzoomed render --
  every golden is unchanged -- and found while verifying the off-canvas cull above.

- **A genuinely broken `spreadlinepi` import is no longer swallowed.** `interactive_controller`
  registers the `SpreadLinesP` wrapper behind `except ImportError: pass`, which is right for the
  module cycle it exists for — `spreadlinepi` imports the controller first and registers itself
  at the end of its own body, so whichever import wins completes the registry — but it also
  caught every unrelated `ImportError`. A real failure inside `spreadlinepi` therefore dropped
  `SpreadLinesP` from `_PLOT_TYPE_TO_WRAPPER_` silently, and `panelize()` then reported `no
  wrapper for component type "SpreadLinesP" (register it in _PLOT_TYPE_TO_WRAPPER_ …)` —
  instructions to do the thing the code already does — while hiding the actual error. The
  handler now re-raises unless the module is genuinely mid-import: a partially initialized
  module is still in `sys.modules`, a broken one has been removed from it. Latent rather than
  live; both import orders resolved correctly before and after, and the registry entry is now
  pinned by `test_spreadlinepi.py::TestWrapperRegistration`.

- **`TestLabelModeCycle` no longer draws its node positions from the unseeded global RNG.**
  The fixture passed no `pos=`, so `LinkP` placed all five nodes randomly; when two adjacent
  nodes landed close together the edge became too short to carry its label (the text is
  cropped to the edge length) and `test_link_states_actually_render_edge_labels` failed. The
  test is about the label-mode cycle, not about layout, so the positions are now pinned.
  Latent since the test was written — every `LinkP` construction and every `renderSVG()`
  draws from `random`, so any change to how many renders precede it reshuffles the outcome.

- **`XYp` resolves the visible world window in one place** (`__resolveRanges__`), which the dot
  transforms, the numeric grid lines, the axis end labels, and everything downstream of
  `x_transform_vars`/`y_transform_vars` (`wxToSx`, background shapes, `filterByRectangle`,
  `recordsAt`) now all read. `__renderContext__` previously recomputed the axis minima and
  maxima from the post-filter dataframe, independently of the window the dots were
  transformed with; the two agreed for every shipped configuration, so this is a no-op for
  existing plots, but it is what lets `aspect=` move the dots and the grid lines together.

### Removed

- **`PolarsForceDirectedLayout` and `ConveyProximityLayout`** — deprecated in 0.2.0 with a
  warning naming this release, and now deleted along with their modules
  (`polars_force_directed_layout.py`, `convey_proximity_layout.py`). Importing either name
  from `polars2svg` now raises `ImportError`.

  The migrations are unchanged from the 0.2.0 deprecation notice:

  | Was | Use |
  |---|---|
  | `PolarsForceDirectedLayout(g).results()` | `networkx.spring_layout(g)` |
  | `PolarsForceDirectedLayout(g, pos=pos, static_nodes=fixed)` | `networkx.spring_layout(g, pos=pos, fixed=list(fixed))` |
  | `ConveyProximityLayout(g)` — for a distance-preserving layout | `LandmarkMDSLayout(g)` or `PivotMDSLayout(g)` |

  Both caveats from that notice still apply. `networkx.spring_layout` is
  Fruchterman-Reingold and is **not** distance-preserving — if screen distance tracking
  graph distance is what you wanted, the MDS pair is the replacement, not spring. And
  **resistive (effective-resistance) distances have no replacement**:
  `ConveyProximityLayout(use_resistive_distances=True)` was their only source in the
  framework.

  With both gone, the framework no longer implements Cohen (ACM ToCHI 1997), "Drawing
  Graphs to Convey Proximity"; its entry has been dropped from the README's references.
  The `layouts` extra is unaffected — both modules used only networkx and numpy, which
  many other layouts still need.

## [0.2.0] — 2026-08-28

### Removed

- **`linkp`'s `force directed` and `convey proximity` interactive layout operations.** Both
  were unbounded at interactive sizes and neither was the best available implementation of
  what it did. Measured on `barabasi_albert_graph(n, 3)`: `force directed` took 4.28 s /
  36.34 s / 114.59 s / **784.20 s** at n=500/1000/2000/4000 — at n=4000 that is ~75x the
  next-slowest layout operation and ~7,800x the median one. `convey proximity` took
  **12.03 s** at n=2000 with a 2.77 GB peak RSS, scaling as n^2.

  `spring nx` now covers both jobs (see Changed). The classes themselves remain importable
  this release under a deprecation warning — see Deprecated.

### Deprecated

- **`PolarsForceDirectedLayout` and `ConveyProximityLayout`** — both emit a one-time
  deprecation warning on instantiation and will be **removed in 0.3.0**. They are two
  implementations of the same paper (Cohen, ACM ToCHI 1997), and after their removal the
  framework does not implement that method.

  Migration:

  | Was | Use |
  |---|---|
  | `PolarsForceDirectedLayout(g).results()` | `networkx.spring_layout(g)` |
  | `PolarsForceDirectedLayout(g, pos=pos, static_nodes=fixed)` | `networkx.spring_layout(g, pos=pos, fixed=list(fixed))` |
  | `ConveyProximityLayout(g)` — for a distance-preserving layout | `LandmarkMDSLayout(g)` or `PivotMDSLayout(g)` |

  Two caveats worth stating plainly. `networkx.spring_layout` is Fruchterman-Reingold and is
  **not** distance-preserving, so layouts will differ from Cohen's stress majorization — if
  screen distance tracking graph distance is what you wanted, the MDS pair is the
  replacement, not spring. And **resistive (effective-resistance) distances have no
  replacement**: `ConveyProximityLayout(use_resistive_distances=True)` was their only source
  in the framework.

### Added

- **`flowmap_max_flows=`, `flowmap_iterations=` and `flowmap_samples=` on `linkp`** — the
  quality-for-time knobs for `link_shape='flowmap'`. `ODFlowLayout` has always accepted the
  latter two; `linkp` hardwired the paper's defaults, so the only way to make an expensive
  flow map cheaper was not to draw one.

  `flowmap_max_flows` is the new one, and the one with real leverage: it lays out only that
  many flows, largest count first, and draws the rest as plain curves. Because the layout's
  cost grows faster than the square of the flow count, decimating the input beats trimming
  the iteration budget by a wide margin. On a 560-flow render measuring **65.2 s** at the
  defaults:

  | | time | speedup |
  |---|---:|---:|
  | defaults (all flows, 100 iterations, 15 samples) | 65.2 s | — |
  | `flowmap_samples=8` | 32.6 s | 2.0x |
  | `flowmap_iterations=30` | 19.7 s | 3.3x |
  | `flowmap_max_flows=100` | 4.2 s | **15.7x** |
  | `flowmap_max_flows=100, flowmap_samples=8` | 3.0 s | **21.9x** |

  The flows that get dropped are the ones carrying least, which are also the ones a reader
  is least likely to be tracing — and the paper's method targets ~100 flows precisely
  because that is what stays readable. Every link is still drawn either way; decimation
  changes how a flow is drawn, never whether it is.

- **`backend=` on `ODFlowLayout` and `flowmap_backend=` on `linkp`** — `'auto'` (default,
  unchanged behaviour), `'numpy'` or `'mlx'`. The two are not numerically identical: MLX
  computes the force kernels in float32 where NumPy uses float64, and the force iteration
  compounds that into control points differing by pixels rather than by rounding. Pin it
  when a flow map is going to be compared against a stored expectation, so the comparison
  stays a property of the code rather than of whichever extras happen to be installed.

- **`linkpi`'s picker menus say which choices will stop to ask, and stop committing those
  by accident.** An operation that will ask a question at a large enough graph now reads
  `spring nx  (asks >8,000 nodes)` in the picker, and `flowmap  (asks >200 edges)` in the
  shape picker, so the cost is visible at the moment of choosing rather than after
  committing. The annotation comes from the operation's declaration, so it stays true
  whatever is on screen.

  Those items are also exempt from the two ways these menus used to commit without an
  Enter: the single-character mnemonic, and the 2.5-second inactivity timeout. Pressing
  `l` then `3` previously started the force layout in two keystrokes with nothing in
  between, and walking away from an open menu could commit whatever happened to be
  highlighted. Cheap operations are unchanged — annotating everything would make the
  annotation worth nothing.

- **Escape cancels a running layout in `linkpi`, keeping its best-so-far result**, and
  `flowmap_time_budget=` on `linkp` gives the same treatment a wall clock. The iterative
  layouts polars2svg owns — `ODFlowLayout`, `NCPLayout`, `TFDPLayout` — now accept a
  `layout_budget.Budget`, checked once per iteration, which stops on a time limit or on a
  caller-supplied signal and returns what it has. Force layouts truncate gracefully: fewer
  iterations is a less-relaxed layout, not a broken one, and every node or flow still comes
  back with a finite position. What it cost is reported in the interactive info line.

  Opt-in by design — with no budget these layouts behave exactly as before, which is what
  keeps their determinism meaningful, since a wall-clock limit cannot be reproducible. For
  the same reason a truncated flow map is **not** cached: it reflects how fast the machine
  happened to be at that moment, and caching it would make one slow instant permanent for
  the rest of the session.

  This is the treatment that only works on loops polars2svg owns. `spring nx` and louvain
  are imported and expose no per-iteration hook, so they keep the confirmation gate and the
  before-the-call levers instead.

- **`linkpi` keeps working while a slow operation runs.** Layout operations, community
  detection, background producers and the switch to `link_shape='flowmap'` now run on a
  worker thread instead of on the event loop, so the widget keeps repainting, the status
  line stays visible, and a long operation looks like a long operation rather than like a
  hang. A short note naming the running operation is painted before the work starts.

  Being plain about what this is not: it does **not** make anything interruptible. Python
  cannot stop a thread parked inside numpy or networkx, so the confirmation gate and the
  quality-for-time levers remain the things that bound the cost. What this changes is
  whether the browser is alive while you wait.

  A user action that arrives while an operation is running is now **dropped rather than
  queued**, with a brief `busy` notice. Queueing them meant a burst of stale operations
  replaying against a view that had since moved — for a widget driven by held-down keys,
  worse than losing the keystrokes. Updates arriving from *linked views* are not dropped:
  those are peer-driven, and skipping one would leave this view showing something the
  others are not.

- **`linkpi` asks before running an operation that is declared to need asking at the
  current graph size.** Each layout and background operation now carries a declaration of
  what can be done about it if it runs long — whether it has a loop that could take a
  deadline, whether it is pure enough to move to a subprocess, which parameters trade
  quality for time, and the node count above which it should ask first. Over that count
  the operation refuses once and says so on the canvas; repeating the same operation runs
  it, and asking for anything else in between cancels the pending confirmation. Switching
  `link_shape` to `'flowmap'` is gated the same way.

  The declarations are deliberately *not* a cost model. Measured growth is too unstable to
  fit: the same algorithm on the same graph family produced per-doubling exponents of 3.1,
  1.7 and 2.8, and the flow-map layout varies 12x in runtime at a *fixed* flow count
  depending only on how clustered the flows are. So the registry records properties of the
  code — readable and checkable — and the confirmation message names the size and the
  threshold, never a predicted duration.

### Changed

- **`linkpi`'s `spring nx` spends fewer iterations on large graphs.** networkx's default of
  50 costs 10.4 s at 4,000 nodes and 43.2 s at 8,000. Above 2,000 nodes the count now scales
  down proportionally (floored at 10), which brings 8,000 nodes to 10.6 s — a 4.1x saving.
  networkx exposes no per-iteration hook, so unlike the layouts polars2svg owns, the choice
  has to be made before the call rather than by interrupting it. What was spent is reported
  in the interactive info line. Note this bounds the growth without flattening it: the
  per-iteration cost still rises with the graph.

- **`linkp`'s `spring nx` layout operation now runs with a selection**, laying out the
  selected nodes while pinning the rest through `networkx.spring_layout`'s `fixed=`. It
  previously declined outright when anything was selected, which is why a second
  force-directed implementation existed. Measured 3–13x faster than the implementation it
  replaces on the selection path (0.180 s vs 2.30 s at n=500; 1.799 s vs 7.31 s at n=2000),
  holding pinned nodes to within float32 rounding. `fixed=` also suppresses networkx's
  rescale, so pinned nodes keep their exact coordinates.

- **`linkp` caches the `link_shape='flowmap'` force layout** instead of recomputing it on
  every render. The layout depends only on the flow endpoints and the obstacle geometry, so
  renders that change neither — a label toggle, a selection, a brush, a stack step — now
  reuse the previous result. Pan and zoom still recompute: the layout runs in screen
  coordinates, so they genuinely change its input.

- **`linkp`'s flowmap warning is more accurate.** It described the layout as quadratic in the
  flow count; measured growth is faster than that (exponent 3.0–4.0 on both the NumPy and MLX
  paths), and the count is not the whole story — the intersection-reduction pass works on
  flows sharing a node, so a dispersed set of flows costs far more than a hub-heavy set of
  the same size.

### Fixed

- **A missing golden-image reference was silently created instead of failing the test.**
  The helper wrote the file whenever it did not exist, which is a convenient default
  exactly once — on the very first run — and a trap afterwards: any checkout without the
  reference files re-baselined the whole suite against whatever that machine produced and
  reported green. Writing now requires `UPDATE_GOLDEN=1`; a missing golden fails and says
  so. (Test-suite only; no effect on the published package.)

- **A `linkpi` layout operation that declined to run still consumed an undo level.** Any
  operation that returned without moving anything — a global layout asked for with a
  selection in place, or one that raised — left a no-change snapshot on the undo stack, so
  the next `u` was a silent no-op the user had to press twice.

- **A `linkpi` layout operation or community detection that ran out of memory looked like a
  key press that did nothing.** Both call sites caught bare `Exception`, which swallowed
  `MemoryError` (and `KeyboardInterrupt`) and left the view untouched with no message. Those
  two now propagate, and every other failure is logged through the package logger rather
  than discarded.

- **`LandmarkMDSLayout` computed √n full-graph Dijkstras and discarded the result.** The
  block recomputed the adjacency matrix and landmark distance array after the coordinates
  were already assigned, and nothing read it. Removing it cuts 18–27% off every call
  (0.04 s → 0.024 s at n=2000).

### Added

- **`FlowFieldBackground` — a layered flow-field background for an existing layout**
  (PLANNING.md **§9.2 / B4**). Given the positions a `linkp` is already drawing and the
  individual edge records behind it, it returns `{name: BackgroundShape}` cells that
  linkp draws under the links to show which way traffic is moving. A vector field holds
  one vector per point, so opposing and crossing flows cancel where they overlap; the
  edges are split into `k_layers` internally coherent layers instead, each drawn as its
  own field. `k_layers=1` is the plain (cancelling) net field, `2` is the dominant flow
  plus what fights it, `3+` peels a further crossing stream. Every edge lands in exactly
  one layer, so K is a hard count rather than a cap. `glyph='arrow'` draws filled darts
  anchored on the grid; `glyph='streamline'` draws evenly-spaced integral curves with
  filled head markers. NumPy and Polars only — unlike the graph layouts it needs no
  optional extra. Exported as `p2s.FlowFieldBackground` and
  `from polars2svg import FlowFieldBackground`.
  - **Not a layout.** It moves no nodes and has no `results()`, so it does not satisfy
    `LayoutAlgorithm` and cannot be mistaken for one. Its cells carry their own
    appearance, so `background=` is the only argument a caller passes.
  - **Cost is bounded by two limits, because there are two costs.** The kernel footprint
    is memory and grows with edge *length* (`support_budget=`, default 6M grid cells);
    the layer assignment is time and grows with edge *count* (`max_edges=`, default
    25 000). Over budget, the grid is coarsened toward `min_grid_res` first — every edge
    kept, spatial detail lost — and only then are the lightest edges dropped.
    `summary()` reports whatever happened. A 5 000-node graph of 400 000 canvas-spanning
    edges went from exhausting memory to 1.9 s.
- **Background operations in `linkpi` (shift-b)** — a picker of background *producers*,
  separate from the layout-operation picker. Committing an entry runs it immediately
  (these are one-shot actions, not a mode). Ships `flow field (2 layers)`,
  `flow field (3 layers)`, `flow field (streamlines)` and `clear background`; `b` still
  cycles background visibility. A background operation deliberately does **not** go
  through `apply_layout_operation()`: it costs no undo slot (undo restores positions, and
  none moved), does not reset the view window, and skips `__contractCollapsedGraph__`.

### Changed

- **`neighborhood (spatial)` moved from the layout picker to the background picker**
  (shift-G → shift-b, mnemonic `n` in both). It never was a layout: it clusters the
  positions already on screen and outlines each neighbourhood, leaving every node
  exactly where it was (measured: 0 of 40 moved, against 40 of 40 for `hyper tree
  donut`, `circle pack` and `neighborhood (graph)`). As a layout operation it cost an
  undo slot and reset the view window for a change it never made, ran through
  `__contractCollapsedGraph__` (which hands a non-moving producer a `.pos` that
  disagrees with its `.df`), and its cells were treated as layout-owned — so any later
  layout wiped neighbourhoods that still described the unchanged positions. As a
  background operation it does none of that and its cells are contextual. It is
  **removed from the layout picker**, not listed in both. `neighborhood (graph)` stays a
  layout operation: it repositions communities, so its cells really are its own output.
  Its selection guard is also gone — a background describes the whole embedding, and
  `neighborhoodLayout` has no way to scope the clustering anyway.

- **A background now has a lifetime determined by its provenance** (PLANNING.md **B4**).
  A background that *is* a layout's own output (`hyper tree donut`, `circle pack`, the
  `neighborhood` pair) still dies when a later layout produces none. A background
  produced *for* a layout — anything from the shift-b picker — is contextual: it survives
  node drags and later layouts, and is replaced only by another background or an explicit
  clear. Moving nodes in response to what a background showed is the intended workflow,
  so doing it no longer erases the background. Previously any layout operation without a
  background of its own cleared whatever was showing.

- **Background records — `background=` entries can carry their own appearance**
  (PLANNING.md **§9.1 / B1–B3**). An entry in `background=` is still a bare shape
  descriptor (shapely geometry, `[(x, y), ...]`, `'<circle .../>'`, or an `M/L/C/Z`
  path string), but it may now instead be a **record** built with
  `p2s.bgShape(shape, **fields)` — or written as a plain `{'shape': ..., 'fill': ...}`
  dict — that carries `fill`, `fill_opacity`, `stroke`, `stroke_opacity`,
  `stroke_width`, `dash`, `stroke_linecap`, `stroke_linejoin`, `label` and
  `label_color`. Both forms mix freely in one dict. Shared by `xyp` and `linkp`
  through `P2SBackgroundMixin`. Reachable both ways: `p2s.bgShape(...)`,
  `p2s.INHERIT` and `p2s.BackgroundShape` on the instance, and
  `from polars2svg import BackgroundShape, INHERIT` at module level.
  - **Style was keyed by name alongside the geometry rather than attached to it.**
    Appearance lived in five parallel `background_*` dicts, so every new capability
    cost a new top-level parameter × its scalar/dict forms × a fallback chain. The
    five parameters remain and are unchanged — they are now what a record's
    `p2s.INHERIT` fields defer to — but **new appearance goes on the record**:
    `stroke_opacity=`, `dash=`, `stroke_linecap=`, `stroke_linejoin=` and `label=`
    arrived without a sixth, seventh or eighth parameter.
  - **`INHERIT` vs `None` is the load-bearing distinction.** Every field defaults to
    `p2s.INHERIT` ("use the component's `background_*` parameter"), so a bare
    descriptor is exactly a record with every field `INHERIT` — back-compatibility by
    construction rather than by maintenance. `None` means *explicitly off*, which the
    parameters could not express: a name missing from a `background_fill` dict was
    filled with the axis colour at full opacity, so callers had to smuggle
    suppression through values (`fill-opacity` 0 for shapes that must not be filled,
    `stroke-width` 0 for shapes that must not be stroked).
  - **`stroke-opacity` is emitted for the first time.** A stroked background could not
    be made translucent, so it competed with the links it sat under; the workaround
    was pre-lightening the stroke colour toward the background. `dash` →
    `stroke-dasharray` is new for the same reason. Cap and join reach the SVG only —
    the GPU line primitive carries no cap/join field.
  - **`label=` decouples the drawn label from the dict key**, and `label=None`
    suppresses one entirely. `background_label_color` still governs whether labels are
    drawn at all (it is what the interactive `b` cycle drives), so a record supplies
    its own `label_color` to force one on.
  - **Draw order is now documented contract**: dict insertion order, all shapes then
    all labels, so a later entry lands over an earlier one. Previously true, but
    incidental; a producer emitting several layers depends on it.
  - `p2s.bgShape()` records are immutable — template cloning shares non-container
    leaves by reference, so a mutable record would leak edits from a clone back into
    its template and every sibling.

- **`draw_link_labels=` on `linkp`** — label each drawn edge with the third element
  of its relationship tuple (`[('fm','to','predicate')]`), or, for a two-part tuple,
  with the field driving `color=` (rtsvg `rt_linknode_mixin.py:1413-1425`
  parity, where that fallback was `color_by`). An edge whose rows carry more than
  one value is labeled `*` rather than left blank, so a collision never reads as
  an edge with no data. A label whose field is also the link color field takes the
  link's color; otherwise it uses the default label foreground. Text is cropped to
  the edge length and dropped entirely when not even one character fits.
  - **`link_labels=`** is the link-side counterpart of `node_labels=`: a
    `{label_value: display_str}` dict that renames values for display, and — like
    `node_labels=` — leaves an edge unlabeled when its value is absent from the
    dict. `'*'` is a value like any other, so a collision marker can be renamed too.
  - **`label_only=` now gates both channels** from one set of names: a node by its
    node name, an edge by its label value. A `*` edge survives when any of the
    values behind it is in the set (rtsvg `rt_linknode_mixin.py:1419-1422`). Both
    tests run against the raw value, before `node_labels=`/`link_labels=` rename it
    for display. Consequence worth knowing: a `label_only=` naming only nodes now
    silences every edge label.
  - **Bidirectional edges are labeled twice**, once per direction, on opposite
    sides of the edge: both directions are canonicalized onto one baseline
    (ordered by node name), so `a→b` and `b→a` never overprint.
  - **Clearance is measured to the ink, not the baseline.** A label whose glyphs
    grow away from its edge is offset by its descent; one whose glyphs grow back
    over the edge is offset by its ascent — so both sides of a pair sit the same
    distance off the edge whatever the strings are. Ascent and descent come from
    the bundled font's own glyph outlines (`_labelInk_` → `textInk()`, see below),
    so every string shape clears its edge by exactly the intended 2 + stroke/2 px;
    a single flat offset put x-height-only labels (`cow`) ~3px too far out and let
    a descender (`dog`) touch the edge on the other side.
  - **`link_shape='line'`** rotates the text onto the chord and
    **`link_shape='curve'`** runs it along the drawn Bezier via an SVG
    `<textPath>` (one invisible per-edge path in `<defs>`, id-scoped per
    instance). Rotations stay within ±90° so text is never upside down.
    **`'flowmap'` is not labeled** — its edges are force-routed around each other
    and text threaded along them fights the routing; setting `draw_link_labels=`
    with that shape warns.
  - The **WebGPU** path draws the same labels as rotated glyph runs; having no
    text-on-path primitive, it approximates the curve case as a straight run along
    the curve's midpoint tangent (same anchor, same side).
  - Independent of `draw_node_labels=`. The third tuple element is validated only
    when `draw_link_labels=` is on, so renders that carry an unused third element
    keep working.

- **`linkpi`'s label cycle (`ctrl-shift-s`) covers the link channel.** The walk is
  now `none → node → node+link → link → sticky → none`, so edge labels can be
  brought up on their own or alongside node labels. The two link states are only
  offered when the graph has something to put in them — some relationship naming a
  label field (a third tuple element, or a `color=` field for the two-part
  fallback) on a `line`/`curve` shape; without one the cycle stays the three-state
  walk it was before. `LinkP.linkLabelsAvailable()` is the check, and
  `labelModeCycle()` / `nextLabelMode()` expose the walk. The sticky state keeps
  link labels off: sticky holds selected *nodes*, and `label_only=` now gates both
  channels off the same names, so leaving them on would filter every edge label
  away. A mode that becomes unreachable (link shape switched to `flowmap`) restarts
  the cycle rather than sticking.

- **`linkpi` layout mode `circle (color)` (shift-G → `C`).** A color-grouped
  counterpart to `circle`, in the same spirit as `grid (color)` is to `grid`. It
  uses the identical circular drag shape (press-point = center, drag distance =
  radius), but hands out the circumference slots one color at a time, so every
  node color owns a single contiguous arc, with an extra slot-width of empty
  space at each color boundary to make the switch visible. Arcs are ordered — and
  the whole ring rotated — by the direction of each color's off-circle neighbors,
  and nodes within an arc are ordered the same way, so a color lands near the
  nodes it connects to. When the grouping carries no information (every node one
  color / uncolored, or every node its own color) it falls back to the plain
  `circle` layout. Backed by the new `Polars2SVG.circularNodeColorLayout()`.

- **Stack control widget — `c` / `ctrl+shift+c` collapse shortcuts and an `h`
  help overlay.** Two keyboard shortcuts prune the interaction stack directly
  from the stack control widget. `c` *collapses* the stack to just the base and
  the currently visible frame, leaving `[base, current]` (or just `[base]` when
  the base itself is the visible frame). `ctrl+shift+c` *rebases* — it discards
  the entire stack and makes the visible dataframe the new base, leaving
  `[current]` (routed through `replaceStack`, so peers that track a base
  dataframe — e.g. the graph view — reset accordingly). Both ops propagate to
  every view sharing the stack. A new `h` **help overlay** lists the shortcuts in
  the same translucent-box style as the other interactive components' help
  menus, and the widget now takes keyboard focus on hover so it receives keys.

- **Interactive structure navigation on `linkpi` — `f` / `F` keyboard
  shortcuts.** Two graph-structure counterparts to the `xypi`/`timepi` time
  shortcuts: instead of a time window, they recover rows from the base
  (bottom-of-stack) dataframe by graph adjacency and **add them on top of the
  current view**. `f` *edge-unfilters* — for the currently-visible edges it adds
  back every base row lying on those edges (restoring rows thinned by
  color/brush/other filters). `shift+f` *node-expands* — for the
  currently-visible nodes it adds back every base row incident to them (source or
  destination), pulling previously-filtered neighbors and their edges in. Both
  keep the entire current view; a targeted edge is refilled to its full base set
  while every other visible row is preserved. When nodes are selected, the
  operation is scoped to the selected subgraph — `f` refills only the edges among
  the selected nodes and `F` only the rows incident to them, leaving the rest of
  the view untouched. Each op mines the pristine base dataframe, pushes onto the
  stack (undoable via `X`), and is a no-op when nothing new can be added.

- **Interactive time-axis navigation on `xypi` and `timepi` — `u` / `e`
  keyboard shortcuts.** When the interactive view's time axis represents linear
  time, three shortcuts refilter the interaction stack against the base
  (bottom-of-stack) dataframe by time window. `u` unfilters every base row
  within the currently visible timeframe — the visible rows plus any that were
  filtered out of it — and is a no-op at the base of the stack. `e` expands the
  timeframe in **both** directions; `shift+e` expands backward (earlier events)
  only and `ctrl+e` forward (later events) only. Each expansion pulls in a chunk
  equal to `x_time_expand_perc` of the visible time span per direction and
  pushes the widened dataframe onto the stack (a no-op when there are no further
  rows to add). New **`x_time_expand_perc=` on `xyp` and `timep`** (default
  `0.1`) sets the expansion amount and is carried through `template=` clones.
  The shortcuts are inert on non-time / non-linear axes.

  The two components differ in how expansion snaps, matching their axis type:
  `xypi` has a continuous axis, so it grows by a **raw time slice** equal to
  `x_time_expand_perc` of the visible span. `timepi` is **binned**, so its
  visible timeframe spans the currently visible bins (start of the first to end
  of the last) and expansion snaps to **whole bins** — each side grows by
  `max(1, round(x_time_expand_perc × visible_bin_count))` bins, so a day/week/
  month view always gains whole day/week/month bars rather than a partial edge
  bar. `timepi`'s shortcuts are additionally inert on a **periodic** time axis.

- **`null_nodes=` on `linkp`** — draw a missing relationship endpoint instead of
  silently leaving the entity beside it as an unconnected dot. Each entity gets its
  **own** null partner, `p2s.NULL_NODE_PREFIX + entity`, so a row with a null `to`
  renders as a short stub edge from the entity to a node of its own; two records
  with a missing endpoint are never asserted to point at the same thing. (A single
  shared null node would make every such entity one connected component — neighbor
  expansion from it would select all of them at once, community detection would
  group them, and force layout would ball them up.) Off by default, since it
  changes what is rendered.
  - The sentinel is built from the non-printable ASCII US (`0x1f`), like
    `MULTI_FIELD_SEP`, because `'None'`, `'null'` and `''` are all plausible values
    in real data and a readable sentinel would collide with them. Node labels show
    it as `(null)` via `nullNodeDisplay()`.
  - The substitution happens once, in `linkp.__validateInput__()`, and fills both
    `df` and `df_orig` — the render reads the first, `linkpi()`'s stack and graph
    read the second, and filling only one would recreate the very split the
    parameter exists to close. `p2s.nullFillEndpoints()` is idempotent, so a
    template clone of an already-filled frame is a no-op. Rows with **both**
    endpoints null have no entity to anchor to and are left alone.

- **`linkp` timing marks now render on the WebGPU path.** `time=` marks shipped
  SVG-only in 0.1.2, so a `use_webgpu=True` render — including a `linkp` drawn as a
  `smallp` GPU cell — silently dropped them. `__renderTimingMarks__()` now retains the
  per-mark segment geometry it already computes as a numeric table, and
  `gpuDisplayList()` emits it as line primitives between the links and the nodes; the
  GPU never re-derives the geometry, so the two paths cannot drift. The per-pixel
  decimation and the exact-duplicate collapse are inherited from that same table, so the
  GPU mark count equals the SVG mark count. Marks are guarded independently of link
  drawing, matching SVG: `link_size=None` draws no links but still draws its marks.

- **`p2s.chordpi()`, `p2s.piepi()` and `p2s.spreadlinepi()`** — three of the eight
  interactive wrappers existed only as module-level functions. All eight are now
  reachable as `p2s.` methods, like the other five.

- **`p2s.panelizeSketch(layout, use_webgpu=)`** — the method dropped the argument the
  underlying `interactive_controller.panelizeSketch()` has always accepted, so a sketch
  could not be asked for GPU rendering through `p2s.`.

- **`spreadlinesp` is instrumented for WebGPU** instead of reaching the GPU by re-parsing
  its own finished SVG. It was the last component on the `svgToDisplayList()` route; every
  component now records primitives as it renders, so both representations come from one set
  of numbers. What this changes for a render:
  - **The ego-cloud selection ring is correct again.** The parse route lost it in both
    directions — a *fully* selected cloud stroked `<use href="#cloud_outline">`, which the
    parser filled at alpha 0 (invisible, so it read as unselected), and a *partially*
    selected cloud had its `<clipPath>` window ignored, so the whole ring was stroked and it
    read as fully selected. The clip is now a `DisplayList` scissor.
  - Curves (bin outlines, cross-connects, channel pills, discontinuity zigzags) are recorded
    by handing their `d` string to the new shared `pathToDL()` — the same flattener the
    parser uses, so a curve cannot land in two different places.
  - Alter circles keep their translucent fill *and* opaque ring: `DisplayList.circle()` now
    takes `stroke_opacity=` separately from `opacity=`.
  - **`DisplayList.applyTransform(scale, tx, ty)`** is new and is what made this possible.
    `spreadlinesp` sizes its viewBox from the bins it has just placed, so the world→canvas
    mapping is not known until the render is over; the body records in world coordinates and
    is mapped once at the end, using the same triple `_rootViewBoxTransform_()` derives. The
    legend is recorded in screen pixels and spliced on afterwards, never transformed twice.
  - Recording is unconditional, matching the other seven components, so an SVG-only render
    now pays for GPU primitives it may not use: ~21 ms → ~31 ms on a 300-row / 800×400
    fixture. Regenerate `tests/perf_baseline.json` (machine-local) if you track it.
  - `svgToDisplayList()` stays as the universal fallback for markup that arrives as a
    finished string — it is no longer any component's primary route.

### Changed

- **An unfilled background shape emits `fill="none"`** instead of `fill-opacity="0.0"`
  with no `fill` attribute. Both render the same, but only because SVG's initial fill
  (black) was being drawn at zero alpha; background shapes sit directly under `<svg>`
  with no ancestor carrying a fill, so "no fill" now says so. Applies to
  `background_fill=None` / `background_opacity=None` as well as a record's
  `fill=None`. String-matching that attribute in an emitted SVG is the only thing
  affected.

### Fixed

- **A shapely `LineString` / `MultiLineString` background was filled with the axis
  colour** despite the documented "fill forced to `'none'`". The coercion assigned the
  string `'none'` to the fill parameter, which then fell past every branch of the
  colour ladder to the axis-inner fallback — so an open path was painted with the
  interior SVG implies when it closes a subpath in order to fill it. Now genuinely
  unfilled, unless the entry's record sets `fill=` explicitly.
- **A name missing from a `background_stroke_w` dict emitted the dict itself** —
  `stroke-width="{'flow 1': 1.0, ...}"`, invalid SVG, and a `ValueError` when the GPU
  path parsed it back. It falls back to `1.0`.
- **The GPU display-list path re-parsed the SVG the writer had just produced.**
  `__backgroundShapeToDL__` regexed `fill`, `fill-opacity`, `stroke` and
  `stroke-width` back out of the emitted string, and `__backgroundLabelToDL__` did the
  same to the `<text>` element — the same class of defect as the `svgToDisplayList()`
  re-parse route removed from `spreadlinesp` in 0.1.2. Both writers now read the same
  resolved record, which is what lets `stroke-opacity` and `dash` reach the GPU path
  at all. Both methods also moved to `P2SBackgroundMixin`: they were duplicated in
  `xyp` and `linkp`, differing by one dead local.

- **A partial `order=` silently misrepresented the data, in two different ways.**
  Both components took a caller's incomplete ordering and quietly disposed of
  whatever it left out (PLANNING.md **C1**, **C2**).
  - **`chordp` dropped every unlisted node** — its arc *and* its ribbons. `df_node`
    is built from `self.order`, so a 5-node graph rendered with `order=['a','b','c']`
    lost two arcs and five of eleven chords with no warning. (The audit note blamed
    an inner join in `__calculateGeometry_NONPOLARS__`; that method has no call site
    and never runs. The live path drops the nodes in *both* the `node_size='vary'`
    and fixed-size branches.)
  - **`xyp` collapsed every unlisted value onto one shared row/column** — the list
    form via `fill_null(len(order))` and the dict form via `fill_null(max+1)`. The
    categories overplotted each other on a single slot, and because an axis label is
    read from the `__x__`/`__y__` value at `arg_min()`/`arg_max()` of the index, that
    slot was then labelled with whichever collided value happened to sort first. The
    audit note recorded only the dict form; both were affected.

  Unlisted values are now **appended in sorted order, each keeping its own arc or
  slot**, so nothing is hidden and nothing collides — matching what `chordp`'s `pos=`
  path already did. To merge them deliberately, place **`p2s.REMAINDERp`** anywhere in
  the order: everything unlisted collapses into one bucket at the sentinel's position,
  named `remainder`.

  ```python
  p2s.chordp(df, [('fm','to')], order=['a','b','c'])                 # a b c d e …
  p2s.chordp(df, [('fm','to')], order=['a','b','c', p2s.REMAINDERp]) # a b c [remainder]
  p2s.xyp(df, x='k', y='v', x_order=[p2s.REMAINDERp, 'a','b'])       # [remainder] a b
  ```

  The bucket is a data operation, not just a relabelling: `chordp` rewrites the edge
  endpoints and re-aggregates (so edges wholly inside the remainder become self-loops
  on it, and total edge weight is conserved), and `xyp` rewrites the source value so
  the axis label, coloring and brushing all read `remainder`. Merging needs one name to
  stand for many values, so a non-String node/axis column is cast to String and the
  listed keys with it. A listed value literally named `remainder` collides with the
  bucket and raises `ValueError`; `p2s.REMAINDERp` against a struct/tuple `x_order=`
  raises `NotImplementedError` (no single struct value can name the bucket) — the
  append behaviour still applies there.

- **`chordp` allocated arc gaps against the wrong node count.** `_nodes_len_` came from
  `nodes_all` while the arcs are drawn from `df_node`. The two diverge whenever `order=`
  names a node absent from the data (and now whenever a `REMAINDERp` bucket collapses
  several nodes into one arc), so the circle was divided into too few slices and the
  arcs ran past 360° — `order=['a','zz','b']` on a 5-node graph tiled to 432°. Gap
  allocation now counts the arcs actually drawn.

- **Text was measured in one font and rendered in another.** Every text-derived
  coordinate the package emits — where a label is cropped, how wide a legend is,
  how far a link label sits off its edge — is computed from the bundled
  `NotoSans-Regular-subset.ttf` via the baked table in `p2s_font_metrics.py`. The
  emitted markup never said so. `P2STextMixin.default_font` was only ever applied
  by `svgText()`; the raw `<text>` strings that `linkp` (12 of them), `spreadlinesp`
  (5) and `xyp` (1) build by hand named no `font-family` at all, so they inherited
  whatever the host page or viewer supplied, and `chordp`'s two label emitters
  asked for a bare `sans-serif`. Under a wider face a label overflows the width
  `cropText()` trimmed it to fit; under a taller one a link label touches the edge
  it was offset to clear. Neither reads as a metrics bug downstream — an
  overflowing label just looks slightly too long — and no golden could catch it,
  since the SVG goldens compare our markup to our markup and the PNG goldens
  rasterize through a third font engine.
  - **Every component's root `<svg>` now carries `font-family="{default_font}"`**,
    which CSS inheritance carries to every `<text>` beneath it — one site per
    component rather than one per emitter, so a newly added raw emitter is covered
    by construction. `chordp`'s two label emitters name the same face explicitly.
  - Still a *request*, not a guarantee: a machine without Noto Sans installed falls
    back to the generic sans and the measurement is approximate again. Embedding
    the subset as a base64 `@font-face` (~90KB per document) would close that and
    is deliberately not done.
- **`linkp` link-label clearance came from constants calibrated against a font that
  was not being used.** `_labelInk_`'s four per-character-class fractions (0.67em
  ascender, 0.56em short ascender, 0.46em x-height, 0.20em descent) were eyeballed
  against whatever face WebKit picked. Real Noto Sans ascends 0.760em, descends
  0.240em and has a 0.536em x-height, so every class of label sat ~0.5–1.1px closer
  to its edge than intended. `tools/gen_font_metrics.py` now bakes per-glyph ink
  extents (`INK_EXTENTS`, the outlines' yMin/yMax) alongside the advances, and the
  new `Polars2SVG.textInk(txt, txt_h)` — the vertical companion to `textLength()`,
  quantizing size the same way — reads them. Link labels move out by that much;
  nothing else in any component moves.

- **A node could be drawn but absent from the graph, so `x` crashed on it.**
  `createNetworkXGraph()` builds a graph purely from `add_edge()` calls over rows
  that survive `polarsFilterColumnsWithNaNs()`, which drops a whole row when
  *either* endpoint is null — or, for a three-part relationship, when the label
  field is null. `linkp` draws and hit-tests from the same columns *without* that
  row filter, so an entity that only ever appears opposite a null was on screen and
  rubber-band selectable while the graph had never heard of it. Every graph-derived
  interactive op then disagreed with the view: removing the selection (`x`) raised
  `NetworkXError: The node ... is not in the graph` and aborted the whole filter
  after deep-copying the graph, and invert-selection (`q`) could never reach those
  nodes, so they stayed stubbornly unselected. Entities like this now enter the
  graph as **isolated nodes**, restoring the "every drawn node is a graph node"
  invariant without changing what any existing chart renders. Reported against a
  ~69K-node email graph where 21,846 rows carried a null `to`, stranding 486
  entities. Use `null_nodes=True` (above) to give them a visible partner instead.
- **A selection could outlive the stack level it was made on.** `pushStack()`
  re-intersected the selection with the new level's graph but `popStack()` and
  `setStackPostion()` did not. That is harmless for a plain filter push (the parent
  has every node back), but `f`/`F` push a **superset**, so popping off one of those
  — or jumping levels outright — left entities selected that the landing level had
  never had, and the next `x` raised `NetworkXError` again. Both now re-intersect,
  without an mvc broadcast (`display()` pops in a loop to walk the stack, and one
  notification per level would be chatter). `apply_push_selected()` additionally
  uses `remove_nodes_from()` as a backstop, which ignores an unknown name instead of
  raising, and the `e` / `Q` key ops guard their neighbor lookups the way `E`
  already did.
- **`x` left orphaned nodes in the pushed graph.** `apply_push_selected()` hands
  its surgically-edited graph to `pushStack()` rather than paying to rebuild one
  from the filtered dataframe, but `filterDataFrameByGraph()` keeps only rows that
  are edges — so a leaf whose only neighbor was just removed lost all of its rows
  while staying in the graph. The pushed level then held nodes it did not draw, and
  invert-selection handed back names with nothing on screen behind them. The graph
  is now trimmed to the entities the filtered frame actually contains.
- **`hyperTreeLayout` drew crossing edges.** The radial layout gave each node an
  angular sector sized by its leaf count and placed the node at the sector's
  midpoint, but never constrained where in that sector the children could go.
  When a sector was wide, the straight segment from a node down to a child on
  the far side of it dipped back inside the node's own circle and cut through a
  sibling subtree. The layout now also clips the children's range to the tangent
  cone of the node's circle, `|θ − θ_node| ≤ acos(r_depth / r_depth+1)` — the
  *annulus wedge* constraint from Eades' "Drawing free trees" (1992) — which
  pins every parent-to-child segment inside both its annulus band and its own
  sector, so no two edges of the drawn tree can cross. Separately, components of
  four or fewer nodes were placed at hard-coded square corners, which drew a
  4-node path as a crossed `X`; they now go through the same radial algorithm as
  every other component. The guarantee covers the spanning tree the layout
  draws; edges of the input graph outside that tree (any cycle) are not placed
  by the layout and may still cross. `hyperTreeDonutLayout` is unchanged — its
  leaves are packed into a 2-D ring band by design, so its leaf edges cross
  regardless of the sector math.

- **Interactive render caches could serve a stale render after an `id()`
  collision.** Each interactive view memoizes rendered frames in a cache keyed on
  `id(df)`, but a dropped frame's id can be reused by a later dataframe, so a
  cache hit was not guaranteed to belong to the requested frame — occasionally
  painting a since-freed frame's render. Cache entries now carry their source
  dataframe and every hit is identity-checked, re-rendering on a mismatch.
  Affects the stack control widget, the generic interactive views
  (`xypi` / `timepi` / `histopi` / `chordpi` / `piepi`), `smallpi`, and
  `spreadlinepi`.

- **Dashed strokes restarted their dash pattern at every vertex on the WebGPU path.**
  SVG runs `stroke-dasharray` continuously along a whole `<path>`, but each flattened
  segment reached the shader as an independent instance whose dash offset began at zero
  — so a dashed polyline or curve showed a dash boundary at every vertex, most visibly
  on `xyp`'s `LINESTYLE_DOTTED` / `LINESTYLE_SPECIFIED` lines. The line instance now
  carries a twelfth float, the arc length already travelled along the parent stroke,
  which `line_vs` adds to the fragment's distance. Emitted by `xyp`'s polyline path and
  by the `svgToDisplayList()` path/polygon stroke flattener; solid strokes are unaffected
  and pay nothing for it.

- **`linkp`'s collapsed-node cloud drew as a plain circle on the WebGPU path** while
  `spreadlinesp`'s drew as a rounded rect, so the same collapsed node looked like two
  different things depending on which component rendered it. Both now use one shared
  approximation of the `<use href="#cloud">` icon (`CLOUD_ICON_W/H/RX` in
  `p2s_displaylist.py`), which is also what the SVG parser has always produced.

- **Three places still said WebGPU covered "currently xyp, histop".** All eight static
  components have had a `webgpu()` representation for some time; `panelize()`'s
  docstring, `webgpuHTML()`'s docstring and the `panelize()` dispatch comment now say so.

### Changed

- **BREAKING — `linkp`'s `draw_labels=` is now `draw_node_labels=`.** With edges
  labelable too (see `draw_link_labels=` above), one `draw_labels=` could no
  longer say which channel it meant. `linkp` gains the matched pair
  `draw_node_labels=` / `node_labels=` and `draw_link_labels=` / `link_labels=`.
  The rename is **linkp-only** — `chordp`, `histop`, `piep`, `smallp` and the
  udist tiles each have exactly one kind of entity to label and keep plain
  `draw_labels=`. Passing `draw_labels=` to `linkp` raises `TypeError` naming the
  replacement rather than being silently ignored, matching how `node_shape=` /
  `draw_context=` were retired from the component. The interactive setter
  `LinkP.drawLabels()` becomes `drawNodeLabels()`, joined by `drawLinkLabels()`.

- **Coordinates are rounded where they are generated**, shrinking SVG output with
  no visible change. Three emitters interpolated raw floats and serialized 13-16
  fractional digits:
  - **`linkp` curve/flowmap control points** — the endpoints of every `<path>`
    were already whole pixels (screen coordinates are `Int32`), so the control
    points steering them carried precision that could not mean anything. Rounded
    to 2 decimals at the point of string assembly; the underlying columns keep
    full precision for arrowhead geometry, link labels and the GPU display list.
    A 120-node/600-edge curve render drops **233,863 → 215,805 bytes (-7.7%)**.
  - **`xyp`'s `r=` and `fill-opacity=`** — both come from a normalization ratio.
    Radius rounds to 2 decimals (1/100 px), opacity to 3 (alpha renders at 8
    bits, so 2 would quantize a ramp more coarsely than the renderer does).
    `dot_size='sz'` on 4,000 rows drops **254,754 → 201,199 bytes (-21.0%)**.
    These round the column itself, so the SVG string, the `group_by` keys and the
    GPU instance buffer all stay derived from one value.
  - **`xyp`'s supersampled raster coordinates** — a `dot_size/dot_size_supersample`
    step is rarely representable (4/3 → 1.333…). `dot_size=4,
    dot_size_supersample=3` drops **193,096 → 165,751 bytes (-14.2%)**. The
    `dot_size_supersample=1` path is untouched and remains byte-identical.

  Maximum coordinate movement is half a quantum (0.005 px). Note for anyone
  reading `df_pixels` directly: `__radius__` and `__fill_opacity__` are now
  quantized in the dataframe, not only in the emitted string.

### Fixed

- **`TFDPLayout`'s "mlx is required" error sent Linux users back to the install that
  had just failed.** PyPI's `mlx` is a front-end that ships no backend library: on
  macOS it pulls Metal automatically, on Linux it pulls nothing, so
  `polars2svg[mlx]` — and `polars2svg[all]`, which chains it — installs cleanly and
  then dies at `import mlx.core` with `ImportError: libmlx.so: cannot open shared
  object file`. The handler answered that with `pip install polars2svg[mlx]  #
  Apple silicon (Metal), or CPU elsewhere`, i.e. the extra already installed. It now
  separates the two cases: mlx genuinely absent gets the extras (including
  `[mlx-cuda13]`, previously unnamed), and mlx present-without-a-backend gets the
  backend distribution to add — `mlx[cpu]`, `mlx[cuda12]` or `mlx[cuda13]` — plus the
  underlying error. `README.md`, `CONTRIBUTING.md` and the `pyproject.toml` extras
  comment carried the same "CPU elsewhere" claim and now describe what Linux actually
  resolves.

  Only `TFDPLayout` is affected — `ODFlowLayout` runs on NumPy and reaches for MLX
  only when MLX works. The `[mlx-cpu]` extra below is the other half of this fix.

### Added

- **`[mlx-cpu]` extra — an MLX install that actually works on Linux.**
  `pip install polars2svg[mlx-cpu]` pulls the CPU backend distribution that PyPI's
  `mlx` does not, so a Linux host without an NVIDIA GPU gets a working `TFDPLayout`
  from one command. It completes the set: `[mlx]` (macOS/Metal), `[mlx-cpu]`,
  `[mlx-cuda]` (CUDA 12), `[mlx-cuda13]` (CUDA 13).

  **Install exactly one backend extra.** Every MLX backend ships the same
  `mlx/lib/libmlx.so`, so two in one environment is last-one-installed-wins, with no
  error from pip or uv — enough to leave a CUDA install running on the CPU backend
  after downloading a gigabyte of CUDA wheels. This is also why **`[all]` still
  chains plain `mlx` and no backend**: it keeps `polars2svg[all,mlx-cuda13]` exact
  rather than a race. On Linux, `[all]` alone therefore still has no MLX backend —
  pair it with one, e.g. `polars2svg[all,mlx-cpu]`.

  **Windows has no MLX backend distribution at all.** `mlx` publishes Windows
  front-end wheels, so `[mlx]` and `[all]` install there, but every backend is gated
  to Linux or macOS and `TFDPLayout` cannot run. Nothing else in polars2svg is
  affected.

### Removed

- **`Polars2SVG.roundSvgFloats()`**, along with the eight per-component calls to it.
  The helper trimmed float tails by regex over a *finished* SVG string — a pass that
  cannot tell a coordinate from a label, which is how the node label `1.172.32.1` came
  to render as `1.17.32.1`, taking numeric axis ticks with it. It has been an inert
  `return svg` since that was found, so **removing it changes no output**: every
  component emits the same bytes it did before. Anyone still calling it was getting
  their input back unchanged.

  **Not replaced, deliberately.** Float precision belongs where the number becomes a
  string — the rounding already applied in the emitting expressions (linkp's curve
  control points, xyp's `r=` and `fill-opacity=`) — because that is the only place that
  knows whether a run of digits is geometry or text. An attribute-only rewrite was
  measured first and rejected: it saves a flat 151–213 bytes per file, does not grow
  with row count (0.14% of a 4,000-row scatter), and would have regenerated 52 of 68
  golden images to buy it.

## [0.1.2] — 2026-07-25

### Added

- **Force-directed origin-destination flow maps — `link_shape='flowmap'` on
  `linkp`.** An implementation of Jenny et al. (IJGIS 2017): each flow is drawn
  as a quadratic Bezier whose single control point is placed by an iterative
  equilibrium of five forces (flows-against-flow, nodes-against-flow,
  anti-torsion, spring, angular resolution), plus per-flow/canvas constraint
  rectangles, intersection reduction for flows sharing a node, and clearance
  around unconnected nodes. The layout runs **once** over all aggregated flows
  (`ODFlowLayout` in `polars2svg/od_flow_layout.py`; the paper's tuning
  constants are exposed as keyword arguments at their paper defaults) and is
  deterministic. Runtime is quadratic in the flow count — the method targets
  flow maps of roughly 100–200 aggregated flows, and `linkp` logs a warning
  above 200.
- **`link_arrows=` on `linkp`** — draw arrowheads at link destinations. Under
  `link_shape='flowmap'` the arrowheads are fed to the layout as obstacles
  (paper section 3.2.3), so curves route around them.
- **`time=` / `timing_marks_length=` on `linkp` — timing marks along each
  edge.** When a date/datetime column is supplied, every event is drawn as a
  short colored tick on its edge: position along the edge encodes when the
  event occurred (spectrum color), and side of the edge plus a slight slant
  encode the direction of activity. `time` accepts the same three forms as
  `timep`'s time field (a column-name str, a `TField`, or a `(field,
  TimeLinearTypeP|TimePeriodicTypeP)` tuple); unlike `timep`, `time=None`
  means the feature is off rather than auto-detect. Works under all three
  `link_shape`s (`line`, `curve`, `flowmap`), reusing the same curve/flowmap
  control-point math as link rendering so the two never drift. Interactively,
  the `a` key now cycles all four `link_arrows` × timing-marks combinations
  when exactly one date/datetime column is present on the data (or `time=`
  was set explicitly); with zero or several date columns it falls back to
  toggling arrows only, as before. SVG output only for now — the WebGPU
  display list does not yet emit timing marks.
- **`timing_marks_spacing=` on `linkp`** — the minimum on-screen spacing
  between timing marks, in pixels. It sets the decimation resolution: marks
  landing within `timing_marks_spacing` pixels of each other along an edge
  collapse into one (carrying the bin's mean time/color), so larger values
  render marks proportionally sparser — roughly one mark per that many pixels
  of edge. Defaults to `1.0` (the previous per-pixel behavior) and is clamped
  to `>= 1`, since sub-pixel marks are visually indistinguishable and would
  re-inflate the mark count the decimation exists to bound. Useful for keeping
  netflow-scale renders legible (and their SVG small) without dropping `time=`.
  Interactively, `shift-a` opens a pixel-grid spacing picker (1–32 px) that
  cycles forward and `ctrl-a` backward, mirroring the `shift-l`/`o`/`p` size
  pickers; the committed value re-renders the marks live.
- **MLX acceleration for the flow layout.** `ODFlowLayout`'s O(N²) force
  kernels run on NumPy by default and automatically move to the GPU in float32
  when the optional `[mlx]` extra is installed and a device is available.
  Output stays deterministic for a given machine/backend; the float32 path
  differs from the float64 NumPy path by far less than one pixel. Intersection
  reduction, obstacle clearance, and the per-flow scalar forces always run on
  NumPy/Python.
- **Spectral (Fiedler) seriation for categorical axes on `xyp`** —
  `x_order`/`y_order='spectral'` orders an axis by the Fiedler vector of a
  category × category affinity matrix, so similar categories land adjacent and
  block structure lines up along the axis. Tunable with `spectral_by` (the
  signal column(s) defining similarity; defaults to the opposite axis),
  `spectral_weight`, `spectral_similarity` (`'cosine' | 'linear' |
  'correlation'`), and `spectral_normalize`. Under small multiples, a
  `'spectral'` order on a **shared** axis (`SM_X`/`SM_Y` in `sm_shared`) is
  computed once over the full dataset and applied identically to every tile so
  panels stay comparable; an unshared axis is seriated per tile. The ordering is
  defined up to reflection, and a non-categorical axis raises `ValueError`.
- **MLX / CUDA availability indicator in the interactive stack control** — two
  header rows showing whether MLX and a CUDA device are usable, reusing the
  flow layout's cached GPU probe rather than resolving the device a second time.
- **Neighborhood-preserving circle packing — the `ncp pack` layout operation
  (`NCPLayout`, `[P]` in the shift-W layout picker).** An implementation of Li
  et al. (Computational Visual Media 2026): a compaction pass that takes the
  current layout, gives each node a circle sized by its flow volume, and packs
  the nodes into a tight, non-overlapping arrangement that preserves the
  layout's spatial neighbourhoods — reclaiming the empty space a spring layout
  leaves between nodes. Runs the paper's three-stage continuation pipeline
  (Delaunay planar-graph init → power-diagram compaction → force-directed
  refinement) on the currently visible graph; with a selection only the
  selected nodes are packed, and exactly-coincident nodes are collapsed to one
  circle beforehand like every other layout op. Node radius is `log` of the
  node's count (its total incident edge weight), falling back to the number of
  neighbours when the graph is unweighted. Deterministic; pure NumPy/SciPy
  (`ncp_layout.py`).
- **Interactive community detection in `linkpi` — the `d` key.** Runs Louvain
  community detection (`networkx`, resolution 1.0, fixed seed) over the graph at
  the current stack level and recolors the nodes one hue per community. Exactly
  coincident nodes are contracted first so a stacked group counts as a single
  member, and each community's color is hashed off its canonical (lexicographically
  smallest) member so re-running `d` keeps colors stable rather than reshuffling
  them with louvain's ordering. The new colors are pushed across every stack
  level; `shift-d` restores the node coloring the `LinkP` was created with. An
  algorithm failure leaves the view untouched rather than killing the callback.
- **`websocket_max_message_size=` on `panelize()`.** The Bokeh WebSocket message
  limit (in bytes) you intend to serve the dashboard under. `panelize()` measures
  the composed SVG document and, when it would exceed the limit, logs a warning
  naming the measured size — a large `linkp` (e.g. timing marks over a
  netflow-sized frame) can push the document past Bokeh's 20 MB default and make
  the browser fail with "Unexpected end of JSON input". Pass the same value to
  your `show()`/serve call to actually raise the limit (and silence the warning).
  Defaults to `None` (no check), so existing calls are unaffected.

### Fixed

- **Interactive `linkpi` state now stays consistent across the whole dataframe
  stack.** Layout operations (`w`), even-out-distribution (`E`), and layouts
  loaded from a file now propagate their node positions to every level of the
  stack, and background / label / node-color state is written down onto every
  layer — including `dfs_layout[0]`, the template that pushed layers clone from.
  Previously these applied only to the currently active level, so pushing or
  popping the stack could surface a stale layout, background, or node coloring.
- **`shift-Q` (select common neighbors) did not reach the other components.**
  `linkpi` assigned `selected_entities` directly instead of going through
  `setSelectedEntitiesAndNotifyOthers()`, so the new selection never
  cross-filtered the rest of the dashboard. An empty intersection now clears the
  selection instead of leaving the previous one in place.
- **Browser shortcuts stole `linkpi` keys.** `ctrl-c`, `ctrl-shift-C`,
  `ctrl-e`, `ctrl-s`, and `ctrl-shift-S` now call `preventDefault()`, so the
  native copy/search-bar/Save-Page-As actions can no longer clobber the
  component's own clipboard write and label-mode operations. Verified on macOS;
  conflicts on Windows and Linux browsers are not yet fully resolved.
- **Untrusted label text could break out of an SVG `id` in `xyp` line
  rendering.** The `line_by` value was interpolated into `id="..."` and its
  matching `url(#...)` reference unescaped. It is now passed through an
  allowlist (every character outside `[A-Za-z0-9]` becomes `-`), so XML-special
  characters cannot escape the attribute; per-row uniqueness is unaffected
  because it comes from a separate row-index suffix.
- **`spreadlinesp` node and label text was not HTML-escaped** on the way into
  `<text>` elements, unlike the other components. Focal-node, cloud, and bin
  labels are now escaped, matching the threat model in `SECURITY.md`.
- **The stack control mis-measured its available height** once the MLX/CUDA
  status rows were added, and label centering was off.

### Changed

- **Stack control rendering reworked** — new layout pass for the rows/index
  readout with corrected label centering, and the indicator font is capped at
  12px so it no longer scales past its row.
- **Internal refactors, no behavior change.** Background rendering shared by
  `xyp`/`linkp`/`chordp` moved into `p2s_background_mixin`; node/edge color
  resolution shared by `linkp`/`chordp` into `p2s_component_color_mixin`; and
  the color logic shared by `histop`/`timep` into `p2s_bin_component_mixin`
  (~1,100 lines of duplication removed).
- The `[mlx]` extra now serves `ODFlowLayout` in addition to `TFDPLayout`.
- **`linkp`'s `use_pos_for_bounds` now defaults to `False`** (was `True`). By
  default the view bounds fit only the nodes present in the dataframe at each
  stack level, instead of stretching to every key in `pos` (including nodes not
  drawn at that level). Set it back to `True` to include all `pos` keys in the
  bounds; when `True` it still overrides `SM_X` / `SM_Y` under small multiples.

## [0.1.1] — 2026-07-16

### Added

- **`TFDPLayout` now runs on NVIDIA GPUs via MLX's CUDA backend.** The layout was
  previously documented and packaged as Apple-silicon-only. MLX ships an official
  CUDA backend, and the eight t-FDP compute kernels are backend-agnostic
  `mlx.core` — so the same code runs on Metal or CUDA with **no change to the
  math**. New `[mlx-cuda]` / `[mlx-cuda13]` extras install it (Linux only; NVIDIA
  SM ≥ 7.5, driver ≥ 550.54.14, glibc ≥ 2.35).
- **`polars2svg.gpu_backend()`** — reports which backend `TFDPLayout` resolved to:
  `'metal'`, `'cuda'`, or `'cpu'`.
- **`tests/test_tfdp_backend.py`** — exercises each MLX op t-FDP depends on
  (broadcast all-pairs diff, gather, `.at[].add()` scatter-add with duplicate
  indices, keyed RNG) directly on the resolved device, so a backend gap fails by
  name. Plus GPU-vs-CPU cross-check, convergence, and finiteness tests in
  `test_tfdp_layout.py`.

- **Legends and colorbars: opt-in `legend=` on every rendered component**
  (`xyp`, `histop`, `timep`, `piep`, `linkp`, `chordp`, `spreadlinesp`;
  `smallp` panels inherit it from their template component). Layered value:
  `legend=True` (≡ `'right'`), a position string
  (`'right' | 'left' | 'top' | 'bottom'`), or a dict
  (`{'pos', 'title', 'fmt', 'max_items', 'order'}`). The legend **kind is
  auto-selected** from the resolved color mode — a categorical swatch list
  for `CSETp`/bare-categorical color, a colorbar for the spectrum modes —
  and the strip is reserved **from** `wxh` (the plot region shrinks; the
  physical output size is unchanged). A truthy `legend` with nothing to
  legend (flat/fixed color) silently renders nothing, so
  `set_defaults(legend=True)` is safe as a global default. Legends are
  recorded into the shared `DisplayList`, so SVG **and** WebGPU outputs both
  carry them, and the captured scale/category metadata is exposed as
  `component.legend_info` (a `polars2svg.LegendInfo`). v1 scope is the color
  encoding only (no size legends yet). The default `legend=False` renders
  byte-identically to previous output.

### Fixed

- **Labels containing dotted numbers were silently corrupted in rendered SVG.**
  `roundSvgFloats()` trimmed float precision by regex over the finished SVG
  string, so it matched any digit-dot-digit run *anywhere* — including inside
  `<text>`/`<tspan>` element content, not just numeric attribute values. Any
  label that merely looked like a float was rewritten: the node label
  `1.172.32.1` rendered as `1.17.32.1`. The pass is now disabled pending a
  rewrite that only touches attribute-value floats; `tests/test_svg_float_precision.py`
  guards the behavior. Coordinates are now emitted at full precision, so SVG
  output is byte-different from 0.1.0 (golden images updated) and somewhat
  larger — rendering is unchanged apart from the corrected labels.

- **`pip install polars2svg[mlx]` was broken.** `tfdp_layout.py` imports
  `scipy`/`networkx`/`scikit-learn`, but the `mlx` extra did not chain `[layouts]`
  (as `interactive` does), so the extra resolved to an install whose only module
  could not import. `mlx` now chains `polars2svg[layouts]`.

### Changed

- `TFDPLayout` no longer hardcodes `device=mx.gpu`. It probes the GPU once and
  falls back to the CPU device with a one-time warning if none is usable — the
  plain Linux MLX wheel has no GPU backend, which would otherwise have failed at
  the first kernel.

- **Slimmed the core install; added `[layouts]` and `[interactive]` extras.**
  `pip install polars2svg` now pulls only `polars`, `numpy`, `pyarrow`,
  `pillow`, and `platformdirs` — enough for `xyp`, `histop`, `timep`, `piep`,
  `smallp`, and `spreadlinesp`. `networkx`, `scikit-learn`, `scipy`, `shapely`,
  and `squarify` move to the new `polars2svg[layouts]` extra (needed by
  `linkp`'s/`chordp`'s pluggable layouts, the graph-layout mixin, and
  shapely-typed `background=` shapes on `xyp`/`linkp`); `panel`,
  `jupyter_bokeh`, and `param` move to `polars2svg[interactive]` (which
  includes `layouts`, since the interactive graph views need it too).
  `polars2svg[all]` restores the previous "batteries included" install.
  Calling a component that needs a missing extra (`chordp()`, `panelize()`,
  `xypi()`, a graph-layout mixin method, `background=` shapes) now raises a
  clear `ImportError` naming the extra to install, rather than either
  succeeding silently or failing with a bare `ModuleNotFoundError` — this
  breaks nothing at runtime as long as the extra is installed, but is a
  **breaking change to the default install** if you were relying on
  `linkp`/`chordp`/interactive variants working out of the box with a bare
  `pip install polars2svg`.

## [0.1.0] — 2026-07-10

Initial public release: Polars-native DataFrame → SVG visualizations for Jupyter.
Pass a Polars `DataFrame` straight to a component and get a crisp, self-contained
SVG back. Every component also has a linked, interactive variant (built on Panel)
for brushing and cross-filtering in a notebook, plus optional WebGPU rendering for
large frames.

### Added

- **Component roster** — eight rendered components, each a method on a
  `Polars2SVG` instance:
  - `xyp` — scatter / distribution plot (numeric or categorical x/y).
  - `histop` — horizontal histogram bars, one per category/bin.
  - `timep` — temporal bar chart with linear or periodic (day-of-week, month, …)
    time modes.
  - `linkp` — node-link graph / network with pluggable layouts.
  - `chordp` — chord diagram of weighted flows around a circle.
  - `piep` — pie chart.
  - `spreadlinesp` — egocentric radial "spread" rings for influence/propagation.
  - `smallp` — small multiples: a grid of one template component faceted by a field.
- **Interactive, cross-linked variants** — `xypi`, `histopi`, `timepi`, `linkpi`,
  `smallpi` (and peers) sharing the static signatures, composed into a dashboard
  with `panelize(layout)` for brushing and cross-filtering in a notebook.
- **WebGPU rendering** — pass `use_webgpu=True` to render through WebGPU for large
  frames; a `webgpu()` / `gpuDisplayList()` path exists across all components.
- **Orthogonal `count=` / `color=` encoding** — a shared aggregation rule for
  `count=` (row count, sum, distinct-count, struct distinct-count) and a
  dtype-keyed `color=` inference (numeric → magnitude spectrum, otherwise
  categorical), with enums (`SCALARp`, `SETp`, `CSETp`, `CMAGNITUDE_SUMp`,
  `CROW_MAGNITUDEp`, `CROW_STRETCHEDp`, …) to pin intent explicitly.
- **T-fields** — `p2s.tField(column, enum)` for time-transformation fields
  (returns a frozen `TField` `str` subclass); the legacy `'column|suffix'` string
  form still works with a one-time deprecation warning.
- **Pluggable layout classes** exported from the package: `PolarsForceDirectedLayout`,
  `ConveyProximityLayout`, `LandmarkMDSLayout`, `PivotMDSLayout`, `TFDPLayout`
  (all satisfy the `LayoutAlgorithm` protocol via `.results()`).
- **Export API** — `save(path)` / `savePNG(path)` on every rendered component;
  SVG save has no extra dependency, PNG rasterization is behind the `[export]`
  extra (`svglib`, `reportlab`, `rlPyCairo`).
- **Typed package** — ships a `py.typed` marker with type hints on the public
  surface (constructor, component factories, `tField`, `panelize`, layout classes).
- **Exception hierarchy** — `Polars2SVGError` base with `InvalidSpecError` and
  `DataError` subclasses, all exported from the package.
- **`__version__`** attribute, read from installed package metadata.
- **Optional extras** — `[mlx]` (Apple-silicon MLX-accelerated force-directed
  layout) and `[export]` (PNG rasterization).
- **Diagnostic INFO logging** through the `polars2svg_logger` for dtype-keyed
  `count=`/`color=` inference choices (off by default).
- **SECURITY.md** documenting the SVG-injection threat model (row-data label text
  is HTML-escaped; component configuration is trusted).

[Unreleased]: https://github.com/datrcode/polars2svg/compare/v0.7.0...HEAD
[0.7.0]: https://github.com/datrcode/polars2svg/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/datrcode/polars2svg/compare/v0.5.1...v0.6.0
[0.5.1]: https://github.com/datrcode/polars2svg/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/datrcode/polars2svg/compare/v0.4.2...v0.5.0
[0.4.2]: https://github.com/datrcode/polars2svg/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/datrcode/polars2svg/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/datrcode/polars2svg/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/datrcode/polars2svg/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/datrcode/polars2svg/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/datrcode/polars2svg/compare/v0.1.2...v0.2.0
[0.1.2]: https://github.com/datrcode/polars2svg/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/datrcode/polars2svg/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/datrcode/polars2svg/releases/tag/v0.1.0
