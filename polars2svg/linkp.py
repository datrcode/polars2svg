from typing import Any, TypedDict, Unpack, cast
import polars as pl
import random
import time

import polars2svg
from polars2svg.p2s_displaylist import (DisplayList, hexToRGBA, cubicBezierSegmentsTable,
                                        CLOUD_ICON_UNIT, cloudIconDef, cloudsToDL)
from polars2svg.export import ExportMixin
from polars2svg.p2s_component_color_mixin import P2SComponentColorMixin
from polars2svg.p2s_background_mixin import P2SBackgroundMixin
from polars2svg.exceptions import DataError
from polars2svg.od_flow_layout import ODFlowLayout
from polars2svg.layout_budget import Budget
from polars2svg.p2s_enums import SelectShapeP, NodeLabelP, LabelLine

class LinkPKwargs(TypedDict, total=False):
    """Keyword arguments accepted by ``p2s.linkp()`` / ``LinkP(...)``.

    Every key is optional (``total=False``); the set is exactly LinkP._VALID_KWARGS,
    which is what the constructor validates at runtime -- a name not listed here
    raises TypeError.  Declaring it lets a type checker catch the misspelling
    before the call runs, and gives editors completion over the parameter set.

    Value types are deliberately conservative.  Most parameters are data-drivable
    (they take a literal *or* a column name *or* a ``(field, enum)`` spec), so they
    are typed ``Any`` rather than guessed at; the precise ones were each confirmed
    against how the test suite actually calls them.

    Keys wrapped in underscores are internal -- smallp sets them when it shares
    state across small-multiple panels; callers have no reason to pass them.
    """
    _shared_vary_max_:        Any
    _shared_view_x_:          Any
    _shared_view_y_:          Any
    background:               Any
    background_fill:          Any
    background_label_color:   str | dict | None
    background_opacity:       float | dict | None
    background_stroke:        str | dict | None
    background_stroke_w:      float | dict | None
    bounds_percent:           Any
    color:                    Any
    color_stat_range_shared:  Any
    convex_hull_labels:       bool
    convex_hull_lu:           dict | None
    convex_hull_opacity:      Any
    convex_hull_stroke_width: Any
    count:                    Any
    count_range_shared:       Any
    df:                       pl.DataFrame | None
    draw_border:              bool
    draw_link_labels:         bool
    draw_node_labels:         bool
    flowmap_backend:          Any
    flowmap_iterations:       Any
    flowmap_max_flows:        int | None
    flowmap_samples:          Any
    flowmap_time_budget:      int | None
    insets:                   tuple
    label_ellipsis:           bool
    label_line_width:         Any
    label_max_lines:          Any
    label_only:               Any
    legend:                   Any
    link_arrows:              bool
    link_labels:              Any
    link_opacity:             Any
    link_shape:               str
    link_size:                str | float | None
    link_size_range:          tuple
    node_color:               Any
    node_labels:              Any
    node_opacity:             Any
    node_size:                float | str | None
    node_size_range:          tuple
    null_nodes:               bool
    pos:                      Any
    relationships:            Any
    sm_shared:                set
    template:                 'LinkP | None'
    time:                     Any
    timing_marks_length:      Any
    timing_marks_spacing:     Any
    txt_h:                    Any
    use_pos_for_bounds:       bool
    view_window:              Any
    wxh:                      Any


class LinkP(P2SComponentColorMixin, P2SBackgroundMixin, ExportMixin):

    _COMPONENT_NAME_ = 'LinkP'   # dtype-keyed log + validation/error message prefix

    _VALID_KWARGS = frozenset({
        'template', 'df',
        'relationships', 'pos', 'view_window', 'null_nodes',
        'color', 'node_color', 'count',
        'node_size', 'node_opacity', 'node_size_range',
        'draw_node_labels', 'node_labels', 'label_only',
        'label_line_width', 'label_max_lines', 'label_ellipsis',
        'link_size', 'link_shape', 'link_opacity', 'link_size_range', 'link_arrows',
        'flowmap_max_flows', 'flowmap_iterations', 'flowmap_samples', 'flowmap_time_budget',
        'flowmap_backend',
        'draw_link_labels', 'link_labels',
        'time', 'timing_marks_length', 'timing_marks_spacing',
        'wxh', 'insets', 'bounds_percent', 'use_pos_for_bounds',
        'convex_hull_lu', 'convex_hull_opacity', 'convex_hull_labels', 'convex_hull_stroke_width',
        'background', 'background_label_color', 'background_opacity',
        'background_fill', 'background_stroke_w', 'background_stroke',
        'sm_shared', '_shared_view_x_', '_shared_view_y_', '_shared_vary_max_',
        'count_range_shared', 'color_stat_range_shared',
        'draw_border', 'txt_h', 'legend',
    })

    # Arrowhead size: length = width = max(_ARROW_LEN_FACTOR_ * stroke_w, _ARROW_LEN_MIN_).
    # Loosely follows Jenny et al. 2017 section 3.3 (arrowheads scaled to flow
    # width); the factor/floor are enlarged well past the paper's literal 1.6x
    # for on-screen legibility at typical linkp stroke widths.
    _ARROW_LEN_FACTOR_ = 3.2
    _ARROW_LEN_MIN_     = 6.0

    # ---------------------------------------------------------------------
    # Parameters assigned onto the instance from _defaults_ by
    # Polars2SVG.assignScratchDefaults() -- setattr(), so no checker can see them.
    #
    # Declarations, not assignments: bare annotations populate __annotations__
    # and create no class attribute, so this block is a no-op at runtime.
    #
    # Types are deliberately conservative -- `Any` wherever a parameter is
    # data-drivable (accepts a literal *or* a column name), which is most of
    # them.  The job here is to make the attribute VISIBLE; the precise
    # per-parameter contract lands in the Unpack[TypedDict] work (phase 2),
    # which is where a caller-facing type belongs.
    #
    # tests/test_typing_surface.py::TestComponentAttrDeclarations checks this
    # block against _VALID_KWARGS, so a new parameter fails the suite until it
    # is declared here too.
    # ---------------------------------------------------------------------
    _shared_vary_max_:        Any
    _shared_view_x_:          Any
    _shared_view_y_:          Any
    bounds_percent:           float
    color:                    Any
    color_stat_range_shared:  Any
    convex_hull_labels:       bool
    convex_hull_lu:           dict | None
    convex_hull_opacity:      float
    convex_hull_stroke_width: Any
    count:                    Any
    count_range_shared:       Any
    draw_border:              bool
    flowmap_backend:          str
    flowmap_iterations:       int
    flowmap_max_flows:        int | None
    flowmap_samples:          int
    flowmap_time_budget:      int | None
    insets:                   tuple
    label_ellipsis:           bool
    label_line_width:         int
    label_max_lines:          int
    legend:                   bool
    link_arrows:              bool
    link_labels:              Any
    link_opacity:             float
    link_shape:               str
    link_size:                Any
    link_size_range:          tuple
    node_color:               Any
    node_labels:              Any
    node_opacity:             float
    node_size:                float | str | None
    node_size_range:          tuple
    null_nodes:               bool
    sm_shared:                set
    time:                     Any
    timing_marks_length:      float
    timing_marks_spacing:     float
    txt_h:                    int
    use_pos_for_bounds:       bool

    # --- state built during __init__/render, not passed in --------------
    # Initialised to None and filled once the frame is resolved, so a checker
    # infers `... | None` and flags every later use.  `Any` because these hold
    # polars frames, display lists and cached statistics whose concrete types
    # this class does not otherwise name.
    _color_stat_max_:       float | None
    _color_stat_min_:       float | None
    _node_count_max_:       float | None
    _dl_legend_:            DisplayList | None
    _flowmap_cache_:        tuple | None
    _flowmap_note_:         str | None
    _gpu_dl_:               DisplayList | None
    _gpu_payload_:          dict | None
    _legend_region_:        tuple | None
    _legend_stat_max_:      float | None
    _legend_stat_min_:      float | None
    _label_lines_:          list | None
    _node_label_fmt_:       list
    _link_count_scale_:     tuple | None
    _time_enum_:            Any
    _time_field_:           Any
    _timing_mark_dl_table_: pl.DataFrame | None
    df:                     pl.DataFrame | None
    df_link:                pl.DataFrame | None
    df_orig:                pl.DataFrame | None
    legend_info:            Any
    relationships_orig:     Any
    template:               'LinkP | None'
    view_window_orig:       Any
    _link_label_svg_:  list
    _link_label_defs_: list
    _link_label_info_: list
    _link_label_seen_: set
    _flowmap_cp_: pl.DataFrame | None
    df_node:      pl.DataFrame
    label_only:   Any
    svg:          str

    #
    # __init__()
    #
    def __init__(self, *args: Any, p2s: 'polars2svg.Polars2SVG | None' = None,
                 **kwargs: Unpack[LinkPKwargs]) -> None:
        self.t_start        = time.time()
        # p2s=: the instance whose factory method built this component, so the render
        # resolves defaults / color overrides against its own caller.  None means direct
        # construction -- that gets a fresh, unconfigured instance of its own, so pass
        # p2s= explicitly to build against a configured one.
        self.p2s            = p2s if p2s is not None else polars2svg.Polars2SVG()
        self.timing_metrics: dict = {}
        self.gatherMetrics(self.__parseInput__, *args, **kwargs)
        self.gatherMetrics(self.__validateInput__)
        if self.df is not None:
            # Held on self because __renderLinks__ mints <textPath> ids for link
            # labels before __renderSVG__ runs.
            rand_id = self._rand_id_ = random.randint(0, 2**32)  # nosec B311 - non-cryptographic SVG id scoping, see SECURITY.md
            self.gatherMetrics(self.__calculateGeometry__)
            self.gatherMetrics(self.__calculateScreenCoordinates__)
            self.gatherMetrics(self.__renderLinks__)
            self.gatherMetrics(self.__renderTimingMarks__)
            self.gatherMetrics(self.__renderNodes__)
            self.gatherMetrics(self.__renderSVG__, rand_id)
        self.t_end     = time.time()
        self.t_overall = self.t_end - self.t_start

    def _repr_svg_(self) -> str: return self.svg

    #
    # webgpu() - WebGPU payload of the same render, extracted from the retained
    # df_link / df_node tables (no recompute of the polars pipelines).  Curve links
    # are flattened to line segments; collapsed-node clouds draw as the icon's own
    # silhouette (cloudsToDL).  Lazy + cached; invalidated by __renderSVG__.
    #
    def webgpu(self) -> dict | None:
        # Honor a pending relayout the same way renderSVG() does, so the
        # interactive GPU path never serves a stale payload after a node move /
        # layout op / zoom (which set _render_invalid_ but don't clear the cache).
        if getattr(self, '_render_invalid_', False): self.renderSVG()
        if getattr(self, '_gpu_payload_', None) is not None: return self._gpu_payload_
        _dl_ = self.gpuDisplayList()
        if _dl_ is None: return None
        self._gpu_payload_ = _dl_.webgpu_payload(self.p2s.glyphAtlas())
        return self._gpu_payload_

    #
    # gpuDisplayList() - the composed backend-neutral display list (also consumed
    # by smallp when this component renders as a cell)
    #
    def gpuDisplayList(self) -> Any:
        if self.df is None or getattr(self, 'svg', None) is None: return None
        if getattr(self, '_render_invalid_', False): self.renderSVG()
        if getattr(self, '_gpu_dl_', None) is not None: return self._gpu_dl_
        w, h    = self.wxh
        _bg_co_ = self.p2s.colorTyped('background', 'default')
        _dl_    = DisplayList(w, h, bg=_bg_co_)
        _dl_.rect(0, 0, w, h, _bg_co_)
        # Background shapes (recorded during __renderBackground__)
        if getattr(self, '_dl_background_', None) is not None: _dl_.extend(self._dl_background_)
        # Convex hulls (recorded during __renderConvexHull__)
        if getattr(self, '_dl_hull_', None) is not None: _dl_.extend(self._dl_hull_)
        # Links
        _node_size_lu_ = {'small': 1, 'nil': 0.2, 'medium': 3, 'large': 5}
        _lk_w_ = _node_size_lu_.get(self.link_size, 1.0)
        if isinstance(self.link_size, (int, float)): _lk_w_ = float(self.link_size)
        if self.df_link is not None and self.link_size is not None:
            for i in range(len(self.relationships)):
                _fm_sx_, _fm_sy_ = f'__rel{i}_fm_sx__', f'__rel{i}_fm_sy__'
                _to_sx_, _to_sy_ = f'__rel{i}_to_sx__', f'__rel{i}_to_sy__'
                if _fm_sx_ not in self.df_link.columns: continue
                _sub_ = self.df_link.drop_nulls(subset=[_fm_sx_, _to_sx_])
                if len(_sub_) == 0: continue
                _sub_ = _sub_.with_columns(self.p2s.rgbFromHexPolarsOperations('__lc_hex__', '__r_f__', '__g_f__', '__b_f__'))
                if self.link_size == 'vary':
                    # the scale the SVG drew with: __renderLinks__ sets it before df_link
                    # exists, so the fallback is only for a checker's benefit
                    _lc_max_ = (self._link_count_scale_ or self.__countMinMax__(_sub_['__count__']))[1]
                    _sub_  = _sub_.with_columns(self.__varySizeExpr__(self.link_size_range, _lc_max_).alias('__w_f__'))
                    _w_arg_: str | float = '__w_f__'
                else:
                    _w_arg_ = _lk_w_
                if self.link_shape in ('curve', 'flowmap'):
                    _seg_ = cubicBezierSegmentsTable(_sub_, _fm_sx_, _fm_sy_,
                                                     f'__xo0{i}__', f'__yo0{i}__', f'__xo1{i}__', f'__yo1{i}__',
                                                     _to_sx_, _to_sy_)
                    _dl_.lines_table(_seg_, '__bx__', '__by__', '__bx2__', '__by2__',
                                     ('__r_f__', '__g_f__', '__b_f__'), width=_w_arg_,
                                     opacity=self.link_opacity, svg_col=None)
                else:
                    _dl_.lines_table(_sub_, _fm_sx_, _fm_sy_, _to_sx_, _to_sy_,
                                     ('__r_f__', '__g_f__', '__b_f__'), width=_w_arg_,
                                     opacity=self.link_opacity, svg_col=None)
                # Arrowheads: one triangle per link, per-vertex color from the link hex
                if self.link_arrows and f'__arr{i}_tx__' in _sub_.columns:
                    import numpy as np
                    _arr_cols_ = [f'__arr{i}_tx__', f'__arr{i}_ty__', f'__arr{i}_lx__', f'__arr{i}_ly__',
                                  f'__arr{i}_rx__', f'__arr{i}_ry__']
                    _arr_ = (_sub_.filter(pl.col(f'__arr{i}_mag__') > 1e-9)
                                  .drop_nulls(subset=_arr_cols_)
                                  .select(_arr_cols_ + ['__r_f__', '__g_f__', '__b_f__']).to_numpy())
                    if len(_arr_) > 0:
                        _xy_   = _arr_[:, 0:6].reshape(-1, 2)
                        _rgb_  = np.repeat(_arr_[:, 6:9], 3, axis=0)
                        _rgba_ = np.hstack([_rgb_, np.full((len(_rgb_), 1), self.link_opacity)])
                        _dl_.tris(_xy_.flatten().tolist(), list(range(len(_xy_))), _rgba_)
        # Timing marks (above the edges, below the nodes -- SVG order).  Recorded during
        # __renderTimingMarks__ and deliberately guarded on its own: marks are independent
        # of whether links are drawn at all, so they render even at link_size=None.  A mark
        # is a short straight tick regardless of link_shape, so unlike the links themselves
        # it never goes through cubicBezierSegmentsTable.
        _tm_ = getattr(self, '_timing_mark_dl_table_', None)
        if _tm_ is not None and len(_tm_) > 0:
            _dl_.lines_table(_tm_, '__tm_x0__', '__tm_y0__', '__tm_x1__', '__tm_y1__',
                             ('__tm_cr__', '__tm_cg__', '__tm_cb__'), width=1.5, opacity=1.0,
                             svg_col=None)
        # Link labels (recorded during __renderLinks__).  The GPU has no text-on-path
        # primitive, so the 'curve' shape's <textPath> becomes a straight run rotated to
        # the curve's midpoint tangent -- same anchor and side, no per-glyph bend.
        for _lx_, _ly_, _ldeg_, _ltxt_, _lco_ in getattr(self, '_link_label_info_', []):
            _dl_.text(self.p2s, _ltxt_, _lx_, _ly_, txt_h=self.txt_h, anchor='middle',
                      color=_lco_, rotation=_ldeg_, svg='')
        # Nodes
        # Node outlines are drawn in the palette's ink -- black on light, near-white on
        # dark.  'label/defaultfg' rather than a border slot because there isn't one
        # (borders elsewhere borrow 'axis/inner', which is gray and would change the
        # light render); ink is what an outline against the canvas actually wants.
        _nsz_lu_ = {'small': 3, 'medium': 5, 'large': 7, 'nil': 0.5}
        _node_stroke_ = self.p2s.colorTyped('label', 'defaultfg')
        if self.df_node is not None and self.node_size is not None and len(self.df_node) > 0:
            _dfn_ = self.df_node.with_columns(self.p2s.rgbFromHexPolarsOperations('__nc_hex__', '__r_f__', '__g_f__', '__b_f__'))
            if self.node_size == 'vary':
                _dl_.circles_table(_dfn_, '__sx__', '__sy__', '__sz__',
                                   ('__r_f__', '__g_f__', '__b_f__'), opacity=self.node_opacity,
                                   stroke=hexToRGBA(_node_stroke_, self.node_opacity), stroke_w=1.0, svg_col=None)
            else:
                # 'vary' is handled above; every other accepted name is in the
                # lookup, so this is a number at runtime.  An unrecognised name
                # would stay a str and fail on the comparison below.
                _sz_: Any = _nsz_lu_.get(self.node_size, self.node_size) if isinstance(self.node_size, str) else float(self.node_size)
                _sw_ = 1.0 if _sz_ > 3 else _sz_ / 2.0
                _singles_ = _dfn_.filter(pl.col('__nodes__') == 1)
                _dl_.circles_table(_singles_, '__sx__', '__sy__', _sz_,
                                   ('__r_f__', '__g_f__', '__b_f__'), opacity=self.node_opacity,
                                   stroke=hexToRGBA(_node_stroke_, self.node_opacity), stroke_w=_sw_, svg_col=None)
                # Collapsed nodes (<use href="#cloud"> in SVG) -- the icon's own silhouette,
                # outlined in the ink its definition strokes with, at the <g>'s
                # stroke-width="0.5" in icon units.  The shared cloudsToDL() is what
                # spreadlinesp and svgToDisplayList() draw it with too.
                _multis_ = _dfn_.filter(pl.col('__nodes__') > 1)
                cloudsToDL(_dl_, _multis_['__sx__'].to_numpy(), _multis_['__sy__'].to_numpy(),
                           fill_rgba=_multis_.select('__r_f__', '__g_f__', '__b_f__',
                                                     pl.lit(float(self.node_opacity))).to_numpy(),
                           stroke_rgba=hexToRGBA(_node_stroke_, self.node_opacity),
                           stroke_w=0.5 * CLOUD_ICON_UNIT)
        # Node labels (info recorded during __renderNodes__)
        # _node_label_info_ carries the label as the caller wrote it -- __renderNodes__
        # escapes only on its way into markup (p2s_text_mixin.svgEscape), so there is no
        # entity here to undo; the glyph atlas draws characters.
        for (_sx_, _y0_, _lines_), (_sizes_, _fills_) in zip(getattr(self, '_node_label_info_', []),
                                                            getattr(self, '_node_label_fmt_', [])):
            _y_ = _y0_
            for _li_, _line_ in enumerate(_lines_):
                if _li_ > 0: _y_ += _sizes_[_li_]
                _dl_.text(self.p2s, _line_, _sx_, _y_, txt_h=_sizes_[_li_], color=_fills_[_li_],
                          anchor='middle', svg='')
        # Legend (recorded during __renderSVG__)
        if getattr(self, '_dl_legend_', None) is not None: _dl_.extend(self._dl_legend_)
        # Border
        if self.draw_border:
            _border_co_ = self.p2s.colorTyped('axis', 'inner')
            _dl_.line(0, 0, w-1, 0, _border_co_, width=1.0)
            _dl_.line(0, h-1, w-1, h-1, _border_co_, width=1.0)
            _dl_.line(0, 0, 0, h-1, _border_co_, width=1.0)
            _dl_.line(w-1, 0, w-1, h-1, _border_co_, width=1.0)
        self._gpu_dl_ = _dl_
        return _dl_

    #
    # gatherMetrics()
    #
    def gatherMetrics(self, callable: Any, *args: Any, **kwargs: Any) -> int:
        t0 = time.time()
        _results_ = callable(*args, **kwargs)
        t1 = time.time()
        if callable.__name__ not in self.timing_metrics: self.timing_metrics[callable.__name__] = 0.0
        self.timing_metrics[callable.__name__] += t1 - t0
        return _results_

    #
    # __parseInput__()
    #
    # Parameters renamed when the link-label channel landed, kept here only to turn the
    # generic unknown-kwarg TypeError into one that names the replacement.
    _RENAMED_KWARGS_ = {'draw_labels': 'draw_node_labels'}

    def __parseInput__(self, *args: Any, **kwargs: Unpack[LinkPKwargs]) -> None:
        _unknown_ = set(kwargs) - self._VALID_KWARGS
        if _unknown_:
            _hints_ = [f'{k} -> {self._RENAMED_KWARGS_[k]}' for k in sorted(_unknown_)
                       if k in self._RENAMED_KWARGS_]
            _hint_  = f' (renamed: {"; ".join(_hints_)})' if _hints_ else ''
            raise TypeError(f'LinkP: unexpected keyword argument(s): {sorted(_unknown_)}{_hint_}')

        # Single source of truth for every parameter (name -> from-scratch default);
        # drives both the from-scratch assignment and the keyword-override copy below.
        # node_color: None | '#rrggbb' | p2s.COLOR_BY_NODE_NAME | p2s_constant | ('field', p2s_constant) | {node: '#rrggbb'}
        _defaults_ = {
            # Core
            'relationships':          None,
            'pos':                    {},
            'view_window':            None,
            # Draw a missing relationship endpoint as that entity's own null node
            # (p2s.NULL_NODE_PREFIX + entity) instead of leaving the entity as an
            # unconnected dot. Off by default: it changes what is rendered.
            'null_nodes':             False,
            # Color (p2s style)
            'color':                  None,   # None | '#rrggbb' | 'field'
            'node_color':             None,
            # Count
            'count':                  self.p2s.ROW_COUNTp,
            # Node styling
            'node_size':              'medium',
            'node_opacity':           1.0,
            'node_size_range':        (0.3, 4),
            'draw_node_labels':       False,
            'node_labels':            None,
            # label_only gates BOTH channels: a node is labeled only if its name is in the
            # set, and an edge only if its label value is (for a '*' collision, if any of
            # the values behind the '*' is).  Filtering happens on the raw value, before
            # node_labels / link_labels rename it for display.
            'label_only':             set(),
            'label_line_width':       32,
            'label_max_lines':        4,
            'label_ellipsis':         True,
            # Link styling
            'link_size':              'small',
            'link_shape':             'line',
            # link_shape='flowmap' quality-for-time knobs.  ODFlowLayout has always taken
            # these; until now linkp hardwired the paper's defaults, so the only way to make
            # an expensive flow map cheaper was not to draw one.
            #   flowmap_max_flows -- lay out only this many flows, largest count first; the
            #     rest are drawn as plain curves.  None = every flow, the previous behaviour.
            #     Cost grows faster than quadratically in the flow count, so this is the
            #     lever with real leverage -- and the flows it drops are the ones carrying
            #     least, which are also the ones a reader is least likely to be tracing.
            #   flowmap_iterations -- force iterations (paper default 100); linear in cost.
            #   flowmap_samples -- sample points per flow (paper default 15).  Cost goes as
            #     (flows x samples)^2, so this is a quadratic lever: 15 -> 8 is ~3.5x.
            #   flowmap_time_budget -- seconds of wall clock; the force iteration stops when
            #     it is spent and the control points found so far are used.  Truncating a
            #     force layout gives a less-relaxed flow map, not a broken one.  None (the
            #     default) means run every iteration, which is what keeps the render
            #     reproducible -- a wall-clock limit cannot be.
            #   flowmap_backend -- 'auto' | 'numpy' | 'mlx'.  The force kernels run on the
            #     MLX GPU when it is installed and usable, and MLX computes in float32 where
            #     NumPy uses float64; the force iteration compounds that into control points
            #     that differ by pixels.  'auto' is what a caller wants; pin it when a render
            #     is going to be compared against a stored expectation, or the comparison
            #     becomes a property of whichever extras happen to be installed.
            'flowmap_backend':        'auto',
            'flowmap_time_budget':    None,
            'flowmap_max_flows':      None,
            'flowmap_iterations':     100,
            'flowmap_samples':        15,
            'link_opacity':           1.0,
            'link_size_range':        (0.25, 4),
            'link_arrows':            False,
            # Edge labels (rtsvg rt_linknode_mixin.py:1413 parity): label each drawn edge with
            # the third element of its relationship tuple -- or, for a two-part tuple, with the
            # field driving the link color.  Only 'line' and 'curve' are labeled ('flowmap' is
            # not).  Independent of draw_node_labels, which governs the node channel.
            'draw_link_labels':       False,
            # {label_value: display_str} -- the link-side counterpart of node_labels, and it
            # behaves the same way: when supplied, an edge whose value is absent from the dict
            # goes unlabeled.
            'link_labels':            None,
            # Timing marks (rtsvg linknode parity): short colored ticks along each edge
            # encoding when each event occurred (position + spectrum color) and the
            # direction of activity (side of the edge + slight slant).  Rendered iff
            # time is not None (None -> feature off, unlike timep where None auto-detects).
            # time= otherwise mirrors timep's time field: a column-name str, a TField, or
            # a (field, TimeLinearTypeP|TimePeriodicTypeP) tuple.
            'time':                   None,
            'timing_marks_length':    3.0,   # tick length in pixels (frame-size independent)
            'timing_marks_spacing':   1.0,   # min on-screen spacing between marks, in pixels (decimation
                                             # resolution): marks closer than this along an edge collapse to
                                             # one; larger = sparser. 1.0 = the per-pixel default; clamped to >=1.
            # Geometry (p2s style)
            'wxh':                    (256, 256),
            'insets':                 (3, 3),
            'bounds_percent':         0.05,
            'use_pos_for_bounds':     False,
            # Convex hulls
            'convex_hull_lu':           None,
            'convex_hull_opacity':      0.3,
            'convex_hull_labels':       False,
            'convex_hull_stroke_width': None,
            # Background shapes (p2s naming, matching xyp's background_* convention)
            'background':             None,
            'background_label_color': None,
            'background_opacity':     1.0,
            'background_fill':        None,
            'background_stroke_w':    1.0,
            'background_stroke':      'default',
            # Small multiples
            'sm_shared':              set(),
            '_shared_view_x_':        None,
            '_shared_view_y_':        None,
            '_shared_vary_max_':      None,     # (link max, node max) under SM_COUNT
            'count_range_shared':     None,
            'color_stat_range_shared': None,
            # Context
            'draw_border':            True,
            'txt_h':                  12,
            'legend':                 False,
        }
        self.p2s.assertParamSpecMatches('LinkP', self._VALID_KWARGS, _defaults_)

        self.df, self.df_orig = None, None

        # Template support
        self.template = None
        for i in range(len(args)):
            if isinstance(args[i], LinkP): self.template = args[i]
        if 'template' in kwargs: self.template = kwargs['template']
        if self.template is not None:
            _template_copy_ = self.template
            self.p2s._clone_template_state(self, _template_copy_)
            self.template = _template_copy_
            self._node_count_max_ = None
            self._link_count_scale_ = None
            self._color_stat_min_ = None
            self._color_stat_max_ = None
        else:
            self.p2s.assignScratchDefaults(self, _defaults_)
            # Internal (non-parameter) state — not part of the kwarg spec
            self._view_window_user_set_ = False
            self._node_count_max_       = None
            self._link_count_scale_     = None
            self._color_stat_min_       = None
            self._color_stat_max_       = None
            self.color_nodes_final: dict      = {}
            self.view_window_orig       = None
            self._render_invalid_       = False
            self._flowmap_cache_        = None   # (key, cp table) -- see __flowmapControlPoints__
            self._flowmap_note_         = None   # what __flowmapTopK__ dropped, if anything
            # from-scratch builds only — a template clone is an exact snapshot and
            # must not re-apply session defaults (see Polars2SVG._apply_defaults)
            kwargs = cast(LinkPKwargs, self.p2s._apply_defaults('linkp', kwargs))

        # Extract DataFrame
        _new_df_ = None
        for _arg_ in args:
            if isinstance(_arg_, pl.DataFrame):
                if _new_df_ is None: _new_df_ = _arg_
                else:                raise ValueError('LinkP.__parseInput__(): df already set')
        if 'df' in kwargs:
            if _new_df_ is None: _new_df_ = kwargs['df']
            else:                raise ValueError('LinkP.__parseInput__(): df already set')
        if _new_df_ is not None:
            self.df = self.df_orig = _new_df_

        # Infer relationships and pos from positional args
        # - list of tuples (each length >= 2) → relationships
        # - dict with values that are length-2 numeric coordinate pairs → pos
        def _is_pos_dict_(arg: dict | str) -> bool:
            if not isinstance(arg, dict) or len(arg) == 0: return False
            for v in arg.values():
                if isinstance(v, (str, dict)) or not hasattr(v, '__len__') or len(v) != 2: return False
                try:    float(v[0]); float(v[1])
                except (TypeError, ValueError): return False
            return True

        _rel_from_pos_ = None
        _pos_from_pos_ = None
        for _arg_ in args:
            if   isinstance(_arg_, pl.DataFrame): pass
            elif isinstance(_arg_, LinkP):        pass
            elif isinstance(_arg_, list) and len(_arg_) > 0 and all(isinstance(t, tuple) and len(t) >= 2 for t in _arg_):
                if _rel_from_pos_ is not None: raise ValueError('LinkP.__parseInput__(): relationships specified twice positionally')
                _rel_from_pos_ = _arg_
            elif _is_pos_dict_(_arg_):
                if _pos_from_pos_ is not None: raise ValueError('LinkP.__parseInput__(): pos specified twice positionally')
                _pos_from_pos_ = _arg_
            else:
                raise ValueError(f'LinkP.__parseInput__(): Unrecognized positional argument type {type(_arg_).__name__}')

        # Track positional origin so a downstream "field not found" can name positional
        # dispatch (list-of-tuples -> relationships) as the likely cause; a relationships=
        # keyword is an explicit assignment, so no dispatch ambiguity to flag.
        self._relationships_from_positional_ = _rel_from_pos_ is not None
        if _rel_from_pos_ is not None:
            if 'relationships' in kwargs: raise ValueError('LinkP.__parseInput__(): relationships specified both positionally and as a keyword')
            self.relationships = _rel_from_pos_
        if _pos_from_pos_ is not None:
            if 'pos' in kwargs: raise ValueError('LinkP.__parseInput__(): pos specified both positionally and as a keyword')
            self.pos = _pos_from_pos_

        # Apply kwargs overrides (view_window carries a side effect, handled below)
        self.p2s.assignKwargOverrides(self, _defaults_, kwargs, skip={'view_window'})
        if 'view_window'            in kwargs:
            self.view_window              = kwargs['view_window']
            self._view_window_user_set_   = kwargs['view_window'] is not None

        # A label map / label filter is not the flag that turns labels on.  Caught here,
        # before the normalization below and long before a render, rather than left to
        # fail on len() somewhere in the middle of one -- see rejectBoolParam().
        self.p2s.rejectBoolParam(self.node_labels, 'LinkP', 'node_labels',
                                 'a {node_name: display_str} dict or a list of label lines', 'draw_node_labels')
        self._label_lines_ = self.__parseLabelLines__(self.node_labels)
        self.p2s.rejectBoolParam(self.link_labels, 'LinkP', 'link_labels',
                                 'a {label_value: display_str} dict', 'draw_link_labels')
        self.p2s.rejectBoolParam(self.label_only, 'LinkP', 'label_only',
                                 'a set of names (or a list, or a single name)')

        # Normalize label_only to a set
        if isinstance(self.label_only, list): self.label_only = set(self.label_only)
        if isinstance(self.label_only, str):  self.label_only = {self.label_only}

        # "No data" placeholder for early error visibility -- only ever seen when
        # no df is supplied (a successful render overwrites self.svg); makes a
        # dropped-df plumbing mistake visible instead of a silently blank canvas.
        self.wxh = self.p2s.normalizeWxh(self.wxh, 'LinkP')
        w, h = self.wxh
        self.svg = self.p2s.placeholderSVG(w, h)

        if self.df is None: return

        # Copy the DataFrame and add the row index if not already present
        self.df = self.df.clone()
        if '__p2s_index__' not in self.df.columns:
            self.df = self.df.with_row_index('__p2s_index__')

        # Expand tuple-based node fields into concatenated columns.
        #
        # A template clone (render_with(), the interactive stack) inherits the template's
        # ALREADY-expanded relationships, whose tuple endpoints are plain '__fm0__' /
        # '__to0__' strings by then.  Re-running the loop over those is a no-op, so the
        # clone's fresh df never gets the synthetic columns and __validateInput__ fails on
        # a field that "isn't in the DataFrame" -- the clone's own expansion output.
        # Restart from the pristine spec instead, unless this construction supplied a
        # relationships= of its own (which is pristine already).
        if (self.template is not None
                and not self._relationships_from_positional_ and 'relationships' not in kwargs
                and getattr(self, 'relationships_orig', None) is not None):
            self.relationships = self.relationships_orig
        self.relationships_orig = self.relationships
        self.relationships, i = [], 0
        # No relationships at all is the empty list, so __validateInput__ names it rather than
        # this loop failing on None (PLANNING.md §5 C-chordp-no-relationships).
        for _edge_ in self.relationships_orig or []:
            _fm_, _to_ = _edge_[0], _edge_[1]
            new_fm, new_to = _fm_, _to_
            if isinstance(_fm_, tuple):
                new_fm = f'__fm{i}__'
                self.df = self._createConcatColumn_(self.df, _fm_, new_fm)
            if isinstance(_to_, tuple):
                new_to = f'__to{i}__'
                self.df = self._createConcatColumn_(self.df, _to_, new_to)
            if   len(_edge_) == 2: self.relationships.append((new_fm, new_to))
            elif len(_edge_) == 3: self.relationships.append((new_fm, new_to, _edge_[2]))
            else: raise ValueError(f'LinkP: relationship tuples must have 2 or 3 parts, got {_edge_!r}')
            i += 1

        self.__validateLabelLines__()

        # color= is checked here rather than in __validateInput__: the categorical column
        # below is pre-built from its field, and a misspelt one would fail inside polars first
        self.__validateColorSpec__(self.color, 'color')
        # Classify color modes and pre-build categorical color columns (must happen before group_by)
        self._link_color_mode_ = self.__colorModeInfo__(self.__effectiveColorSpec__('links'))
        self._node_color_mode_ = self.__colorModeInfo__(self.__effectiveColorSpec__('nodes'))
        if self._link_color_mode_['kind'] == 'categorical' and self._link_color_mode_['field']:
            self.df = self.df.with_columns(
                self.p2s.colorizeColumnPolarsOperations(self._link_color_mode_['field']).alias('__lc_cat__')
            )
        elif self._link_color_mode_['kind'] == 'cset' and self._link_color_mode_['field']:
            self.df = self.df.with_columns(
                pl.col(self._link_color_mode_['field']).cast(pl.String).alias('__lc_cat__')
            )
        # Node categorical color is derived in __renderNodes__ after concatenating all edge endpoints,
        # so each node's color reflects field values seen across all its edges (both fm and to sides).

    #
    # Label lines: node_labels=[...] -- one element per line of a node's label.
    #
    #   p2s.NODE_IDp                       the node's own name
    #   {node: str}                        a lookup (need not name every node)
    #   (key, value)                       value read from the rows where the node is `key`
    #   [(key, value), (key, value), ...]  one line fed by several roles, merged
    #   p2s.labelLine(source, name=)       any of the above, shown as name=value
    #
    # key and value are each a column name or a tuple of column names.  A tuple key is
    # joined with '|' exactly as a tuple relationship endpoint is, so it matches that
    # node's name.  A dict alone (the old form) is not a list and keeps wrapping as before.
    #
    @staticmethod
    def _isColumnSpec_(x: Any) -> bool:
        return (isinstance(x, str) and x != '') or \
               (isinstance(x, tuple) and len(x) > 0 and all(isinstance(c, str) and c != '' for c in x))

    @staticmethod
    def _isPair_(x: Any) -> bool:
        return isinstance(x, tuple) and len(x) == 2 and LinkP._isColumnSpec_(x[0]) and LinkP._isColumnSpec_(x[1])

    def __parseLabelLines__(self, node_labels: Any) -> list | None:
        if node_labels is None or isinstance(node_labels, dict): return None
        if not isinstance(node_labels, list):
            raise TypeError(f'LinkP: node_labels= takes a {{node: str}} dict or a list of label lines, '
                            f'not {type(node_labels).__name__}')
        if len(node_labels) == 0:
            raise ValueError('LinkP: node_labels= is an empty list; give at least one label line')
        _lines_, _names_ = [], set()
        for _i_, _el_ in enumerate(node_labels):
            _name_: str | None = None
            _line_: dict[str, Any]
            _color_: Any = None
            _size_: float | None = None
            _wrap_ = False
            if isinstance(_el_, LabelLine): _name_, _color_, _size_, _wrap_, _el_ = _el_.name, _el_.color, _el_.size, _el_.wrap, _el_.source
            _where_ = f'LinkP: node_labels[{_i_}]'
            if _el_ is NodeLabelP.NODE_IDp:
                _line_ = {'kind': 'id', 'name': _name_}
            elif isinstance(_el_, dict):
                _line_ = {'kind': 'map', 'name': _name_, 'map': {str(k): str(v) for k, v in _el_.items()}}
            elif LinkP._isPair_(_el_):
                _line_ = {'kind': 'pairs', 'name': _name_, 'pairs': [LinkP._pairCols_(_el_)]}
            elif isinstance(_el_, list) and len(_el_) > 0 and all(LinkP._isPair_(_p_) for _p_ in _el_):
                _line_ = {'kind': 'pairs', 'name': _name_, 'pairs': [LinkP._pairCols_(_p_) for _p_ in _el_]}
            elif isinstance(_el_, str):
                raise ValueError(f"{_where_}: the column {_el_!r} has to say which node it describes; "
                                 f"write (node_column, {_el_!r}), for example ('sip', {_el_!r})")
            else:
                raise TypeError(f'{_where_}: not a label line (got {_el_!r}); use p2s.NODE_IDp, a dict, '
                                f'a (node_column, label_column) pair, or a list of pairs')
            _line_['color'], _line_['size'], _line_['wrap'] = _color_, _size_, _wrap_
            if _name_ is not None:
                if _name_ in _names_: raise ValueError(f'LinkP: node_labels has two lines named {_name_!r}')
                _names_.add(_name_)
            _lines_.append(_line_)
        return _lines_

    @staticmethod
    def _pairCols_(pair: tuple) -> tuple:
        return tuple((c,) if isinstance(c, str) else tuple(c) for c in pair)

    # Fresh construction checks the columns; a template clone (a stack layer) may be handed a
    # frame without one, and then that pair simply yields no line.  The key has to be a
    # relationship endpoint either way: nothing else can be a node's name.
    def __validateLabelLines__(self) -> None:
        if not self._label_lines_: return
        _endpoints_ = set()
        for _edge_ in self.relationships_orig or []:
            for _e_ in (_edge_[0], _edge_[1]):
                _endpoints_.add((_e_,) if isinstance(_e_, str) else tuple(_e_))
        _cols_ = set(self.df.columns) if self.df is not None else set()
        for _i_, _line_ in enumerate(self._label_lines_):
            for _key_, _val_ in _line_.get('pairs', []):
                if _key_ not in _endpoints_:
                    _have_ = sorted(('|'.join(e) if len(e) > 1 else e[0]) for e in _endpoints_)
                    raise ValueError(f'LinkP: node_labels[{_i_}]: {_key_ if len(_key_) > 1 else _key_[0]!r} is not a '
                                     f'node column of any relationship, so it cannot name a node; the node '
                                     f'columns are {_have_}')
                if self.template is None and self.df is not None:
                    _missing_ = [c for c in _key_ + _val_ if c not in _cols_]
                    if _missing_: raise ValueError(f'LinkP: node_labels[{_i_}]: column(s) {_missing_} not in the DataFrame')

    # The {node: str} view of node_labels: the dict itself, or the dict lines of a list.
    # Search and copy read this; they match a node by what a lookup calls it.
    def labelDict(self) -> dict | None:
        if self.node_labels is None or isinstance(self.node_labels, dict): return self.node_labels
        _merged_: dict = {}
        for _line_ in reversed(self._label_lines_ or []):
            if _line_['kind'] == 'map': _merged_.update(_line_['map'])
        return _merged_ or None

    def _labelDisplay_(self, name: str) -> str:
        return self.p2s.nullNodeDisplay(name) if name.startswith(self.p2s.NULL_NODE_PREFIX) else name

    # Most common value of a pair line for each node: ties go to the first row, and the
    # others are counted rather than dropped, 'googledns (+1)'.
    def _pairLineValues_(self, pairs: list, names: list) -> dict[str, tuple[str, str]]:
        if self.df is None or not names: return {}
        _frames_ = []
        for _key_, _val_ in pairs:
            if any(c not in self.df.columns for c in _key_ + _val_): continue
            _k_ = pl.concat_str([pl.col(c).cast(pl.String) for c in _key_], separator='|')
            _v_ = pl.concat_str([pl.col(c).cast(pl.String) for c in _val_], separator='|')
            _frames_.append(self.df.select(_k_.alias('k'), _v_.alias('v'), pl.int_range(pl.len()).alias('i'))
                                  .filter(pl.col('k').is_in(names) & pl.col('v').is_not_null() & (pl.col('v') != '')))
        if not _frames_: return {}
        _best_ = (pl.concat(_frames_).group_by(['k', 'v']).agg(pl.len().alias('n'), pl.col('i').min().alias('i0'))
                    .sort(['k', 'n', 'i0'], descending=[False, True, False])
                    .group_by('k', maintain_order=True).agg(pl.col('v').first(), pl.len().alias('d')))
        return {k: (v, '' if d == 1 else f' (+{d - 1})') for k, v, d in _best_.iter_rows()}

    # name -> its lines as (text, size, fill, wrap), skipping empty ones.  A node with no line at
    # all is absent, which is how a dict that does not name it already behaves.  size is the
    # line's own or txt_h; fill is None (the label colour) or a hex.  COLOR_BY_TEXT hashes the
    # value alone, not the name= prefix or the (+n) suffix, so a value is one colour wherever
    # it appears; the whole line is painted.
    def _labelLinesFor_(self, names: list) -> dict[str, list[tuple[str, float, str | None, bool]]]:
        _per_line_ = []
        for _line_ in self._label_lines_ or []:
            _m_: dict[str, tuple[str, str]]
            if   _line_['kind'] == 'id':  _m_ = {n: (self._labelDisplay_(n), '') for n in names}
            elif _line_['kind'] == 'map': _m_ = {n: (_line_['map'][n], '') for n in names if _line_['map'].get(n, '') != ''}
            else:                         _m_ = self._pairLineValues_(_line_['pairs'], names)
            _pre_  = f"{_line_['name']}=" if _line_['name'] else ''
            _size_ = float(_line_['size']) if _line_['size'] is not None else float(self.txt_h)
            _col_  = _line_['color']
            _wrap_ = _line_['wrap']
            if _col_ is NodeLabelP.COLOR_BY_TEXT:
                _hex_ = self.p2s.colors({v for v, _ in _m_.values()})
                _per_line_.append({n: (_pre_ + v + suf, _size_, _hex_[v], _wrap_) for n, (v, suf) in _m_.items()})
            else:
                _per_line_.append({n: (_pre_ + v + suf, _size_, _col_, _wrap_) for n, (v, suf) in _m_.items()})
        _out_ = {}
        for _n_ in names:
            _rows_ = [_m_[_n_] for _m_ in _per_line_ if _n_ in _m_]
            if _rows_: _out_[_n_] = _rows_
        return _out_

    @staticmethod
    def _truncateLine_(text: str, width: int) -> str:
        return text if len(text) <= width else text[:max(width - 1, 0)] + '…'

    # One row, or wrapped rows.  A newline in a value always starts a row: each paragraph is
    # wrapped on its own, blank ones dropped, and the rows are then capped at max_lines (-1 is
    # no cap), the last one ending in an ellipsis when the cap cut something and ellipsis is on.
    def _wrapRows_(self, text: str, width: int, max_lines: int, ellipsis: bool) -> list[str]:
        _rows_: list[str] = []
        for _para_ in text.splitlines():
            if _para_.strip(): _rows_.extend(self._wrap_label_(_para_, width, -1, False))
        if max_lines != -1 and len(_rows_) > max_lines:
            _rows_ = _rows_[:max_lines]
            if ellipsis and _rows_:
                _last_ = _rows_[-1]
                _rows_[-1] = _last_[:width - 1] + '…' if len(_last_) >= width else _last_ + '…'
        return _rows_

    # The (text, size, fill, wrap) lines of one node -> parallel lists, one entry per drawn row.
    # An unwrapped line is one row, its newlines read as spaces; a wrapped one is several rows
    # that share the line's size and fill.
    def _expandRows_(self, rows: list, max_lines: int) -> tuple[list[str], list[float], list[str | None]]:
        _lines_: list[str] = []
        _sizes_: list[float] = []
        _fills_: list[str | None] = []
        for _t_, _s_, _f_, _w_ in rows:
            _r_ = (self._wrapRows_(_t_, self.label_line_width, max_lines, self.label_ellipsis) if _w_
                   else [self._truncateLine_(' '.join(_p_ for _p_ in _t_.splitlines() if _p_.strip()), self.label_line_width)])
            _lines_.extend(_r_)
            _sizes_.extend([_s_] * len(_r_))
            _fills_.extend([_f_] * len(_r_))
        return _lines_, _sizes_, _fills_

    #
    # _wrap_label_() - word-wrap a label string into lines
    # - breaks at word boundaries; hard-breaks words longer than line_width
    # - truncates to max_lines (pass -1 for unlimited)
    # - appends '…' on the last line when truncated and use_ellipsis is True
    #
    def _wrap_label_(self, text: str, line_width: int, max_lines: int, use_ellipsis: bool) -> list:
        words = text.split(' ')
        lines, current = [], ''
        for word in words:
            if not current:
                while len(word) > line_width:
                    lines.append(word[:line_width])
                    word = word[line_width:]
                current = word
            elif len(current) + 1 + len(word) <= line_width:
                current += ' ' + word
            else:
                lines.append(current)
                current = ''
                while len(word) > line_width:
                    lines.append(word[:line_width])
                    word = word[line_width:]
                current = word
        if current:
            lines.append(current)
        if max_lines != -1 and len(lines) > max_lines:
            lines = lines[:max_lines]
            if use_ellipsis:
                last = lines[-1]
                lines[-1] = last[:line_width - 1] + '…' if len(last) >= line_width else last + '…'
        return lines

    #
    # _labelInk_() - (above, below) reach of a label's ink from its own baseline, in pixels.
    #
    # A link label is positioned by its baseline, but what has to clear the edge is its ink,
    # and that varies with the string: 'cow' rises only to the x-height where 'CAT2' reaches
    # the cap height, and 'dog' hangs a descender below.  Both numbers come from the bundled
    # font's own glyph outlines (p2s_font_metrics.INK_EXTENTS), the same table textLength()
    # measures widths from -- and the root <svg> names that font, so the metrics describe the
    # face that actually draws the glyphs.  (This was a set of hand-tuned per-character-class
    # constants calibrated against whatever face WebKit picked, back when the markup named no
    # font at all; every class of string clears its edge by ~0.5-1px more now, because a real
    # ascender reaches 0.76em where the constant said 0.67em.)
    #
    def _labelInk_(self, txt: str) -> tuple:
        return self.p2s.textInk(txt, self.txt_h)

    #
    # _createConcatColumn_() - concatenate multiple fields into one string column
    #
    def _createConcatColumn_(self, df: pl.DataFrame, fields: tuple, new_col: str) -> pl.DataFrame:
        _parts_ = []
        for i, f in enumerate(fields):
            if i > 0: _parts_.append(pl.lit('|'))
            _parts_.append(pl.col(f).cast(pl.String))
        return df.with_columns(pl.concat_str(_parts_).alias(new_col))

    #
    # __countAggExpr__() - return the Polars aggregation expression for counting edges
    # - mirrors the identical method in Timep and Histop
    #
    def __countAggExpr__(self) -> pl.Expr:
        if self.count == self.p2s.ROW_COUNTp:
            return pl.len().alias('__count__')
        elif isinstance(self.count, str):
            _is_num_ = self.p2s.numericColumn(self.df, self.count)
            self.p2s.logDtypeKeyedCount('LinkP', self.count, _is_num_)
            if _is_num_: return pl.col(self.count).sum()    .alias('__count__')
            else:        return pl.col(self.count).n_unique().alias('__count__')
        elif isinstance(self.count, tuple):
            _fields_ = [_f_ for _f_ in self.count if isinstance(_f_, str)]
            if self.p2s.SETp in self.count:      return pl.col(_fields_[0]).n_unique().alias('__count__')
            elif len(_fields_) == 1:             return pl.col(_fields_[0]).sum()    .alias('__count__')
            else:                                return pl.struct(_fields_).n_unique().alias('__count__')
        return pl.len().alias('__count__')

    def __countFields__(self) -> set:
        if self.count == self.p2s.ROW_COUNTp: return set()
        if isinstance(self.count, str):        return {self.count}
        if isinstance(self.count, tuple):      return {_f_ for _f_ in self.count if isinstance(_f_, str)}
        return set()

    #
    # __validateInput__()
    #
    def __validateInput__(self) -> None:
        # Normalize legend= eagerly so a bad spec fails fast (raises InvalidSpecError).
        self.legend_spec = self.p2s.legendResolveSpec(self.legend)
        if self.df is None: return
        self.p2s.checkReservedColumns(self.df, 'LinkP')
        if self.relationships is None or len(self.relationships) == 0:
            raise ValueError('LinkP.__validateInput__(): relationships must be specified')
        _rel_hint_ = self.p2s.positionalDispatchHint('LinkP', 'relationships',
                                                     self._relationships_from_positional_)
        for _rel_ in self.relationships:
            for _field_ in _rel_[:2]:
                if _field_ not in self.df.columns:
                    raise ValueError(f'LinkP.__validateInput__(): field "{_field_}" not found in DataFrame{self.p2s.columnSuggestion(_field_, self.df)}{_rel_hint_}')
        # null_nodes= materializes a missing endpoint as that entity's own null node, in
        # BOTH frames: df drives this render, while df_orig is what linkpi() puts on the
        # interaction stack and builds its NetworkX graph from. Filling only one of them
        # would leave the render and the graph disagreeing about which nodes exist -- the
        # very split this parameter exists to close. Idempotent, so a template clone of an
        # already-filled frame (render_with() on a pushed df) is a no-op.
        if self.null_nodes:
            self.df = self.df_orig = self.p2s.nullFillEndpoints(self.df, self.relationships)

        # The third tuple element is only read when draw_link_labels is on, so it is only
        # validated then -- a stale third element in an unlabeled render keeps working.
        if self.draw_link_labels:
            for _rel_ in self.relationships:
                if len(_rel_) == 3 and _rel_[2] not in self.df.columns:
                    raise ValueError(f'LinkP.__validateInput__(): link label field "{_rel_[2]}" '
                                     f'not found in DataFrame{self.p2s.columnSuggestion(_rel_[2], self.df)}{_rel_hint_}')
            if self.link_shape == 'flowmap':
                self.p2s.logger.warning(
                    "LinkP: draw_link_labels= is set but link_shape='flowmap' edges are not "
                    "labeled; use link_shape='line' or 'curve'"
                )
            elif self.link_size is None:
                self.p2s.logger.warning(
                    'LinkP: draw_link_labels= is set but link_size=None draws no links, so there '
                    'is nothing to label'
                )
            elif all(self.__linkLabelField__(i) is None for i in range(len(self.relationships))):
                self.p2s.logger.warning(
                    'LinkP: draw_link_labels= is set but no relationship has a third (label '
                    'field) element and color= names no field, so there is nothing to label; use '
                    "relationships=[('fm','to','label_field')]"
                )
        for _field_ in self.__countFields__():
            if _field_ not in self.df.columns:
                raise ValueError(f'LinkP.__validateInput__(): count field "{_field_}" not found in DataFrame{self.p2s.columnSuggestion(_field_, self.df)}')
        if self.color == self.p2s.COLOR_BY_NODE_NAME:
            raise ValueError(
                'LinkP.__validateInput__(): color=p2s.COLOR_BY_NODE_NAME is not valid for the '
                'color parameter; use node_color=p2s.COLOR_BY_NODE_NAME instead'
            )
        self.__validateColorSpec__(self.node_color, 'node_color', allow_dict=True)

        # Timing marks: resolve/validate the time field (no-op when time is None)
        self.__resolveTimeField__()

        # count= is only consumed by 'vary' sizing: fixed node/link sizes ignore it,
        # CROW_* color modes use raw row count (__row_count__), and the fallback
        # layout assigns random positions without regard to edge weights.
        if self.count != self.p2s.ROW_COUNTp and \
           self.node_size != 'vary' and self.link_size != 'vary':
            self.p2s.logger.warning(
                "LinkP: count= is set but has no visible effect at the current settings; "
                "use node_size='vary' and/or link_size='vary' to size nodes/links by count "
                "(CROW_* color modes use raw row count, not count=)"
            )

    #
    # __resolveTimeField__() - resolve/validate the timing-marks time field.
    # Mirrors Timep.__validateInput__ (the four accepted forms) but treats time=None as
    # "feature off" rather than "auto-detect".  Sets self._time_field_ (None when off),
    # self._time_enum_ (a TimeLinearTypeP / TimePeriodicTypeP / None), and
    # self._is_periodic_.
    #
    def __resolveTimeField__(self) -> None:
        # __init__ gates the render stage on `self.df is not None`, so this cannot
        # fire; the guard is what lets a checker see it.  Same idiom as the other
        # components.  PLANNING.md T7.
        if self.df is None: return
        self._time_field_  = None
        self._time_enum_   = None
        self._is_periodic_ = False
        if self.time is None:
            return
        # TField is a str subclass, so it must be checked before the bare-str case.
        if   isinstance(self.time, self.p2s.TField):
            self._time_field_ = self.time.column
            self._time_enum_  = self.time.transform
        elif isinstance(self.time, str):
            self._time_field_ = self.time
        elif isinstance(self.time, tuple) and len(self.time) == 2 and \
             isinstance(self.time[0], str) and \
             (isinstance(self.time[1], self.p2s.TimePeriodicTypeP) or
              isinstance(self.time[1], self.p2s.TimeLinearTypeP)):
            self._time_field_ = self.time[0]
            self._time_enum_  = self.time[1]
        else:
            raise ValueError(
                'LinkP.__validateInput__(): time must be a column-name str, a TField, or a '
                f'(field, TimeLinearTypeP|TimePeriodicTypeP) tuple, got {self.time!r}'
            )
        if self._time_field_ not in self.df.columns:
            raise ValueError(f'LinkP.__validateInput__(): time field "{self._time_field_}" not found in DataFrame{self.p2s.columnSuggestion(self._time_field_, self.df)}')
        if not (self.p2s.dateColumn(self.df, self._time_field_) or self.p2s.dateTimeColumn(self.df, self._time_field_)):
            raise ValueError(f'LinkP.__validateInput__(): time field "{self._time_field_}" is not a date/datetime column')
        if self._time_enum_ is not None:
            self.p2s.refuseTimeOfDayOnDate(self.p2s.tField(self._time_field_, self._time_enum_), self.df, 'LinkP')
        self._is_periodic_ = isinstance(self._time_enum_, self.p2s.TimePeriodicTypeP)

    # Color-mode kinds that carry data-driven color semantics a legend can describe
    # ('default' / 'fixed_hex' / node-dict overrides do not).
    _LEGENDABLE_KINDS_ = frozenset({'categorical', 'cset', 'crow_magnitude', 'crow_stretched',
                                    'cset_magnitude', 'cset_stretched', 'stat_magnitude', 'stat_stretched'})

    #
    # __legendPrepare__() - resolve legend kind/metadata (the capture hook) and the
    # strip to reserve.  LinkP has two color channels; the legend describes the link
    # channel (color=) when it is legend-able, otherwise the node channel
    # (node_color=).  Colorbar domains are only known after __renderLinks__/
    # __renderNodes__ run (__applyColorToDF__ accumulates _legend_stat_min_/_max_),
    # so the colorbar is finalized in __renderSVG__.  Decision A: a truthy legend
    # with nothing to legend silently reserves nothing.
    #
    def __legendPrepare__(self) -> None:
        self.legend_info       = None
        self._legend_region_   = None
        self._legend_reserve_  = (0, 0, 0, 0)
        self._legend_stat_min_ = None
        self._legend_stat_max_ = None
        if self.legend_spec is None or self.df is None or len(self.df) == 0: return
        _mode_, _channel_spec_ = None, None
        if   self._link_color_mode_['kind'] in self._LEGENDABLE_KINDS_:
            _mode_, _channel_spec_ = self._link_color_mode_, self.color
        elif self._node_color_mode_['kind'] in self._LEGENDABLE_KINDS_:
            _mode_, _channel_spec_ = self._node_color_mode_, self.node_color
        if _mode_ is None: return
        _spec_  = self.legend_spec
        _kind_  = 'categorical' if _mode_['kind'] in ('categorical', 'cset') else 'colorbar'
        if   _mode_['kind'] in ('crow_magnitude', 'crow_stretched'):    _title_default_ = 'rows'
        elif _mode_['field'] is not None:                               _title_default_ = _mode_['field']
        elif _channel_spec_ == self.p2s.COLOR_BY_NODE_NAME:             _title_default_ = 'node'
        else:                                                           _title_default_ = ''
        _title_ = _spec_['title'] if _spec_['title'] is not None else _title_default_
        if _kind_ == 'categorical':
            _field_ = _mode_['field']
            if _field_ is None:
                # COLOR_BY_NODE_NAME: entries are the (string-cast) node names, which
                # is exactly what __renderNodes__ colorizes
                _names_ = pl.concat([self.df.select(pl.col(_r_[_j_]).cast(pl.String).alias('__legend_node__'))
                                     for _r_ in self.relationships for _j_ in (0, 1)])
                _vc_ = self.p2s.legendCategoricalValueCounts(_names_, '__legend_node__')
                self.legend_info = self.p2s.legendInfoCategorical(_spec_, _vc_, _title_)
            elif _mode_['kind'] == 'cset':
                # cset colorizes the string-cast values -> the default string-hash matches
                _vc_ = self.p2s.legendCategoricalValueCounts(self.df, _field_)
                self.legend_info = self.p2s.legendInfoCategorical(_spec_, _vc_, _title_)
            else:
                # 'categorical' colorizes the raw (dtype-sensitive) values -- compute the
                # hashes the same way and hand them to the capture as an explicit lookup
                _agg_ = (self.df.group_by(_field_).agg(pl.len().alias('__legend_n__'))
                                .with_columns(self.p2s.colorizeColumnPolarsOperations(_field_).alias('__legend_hex__')))
                _vc_     = [(str(_k_), _n_, _k_) for _k_, _n_ in zip(_agg_[_field_].to_list(),
                                                                     _agg_['__legend_n__'].to_list())]
                _hex_lu_ = {str(_k_): _h_ for _k_, _h_ in zip(_agg_[_field_].to_list(),
                                                              _agg_['__legend_hex__'].to_list())}
                self.legend_info = self.p2s.legendInfoCategorical(_spec_, _vc_, _title_, hex_lu=_hex_lu_)
        else:
            self.legend_info = self.p2s.legendInfoColorbar(_title_)
            self._legend_stretched_ = _mode_['kind'].endswith('stretched')
        _reserve_ = self.p2s.legendReserve(_spec_, self.legend_info, self.txt_h, self.wxh)
        _l_, _r_, _t_, _b_ = _reserve_
        if self.wxh[0] - (_l_ + _r_) < 48 or self.wxh[1] - (_t_ + _b_) < 48:
            self.p2s.logger.warning(f'LinkP.__legendPrepare__(): not enough space for legend (wxh = {self.wxh}); legend dropped')
            self.legend_info = None
            return
        self._legend_reserve_ = _reserve_
        _pos_ = _spec_['pos']
        if   _pos_ == 'right':  self._legend_region_ = (self.wxh[0] - _r_, 0, _r_, self.wxh[1])
        elif _pos_ == 'left':   self._legend_region_ = (0, 0, _l_, self.wxh[1])
        elif _pos_ == 'top':    self._legend_region_ = (0, 0, self.wxh[0], _t_)
        else:                   self._legend_region_ = (0, self.wxh[1] - _b_, self.wxh[0], _b_)

    #
    # __positionsByNodeString__() - the world x / y of every node, keyed by its name as a
    # string, for a graph whose node keys mix types.
    # - the strings are each endpoint column's own polars cast (what __nm__ draws), not
    #   Python str() of the node set: Python makes 1 and 1.0 one key, but they cast to '1'
    #   and '1.0', and keying by str() would leave one of them with no position.
    # - each value finds its position by its raw key first, then by its string (a positions
    #   file's keys are strings), and a node with neither gets a random one under its raw key.
    # - '2' and 2 are one node: the first endpoint column to name it fixes its position.
    #
    def __positionsByNodeString__(self) -> tuple[dict[str, float], dict[str, float]]:
        if self.df is None: return {}, {}
        _pos_str_: dict[str, tuple] = {}
        for _k_, _v_ in self.pos.items():
            _pos_str_.setdefault(str(_k_), _v_)
        _xpos_: dict[str, float] = {}
        _ypos_: dict[str, float] = {}
        for _rel_ in self.relationships:
            for _col_ in _rel_[:2]:
                _u_ = (self.df.select(pl.col(_col_)).drop_nulls().unique(maintain_order=True)
                              .with_columns(pl.col(_col_).cast(pl.String).alias('__s__')))
                for _raw_, _s_ in _u_.iter_rows():
                    if _s_ in _xpos_: continue
                    _v_ = self.pos.get(_raw_)
                    if _v_ is None: _v_ = _pos_str_.get(_s_)
                    if _v_ is None:
                        _v_ = self.pos[_raw_] = (random.random(), random.random())  # nosec B311 - non-cryptographic initial layout jitter
                        _pos_str_[_s_] = _v_
                    _xpos_[_s_], _ypos_[_s_] = float(_v_[0]), float(_v_[1])
        return _xpos_, _ypos_

    #
    # __calculateGeometry__()
    # - map node names to world coordinates using pos dict (via replace_strict for O(n) lookup)
    # - compute world bounds and coordinate transform lambdas
    #
    def __calculateGeometry__(self) -> None:
        # Legend strip (if any) comes out of wxh first -- the plot region shrinks,
        # the physical output size does not ("reserve from wxh").
        # __init__ gates the render stage on `self.df is not None`, so this cannot
        # fire; the guard is what lets a checker see it.  Same idiom as the other
        # components.  PLANNING.md T7.
        if self.df is None: return
        self.__legendPrepare__()
        # Collect all nodes from the data (unique in Polars; only the distinct
        # values cross into Python instead of every row)
        self.all_nodes = set()
        for _rel_ in self.relationships:
            self.all_nodes |= set(self.df[_rel_[0]].drop_nulls().unique().to_list())
            self.all_nodes |= set(self.df[_rel_[1]].drop_nulls().unique().to_list())

        # Node keys of more than one type (a string column linked to an integer one, a tuple
        # endpoint against an integer column, or a positions file's string keys on an
        # integer graph) cannot be one replace_strict literal, so those graphs look their
        # positions up by node name as a string -- the name __nm__ already draws them by.
        # Same-type graphs keep the raw lookup.  PLANNING.md §5 C-linkp-mixed-endpoint-dtypes.
        _by_str_ = len({type(_k_) for _k_ in self.all_nodes} | {type(_k_) for _k_ in self.pos}) > 1
        if _by_str_:
            _xpos_, _ypos_ = self.__positionsByNodeString__()
        else:
            # Assign random positions for any node not in pos
            for _node_ in self.all_nodes - self.pos.keys():
                self.pos[_node_] = (random.random(), random.random())  # nosec B311 - non-cryptographic initial layout jitter

            # Shadow pos as float dicts for replace_strict compatibility
            _xpos_ = {k: float(v[0]) for k, v in self.pos.items()}
            _ypos_ = {k: float(v[1]) for k, v in self.pos.items()}

        def _name_(col: str) -> pl.Expr:
            return pl.col(col).cast(pl.String) if _by_str_ else pl.col(col)

        # Batch: map all from/to node columns to world x/y coordinates
        _operations_, self.xcols, self.ycols = [], [], []
        for i, _rel_ in enumerate(self.relationships):
            _fmx_, _fmy_ = f'__rel{i}_fm_wx__', f'__rel{i}_fm_wy__'
            _tox_, _toy_ = f'__rel{i}_to_wx__', f'__rel{i}_to_wy__'
            _operations_ += [
                _name_(_rel_[0]).replace_strict(_xpos_, default=None).alias(_fmx_),
                _name_(_rel_[0]).replace_strict(_ypos_, default=None).alias(_fmy_),
                _name_(_rel_[1]).replace_strict(_xpos_, default=None).alias(_tox_),
                _name_(_rel_[1]).replace_strict(_ypos_, default=None).alias(_toy_),
            ]
            self.xcols += [_fmx_, _tox_]
            self.ycols += [_fmy_, _toy_]
        self.df = self.df.with_columns(*_operations_)

        # Compute world bounds.
        #
        # Accumulated in LOCALS through the None-handling, then assigned once, so that
        # self.wx0/wy0/wx1/wy1 are plain floats for every later reader.  That matters
        # because the four transform lambdas built at the end of this method close over
        # `self` and read the attributes' DECLARED type -- narrowing the attribute here
        # would not reach inside them.  The values start as polars aggregates, typed as
        # the ten-way PythonLiteral union, and mypy reports one error per incompatible
        # operand PAIR: this block and those lambdas came to 782 errors over twelve
        # lines once `df` was typed honestly.  Same logic as before, same values, just
        # held somewhere a checker can follow.  PLANNING.md T7.
        _wx0_ = cast('float | None', self.df[self.xcols[0]].min())
        _wy0_ = cast('float | None', self.df[self.ycols[0]].min())
        _wx1_ = cast('float | None', self.df[self.xcols[0]].max())
        _wy1_ = cast('float | None', self.df[self.ycols[0]].max())
        for i in range(1, len(self.xcols)):
            _xmin_ = cast('float | None', self.df[self.xcols[i]].min())
            _ymin_ = cast('float | None', self.df[self.ycols[i]].min())
            _xmax_ = cast('float | None', self.df[self.xcols[i]].max())
            _ymax_ = cast('float | None', self.df[self.ycols[i]].max())
            if _xmin_ is not None: _wx0_ = min(_wx0_, _xmin_) if _wx0_ is not None else _xmin_
            if _ymin_ is not None: _wy0_ = min(_wy0_, _ymin_) if _wy0_ is not None else _ymin_
            if _xmax_ is not None: _wx1_ = max(_wx1_, _xmax_) if _wx1_ is not None else _xmax_
            if _ymax_ is not None: _wy1_ = max(_wy1_, _ymax_) if _wy1_ is not None else _ymax_

        # Extend bounds to include all pos nodes if requested
        if self.use_pos_for_bounds:
            for _node_, _v_ in self.pos.items():
                _px_, _py_ = float(_v_[0]), float(_v_[1])
                _wx0_ = min(_wx0_, _px_) if _wx0_ is not None else _px_
                _wy0_ = min(_wy0_, _py_) if _wy0_ is not None else _py_
                _wx1_ = max(_wx1_, _px_) if _wx1_ is not None else _px_
                _wy1_ = max(_wy1_, _py_) if _wy1_ is not None else _py_

        # Defaults if still None
        self.wx0 = 0.0 if _wx0_ is None else _wx0_
        self.wy0 = 0.0 if _wy0_ is None else _wy0_
        self.wx1 = 1.0 if _wx1_ is None else _wx1_
        self.wy1 = 1.0 if _wy1_ is None else _wy1_

        # Handle degenerate single-point bounds
        if abs(self.wx1 - self.wx0) < 1e-6: self.wx0, self.wx1 = self.wx0 - 0.5, self.wx1 + 0.5
        if abs(self.wy1 - self.wy0) < 1e-6: self.wy0, self.wy1 = self.wy0 - 0.5, self.wy1 + 0.5

        # Apply bounds_percent padding
        if self.bounds_percent != 0:
            _dx_ = (self.wx1 - self.wx0) * self.bounds_percent
            _dy_ = (self.wy1 - self.wy0) * self.bounds_percent
            self.wx0 -= _dx_; self.wx1 += _dx_
            self.wy0 -= _dy_; self.wy1 += _dy_

        # Apply SM_X / SM_Y shared world bounds (from renderSmallMultiples reference)
        if self._shared_view_x_ is not None:
            self.wx0, self.wx1 = self._shared_view_x_
        if self._shared_view_y_ is not None:
            self.wy0, self.wy1 = self._shared_view_y_

        # Apply view_window override
        if self.view_window is not None:
            self.wx0, self.wy0, self.wx1, self.wy1 = self.view_window
        else:
            self.view_window = (self.wx0, self.wy0, self.wx1, self.wy1)

        # Coordinate transform lambdas (world ↔ screen); the legend reserve offsets
        # the plot region within the full canvas
        _lg_l_, _lg_r_, _lg_t_, _lg_b_ = self._legend_reserve_
        w, h   = self.wxh[0] - _lg_l_ - _lg_r_, self.wxh[1] - _lg_t_ - _lg_b_
        xi, yi = self.insets
        self.xT     = lambda wx: _lg_l_ + xi + (w - 2*xi) * (wx - self.wx0) / (self.wx1 - self.wx0)
        self.yT     = lambda wy: _lg_t_ + h - yi - (h - 2*yi) * (wy - self.wy0) / (self.wy1 - self.wy0)
        self.xT_inv = lambda sx: self.wx0 + (sx - _lg_l_ - xi) * (self.wx1 - self.wx0) / (w - 2*xi)
        self.yT_inv = lambda sy: self.wy0 + (_lg_t_ + h - yi - sy) * (self.wy1 - self.wy0) / (h - 2*yi)

    # P2SBackgroundMixin world->screen hooks (xT/yT are set above, before any
    # background shape is transformed)
    def __bgX__(self, _v_: float) -> float: return self.xT(_v_)
    def __bgY__(self, _v_: float) -> float: return self.yT(_v_)

    #
    # __calculateScreenCoordinates__()
    # - batch convert all world coordinate columns to integer screen coordinates
    #
    def __calculateScreenCoordinates__(self) -> None:
        # __init__ gates the render stage on `self.df is not None`, so this cannot
        # fire; the guard is what lets a checker see it.  Same idiom as the other
        # components.  PLANNING.md T7.
        if self.df is None: return
        _lg_l_, _lg_r_, _lg_t_, _lg_b_ = self._legend_reserve_
        w,  h  = self.wxh[0] - _lg_l_ - _lg_r_, self.wxh[1] - _lg_t_ - _lg_b_
        xi, yi = self.insets
        _operations_ = []
        for i in range(len(self.xcols)):
            _wx_col_ = self.xcols[i]
            _wy_col_ = self.ycols[i]
            _sx_col_ = _wx_col_.replace('wx', 'sx')
            _sy_col_ = _wy_col_.replace('wy', 'sy')
            _operations_ += [
                (pl.lit(_lg_l_ + xi) + pl.lit(w - 2*xi) * (pl.col(_wx_col_) - self.wx0) / (self.wx1 - self.wx0)).cast(pl.Int32).alias(_sx_col_),
                (pl.lit(_lg_t_ + h - yi) - pl.lit(h - 2*yi) * (pl.col(_wy_col_) - self.wy0) / (self.wy1 - self.wy0)).cast(pl.Int32).alias(_sy_col_),
            ]
        self.df = self.df.with_columns(*_operations_)

    def __countMinMax__(self, col: pl.Series) -> tuple:
        if self.count_range_shared is not None:
            return float(self.count_range_shared[0]), float(self.count_range_shared[1])
        lo, hi = cast('float | None', col.min()), cast('float | None', col.max())
        return (float(lo) if lo is not None else 0.0, float(hi) if hi is not None else 1.0)

    #
    # __linkCountScale__() - the (lo, hi) every 'vary' link width is scaled against
    # - one scale for the whole picture (PLANNING.md §5 C-linkp-vary-minmax, D1): every
    #   relationship's links together, so a width means the same count anywhere in it
    # - drawn links only: a relationship's table also holds the group of rows whose
    #   endpoints are null for it, which set the SVG's scale while gpuDisplayList()
    #   dropped it, so the two drew different widths (C-linkp-vary-scale-parity)
    #
    def __linkCountScale__(self, rel_tables: list) -> tuple:
        _counts_ = [_t_.drop_nulls(subset=[f'__rel{i}_fm_sx__', f'__rel{i}_to_sx__'])['__count__'].cast(pl.Float64)
                    for i, _t_ in enumerate(rel_tables)]
        _all_ = pl.concat(_counts_) if _counts_ else pl.Series([], dtype=pl.Float64)
        if self.link_size == 'vary': self.__warnNegativeVaryCounts__(_all_, 'link')
        _lo_, _hi_ = self.__countMinMax__(_all_)
        # SM_COUNT: every panel takes the largest link of the whole frame (D3)
        _sh_ = self._shared_vary_max_
        if _sh_ is not None and _sh_[0] is not None: _hi_ = float(_sh_[0])
        return (_lo_, _hi_)

    #
    # __warnNegativeVaryCounts__() - a 'vary' size is proportional to its count from zero, so
    # a negative count draws at the floor; say so once (PLANNING.md §5 C-negative-counts, D5)
    #
    def __warnNegativeVaryCounts__(self, counts: pl.Series, what: str) -> None:
        _n_ = int((counts.cast(pl.Float64) < 0).sum())
        if _n_:
            self.p2s.logger.warning(
                f"LinkP: count={self.count!r} is below zero for {_n_:,} {what}{'s' if _n_ != 1 else ''}; "
                f"'vary' draws a negative count at the size range's floor")

    #
    # __varySizeExpr__() - a 'vary' node radius or link width from '__count__'
    # - proportional from zero (PLANNING.md §5 C-linkp-vary-minmax, rule C): the largest
    #   count `hi` gets size_range[1], half that count half the width -- or, with area=True
    #   (nodes), the radius that gives half the area
    # - size_range[0] is a floor, so a small count stays visible; a count at or below zero
    #   (clamped) draws at it, and so does everything when hi is not above zero
    # - a count above hi (a count_range_shared narrower than the data) draws at size_range[1]
    #
    def __varySizeExpr__(self, size_range: tuple, hi: float, area: bool = False) -> pl.Expr:
        _floor_, _top_ = float(size_range[0]), float(size_range[1])
        if hi <= 0.0: return pl.lit(_floor_)
        _frac_ = (pl.col('__count__').cast(pl.Float64) / hi).clip(0.0, 1.0)
        if area: _frac_ = _frac_.sqrt()
        return pl.max_horizontal(pl.lit(_floor_), pl.lit(_top_) * _frac_)

    #
    # __nodeRadiusEstimate__() - representative node-symbol radius in pixels;
    # 'vary' is approximated with the 'medium' radius (per-node radii differ)
    #
    def __nodeRadiusEstimate__(self) -> float:
        _nsz_lu_ = {'small': 3, 'medium': 5, 'large': 7, 'nil': 0.5}
        if   isinstance(self.node_size, (int, float)): return float(self.node_size)
        elif self.node_size is None:                   return 0.0
        else:                                          return float(_nsz_lu_.get(self.node_size, 5))

    #
    # __arrowColumns__() - arrowhead geometry columns for relationship i
    # - direction is the link's arrival tangent (cubic end tangent for curve /
    #   flowmap, the baseline for line); the tip is pulled back to the node's
    #   edge; sized from the stroke width via _ARROW_LEN_FACTOR_/_ARROW_LEN_MIN_
    #
    def __arrowColumns__(self, df_link: pl.DataFrame, i: int, stroke_w_expr: pl.Expr) -> pl.DataFrame:
        _fm_sx_, _fm_sy_ = f'__rel{i}_fm_sx__', f'__rel{i}_fm_sy__'
        _to_sx_, _to_sy_ = f'__rel{i}_to_sx__', f'__rel{i}_to_sy__'
        if self.link_shape in ('curve', 'flowmap'):
            _sx_ex_, _sy_ex_ = pl.col(f'__xo1{i}__'), pl.col(f'__yo1{i}__')
        else:
            _sx_ex_, _sy_ex_ = pl.col(_fm_sx_).cast(pl.Float64), pl.col(_fm_sy_).cast(pl.Float64)
        # Float64 before the square, for the overflow reason spelled out in
        # __curveControlPointColumns__ -- on the 'line' branch both terms are Int32.
        _adx_  = pl.col(_to_sx_).cast(pl.Float64) - _sx_ex_
        _ady_  = pl.col(_to_sy_).cast(pl.Float64) - _sy_ex_
        _mag_  = f'__arr{i}_mag__'
        _nx_, _ny_   = f'__arr{i}_nx__', f'__arr{i}_ny__'
        _len_        = f'__arr{i}_len__'
        _tx_, _ty_   = f'__arr{i}_tx__', f'__arr{i}_ty__'
        _bx_, _by_   = f'__arr{i}_bx__', f'__arr{i}_by__'
        _lx_, _ly_   = f'__arr{i}_lx__', f'__arr{i}_ly__'
        _rx_, _ry_   = f'__arr{i}_rx__', f'__arr{i}_ry__'
        _node_r_ = self.__nodeRadiusEstimate__()
        return (
            df_link
            .with_columns(((_adx_ ** 2 + _ady_ ** 2).sqrt()).alias(_mag_))
            .with_columns(
                (pl.when(pl.col(_mag_) < 1e-9).then(pl.lit(0.0)).otherwise(_adx_ / pl.col(_mag_))).alias(_nx_),
                (pl.when(pl.col(_mag_) < 1e-9).then(pl.lit(0.0)).otherwise(_ady_ / pl.col(_mag_))).alias(_ny_),
                pl.max_horizontal(stroke_w_expr * self._ARROW_LEN_FACTOR_, pl.lit(self._ARROW_LEN_MIN_)).alias(_len_),
            )
            .with_columns(
                (pl.col(_to_sx_) - pl.col(_nx_) * _node_r_).alias(_tx_),
                (pl.col(_to_sy_) - pl.col(_ny_) * _node_r_).alias(_ty_),
            )
            .with_columns(
                (pl.col(_tx_) - pl.col(_nx_) * pl.col(_len_)).alias(_bx_),
                (pl.col(_ty_) - pl.col(_ny_) * pl.col(_len_)).alias(_by_),
            )
            .with_columns(   # base corners perpendicular to the arrival direction
                (pl.col(_bx_) - pl.col(_ny_) * pl.col(_len_) / 2.0).alias(_lx_),
                (pl.col(_by_) + pl.col(_nx_) * pl.col(_len_) / 2.0).alias(_ly_),
                (pl.col(_bx_) + pl.col(_ny_) * pl.col(_len_) / 2.0).alias(_rx_),
                (pl.col(_by_) - pl.col(_nx_) * pl.col(_len_) / 2.0).alias(_ry_),
            )
        )

    #
    # __arrowSVGExpr__() - the <polygon> string for relationship i; empty for
    # zero-length links so the row's link string survives
    #
    def __arrowSVGExpr__(self, i: int) -> pl.Expr:
        def _r2_(c: str) -> pl.Expr: return pl.col(c).round(2)
        return (
            pl.when(pl.col(f'__arr{i}_mag__') > 1e-9)
              .then(pl.concat_str([
                  pl.lit('<polygon points="'),
                  _r2_(f'__arr{i}_tx__'), pl.lit(','), _r2_(f'__arr{i}_ty__'), pl.lit(' '),
                  _r2_(f'__arr{i}_lx__'), pl.lit(','), _r2_(f'__arr{i}_ly__'), pl.lit(' '),
                  _r2_(f'__arr{i}_rx__'), pl.lit(','), _r2_(f'__arr{i}_ry__'),
                  pl.lit('" fill="'), pl.col('__lc_hex__'), pl.lit('" />'),
              ]))
              .otherwise(pl.lit(''))
        )

    #
    # __linkLabelField__() - the column whose values label relationship i's edges: the third
    # element of the relationship tuple, or -- when the tuple has only two parts -- the field
    # driving the link color (rtsvg rt_linknode_mixin.py:1414, where that was color_by).
    # None when neither exists, i.e. this relationship has nothing to label.
    #
    def __linkLabelField__(self, i: int) -> str:
        _rel_ = self.relationships[i]
        if len(_rel_) == 3: return _rel_[2]
        return self._link_color_mode_['field']

    #
    # __linkLabelsActive__() - is relationship i labeled?  'flowmap' is excluded: its edges
    # are force-routed around each other and threading text along them fights the routing,
    # so only 'line' and 'curve' carry labels.
    #
    def __linkLabelsActive__(self, i: int) -> bool:
        return self.draw_link_labels and self.__linkLabelDrawable__(i)

    def __linkLabelDrawable__(self, i: int) -> bool:
        return (self.link_size is not None and self.link_shape in ('line', 'curve')
                and self.__linkLabelField__(i) is not None)

    #
    # linkLabelsAvailable() - would draw_link_labels= have anything to draw?  True when
    # some relationship names a label field (a third tuple element, or -- for a two-part
    # tuple -- the field driving the link color) and the shape is one that carries labels.
    # Lets a caller (linkpi's label-mode cycle) offer the link-label states only when the
    # graph actually has edge labels to show.
    #
    def linkLabelsAvailable(self) -> bool:
        if self.df is None or not self.relationships: return False
        return any(self.__linkLabelDrawable__(i) for i in range(len(self.relationships)))

    #
    # __linkLabelAggExprs__() - the extra aggregations link labels add to the per-edge
    # group_by in __renderLinks__: the edge's distinct label values (one value labels the
    # edge, several collapse to '*', and label_only tests the whole list so a '*' survives
    # when any value behind it was asked for), plus the endpoint node names that decide
    # which side of the edge the label sits on.  Sorted/min() rather than first() because
    # group_by output order is not stable and several node names can collapse onto one
    # screen pixel -- both keep the render deterministic.
    #
    def __linkLabelAggExprs__(self, i: int) -> list:
        if not self.__linkLabelsActive__(i): return []
        _fm_, _to_ = self.relationships[i][0], self.relationships[i][1]
        _vals_     = pl.col(self.__linkLabelField__(i)).cast(pl.String).drop_nulls()
        return [
            pl.col(_fm_).cast(pl.String).min().alias('__ll_fm__'),
            pl.col(_to_).cast(pl.String).min().alias('__ll_to__'),
            _vals_.unique().sort().alias('__ll_vals__'),
        ]

    _LINK_LABEL_AGG_COLS_ = ['__ll_fm__', '__ll_to__', '__ll_vals__']

    #
    # __renderLinkLabels__() - label relationship i's edges (rtsvg rt_linknode_mixin.py:
    # 1413-1425 parity).  Called from __renderLinks__ with the aggregated edge table, so a
    # label sees exactly the edge grouping, color and stroke width its edge was drawn with.
    #
    # Placement: both directions of a bidirectional pair are canonicalized onto one
    # A(smaller node name) -> B baseline and then pushed to opposite sides of it, so fm->to
    # and to->fm each get their own legible label instead of overprinting.  'line' rotates
    # the text onto the chord; 'curve' hands SVG a <textPath> so the glyphs follow the drawn
    # Bezier.  Both cases are also recorded in _link_label_info_ for the GPU path, which has
    # no text-on-path primitive and draws the curve case straight along the midpoint tangent.
    #
    # Two filters run before any of that, in the same order the node channel applies its
    # pair: label_only restricts which raw values get labeled at all, then link_labels
    # renames the survivors for display (and drops anything it does not name).
    #
    def __renderLinkLabels__(self, df: pl.DataFrame, i: int, stroke_w_expr: pl.Expr) -> None:
        _fm_sx_, _fm_sy_ = f'__rel{i}_fm_sx__', f'__rel{i}_fm_sy__'
        _to_sx_, _to_sy_ = f'__rel{i}_to_sx__', f'__rel{i}_to_sy__'
        def _f4_(c: str) -> pl.Expr: return pl.col(c).cast(pl.Float64)
        _fmlt_  = pl.col('__ll_fmlt__')
        _curve_ = (self.link_shape == 'curve')

        _d_ = df.filter(pl.col('__ll_vals__').list.len() > 0).drop_nulls(
            subset=[_fm_sx_, _fm_sy_, _to_sx_, _to_sy_])
        if len(_d_) == 0: return

        # The label value, or '*' when the edge's rows disagree.  '*' rather than nothing:
        # an unlabeled edge would read as an edge with no data (rtsvg parity).
        _d_ = _d_.with_columns(
            pl.when(pl.col('__ll_vals__').list.len() == 1)
              .then(pl.col('__ll_vals__').list.first())
              .otherwise(pl.lit('*')).alias('__ll_txt__'),
            (pl.col('__ll_fm__') < pl.col('__ll_to__')).fill_null(True).alias('__ll_fmlt__'),
            stroke_w_expr.cast(pl.Float64).alias('__ll_sw__'),
        )

        # label_only (rtsvg rt_linknode_mixin.py:1419-1422): an edge is labeled when its
        # value was asked for, and a '*' survives when any of the values behind it was --
        # a collision on a requested value is still worth showing.
        if self.label_only and len(self.label_only) > 0:
            _only_ = [str(v) for v in self.label_only]
            _d_ = _d_.filter(
                pl.col('__ll_txt__').is_in(_only_) |
                ((pl.col('__ll_txt__') == '*') &
                 (pl.col('__ll_vals__').list.set_intersection(_only_).list.len() > 0))
            )
            if len(_d_) == 0: return

        # link_labels display names, mirroring node_labels: what the dict does not name
        # goes unlabeled.  Applied after label_only so both filters read raw values.
        if self.link_labels is not None and len(self.link_labels) > 0:
            _map_ = {str(k): str(v) for k, v in self.link_labels.items()}
            _d_ = _d_.with_columns(
                pl.col('__ll_txt__').replace_strict(_map_, default=None).alias('__ll_txt__')
            ).filter(pl.col('__ll_txt__').is_not_null())
            if len(_d_) == 0: return

        # Canonical baseline A -> B ordered by node name, so the two directions of a pair
        # share one perpendicular; __ll_side__ (+1 on the fm<to direction) then sends their
        # labels to opposite sides of it.
        _d_ = _d_.with_columns(
            pl.when(_fmlt_).then(pl.lit(1.0)).otherwise(pl.lit(-1.0)).alias('__ll_side__'),
            pl.when(_fmlt_).then(_f4_(_fm_sx_)).otherwise(_f4_(_to_sx_)).alias('__ll_ax__'),
            pl.when(_fmlt_).then(_f4_(_fm_sy_)).otherwise(_f4_(_to_sy_)).alias('__ll_ay__'),
            pl.when(_fmlt_).then(_f4_(_to_sx_)).otherwise(_f4_(_fm_sx_)).alias('__ll_bx__'),
            pl.when(_fmlt_).then(_f4_(_to_sy_)).otherwise(_f4_(_fm_sy_)).alias('__ll_by__'),
        )

        # Interior control points in the same canonical order.  For 'line' the collinear
        # thirds reduce every formula below to the straight chord, so one path serves both.
        if _curve_:
            _xo0_, _yo0_ = f'__xo0{i}__', f'__yo0{i}__'
            _xo1_, _yo1_ = f'__xo1{i}__', f'__yo1{i}__'
            _d_ = _d_.with_columns(
                pl.when(_fmlt_).then(_f4_(_xo0_)).otherwise(_f4_(_xo1_)).alias('__ll_c1x__'),
                pl.when(_fmlt_).then(_f4_(_yo0_)).otherwise(_f4_(_yo1_)).alias('__ll_c1y__'),
                pl.when(_fmlt_).then(_f4_(_xo1_)).otherwise(_f4_(_xo0_)).alias('__ll_c2x__'),
                pl.when(_fmlt_).then(_f4_(_yo1_)).otherwise(_f4_(_yo0_)).alias('__ll_c2y__'),
            )
        else:
            _d_ = _d_.with_columns(
                (pl.col('__ll_ax__') + (pl.col('__ll_bx__') - pl.col('__ll_ax__')) / 3.0).alias('__ll_c1x__'),
                (pl.col('__ll_ay__') + (pl.col('__ll_by__') - pl.col('__ll_ay__')) / 3.0).alias('__ll_c1y__'),
                (pl.col('__ll_ax__') + (pl.col('__ll_bx__') - pl.col('__ll_ax__')) * 2.0 / 3.0).alias('__ll_c2x__'),
                (pl.col('__ll_ay__') + (pl.col('__ll_by__') - pl.col('__ll_ay__')) * 2.0 / 3.0).alias('__ll_c2y__'),
            )

        # Anchor B(0.5) and the tangent there (proportional to c2 + c3 - c0 - c1), plus the
        # chord length the label has to fit inside -- a curve's arc is a little longer than
        # its chord, so cropping to the chord errs short.
        _d_ = _d_.with_columns(
            ((pl.col('__ll_ax__') + 3.0 * pl.col('__ll_c1x__') + 3.0 * pl.col('__ll_c2x__') + pl.col('__ll_bx__')) / 8.0).alias('__ll_mx__'),
            ((pl.col('__ll_ay__') + 3.0 * pl.col('__ll_c1y__') + 3.0 * pl.col('__ll_c2y__') + pl.col('__ll_by__')) / 8.0).alias('__ll_my__'),
            (pl.col('__ll_c2x__') + pl.col('__ll_bx__') - pl.col('__ll_ax__') - pl.col('__ll_c1x__')).alias('__ll_tx__'),
            (pl.col('__ll_c2y__') + pl.col('__ll_by__') - pl.col('__ll_ay__') - pl.col('__ll_c1y__')).alias('__ll_ty__'),
            (((pl.col('__ll_bx__') - pl.col('__ll_ax__')) ** 2 +
              (pl.col('__ll_by__') - pl.col('__ll_ay__')) ** 2).sqrt()).alias('__ll_mag__'),
        ).with_columns(
            ((pl.col('__ll_tx__') ** 2 + pl.col('__ll_ty__') ** 2).sqrt()).alias('__ll_tlen__'),
        ).filter((pl.col('__ll_mag__') > 1e-9) & (pl.col('__ll_tlen__') > 1e-9))
        if len(_d_) == 0: return

        _d_ = _d_.with_columns(
            (pl.col('__ll_tx__') / pl.col('__ll_tlen__')).alias('__ll_ux__'),
            (pl.col('__ll_ty__') / pl.col('__ll_tlen__')).alias('__ll_uy__'),
        ).with_columns(
            # the baseline's perpendicular; the label is offset along side * this
            pl.col('__ll_uy__').alias('__ll_px__'),
            (-pl.col('__ll_ux__')).alias('__ll_py__'),
            # sigma flips a baseline that would run right-to-left, keeping the text upright
            # and every rotation within +/-90 degrees
            pl.when(pl.col('__ll_ux__') >  1e-9).then(pl.lit(1.0))
              .when(pl.col('__ll_ux__') < -1e-9).then(pl.lit(-1.0))
              .when(pl.col('__ll_uy__') >  0.0).then(pl.lit(1.0))
              .otherwise(pl.lit(-1.0)).alias('__ll_sig__'),
        ).with_columns(
            pl.arctan2(pl.col('__ll_sig__') * pl.col('__ll_uy__'),
                       pl.col('__ll_sig__') * pl.col('__ll_ux__')).degrees().alias('__ll_deg__'),
            # rtsvg's clearance from the edge: 2 + stroke/2.  The ink term that turns this
            # into a baseline offset is per-label (it depends on the string) and so is added
            # in the emission loop below, once the text has been cropped to its final form.
            (2.0 + pl.col('__ll_sw__') / 2.0).alias('__ll_clr__'),
        )

        if _curve_:
            _sigpos_ = pl.col('__ll_sig__') > 0.0
            _d_ = _d_.with_columns(
                # the label's own path, emitted sigma-ward so the text reads left to right
                pl.when(_sigpos_).then(pl.col('__ll_ax__')).otherwise(pl.col('__ll_bx__')).alias('__ll_q0x__'),
                pl.when(_sigpos_).then(pl.col('__ll_ay__')).otherwise(pl.col('__ll_by__')).alias('__ll_q0y__'),
                pl.when(_sigpos_).then(pl.col('__ll_c1x__')).otherwise(pl.col('__ll_c2x__')).alias('__ll_q1x__'),
                pl.when(_sigpos_).then(pl.col('__ll_c1y__')).otherwise(pl.col('__ll_c2y__')).alias('__ll_q1y__'),
                pl.when(_sigpos_).then(pl.col('__ll_c2x__')).otherwise(pl.col('__ll_c1x__')).alias('__ll_q2x__'),
                pl.when(_sigpos_).then(pl.col('__ll_c2y__')).otherwise(pl.col('__ll_c1y__')).alias('__ll_q2y__'),
                pl.when(_sigpos_).then(pl.col('__ll_bx__')).otherwise(pl.col('__ll_ax__')).alias('__ll_q3x__'),
                pl.when(_sigpos_).then(pl.col('__ll_by__')).otherwise(pl.col('__ll_ay__')).alias('__ll_q3y__'),
            )

        # Deterministic emission order: group_by output order is not stable, and the
        # <textPath> ids below are handed out in iteration order.
        _d_ = _d_.sort(['__ll_ax__', '__ll_ay__', '__ll_bx__', '__ll_by__', '__ll_side__', '__ll_txt__'])

        # rtsvg parity: a label whose field is also the link color field is drawn in the
        # link's color; anything else uses the default label foreground.
        _follows_link_color_ = (self.__linkLabelField__(i) == self._link_color_mode_['field'])
        _default_co_ = self.p2s.colorTyped('label', 'defaultfg')
        _cols_ = ['__ll_txt__', '__ll_mag__', '__ll_mx__', '__ll_my__', '__ll_px__', '__ll_py__',
                  '__ll_side__', '__ll_sig__', '__ll_clr__', '__ll_deg__', '__lc_hex__']
        if _curve_:
            _cols_ = _cols_ + ['__ll_q0x__', '__ll_q0y__', '__ll_q1x__', '__ll_q1y__',
                               '__ll_q2x__', '__ll_q2y__', '__ll_q3x__', '__ll_q3y__']
        def _r2_(v: Any) -> float: return round(float(v), 2)
        for _row_ in _d_.select(_cols_).iter_rows(named=True):
            # rtsvg parity: keep the label clear of both endpoints on all but short edges
            _mag_   = float(_row_['__ll_mag__'])
            _avail_ = (_mag_ - 10.0) if _mag_ > 15.0 else _mag_
            _txt_   = self.p2s.cropText(_row_['__ll_txt__'], self.txt_h, _avail_)
            if not _txt_ or _txt_ == '...': continue   # edge too short to say anything
            _co_  = _row_['__lc_hex__'] if _follows_link_color_ else _default_co_
            _esc_ = self.p2s.svgEscape(_txt_)

            # Baseline offset from the edge.  Glyphs rise from the baseline toward sigma, so
            # on the side that matches (sig*side > 0) only the descender hangs back toward
            # the edge and the baseline moves out by that much; on the opposite side the
            # whole ascent points back at the edge and has to be cleared instead.  Measured
            # on the cropped string, so a crop that drops the only ascender is accounted for.
            _asc_, _desc_ = self._labelInk_(_txt_)
            _side_, _sig_ = float(_row_['__ll_side__']), float(_row_['__ll_sig__'])
            _k_  = float(_row_['__ll_clr__']) + (_desc_ if _sig_ * _side_ > 0.0 else _asc_)
            _cx_ = float(_row_['__ll_mx__']) + _side_ * float(_row_['__ll_px__']) * _k_
            _cy_ = float(_row_['__ll_my__']) + _side_ * float(_row_['__ll_py__']) * _k_

            # PLANNING.md S2: drop a label the canvas cannot show -- and with it the
            # <textPath> path it would have needed, which is the pairing S2 calls out: a
            # <defs> entry with no <text> referencing it is exactly the dead weight the
            # cull exists to remove.  Both are appended below, so one `continue` covers it.
            # 'curve' rides its own path, whose control polygon bounds where the glyphs can
            # land; 'line' is a rotated run about (cx,cy), bounded by half its length plus
            # a line's ink either way.
            if _curve_:
                _qx_ = [float(_row_[f'__ll_q{_j_}x__']) for _j_ in range(4)]
                _qy_ = [float(_row_[f'__ll_q{_j_}y__']) for _j_ in range(4)]
                _m_  = self.txt_h + abs(_k_)
                _box_ = (min(_qx_) - _m_, min(_qy_) - _m_, max(_qx_) + _m_, max(_qy_) + _m_)
            else:
                _m_   = self.p2s.textLength(_txt_, self.txt_h) / 2.0 + self.txt_h
                _box_ = (_cx_ - _m_, _cy_ - _m_, _cx_ + _m_, _cy_ + _m_)
            if not self.__onCanvas__(*_box_): continue

            if _curve_:
                _pd_ = (f'M {_r2_(_row_["__ll_q0x__"])} {_r2_(_row_["__ll_q0y__"])} '
                        f'C {_r2_(_row_["__ll_q1x__"])} {_r2_(_row_["__ll_q1y__"])} '
                        f'{_r2_(_row_["__ll_q2x__"])} {_r2_(_row_["__ll_q2y__"])} '
                        f'{_r2_(_row_["__ll_q3x__"])} {_r2_(_row_["__ll_q3y__"])}')
                # <textPath> dy runs along the path's own +y (right of travel) and the path
                # runs sigma-ward, so -side*sigma*k lands the baseline on the label's side.
                # The dy sits on a <tspan> inside the <textPath>, not on the <text>: browsers
                # draw the two identically (checked in Chrome, 2026-10-28), and cairosvg, the
                # PNG rasterizer, ignores a dy on a <text> that holds a <textPath>.
                _dy_  = _r2_(-_side_ * _sig_ * _k_)
                _key_ = (_pd_, _esc_, _dy_, _co_)
                if _key_ in self._link_label_seen_: continue
                self._link_label_seen_.add(_key_)
                _pid_ = f'p2sll{self._rand_id_}_{len(self._link_label_defs_)}'
                self._link_label_defs_.append(f'<path id="{_pid_}" fill="none" stroke="none" d="{_pd_}" />')
                self._link_label_svg_.append(
                    f'<text font-size="{self.txt_h}px" fill="{_co_}" text-anchor="middle">'
                    f'<textPath href="#{_pid_}" startOffset="50%"><tspan dy="{_dy_}">{_esc_}</tspan></textPath></text>'
                )
            else:
                _x_, _y_ = _r2_(_cx_), _r2_(_cy_)
                _svg_ = (f'<text x="{_x_}" y="{_y_}" font-size="{self.txt_h}px" fill="{_co_}" '
                         f'text-anchor="middle" transform="rotate({_r2_(_row_["__ll_deg__"])},{_x_},{_y_})">'
                         f'{_esc_}</text>')
                if _svg_ in self._link_label_seen_: continue
                self._link_label_seen_.add(_svg_)
                self._link_label_svg_.append(_svg_)
            self._link_label_info_.append((_cx_, _cy_, float(_row_['__ll_deg__']), _txt_, _co_))

    #
    # __flowmapControlPoints__() - run the force-directed origin-destination
    # flow layout (Jenny et al., IJGIS 2017; see od_flow_layout.py) once over
    # the combined aggregated flow set of every relationship; returns a join
    # table (__fmx__,__fmy__,__tox__,__toy__ -> __cpx__,__cpy__) of quadratic
    # Bezier control points in screen coordinates
    #
    #
    # __flowmapTopK__() - T2 decimation.  Keep the flowmap_max_flows largest flows by
    # count and drop the rest, which __flowmapControlPointColumns__ then draws as plain
    # curves rather than as nothing.
    #
    # Decimating the INPUT is the lever with the most leverage here, because the layout's
    # cost grows faster than the square of the flow count -- halving the flows is much
    # better than halving the iterations.  Ranking by count means what goes is the tail
    # carrying least, which is also the part a reader is least likely to be tracing; the
    # paper's method targets ~100 flows precisely because that is what stays readable.
    #
    # The tie-break is the sort key rather than the count alone, so which flows survive a
    # tie does not depend on group_by row order -- the layout is order-sensitive and the
    # rest of this path works hard to stay deterministic.
    #
    def __flowmapTopK__(self, flows_df: pl.DataFrame) -> pl.DataFrame:
        self._flowmap_note_ = None
        _k_ = self.flowmap_max_flows
        if _k_ is None or len(flows_df) <= _k_:
            return flows_df
        _kept_ = (flows_df
                  .sort(['__fmcount__', '__fmx__', '__fmy__', '__tox__', '__toy__'],
                        descending=[True, False, False, False, False])
                  .head(int(_k_))
                  .sort(['__fmx__', '__fmy__', '__tox__', '__toy__']))
        self._flowmap_note_ = (f'flowmap: laid out the {len(_kept_):,} largest of '
                               f'{len(flows_df):,} flows; the rest are drawn as curves')
        self.p2s.logger.info('LinkP: %s', self._flowmap_note_)
        return _kept_

    def __flowmapControlPoints__(self, rel_tables: list) -> pl.DataFrame:
        _parts_ = []
        for i in range(len(self.relationships)):
            _fm_sx_, _fm_sy_ = f'__rel{i}_fm_sx__', f'__rel{i}_fm_sy__'
            _to_sx_, _to_sy_ = f'__rel{i}_to_sx__', f'__rel{i}_to_sy__'
            _parts_.append(rel_tables[i].select(
                pl.col(_fm_sx_).alias('__fmx__'), pl.col(_fm_sy_).alias('__fmy__'),
                pl.col(_to_sx_).alias('__tox__'), pl.col(_to_sy_).alias('__toy__'),
                pl.col('__count__').alias('__fmcount__'),
            ).drop_nulls(subset=['__fmx__', '__fmy__', '__tox__', '__toy__']))
        # One screen-space flow can come from several relationships; sum so the ranking in
        # __flowmapTopK__ sees the whole flow rather than one relationship's share.
        _flows_df_ = (pl.concat(_parts_)
                        .group_by(['__fmx__', '__fmy__', '__tox__', '__toy__'])
                        .agg(pl.col('__fmcount__').sum())
                        # sorted so the layout sees a deterministic flow order (group_by row
                        # order varies run to run and the force iteration is order-sensitive)
                        .sort(['__fmx__', '__fmy__', '__tox__', '__toy__']))
        _flows_df_ = self.__flowmapTopK__(_flows_df_)
        _node_r_ = self.__nodeRadiusEstimate__()
        _lg_l_, _lg_r_, _lg_t_, _lg_b_ = self._legend_reserve_
        _canvas_ = (_lg_l_, _lg_t_, self.wxh[0] - _lg_r_, self.wxh[1] - _lg_b_)
        # Arrowheads become obstacles for the layout (paper section 3.2.3);
        # clearance radius from the widest possible stroke ('vary' -> range max)
        _lk_lu_ = {'small': 1, 'nil': 0.2, 'medium': 3, 'large': 5}
        if   isinstance(self.link_size, (int, float)): _lk_w_ = float(self.link_size)
        elif self.link_size == 'vary':                 _lk_w_ = float(self.link_size_range[1])
        else:                                          _lk_w_ = float(_lk_lu_.get(self.link_size, 1.0))
        _arrow_r_ = max(self._ARROW_LEN_FACTOR_ * _lk_w_, self._ARROW_LEN_MIN_) if self.link_arrows else 0.0

        # The layout depends only on the flow endpoints and the obstacle geometry, so a
        # re-render that changed none of them -- a label toggle, a selection, a brush, a
        # stack step -- can reuse the previous result instead of paying for the layout
        # again.  Pan and zoom legitimately miss: the layout runs in screen coordinates,
        # so they genuinely change its input.  Keyed rather than invalidated because
        # __renderLinks__ has no way to know which of its inputs moved.
        _key_ = (hash(tuple(_flows_df_.hash_rows().to_list())), len(_flows_df_),
                 _node_r_, _canvas_, bool(self.link_arrows), _arrow_r_,
                 int(self.flowmap_iterations), int(self.flowmap_samples),
                 self.flowmap_backend)
        _cached_ = getattr(self, '_flowmap_cache_', None)
        if _cached_ is not None and _cached_[0] == _key_:
            return _cached_[1]

        # Warned only when the layout actually runs, so a cache hit is silent.  Runtime is
        # worse than quadratic in practice (measured exponent 3.0-4.0 on both the NumPy and
        # MLX paths), and the flow *count* is not the whole story: the intersection-reduction
        # pass works on flows sharing a node, so a dispersed set costs far more than a
        # hub-heavy set of the same size.
        if len(_flows_df_) > 200:
            self.p2s.logger.warning(
                f"LinkP: link_shape='flowmap' runs a force layout whose cost grows faster "
                f"than the square of the aggregated flow count ({len(_flows_df_)}), and grows "
                f"further the more spread out the flows are; expect long render times (the "
                f"method targets flow maps with up to ~100 flows)"
            )
        _flows_ = list(zip(_flows_df_['__fmx__'], _flows_df_['__fmy__'],
                           _flows_df_['__tox__'], _flows_df_['__toy__']))
        # _flowmap_should_stop_ is set by linkpi so an interactive cancel can reach a layout
        # already in flight; there is no way to interrupt the thread, so the loop has to be
        # asked to look.  Absent (the plain rendering path), there is nothing to poll.
        _stop_ = getattr(self, '_flowmap_should_stop_', None)
        _budget_ = (Budget(time_budget=self.flowmap_time_budget, should_stop=_stop_)
                    if (self.flowmap_time_budget is not None or _stop_ is not None) else None)
        _layout_ = ODFlowLayout(_flows_, node_radius=_node_r_, canvas=_canvas_,
                                arrows=bool(self.link_arrows), arrow_radius=_arrow_r_,
                                iterations=int(self.flowmap_iterations),
                                samples_per_flow=int(self.flowmap_samples), budget=_budget_,
                                backend=self.flowmap_backend)
        _cps_ = _layout_.results()
        if _layout_.budget_note is not None:
            self._flowmap_note_ = ((self._flowmap_note_ + '; ') if self._flowmap_note_ else '') \
                                  + f'flowmap: {_layout_.budget_note}'
            self.p2s.logger.info('LinkP: %s', _layout_.budget_note)
        _result_ = _flows_df_.with_columns(
            pl.Series('__cpx__', [c[0] for c in _cps_], dtype=pl.Float64),
            pl.Series('__cpy__', [c[1] for c in _cps_], dtype=pl.Float64),
        ).drop('__fmcount__')
        # Only a layout that ran to completion is cacheable.  A truncated one depends on
        # how fast the machine happened to be, so serving it again from cache would make a
        # one-off slow moment permanent for the rest of the session.
        if _budget_ is None or _budget_.stopped_at is None:
            self._flowmap_cache_ = (_key_, _result_)
        return _result_

    #
    # __curveControlPointColumns__() - add the cubic Bezier control points __xo0{i}__..
    # __yo1{i}__ for the 'curve' shape to df (a fm->to oriented curve bowed by the
    # perpendicular offset).  Shared by link rendering and timing-mark rendering so the
    # two never drift.
    #
    def __curveControlPointColumns__(self, df: pl.DataFrame, i: int) -> pl.DataFrame:
        _fm_sx_, _fm_sy_ = f'__rel{i}_fm_sx__', f'__rel{i}_fm_sy__'
        _to_sx_, _to_sy_ = f'__rel{i}_to_sx__', f'__rel{i}_to_sy__'
        _xo0_, _yo0_ = f'__xo0{i}__', f'__yo0{i}__'
        _xo1_, _yo1_ = f'__xo1{i}__', f'__yo1{i}__'
        _dx_, _dy_   = f'__dx{i}__', f'__dy{i}__'
        _mag_        = f'__mag{i}__'
        _u_,  _v_    = f'__u{i}__',  f'__v{i}__'
        _pu_, _pv_   = f'__pu{i}__', f'__pv{i}__'
        return (
            df
            # Screen columns are Int32, and dx**2 overflows it past ~46,341px of separation
            # -- reachable at zoom, where it wrapped negative and made mag NaN, which then
            # propagated into the control points and emitted d="... C NaN NaN NaN NaN ...".
            # Lifted to Float64 before squaring, the same reason __segmentDistSqExpr__ does.
            .with_columns(
                (pl.col(_to_sx_).cast(pl.Float64) - pl.col(_fm_sx_).cast(pl.Float64)).alias(_dx_),
                (pl.col(_to_sy_).cast(pl.Float64) - pl.col(_fm_sy_).cast(pl.Float64)).alias(_dy_),
            )
            .with_columns(
                ((pl.col(_dx_)**2 + pl.col(_dy_)**2).sqrt()).alias(_mag_)
            )
            .with_columns(
                (pl.when(pl.col(_mag_) == 0).then(pl.lit(0.0)).otherwise(pl.col(_dx_) / pl.col(_mag_))).alias(_u_),
                (pl.when(pl.col(_mag_) == 0).then(pl.lit(0.0)).otherwise(pl.col(_dy_) / pl.col(_mag_))).alias(_v_),
            )
            .with_columns(
                (-pl.col(_v_)).alias(_pu_),
                ( pl.col(_u_)).alias(_pv_),
            )
            .with_columns(
                (pl.col(_fm_sx_) + pl.col(_mag_) * pl.col(_u_) / 3.0 + pl.col(_mag_) * pl.col(_pu_) / 10.0).alias(_xo0_),
                (pl.col(_fm_sy_) + pl.col(_mag_) * pl.col(_v_) / 3.0 + pl.col(_mag_) * pl.col(_pv_) / 10.0).alias(_yo0_),
                (pl.col(_to_sx_) - pl.col(_mag_) * pl.col(_u_) / 3.0 + pl.col(_mag_) * pl.col(_pu_) / 10.0).alias(_xo1_),
                (pl.col(_to_sy_) - pl.col(_mag_) * pl.col(_v_) / 3.0 + pl.col(_mag_) * pl.col(_pv_) / 10.0).alias(_yo1_),
            )
        )

    #
    # __flowmapControlPointColumns__() - add the cubic control points __xo0{i}__..
    # __yo1{i}__ for the 'flowmap' shape to df by joining the force-layout quadratic
    # control point (self._flowmap_cp_) and converting quadratic -> exact cubic
    # (c = p + 2/3*(cp - p)).  Shared by link and timing-mark rendering.
    #
    def __flowmapControlPointColumns__(self, df: pl.DataFrame, i: int) -> pl.DataFrame:
        _fm_sx_, _fm_sy_ = f'__rel{i}_fm_sx__', f'__rel{i}_fm_sy__'
        _to_sx_, _to_sy_ = f'__rel{i}_to_sx__', f'__rel{i}_to_sy__'
        _xo0_, _yo0_ = f'__xo0{i}__', f'__yo0{i}__'
        _xo1_, _yo1_ = f'__xo1{i}__', f'__yo1{i}__'
        # Curve control points first, as the fallback for any flow the layout did not
        # place.  With flowmap_max_flows unset every flow is in the join and none of this
        # shows; with it set, the decimated tail degrades to a plain curve instead of to
        # null control points and an unrenderable path.
        return (
            self.__curveControlPointColumns__(df, i)
            .join(cast(pl.DataFrame, self._flowmap_cp_),
                  left_on=[_fm_sx_, _fm_sy_, _to_sx_, _to_sy_],
                  right_on=['__fmx__', '__fmy__', '__tox__', '__toy__'],
                  how='left')
            .with_columns(
                pl.when(pl.col('__cpx__').is_null()).then(pl.col(_xo0_))
                  .otherwise(pl.col(_fm_sx_) + (pl.col('__cpx__') - pl.col(_fm_sx_)) * (2.0 / 3.0)).alias(_xo0_),
                pl.when(pl.col('__cpy__').is_null()).then(pl.col(_yo0_))
                  .otherwise(pl.col(_fm_sy_) + (pl.col('__cpy__') - pl.col(_fm_sy_)) * (2.0 / 3.0)).alias(_yo0_),
                pl.when(pl.col('__cpx__').is_null()).then(pl.col(_xo1_))
                  .otherwise(pl.col(_to_sx_) + (pl.col('__cpx__') - pl.col(_to_sx_)) * (2.0 / 3.0)).alias(_xo1_),
                pl.when(pl.col('__cpy__').is_null()).then(pl.col(_yo1_))
                  .otherwise(pl.col(_to_sy_) + (pl.col('__cpy__') - pl.col(_to_sy_)) * (2.0 / 3.0)).alias(_yo1_),
            )
            .drop(['__cpx__', '__cpy__'])
        )

    # -------------------------------------------------------------------------
    # Off-canvas culling (PLANNING.md S2)
    #
    # An element whose bounding box misses the canvas entirely costs bytes and draws
    # nothing, and under zoom that is most of the render -- the S2 table measured ~50% of
    # the elements wholly outside the viewport at 10,000x, and those are the elements
    # carrying the file's widest tokens.  This is the half of "too many digits" that no
    # rounder can reach: magnitude grows with zoom while a fractional-digit rounder's
    # saving shrinks (10.0% at 1x, 1.2% at 10,000x).  Dropping the element removes the
    # token instead of shortening it.
    #
    # Only *wholly* outside is rejected.  An element that straddles the boundary is kept
    # whole; trimming it to the viewport rect is a separate item (S3) and has to be a real
    # clip, never a per-coordinate clamp -- clamping an endpoint changes the line's slope
    # and so moves the part that is still visible.
    #
    # This filters emission only.  df, df_link and df_node keep every row, so recordsAt(),
    # entitiesAtPoint(), overlappingEntities() and __moveSelectedEntities__() -- all of
    # which hit-test the __sx__/__sy__ screen columns rather than the emitted string --
    # still see off-canvas nodes and edges.  The cull is invisible to them by construction.
    #
    # Bounds are conservative.  A cubic lies inside the convex hull of its control points,
    # so the endpoints plus the two control points bound the drawn curve; strokes,
    # arrowheads, node radii, the cloud glyph's box and a label's measured ink are added
    # as padding.  Anything that survives the box was going to be visible.
    # -------------------------------------------------------------------------
    def __onCanvasExpr__(self, xs: list, ys: list, pad: float | pl.Expr = 0.0, pad_y: float | None = None) -> pl.Expr:
        _w_, _h_ = self.wxh
        def _f64_(c: str | pl.Expr) -> pl.Expr: return (pl.col(c) if isinstance(c, str) else c).cast(pl.Float64)
        # A pad may be an expression (a 'vary' radius or stroke width).  Degrade an absent
        # one to zero rather than letting it decide the test: a null/NaN pad would make
        # every comparison false and cull the whole layer, which is a far worse failure
        # than a box that is one stroke width too tight.
        def _f_pad_(v: float | pl.Expr) -> pl.Expr:
            return ((v if isinstance(v, pl.Expr) else pl.lit(float(v)))
                    .cast(pl.Float64).fill_null(0.0).fill_nan(0.0))
        _px_  = _f_pad_(pad)
        _py_  = _px_ if pad_y is None else _f_pad_(pad_y)
        _xs_, _ys_ = [_f64_(c) for c in xs], [_f64_(c) for c in ys]
        return (((pl.max_horizontal(*_xs_) + _px_) >= 0.0) &
                ((pl.min_horizontal(*_xs_) - _px_) <= float(_w_)) &
                ((pl.max_horizontal(*_ys_) + _py_) >= 0.0) &
                ((pl.min_horizontal(*_ys_) - _py_) <= float(_h_)))

    # __onCanvas__() - the scalar form of the same test, for the two label emitters, which
    # already run a Python row loop (a label's extent depends on its cropped string, so it
    # is not known until the loop has one).
    def __onCanvas__(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        _w_, _h_ = self.wxh
        return not (x1 < 0.0 or x0 > float(_w_) or y1 < 0.0 or y0 > float(_h_))

    #
    # __renderLinks__()
    # - uses Polars group_by + concat_str to build SVG strings without Python row loops
    #
    def __renderLinks__(self) -> None:
        # __init__ gates the render stage on `self.df is not None`, so this cannot
        # fire; the guard is what lets a checker see it.  Same idiom as the other
        # components.  PLANNING.md T7.
        if self.df is None: return
        _node_size_lu_ = {'small': 1, 'nil': 0.2, 'medium': 3, 'large': 5}
        _sz_           = _node_size_lu_.get(self.link_size, 1.0)
        if isinstance(self.link_size, (int, float)): _sz_ = float(self.link_size)

        _data_co_ = self.p2s.colorTyped('data', 'default')
        _lc_agg_  = self.__colorAggExprs__(self._link_color_mode_, 'lc')

        _lk_sw_attr_      = '' if self.link_size == 'vary' else f' stroke-width="{_sz_}"'
        _link_group_open_ = f'<g fill="none"{_lk_sw_attr_} opacity="{self.link_opacity}">'

        # Per-relationship SVG fragments, deduped+sorted natively after the loop.
        # A Python set()/sorted() over hundreds of thousands of edge strings costs
        # more than the Polars pipeline that produced them; unique().sort() is the
        # same result (UTF-8 byte order == code-point order) at ~2.5x.
        _all_svg_: list = []
        self.df_link = None
        # Link labels (populated by __renderLinkLabels__ from pass 2; _seen_ dedupes
        # identical labels drawn by more than one relationship)
        self._link_label_svg_, self._link_label_defs_ = [], []
        self._link_label_info_, self._link_label_seen_ = [], set()

        # Pass 1: per-relationship aggregation + link color resolution
        _rel_tables_ = []
        for i in range(len(self.relationships)):
            _fm_sx_, _fm_sy_ = f'__rel{i}_fm_sx__', f'__rel{i}_fm_sy__'
            _to_sx_, _to_sy_ = f'__rel{i}_to_sx__', f'__rel{i}_to_sy__'
            _gb_       = [_fm_sx_, _fm_sy_, _to_sx_, _to_sy_]
            _df_link_  = self.df.group_by(_gb_).agg(self.__countAggExpr__(), *_lc_agg_,
                                                    *self.__linkLabelAggExprs__(i))
            _rel_tables_.append(self.__applyColorToDF__(_df_link_, self._link_color_mode_, 'lc', _data_co_))

        # flowmap: the force layout couples every flow, so it runs once over the
        # combined flow set of all relationships (Jenny et al. 2017).  Stored on self
        # so __renderTimingMarks__ can reuse the same control points.
        self._flowmap_cp_ = self.__flowmapControlPoints__(_rel_tables_) if self.link_shape == 'flowmap' else None
        # One 'vary' scale for every relationship, read again by gpuDisplayList()
        _link_scale_ = self.__linkCountScale__(_rel_tables_)
        self._link_count_scale_ = _link_scale_

        # Pass 2: shape-specific geometry + SVG string assembly
        for i, _rel_ in enumerate(self.relationships):
            _fm_sx_, _fm_sy_ = f'__rel{i}_fm_sx__', f'__rel{i}_fm_sy__'
            _to_sx_, _to_sy_ = f'__rel{i}_to_sx__', f'__rel{i}_to_sy__'
            _df_link_        = _rel_tables_[i]

            if self.link_shape in ('curve', 'flowmap'):
                _xo0_, _yo0_ = f'__xo0{i}__', f'__yo0{i}__'
                _xo1_, _yo1_ = f'__xo1{i}__', f'__yo1{i}__'

            if   self.link_shape == 'curve':   _df_link_ = self.__curveControlPointColumns__(_df_link_, i)
            elif self.link_shape == 'flowmap': _df_link_ = self.__flowmapControlPointColumns__(_df_link_, i)

            # PLANNING.md S1: round where the number becomes a string, never on the finished
            # SVG -- a string pass cannot tell a coordinate from a label that merely looks
            # like one (PLANNING.md S4).  Rounding is applied to the *emitted* expression only -- the
            # underlying control-point / stroke-width columns keep full precision for
            # __arrowColumns__, __renderLinkLabels__ and the GPU display list, so the
            # numeric mirror those paths verify against is unchanged.
            def _r2_(c: str) -> pl.Expr: return pl.col(c).round(2)

            if self.link_size == 'vary':
                _stroke_w_    = self.__varySizeExpr__(self.link_size_range, _link_scale_[1])
                _sw_attr_ops_ = [pl.lit('" stroke-width="'), _stroke_w_.round(2)]
            else:
                _stroke_w_    = pl.lit(float(_sz_))
                _sw_attr_ops_ = []   # fixed width comes from the group attribute

            if self.link_shape in ('curve', 'flowmap'):
                # The endpoints are already Int32 (__calculateScreenCoordinates__); the
                # interpolated control points were the only unrounded floats in the path,
                # emitting 13-16 fractional digits against whole-pixel endpoints.
                _str_ops_ = [
                    pl.lit('<path d="M '), pl.col(_fm_sx_), pl.lit(' '), pl.col(_fm_sy_),
                    pl.lit(' C '), _r2_(_xo0_), pl.lit(' '), _r2_(_yo0_),
                    pl.lit(' '), _r2_(_xo1_), pl.lit(' '), _r2_(_yo1_), pl.lit(' '),
                    pl.col(_to_sx_), pl.lit(' '), pl.col(_to_sy_),
                    pl.lit('" stroke="'), pl.col('__lc_hex__'),
                    *_sw_attr_ops_,
                    pl.lit('" />'),
                ]
            else:  # 'line'
                _str_ops_ = [
                    pl.lit('<line x1="'), pl.col(_fm_sx_), pl.lit('" y1="'), pl.col(_fm_sy_),
                    pl.lit('" x2="'),    pl.col(_to_sx_), pl.lit('" y2="'), pl.col(_to_sy_),
                    pl.lit('" stroke="'), pl.col('__lc_hex__'),
                    *_sw_attr_ops_,
                    pl.lit('" />'),
                ]

            _link_expr_ = pl.concat_str(_str_ops_)
            if self.link_arrows and self.link_size is not None:
                _df_link_   = self.__arrowColumns__(_df_link_, i, _stroke_w_)
                _link_expr_ = _link_expr_ + self.__arrowSVGExpr__(i)

            _link_col_ = '__link_svg__'
            _df_link_  = _df_link_.with_columns(_link_expr_.alias(_link_col_))

            # Edge labels come off the same aggregated table (same grouping, color and
            # stroke width as the edge), then the label-only columns are dropped so the
            # retained df_link stays what the interactive/GPU paths expect.
            if self.__linkLabelsActive__(i):
                self.__renderLinkLabels__(_df_link_, i, _stroke_w_)
                _df_link_ = _df_link_.drop(self._LINK_LABEL_AGG_COLS_)

            self.df_link = _df_link_ if self.df_link is None else pl.concat([self.df_link, _df_link_], how='diagonal')

            if self.link_size is not None:
                # PLANNING.md S2: reject links that miss the canvas entirely.  The cull is
                # applied to the emitted set, not to df_link -- the retained table still
                # feeds the GPU display list and the interactive hit-tests.
                _cull_x_, _cull_y_ = [_fm_sx_, _to_sx_], [_fm_sy_, _to_sy_]
                if self.link_shape in ('curve', 'flowmap'):
                    _cull_x_ += [_xo0_, _xo1_]      # convex hull of the control polygon
                    _cull_y_ += [_yo0_, _yo1_]      # bounds the drawn cubic
                if f'__arr{i}_tx__' in _df_link_.columns:
                    _cull_x_ += [f'__arr{i}_tx__', f'__arr{i}_lx__', f'__arr{i}_rx__']
                    _cull_y_ += [f'__arr{i}_ty__', f'__arr{i}_ly__', f'__arr{i}_ry__']
                _visible_ = _df_link_.filter(
                    self.__onCanvasExpr__(_cull_x_, _cull_y_, pad=_stroke_w_ / 2.0)
                )
                _all_svg_.append(_visible_.drop_nulls(subset=[_link_col_])[_link_col_])

        _sorted_links_        = (pl.concat(_all_svg_).unique().sort().to_list()
                                 if _all_svg_ else [])
        self._link_svg_list_  = ([_link_group_open_] + _sorted_links_ + ['</g>']
                                  if _sorted_links_ else [])

    #
    # __timeNumericExpr__() - a monotonic Int64 expression for the resolved time field,
    # used to normalize timestamps to [0,1].  Raw datetimes/dates cast to their physical
    # integer; a linear granularity truncates first then casts; a periodic granularity is
    # already an integer bin.
    #
    def __timeNumericExpr__(self) -> pl.Expr:
        if self._time_enum_ is None:
            return pl.col(self._time_field_).cast(pl.Int64)
        return self.p2s.polarsOperationForEnum(self._time_field_, self._time_enum_).cast(pl.Int64)

    #
    # __renderTimingMarks__()
    # - short colored ticks along each edge (rtsvg rt_linknode_mixin.py:1537-1569 parity).
    #   Position along the edge and spectrum color both encode the record's timestamp
    #   normalized over the whole DataFrame; the side of the edge and a slight slant encode
    #   the direction of activity.  Built entirely with Polars expressions (the only Python
    #   loop is over relationships, not rows).  A per-edge decimation aggregation bins marks
    #   to ~1px of on-screen edge length so dense links (e.g. the full 2013 netflow set) draw
    #   at most one mark per pixel instead of one per event; the final unique() then collapses
    #   any exact-coordinate collisions across relationships.  No-op unless time= is set.
    #
    def __renderTimingMarks__(self) -> None:
        self._timing_mark_svg_list_  = []
        self._timing_mark_dl_table_  = None   # numeric mirror of the marks for gpuDisplayList()
        if self._time_field_ is None or self.df is None or len(self.df) == 0:
            return
        _tml_ = float(self.timing_marks_length)
        # Decimation bin width in pixels: marks closer than this along an edge merge.
        # Clamped to >= 1px -- sub-pixel bins are visually indistinguishable and would
        # re-inflate the very mark count this decimation exists to bound.
        _tms_ = max(float(self.timing_marks_spacing), 1.0)

        # Normalized time over the whole df (the "min/max timestamp position for the
        # rendered dataframe") + spectrum color, computed once for every record.
        _dfn_  = self.df.with_columns(self.__timeNumericExpr__().alias('__tm_num__'))
        _tmin_ = cast('float | None', _dfn_['__tm_num__'].min())
        _tmax_ = cast('float | None', _dfn_['__tm_num__'].max())
        if _tmin_ is None or _tmax_ is None:
            return
        _tmin_, _tmax_ = float(_tmin_), float(_tmax_)
        # __tm_num__ is Int64, so distinct times differ by >= 1 and tmax == tmin is the only
        # degenerate case (a single timestamp).  A relative 0.001 guard is useless here
        # because the epoch magnitude (~1e15) swamps it (0.001 falls below the f64 ULP), so
        # branch explicitly and place a lone timestamp mid-edge.
        if _tmax_ <= _tmin_:
            _r_expr_ = pl.lit(0.5)
        else:
            _r_expr_ = ((pl.col('__tm_num__').cast(pl.Float64) - _tmin_) / (_tmax_ - _tmin_)).clip(0.0, 1.0)
        # Color is resolved per surviving mark, after the decimation aggregation below (so a
        # collapsed mark is colored by its bin's representative time, not a raw record).
        _dfn_ = _dfn_.with_columns(_r_expr_.alias('__tm_r__'))

        def _r2_(c: str) -> pl.Expr: return pl.col(c).round(2)
        _all_marks_ = set()
        _dl_tables_ = []   # per-relationship numeric segments, concatenated after the loop
        for i, _rel_ in enumerate(self.relationships):
            _fm_name_, _to_name_ = _rel_[0], _rel_[1]
            _fm_sx_, _fm_sy_ = f'__rel{i}_fm_sx__', f'__rel{i}_fm_sy__'
            _to_sx_, _to_sy_ = f'__rel{i}_to_sx__', f'__rel{i}_to_sy__'

            # Keep the real screen-coord column names/dtype (Int32) so the shared
            # control-point helpers and the flowmap join (Int32 keys) work unchanged.
            _d_ = _dfn_.select(
                pl.col(_fm_name_).cast(pl.String).alias('__tm_fm__'),
                pl.col(_to_name_).cast(pl.String).alias('__tm_to__'),
                pl.col(_fm_sx_), pl.col(_fm_sy_), pl.col(_to_sx_), pl.col(_to_sy_),
                pl.col('__tm_r__'),
            ).drop_nulls(subset=[_fm_sx_, _fm_sy_, _to_sx_, _to_sy_, '__tm_r__'])
            if len(_d_) == 0:
                continue

            # Decimation phase (Polars group_by, so it scales to the full netflow-sized
            # frame): a tick is only distinguishable to ~1px along the edge, so binning by
            # pixel offset caps the mark count at the edge's on-screen length no matter how
            # many events share the link.  The bin is the pixel offset along the usable 0.8
            # span of the edge's screen chord divided by timing_marks_spacing (_tms_, >=1px)
            # then rounded; events landing in the same bin on the same directed edge collapse
            # to a single mark carrying the bin's mean normalized time.  So _tms_=1 keeps the
            # per-pixel cap (drops sub-pixel / sub-second detail, e.g. two events ms apart),
            # and a larger _tms_ renders marks proportionally sparser -- one per _tms_ pixels.
            _chord_px_ = ((pl.col(_to_sx_).cast(pl.Float64) - pl.col(_fm_sx_).cast(pl.Float64)) ** 2 +
                          (pl.col(_to_sy_).cast(pl.Float64) - pl.col(_fm_sy_).cast(pl.Float64)) ** 2).sqrt()
            _d_ = _d_.with_columns((pl.col('__tm_r__') * 0.8 * _chord_px_ / _tms_).round().cast(pl.Int32).alias('__tm_bin__'))
            _d_ = _d_.group_by([_fm_sx_, _fm_sy_, _to_sx_, _to_sy_, '__tm_bin__']).agg(
                pl.col('__tm_r__').mean().alias('__tm_r__'),
                pl.col('__tm_fm__').first().alias('__tm_fm__'),
                pl.col('__tm_to__').first().alias('__tm_to__'),
            ).with_columns(
                # spectrum color per surviving (decimated) mark, from its representative time
                self.p2s.colorSpectrumPolarsOperations('__tm_r__', '__tm_cr__', '__tm_cg__', '__tm_cb__')
            ).with_columns(
                self.p2s.hexColorFromRGBTriplesPolarsOperations('__tm_cr__', '__tm_cg__', '__tm_cb__').alias('__tm_hex__')
            )

            # side (+1 when the from-node sorts before the to-node) and the canonical
            # orientation flag (t=0 at the smaller node), so opposite directions land on
            # opposite sides of a shared line with opposite slant.
            _d_ = _d_.with_columns(
                (pl.col('__tm_fm__') < pl.col('__tm_to__')).alias('__tm_fmlt__'),
            ).with_columns(
                pl.when(pl.col('__tm_fmlt__')).then(pl.lit(1.0)).otherwise(pl.lit(-1.0)).alias('__tm_side__'),
                # canonical endpoints A (smaller node) -> B (larger node)
                pl.when(pl.col('__tm_fmlt__')).then(pl.col(_fm_sx_)).otherwise(pl.col(_to_sx_)).alias('__tm_ax__'),
                pl.when(pl.col('__tm_fmlt__')).then(pl.col(_fm_sy_)).otherwise(pl.col(_to_sy_)).alias('__tm_ay__'),
                pl.when(pl.col('__tm_fmlt__')).then(pl.col(_to_sx_)).otherwise(pl.col(_fm_sx_)).alias('__tm_bx__'),
                pl.when(pl.col('__tm_fmlt__')).then(pl.col(_to_sy_)).otherwise(pl.col(_fm_sy_)).alias('__tm_by__'),
                # position along the edge: reserve 10% at each end (avoids the node glyphs)
                (0.1 + 0.8 * pl.col('__tm_r__')).alias('__tm_t__'),
            )

            # Canonical cubic control points P1,P2.  Line: collinear points reduce the
            # cubic to the straight segment.  Curve/flowmap: the edge's own drawn control
            # points, swapped when fm>to so the same curve is traversed smaller->larger.
            if self.link_shape == 'line':
                _d_ = _d_.with_columns(
                    (pl.col('__tm_ax__') + (pl.col('__tm_bx__') - pl.col('__tm_ax__')) / 3.0).alias('__tm_p1x__'),
                    (pl.col('__tm_ay__') + (pl.col('__tm_by__') - pl.col('__tm_ay__')) / 3.0).alias('__tm_p1y__'),
                    (pl.col('__tm_ax__') + (pl.col('__tm_bx__') - pl.col('__tm_ax__')) * 2.0 / 3.0).alias('__tm_p2x__'),
                    (pl.col('__tm_ay__') + (pl.col('__tm_by__') - pl.col('__tm_ay__')) * 2.0 / 3.0).alias('__tm_p2y__'),
                )
            else:
                _d_ = (self.__curveControlPointColumns__(_d_, i) if self.link_shape == 'curve'
                       else self.__flowmapControlPointColumns__(_d_, i))
                _xo0_, _yo0_ = f'__xo0{i}__', f'__yo0{i}__'
                _xo1_, _yo1_ = f'__xo1{i}__', f'__yo1{i}__'
                _d_ = _d_.with_columns(
                    pl.when(pl.col('__tm_fmlt__')).then(pl.col(_xo0_)).otherwise(pl.col(_xo1_)).alias('__tm_p1x__'),
                    pl.when(pl.col('__tm_fmlt__')).then(pl.col(_yo0_)).otherwise(pl.col(_yo1_)).alias('__tm_p1y__'),
                    pl.when(pl.col('__tm_fmlt__')).then(pl.col(_xo1_)).otherwise(pl.col(_xo0_)).alias('__tm_p2x__'),
                    pl.when(pl.col('__tm_fmlt__')).then(pl.col(_yo1_)).otherwise(pl.col(_yo0_)).alias('__tm_p2y__'),
                )

            # Evaluate the cubic B(t) at t (mark base) and t+0.01 (tangent sample).
            def _bez_(_a_: str, _c1_: str, _c2_: str, _b_: str, _t_: pl.Expr) -> pl.Expr:
                _mt_ = (1.0 - _t_)
                return (_mt_**3 * pl.col(_a_) + 3.0 * _mt_**2 * _t_ * pl.col(_c1_)
                        + 3.0 * _mt_ * _t_**2 * pl.col(_c2_) + _t_**3 * pl.col(_b_))
            _t_  = pl.col('__tm_t__')
            _t2_ = pl.col('__tm_t__') + 0.01
            _d_  = _d_.with_columns(
                _bez_('__tm_ax__', '__tm_p1x__', '__tm_p2x__', '__tm_bx__', _t_ ).alias('__tm_px__'),
                _bez_('__tm_ay__', '__tm_p1y__', '__tm_p2y__', '__tm_by__', _t_ ).alias('__tm_py__'),
                _bez_('__tm_ax__', '__tm_p1x__', '__tm_p2x__', '__tm_bx__', _t2_).alias('__tm_qx__'),
                _bez_('__tm_ay__', '__tm_p1y__', '__tm_p2y__', '__tm_by__', _t2_).alias('__tm_qy__'),
            ).with_columns(
                (pl.col('__tm_qx__') - pl.col('__tm_px__')).alias('__tm_dx__'),
                (pl.col('__tm_qy__') - pl.col('__tm_py__')).alias('__tm_dy__'),
            ).with_columns(
                ((pl.col('__tm_dx__')**2 + pl.col('__tm_dy__')**2).sqrt()).alias('__tm_len__'),
            ).with_columns(
                pl.when(pl.col('__tm_len__') < 0.001).then(pl.lit(1.0)).otherwise(pl.col('__tm_len__')).alias('__tm_len__'),
            ).with_columns(
                (pl.col('__tm_dx__') / pl.col('__tm_len__')).alias('__tm_udx__'),
                (pl.col('__tm_dy__') / pl.col('__tm_len__')).alias('__tm_udy__'),
            ).with_columns(
                # tick end: side*( tml*perp - (tml/2)*tangent ); perp = (udy, -udx)
                (pl.col('__tm_px__') - pl.col('__tm_side__') * pl.col('__tm_udx__') * _tml_ / 2.0
                                     + pl.col('__tm_side__') * pl.col('__tm_udy__') * _tml_).alias('__tm_xe__'),
                (pl.col('__tm_py__') - pl.col('__tm_side__') * pl.col('__tm_udy__') * _tml_ / 2.0
                                     - pl.col('__tm_side__') * pl.col('__tm_udx__') * _tml_).alias('__tm_ye__'),
            ).with_columns(
                pl.concat_str([
                    pl.lit('<line x1="'), _r2_('__tm_px__'), pl.lit('" y1="'), _r2_('__tm_py__'),
                    pl.lit('" x2="'),     _r2_('__tm_xe__'), pl.lit('" y2="'), _r2_('__tm_ye__'),
                    pl.lit('" stroke="'), pl.col('__tm_hex__'), pl.lit('" stroke-width="1.5" />'),
                ]).alias('__tm_svg__')
            )
            _d_ = _d_.drop_nulls(subset=['__tm_svg__'])
            # PLANNING.md S2: a mark riding an edge that runs off-canvas is off-canvas too.
            # Filtered here, ahead of both consumers, so the GPU mirror below stays exactly
            # the segments the SVG strings encode.
            _d_ = _d_.filter(self.__onCanvasExpr__(['__tm_px__', '__tm_xe__'],
                                                   ['__tm_py__', '__tm_ye__'], pad=0.75))
            _all_marks_ |= set(_d_['__tm_svg__'].unique())
            # Numeric mirror for the GPU path: the same segments the SVG strings encode.
            # Coordinates are rounded exactly as the strings are and the hex rides along as
            # the color half of the dedup key, so the round-then-unique below collapses the
            # same marks the SVG set() does.  The spectrum floats are kept as-is (a hex
            # round-trip would only re-quantize what they already produced).
            _dl_tables_.append(_d_.select(
                _r2_('__tm_px__').alias('__tm_x0__'), _r2_('__tm_py__').alias('__tm_y0__'),
                _r2_('__tm_xe__').alias('__tm_x1__'), _r2_('__tm_ye__').alias('__tm_y1__'),
                pl.col('__tm_cr__'), pl.col('__tm_cg__'), pl.col('__tm_cb__'), pl.col('__tm_hex__'),
            ))

        _sorted_ = sorted(_all_marks_)
        self._timing_mark_svg_list_ = (['<g fill="none">'] + _sorted_ + ['</g>']) if _sorted_ else []
        if _dl_tables_:
            _tm_dl_ = pl.concat(_dl_tables_).unique(
                subset=['__tm_x0__', '__tm_y0__', '__tm_x1__', '__tm_y1__', '__tm_hex__'],
                maintain_order=True,
            )
            self._timing_mark_dl_table_ = _tm_dl_ if len(_tm_dl_) > 0 else None

    #
    # __renderNodes__()
    # - build a node DataFrame from all relationship endpoints via pl.concat
    # - group by screen coordinates and assemble SVG strings without Python row loops
    #
    def __renderNodes__(self) -> None:
        # __init__ gates the render stage on `self.df is not None`, so this cannot
        # fire; the guard is what lets a checker see it.  Same idiom as the other
        # components.  PLANNING.md T7.
        if self.df is None: return
        _node_size_lu_ = {'small': 3, 'medium': 5, 'large': 7, 'nil': 0.5}

        # Build node DataFrame by concat of fm/to columns for each relationship
        _nc_extra_ = ([] if '__nc_cat__' not in self.df.columns else [pl.col('__nc_cat__')])
        _nc_stat_f_ = self._node_color_mode_.get('field') \
            if self._node_color_mode_['kind'] in ('stat_magnitude', 'stat_stretched',
                                                   'cset_magnitude', 'cset_stretched') else None
        if _nc_stat_f_ and _nc_stat_f_ in self.df.columns:
            _nc_extra_.append(pl.col(_nc_stat_f_))
        _nc_cat_f_ = self._node_color_mode_.get('field') \
            if self._node_color_mode_['kind'] in ('categorical', 'cset') else None
        if _nc_cat_f_ and _nc_cat_f_ in self.df.columns:
            _nc_extra_.append(pl.col(_nc_cat_f_))
        _existing_extra_names_ = ({_nc_stat_f_} if _nc_stat_f_ else set()) | \
                                 ({_nc_cat_f_} if _nc_cat_f_ else set()) | \
                                 ({'__nc_cat__'} if '__nc_cat__' in self.df.columns else set())
        if self.node_size == 'vary':
            for _cf_ in self.__countFields__():
                if _cf_ in self.df.columns and _cf_ not in _existing_extra_names_:
                    _nc_extra_.append(pl.col(_cf_))
        _dfs_ = []
        for i, _rel_ in enumerate(self.relationships):
            for j in range(2):
                _sxfld_ = f'__rel{i}_{"fm" if j == 0 else "to"}_sx__'
                _syfld_ = f'__rel{i}_{"fm" if j == 0 else "to"}_sy__'
                _nmfld_ = _rel_[j]
                _dfs_.append(
                    self.df.select(
                        pl.col(_sxfld_).alias('__sx__'),
                        pl.col(_syfld_).alias('__sy__'),
                        pl.col(_nmfld_).cast(pl.String).alias('__nm__'),
                        *_nc_extra_,
                    ).drop_nulls(subset=['__sx__', '__sy__', '__nm__'])
                )
        _df_node_ = pl.concat(_dfs_, how='diagonal')

        # For categorical node color: derive __nc_cat__ from either the field values or node name.
        if self._node_color_mode_['kind'] == 'categorical':
            _cat_field_ = self._node_color_mode_.get('field')
            if _cat_field_:
                # Field-based: colorize the field value. Nodes with one unique value get that
                # value's hash color; nodes with mixed values get background (n_unique > 1).
                _df_node_ = _df_node_.with_columns(
                    self.p2s.colorizeColumnPolarsOperations(_cat_field_).alias('__nc_cat__')
                )
            else:
                # COLOR_BY_NODE_NAME: colorize by node name so each node always gets its own color.
                _df_node_ = _df_node_.with_columns(
                    self.p2s.colorizeColumnPolarsOperations('__nm__').alias('__nc_cat__')
                )
        elif self._node_color_mode_['kind'] == 'cset':
            _cat_field_ = self._node_color_mode_.get('field')
            if _cat_field_:
                # Cast to String so colorization uses the string representation, matching histop.
                _df_node_ = _df_node_.with_columns(
                    pl.col(_cat_field_).cast(pl.String).alias('__nc_cat__')
                )

        # Group by screen coords: count, unique names, color aggregation
        _nc_agg_ = self.__colorAggExprs__(self._node_color_mode_, 'nc')
        _bg_co_  = self.p2s.colorTyped('background', 'default')
        # See the note in gpuDisplayList(): node outlines ride the palette's ink.
        _node_stroke_ = self.p2s.colorTyped('label', 'defaultfg')
        _df_node_ = (
            _df_node_.group_by(['__sx__', '__sy__'])
                     .agg(
                         self.__countAggExpr__() if self.node_size == 'vary' else (pl.len() / 2.0).alias('__count__'),
                         pl.col('__nm__').unique(),
                         *_nc_agg_,
                     )
                     .with_columns(
                         pl.col('__nm__').list.len().alias('__nodes__'),
                         pl.col('__nm__').list.get(0).alias('__first__'),
                     )
        )
        # When the links carry a colour scale of their own, the scale -- the legend's domain,
        # smallp's shared SM_COLOR range -- stays theirs (PLANNING.md §5 C-linkp-two-scales).
        _df_node_ = self.__applyColorToDF__(_df_node_, self._node_color_mode_, 'nc', _bg_co_,
                                            owns_scale=self._link_color_mode_['kind'] not in self._SCALE_KINDS_)

        # Node dict override: apply per-node-name hex colors after grouping (keyed on __first__)
        if isinstance(self.node_color, dict):
            _filled_ = {str(k): (v if isinstance(v, self.p2s.HexColorString) else self.p2s.color(v))
                        for k, v in self.node_color.items()}
            _df_node_ = _df_node_.with_columns(
                pl.col('__first__').replace_strict(_filled_, default=_bg_co_).alias('__nc_hex__')
            )

        # Build node SVG strings
        _svg_strs_ = []
        # Does this render emit <use href="#cloud">?  Decided here, every render: collapsing
        # is a group_by on *screen* coordinates, so the same graph collapses at one zoom and
        # not at another.  __renderSVG__ reads this to size the <defs> block (PLANNING.md S5).
        # Only the node_size branch below emits clouds -- 'vary' draws every node as a circle.
        self._has_cloud_ = False
        if self.node_size is None:
            pass
        elif self.node_size == 'vary':
            self.__warnNegativeVaryCounts__(_df_node_['__count__'], 'node')
            _sh_ = self._shared_vary_max_
            _nc_max_ = float(_sh_[1]) if _sh_ is not None and _sh_[1] is not None \
                       else self.__countMinMax__(_df_node_['__count__'])[1]
            self._node_count_max_ = _nc_max_
            _df_node_ = _df_node_.with_columns(
                self.__varySizeExpr__(self.node_size_range, _nc_max_, area=True).alias('__sz__')
            )
            _str_op_ = [
                pl.lit('<circle cx="'), pl.col('__sx__'), pl.lit('" cy="'), pl.col('__sy__'),
                pl.lit('" r="'), pl.col('__sz__').round(1),
                pl.lit('" fill="'), pl.col('__nc_hex__'),
                pl.lit('" />'),
            ]
            _df_node_ = _df_node_.with_columns(pl.concat_str(_str_op_).alias('__node_svg__'))
            # PLANNING.md S2: emit only the circles the canvas can show.  df_node itself is
            # left whole -- recordsAt() and the GPU path read it.
            _vis_ = _df_node_.filter(
                self.__onCanvasExpr__(['__sx__'], ['__sy__'], pad=pl.col('__sz__') + 0.5)
            )
            _raw_svgs_ = sorted(_vis_.drop_nulls(subset=['__node_svg__'])['__node_svg__'].unique())
            _svg_strs_ = ([f'<g stroke="{_node_stroke_}" stroke-width="1" opacity="{self.node_opacity}">']
                          + _raw_svgs_ + ['</g>'] if _raw_svgs_ else [])
        else:
            # 'vary' is handled above; every other accepted name is in the
            # lookup, so this is a number at runtime.  An unrecognised name
            # would stay a str and fail on the comparison below.
            _sz_: Any = _node_size_lu_.get(self.node_size, self.node_size) if isinstance(self.node_size, str) else float(self.node_size)
            _sw_ = 1.0 if _sz_ > 3 else _sz_ / 2.0
            # Single nodes (not collapsed)
            _str_op_ = [
                pl.lit('<circle cx="'), pl.col('__sx__'), pl.lit('" cy="'), pl.col('__sy__'),
                pl.lit(f'" r="{_sz_}" fill="'), pl.col('__nc_hex__'),
                pl.lit('" />'),
            ]
            _df_singles_ = _df_node_.filter(
                (pl.col('__nodes__') == 1) &
                self.__onCanvasExpr__(['__sx__'], ['__sy__'], pad=_sz_ + _sw_ / 2.0)
            ).with_columns(
                pl.concat_str(_str_op_).alias('__node_svg__')
            )
            _singles_svgs_ = sorted(_df_singles_.drop_nulls(subset=['__node_svg__'])['__node_svg__'].unique())
            _svg_strs_ = ([f'<g stroke="{_node_stroke_}" stroke-width="{_sw_}" opacity="{self.node_opacity}">']
                          + _singles_svgs_ + ['</g>'] if _singles_svgs_ else [])
            # Collapsed nodes (multiple nodes at same pixel): render as cloud symbol
            _str_op_multi_ = [
                pl.lit(f'<use href="#cloud_{self._rand_id_}" x="'), pl.col('__sx__'),
                pl.lit('" y="'), pl.col('__sy__'),
                pl.lit('" fill="'), pl.col('__nc_hex__'),
                pl.lit('" />'),
            ]
            # The cloud glyph is drawn centered on the node: <use> translates a 100x50
            # viewport that the <g> re-centers, so its box is +/-50 x +/-25 (the ink inside
            # that box is only about 20x13, but the cull pads by the box).
            _df_multis_ = _df_node_.filter(
                (pl.col('__nodes__') > 1) &
                self.__onCanvasExpr__(['__sx__'], ['__sy__'], pad=50.0, pad_y=25.0)
            ).with_columns(
                pl.concat_str(_str_op_multi_).alias('__node_svg__')
            )
            _multis_svgs_ = sorted(_df_multis_.drop_nulls(subset=['__node_svg__'])['__node_svg__'].unique())
            if _multis_svgs_:
                self._has_cloud_ = True
                _svg_strs_.extend([f'<g stroke-width="0.5" opacity="{self.node_opacity}">']
                                   + _multis_svgs_ + ['</g>'])

        # Publish the finished table in one assignment.  It is built in a local because
        # other threads read df_node while a render is in flight: renderSVG runs on a worker
        # under _refreshViewOffloop_, and the browser harness reads it from the test thread.
        # Building it on self in stages exposed intermediate tables -- one with no
        # __first__ yet failed node_screen_xy() in production CI (PLANNING.md §5
        # C-linkp-df-node-partial).
        self.df_node = _df_node_

        # Labels (deferred to after main node SVG)
        self._node_label_svg_  = []
        self._node_label_info_ = []   # (sx, y0, lines) -- for the WebGPU glyph path
        self._node_label_fmt_  = []   # ([size per line], [fill per line]), parallel to _node_label_info_
        if self.draw_node_labels and len(_svg_strs_) > 0:
            _sz_for_label_ = _node_size_lu_.get(self.node_size, self.node_size) \
                if isinstance(self.node_size, str) else (float(self.node_size) if self.node_size is not None else 5)
            _df_labels_ = self.df_node.filter(pl.col('__nodes__') == 1)

            if self.label_only and len(self.label_only) > 0:
                # __first__ holds the STRINGIFIED node name, while label_only comes from
                # the controller's selection, which keeps the original ids -- ints on an
                # integer-id graph.  Comparing the two raises InvalidOperationError
                # ("'is_in' cannot check for List(Int64) values in String data") and kills
                # the render, so stringify to match, as __renderNodes__ already does for
                # node_labels two lines below and as nodesWithColor()/entity lookups do.
                _df_labels_ = _df_labels_.filter(
                    pl.col('__first__').is_in([str(_e_) for _e_ in self.label_only]))

            _by_name_ = (self._labelLinesFor_(_df_labels_['__first__'].to_list())
                         if self._label_lines_ is not None else None)
            if _by_name_ is not None:
                _df_labels_ = _df_labels_.with_columns(pl.col('__first__').alias('__label__'))
            elif self.node_labels is not None and len(self.node_labels) > 0:
                _label_map_ = {str(k): str(v) for k, v in self.node_labels.items()}
                _df_labels_ = _df_labels_.with_columns(
                    pl.col('__first__').replace_strict(_label_map_, default=None).alias('__label__')
                ).filter(pl.col('__label__').is_not_null())
            else:
                _df_labels_ = _df_labels_.with_columns(pl.col('__first__').alias('__label__'))

            # A null_nodes= partner is named with the non-printable NULL_NODE_PREFIX, so it
            # is shown as '(null)' -- the same internal-key/display split MULTI_FIELD_SEP
            # has. A name renamed by node_labels= no longer carries the prefix and so keeps
            # whatever the caller mapped it to.
            _df_labels_ = _df_labels_.with_columns(
                pl.when(pl.col('__label__').str.starts_with(self.p2s.NULL_NODE_PREFIX))
                  .then(pl.lit(self.p2s.nullNodeDisplay(self.p2s.NULL_NODE_PREFIX)))
                  .otherwise(pl.col('__label__')).alias('__label__')
            )
            if '__sz__' not in _df_labels_.columns:
                _df_labels_ = _df_labels_.with_columns(pl.lit(float(_sz_for_label_)).alias('__sz__'))
            # p2s_text_mixin.svgEscape(), applied per line at the moment each one is
            # interpolated into markup and not one step earlier.  __label__ is still exactly
            # what the caller passed, because everything between here and there cuts or
            # measures it by count: _wrap_label_() breaks at label_line_width *characters*
            # and the ellipsis path slices the last line, so an entity in the string would
            # be split down the middle -- '&amp;' across two <tspan>s is not well-formed XML
            # -- and textLength() below would charge five characters for a '&' that draws as
            # one.  Escape last; see that function's header.
            _E_ = self.p2s.svgEscape
            _lbl_set_ = set()
            for _sx_, _sy_, _sz_, _label_, _first_ in _df_labels_.select('__sx__', '__sy__', '__sz__', '__label__', '__first__').iter_rows():
                if not _label_:
                    continue
                _sizes_: list = []
                _fills_: list = []
                if _by_name_ is not None:
                    # An element is one row cut to the width, or with wrap=True wrapped into at
                    # most label_max_lines rows of its own.
                    _lines_, _sizes_, _fills_ = self._expandRows_(_by_name_.get(_first_, []), self.label_max_lines)
                else:
                    _lines_ = self._wrap_label_(_label_, self.label_line_width, self.label_max_lines, self.label_ellipsis)
                    _sizes_ = [float(self.txt_h)] * len(_lines_)
                    _fills_ = [None] * len(_lines_)
                if not _lines_:
                    continue
                _y0_ = _sy_ + _sz_ + _sizes_[0]
                # PLANNING.md S2: measure the wrapped label's own ink box (text-anchor is
                # middle, so it straddles __sx__; the first line rises one size above the
                # baseline and each further line drops one size below).  Culled here rather
                # than on the string, so the SVG and the GPU list drop the same labels -- and
                # measured on the unescaped line, which is what actually gets drawn.
                _hw_ = max(self.p2s.textLength(_l_, _s_) for _l_, _s_ in zip(_lines_, _sizes_)) / 2.0
                if not self.__onCanvas__(_sx_ - _hw_, _y0_ - _sizes_[0],
                                         _sx_ + _hw_, _y0_ + sum(_sizes_)):
                    continue
                self._node_label_info_.append((_sx_, _y0_, _lines_))
                self._node_label_fmt_.append((_sizes_, _fills_))
                # size and fill are written only where they differ from the text's own, so a
                # label with no options is the markup it always was.
                def _attrs_(_i_: int) -> str:
                    return (f' font-size="{_sizes_[_i_]:g}px"' if _sizes_[_i_] != self.txt_h else '') + \
                           (f' fill="{_fills_[_i_]}"' if _fills_[_i_] else '')
                if len(_lines_) == 1:
                    _lbl_set_.add(
                        f'<text x="{_sx_}" y="{_y0_}" font-size="{_sizes_[0]:g}px" text-anchor="middle"'
                        f'{(" fill=" + chr(34) + _fills_[0] + chr(34)) if _fills_[0] else ""}>{_E_(_lines_[0])}</text>'
                    )
                else:
                    _spans_ = [f'<tspan x="{_sx_}" dy="0"{_attrs_(0)}>{_E_(_lines_[0])}</tspan>']
                    for _i_ in range(1, len(_lines_)):
                        _spans_.append(f'<tspan x="{_sx_}" dy="{_sizes_[_i_]:g}"{_attrs_(_i_)}>{_E_(_lines_[_i_])}</tspan>')
                    _lbl_set_.add(
                        f'<text x="{_sx_}" y="{_y0_}" font-size="{self.txt_h}px" text-anchor="middle">{"".join(_spans_)}</text>'
                    )
            self._node_label_svg_ = sorted(_lbl_set_)

        self._node_svg_list_ = _svg_strs_

        # Track final node colors for interactive queries (nodeColor, nodesWithColor)
        self.color_nodes_final = {}
        for _nm_list_, _hex_ in self.df_node.select('__nm__', '__nc_hex__').iter_rows():
            for _node_ in _nm_list_:
                self.color_nodes_final[_node_] = _hex_


    #
    # __renderConvexHull__() - render convex hull annotations
    #
    def __renderConvexHull__(self) -> str:
        self._dl_hull_ = _dl_ = DisplayList(self.wxh[0], self.wxh[1],
                                            bg=self.p2s.colorTyped('background', 'default'))
        if not self.convex_hull_lu: return ''
        _svg_ = []
        _pt_lu_ = {}

        _first_value_ = next(iter(self.convex_hull_lu.values()))

        if isinstance(_first_value_, (list, set)):
            for hull_name, node_list in self.convex_hull_lu.items():
                _pts_ = {}
                for _node_ in node_list:
                    if _node_ in self.pos:
                        _pts_[_node_] = (self.xT(self.pos[_node_][0]), self.yT(self.pos[_node_][1]))
                if _pts_: _pt_lu_[hull_name] = _pts_
        else:
            # regex pattern → hull name
            import re as _re_
            for _node_ in self.all_nodes:
                _x_ = self.xT(self.pos[_node_][0]) if _node_ in self.pos else None
                _y_ = self.yT(self.pos[_node_][1]) if _node_ in self.pos else None
                if _x_ is None: continue
                for _pattern_, _hull_name_ in self.convex_hull_lu.items():
                    if _re_.match(_pattern_, str(_node_)):
                        if _hull_name_ not in _pt_lu_: _pt_lu_[_hull_name_] = {}
                        _pt_lu_[_hull_name_][_node_] = (_x_, _y_)

        for hull_name, _pts_ in _pt_lu_.items():
            _color_ = self.p2s.color(hull_name)
            _pts_list_ = list(_pts_.values())
            if len(_pts_list_) == 1:
                _x_, _y_ = _pts_list_[0]
                _svg_.append(f'<circle cx="{_x_}" cy="{_y_}" r="8" fill="{_color_}" fill-opacity="{self.convex_hull_opacity}" />')
                _dl_.circle(_x_, _y_, 8, _color_, opacity=self.convex_hull_opacity)
            elif len(_pts_list_) == 2:
                _x0_, _y0_ = _pts_list_[0]
                _x1_, _y1_ = _pts_list_[1]
                _svg_.append(f'<line x1="{_x0_}" y1="{_y0_}" x2="{_x1_}" y2="{_y1_}" stroke="{_color_}" stroke-width="8" stroke-opacity="{self.convex_hull_opacity}" />')
                _dl_.line(_x0_, _y0_, _x1_, _y1_, _color_, width=8, opacity=self.convex_hull_opacity)
            else:
                # Compute convex hull via gift wrapping
                _hull_pts_ = self._convexHull_(_pts_list_)
                _poly_pts_ = ' '.join(f'{x},{y}' for x, y in _hull_pts_)
                _svg_.append(f'<polygon points="{_poly_pts_}" fill="{_color_}" fill-opacity="{self.convex_hull_opacity}" stroke="none" />')
                _dl_.polygon(_hull_pts_, _color_, opacity=self.convex_hull_opacity)
                if self.convex_hull_stroke_width is not None:
                    _sw_ = self.convex_hull_stroke_width
                    _op_ = min(1.0, self.convex_hull_opacity + 0.2)
                    _svg_.append(f'<polygon points="{_poly_pts_}" fill="none" stroke="{_color_}" stroke-width="{_sw_}" stroke-opacity="{_op_}" />')
                    _closed_ = list(_hull_pts_) + [_hull_pts_[0]]
                    for _j_ in range(len(_closed_) - 1):
                        _dl_.line(_closed_[_j_][0], _closed_[_j_][1], _closed_[_j_+1][0], _closed_[_j_+1][1],
                                  _color_, width=_sw_, opacity=_op_)
            if self.convex_hull_labels:
                _cx_ = sum(p[0] for p in _pts_list_) / len(_pts_list_)
                _cy_ = sum(p[1] for p in _pts_list_) / len(_pts_list_)
                _svg_.append(_dl_.text(self.p2s, hull_name, _cx_, _cy_, txt_h=self.txt_h, anchor='middle'))
        return ''.join(_svg_)

    #
    # _convexHull_() - gift-wrapping convex hull for a list of (x, y) points
    #
    def _convexHull_(self, points: list) -> list:
        if len(points) <= 2: return points
        _pts_ = sorted(set(points))
        if len(_pts_) <= 2: return _pts_
        def _cross_(o: tuple, a: tuple, b: tuple) -> float: return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
        _lower_: list
        _upper_: list
        _lower_, _upper_ = [], []
        for p in _pts_:
            while len(_lower_) >= 2 and _cross_(_lower_[-2], _lower_[-1], p) <= 0: _lower_.pop()
            _lower_.append(p)
        for p in reversed(_pts_):
            while len(_upper_) >= 2 and _cross_(_upper_[-2], _upper_[-1], p) <= 0: _upper_.pop()
            _upper_.append(p)
        return _lower_[:-1] + _upper_[:-1]

    #
    # __shapelyToSVGPath__() - convert a Shapely geometry to an SVG path description string
    # - background= is the only feature that needs shapely, so the import is
    #   deferred here rather than paid by every linkp render.
    #
    def __shapelyToSVGPath__(self, shape: Any) -> str | None:
        try:
            from shapely.geometry import Polygon, MultiPolygon, LineString, MultiLineString, GeometryCollection
        except ImportError as _e_:
            raise ImportError(
                "background= shapes require the optional 'layouts' dependency (shapely). "
                "Install it with:\n"
                "    pip install polars2svg[layouts]"
            ) from _e_
        if isinstance(shape, MultiPolygon):
            _parts_ = [self.__shapelyToSVGPath__(subpoly) for subpoly in shape.geoms]
            return ' '.join(_p_ for _p_ in _parts_ if _p_ is not None)
        elif isinstance(shape, MultiLineString):
            _parts_ = [self.__shapelyToSVGPath__(subline) for subline in shape.geoms]
            return ' '.join(_p_ for _p_ in _parts_ if _p_ is not None)
        elif isinstance(shape, LineString):
            coords = shape.coords
            path_str = f'M {coords[0][0]} {coords[0][1]}'
            for i in range(1, len(coords)):
                path_str += f' L {coords[i][0]} {coords[i][1]}'
            return path_str
        elif isinstance(shape, Polygon):
            xx, yy = shape.exterior.coords.xy
            path_str = f'M {xx[0]} {yy[0]}'
            for i in range(1, len(xx)):
                path_str += f' L {xx[i]} {yy[i]}'
            for interior in shape.interiors:
                ix, iy = interior.coords.xy
                path_str += f' M {ix[0]} {iy[0]}'
                for i in range(1, len(ix)):
                    path_str += f' L {ix[i]} {iy[i]}'
            return path_str + ' Z'
        elif isinstance(shape, GeometryCollection):
            if len(shape.geoms) > 0:
                raise DataError('LinkP.__shapelyToSVGPath__() - non-empty GeometryCollection not supported')
            return None
        else:
            raise DataError(f'LinkP.__shapelyToSVGPath__() - unsupported type: {type(shape)}')

    # __renderBackground__() / __backgroundShapeToDL__() / __backgroundLabelToDL__()
    # live in P2SBackgroundMixin -- the three were duplicated here and in the other
    # coordinate-plane component, differing by one dead local.


    #
    # __renderSVG__()
    #
    def __renderSVG__(self, rand_id: int) -> None:
        self._gpu_payload_ = self._gpu_dl_ = None   # invalidate GPU state cached from a template
        if self.view_window_orig is None:
            self.view_window_orig = self.view_window
        self._render_invalid_ = False

        w, h = self.wxh
        _bg_co_     = self.p2s.colorTyped('background', 'default')
        _border_co_ = self.p2s.colorTyped('axis', 'inner')

        svg = [f'<svg x="0" y="0" width="{w}" height="{h}" font-family="{self.p2s.default_font}" xmlns="http://www.w3.org/2000/svg">']
        # Only collapsed nodes reference the cloud icon, so it is emitted only when this
        # render has one -- 657 bytes off every ordinary linkp.  __renderNodes__ decides
        # that per render (collapsing is a group_by on screen coordinates, so it follows
        # the zoom), which is why the flag is read here rather than resolved once in
        # __init__.  The definition itself lives beside CLOUD_ICON_UNIT in p2s_displaylist,
        # shared with spreadlinesp's two copies.
        # Scoped per render (cloud_<rand_id>) because the stroke is now the palette's
        # ink, which makes this definition render-dependent -- see cloudIconDef().
        _cloud_defs_ = (cloudIconDef(f'cloud_{rand_id}',
                                     stroke=self.p2s.colorTyped('label', 'defaultfg'))
                        if getattr(self, '_has_cloud_', True) else '')
        # invisible per-edge paths for the 'curve' shape's <textPath> link labels -- an
        # independent payload: <defs> stays for these alone, and is dropped only when both
        # are empty (svgToDisplayList()'s <defs> strip is a no-op when there is none).
        _label_defs_ = ''.join(getattr(self, '_link_label_defs_', []))
        if _cloud_defs_ or _label_defs_:
            svg.append('<defs>' + _cloud_defs_ + _label_defs_ + '</defs>')
        svg.append(f'<rect x="0" y="0" width="{w}" height="{h}" fill="{_bg_co_}" />')

        # Background shapes (behind hulls, links, and nodes)
        self.__renderBackground__()
        svg.append(self.svg_background)

        # Convex hulls (behind links and nodes)
        svg.append(self.__renderConvexHull__())

        # Links
        svg.extend(self._link_svg_list_)

        # Timing marks (above the edges, below the nodes)
        svg.extend(getattr(self, '_timing_mark_svg_list_', []))

        # Link labels (rtsvg parity: over the edges, under the nodes)
        svg.extend(getattr(self, '_link_label_svg_', []))

        # Nodes
        svg.extend(self._node_svg_list_)

        # Deferred: node labels on top
        svg.extend(self._node_label_svg_)

        # Legend (drawn into the strip reserved by __legendPrepare__); the colorbar
        # domain is finalized here -- __applyColorToDF__ has run by now
        self._dl_legend_ = None
        if getattr(self, 'legend_info', None) is not None and self._legend_region_ is not None:
            if self.legend_info.kind == 'colorbar':
                if self.color_stat_range_shared is not None and not getattr(self, '_legend_stretched_', False):
                    _vmin_, _vmax_ = self.color_stat_range_shared
                else:
                    _vmin_, _vmax_ = self._legend_stat_min_, self._legend_stat_max_
                self.p2s.legendInfoColorbarFinalize(self.legend_info, self.legend_spec, _vmin_, _vmax_)
            self._dl_legend_ = self.p2s.legendRenderDL(self.wxh, self._legend_region_, self.legend_spec,
                                                       self.legend_info, self.txt_h)
            svg.append(self._dl_legend_.svg())

        # Border
        if self.draw_border:
            svg.append(f'<rect x="0" y="0" width="{w-1}" height="{h-1}" fill="none" stroke="{_border_co_}" stroke-width="1" />')

        svg.append('</svg>')
        self.svg = ''.join(svg)

    #
    # renderSmallMultiples() - smallp integration
    # - each panel gets the same pos/relationships (graph layout) but a different data subset
    #
    def renderSmallMultiples(self, df_all: pl.DataFrame, df_lu: dict, all_key: str,
                             category_fields: list[str] | None = None) -> dict:
        # category_fields: smallp's category column(s); only xyp uses them (line_split_by=).
        _kwargs_: dict[str, Any] = {}

        # The template's computed view_window would otherwise be inherited by every sub-panel
        # and force all panels to share the same bounds. Reset it unless the user explicitly
        # set a view_window on the template (in which case they want it shared).
        if not self._view_window_user_set_:
            _kwargs_['view_window'] = None

        _needs_ref_ = (self.p2s.SM_X     in self.sm_shared or
                       self.p2s.SM_Y     in self.sm_shared or
                       self.p2s.SM_COUNT in self.sm_shared or
                       self.p2s.SM_COLOR in self.sm_shared)
        if _needs_ref_:
            _ref_ = LinkP(df=df_all, template=self, p2s=self.p2s, **{k: v for k, v in _kwargs_.items()
                                                        if k == 'view_window'})
            if self.p2s.SM_X in self.sm_shared:
                _kwargs_['_shared_view_x_'] = (_ref_.wx0, _ref_.wx1)
            if self.p2s.SM_Y in self.sm_shared:
                _kwargs_['_shared_view_y_'] = (_ref_.wy0, _ref_.wy1)
            if self.p2s.SM_COUNT in self.sm_shared:
                # links and nodes are counts of different things, so each shares its own
                # largest count (PLANNING.md §5 C-linkp-vary-minmax, D3); one range over
                # both had scaled every link against the node totals
                _lmax_ = _ref_._link_count_scale_[1] if _ref_._link_count_scale_ is not None else None
                _kwargs_['_shared_vary_max_'] = (_lmax_, _ref_._node_count_max_)
            if self.p2s.SM_COLOR in self.sm_shared and _ref_._color_stat_min_ is not None:
                _kwargs_['color_stat_range_shared'] = (_ref_._color_stat_min_, _ref_._color_stat_max_)
        return {k: LinkP(df=v, template=self, p2s=self.p2s, **_kwargs_) for k, v in df_lu.items()}

    #
    # render_with() - create a new instance with overrides (used by smallp cycle_by mode)
    #
    def render_with(self, df: pl.DataFrame, **overrides: Any) -> 'LinkP':
        # `overrides` cannot be Unpack[LinkPKwargs]: PEP 692 rejects a TypedDict
        # that repeats a named parameter, and `df` is both.
        return LinkP(df=df, template=self, p2s=self.p2s, **overrides)

    # -------------------------------------------------------------------------
    # Interactive methods — called by linkpi() on dfs_layout entries
    # Modeled on RTLink in racetrack_svg_framework/rtsvg/rt_link_mixin.py
    # -------------------------------------------------------------------------

    def invalidateRender(self) -> None:
        self._render_invalid_ = True

    def renderSVG(self) -> str:
        if self._render_invalid_:
            rand_id = self._rand_id_ = random.randint(0, 2**32)  # nosec B311 - see __init__
            self.gatherMetrics(self.__calculateGeometry__)
            self.gatherMetrics(self.__calculateScreenCoordinates__)
            self.gatherMetrics(self.__renderLinks__)
            self.gatherMetrics(self.__renderTimingMarks__)
            self.gatherMetrics(self.__renderNodes__)
            self.gatherMetrics(self.__renderSVG__, rand_id)
        return self.svg

    def setViewWindow(self, view_window: tuple) -> None:
        self.view_window = view_window
        self.wx0, self.wy0, self.wx1, self.wy1 = view_window
        self.invalidateRender()

    def getViewWindow(self) -> tuple:
        return self.view_window

    def applyScrollEvent(self, scroll_amount: int, coordinate: list | tuple | None = None) -> bool:
        factor = 1.0 + scroll_amount / 1000.0
        wx0, wy0, wx1, wy1 = self.view_window
        cx = self.xT_inv(coordinate[0]) if coordinate is not None else (wx0 + wx1) / 2
        cy = self.yT_inv(coordinate[1]) if coordinate is not None else (wy0 + wy1) / 2
        self.setViewWindow((cx + (wx0 - cx) * factor, cy + (wy0 - cy) * factor,
                            cx + (wx1 - cx) * factor, cy + (wy1 - cy) * factor))
        return True

    def applyMiddleClick(self, coordinate: list | tuple) -> bool:
        if self.view_window != self.view_window_orig:
            self.setViewWindow(self.view_window_orig)
            return True
        return False

    def applyMiddleDrag(self, coordinate: list, delta: list) -> bool:
        if self.view_window is not None:
            dwx = self.xT_inv(coordinate[0]) - self.xT_inv(coordinate[0] + delta[0])
            dwy = self.yT_inv(coordinate[1]) - self.yT_inv(coordinate[1] + delta[1])
            wx0, wy0, wx1, wy1 = self.view_window
            self.setViewWindow((wx0 + dwx, wy0 + dwy, wx1 + dwx, wy1 + dwy))
            return True
        return False

    def applyViewConfiguration(self, other: Any) -> bool:
        other_vw = other.getViewWindow()
        if other_vw != self.getViewWindow():
            self.setViewWindow(other_vw)
            return True
        return False

    def overlappingEntities(self, to_intersect: Any) -> list:
        from shapely.geometry import Point
        _str_to_key_ = {str(k): k for k in self.pos.keys()}
        _set_ = set()
        for sx, sy, nm_list in self.df_node.select('__sx__', '__sy__', '__nm__').iter_rows():
            if Point(sx, sy).within(to_intersect):
                for nm in (nm_list if isinstance(nm_list, (list, set)) else [nm_list]):
                    _set_.add(_str_to_key_.get(nm, nm))
        return list(_set_)

    def entitiesAtPoint(self, xy: list | tuple) -> list:
        from shapely.geometry import Polygon
        poly = Polygon([(xy[0] - 5, xy[1] - 5), (xy[0] - 5, xy[1] + 5),
                        (xy[0] + 5, xy[1] + 5), (xy[0] + 5, xy[1] - 5)])
        return self.overlappingEntities(poly)

    # __segmentDistSqExpr__() - squared screen distance from point (px,py) to the line
    # segment (ax_col,ay_col)->(bx_col,by_col).  Standard clamped-projection formula;
    # degenerate zero-length segments (self-loops) collapse to point distance.  Int32
    # screen columns are lifted to Float64 so squaring can't overflow.
    def __segmentDistSqExpr__(self, px: float, py: float, ax_col: str, ay_col: str, bx_col: str, by_col: str) -> pl.Expr:
        _ax_, _ay_ = pl.col(ax_col).cast(pl.Float64), pl.col(ay_col).cast(pl.Float64)
        _bx_, _by_ = pl.col(bx_col).cast(pl.Float64), pl.col(by_col).cast(pl.Float64)
        _dx_, _dy_ = _bx_ - _ax_, _by_ - _ay_
        _seg_ = _dx_ * _dx_ + _dy_ * _dy_
        _t_   = pl.when(_seg_ <= 0.0).then(pl.lit(0.0)).otherwise(
                    (((px - _ax_) * _dx_ + (py - _ay_) * _dy_) / _seg_).clip(0.0, 1.0))
        _cx_, _cy_ = _ax_ + _t_ * _dx_, _ay_ + _t_ * _dy_
        return (px - _cx_).pow(2) + (py - _cy_).pow(2)

    # recordsAt() - rows near the screen point xy, for brush propagation.  Mirrors the
    # recordsAt() contract of xyp/chordp/timep (returns a row-subset with the original
    # schema), but a LinkP hit-tests two things within `threshold` pixels:
    #   * nearest links (edges): each hit contributes its own rows.  Because a row already
    #     encodes its fm->to orientation, only rows drawn in the hit edge's direction are
    #     included (directional edges stay directional).
    #   * nearest nodes: each hit node contributes every row where it appears as a source
    #     OR a destination in any relationship.
    # Matching is done on __p2s_index__ (a stable row id) and the original columns are
    # re-selected, so synthetic concat/geometry columns never leak to peers.  Only
    # SELECT_CIRCLEp is supported (a radius); bands don't fit a 2-D node-link view.
    def recordsAt(self, xy: tuple, shape: SelectShapeP | None = None, threshold: float = 5.0) -> pl.DataFrame:
        if shape is None: shape = self.p2s.SELECT_CIRCLEp
        if shape != self.p2s.SELECT_CIRCLEp:
            raise ValueError(f'LinkP.recordsAt(): only SELECT_CIRCLEp is supported, got {shape}')
        if self.df is None or self.df_orig is None:
            return self.df_orig if self.df_orig is not None else pl.DataFrame()
        # Screen geometry is produced by renderSVG(); it is cached, so this re-runs only
        # when the layout was invalidated since the last paint.
        if '__rel0_fm_sx__' not in self.df.columns or self.df_node is None:
            self.renderSVG()

        _px_, _py_ = float(xy[0]), float(xy[1])
        _r2_       = float(threshold) ** 2
        _idx_      = set()

        # (1) edges - point-to-segment distance, per relationship
        for i in range(len(self.relationships)):
            _fm_sx_, _fm_sy_ = f'__rel{i}_fm_sx__', f'__rel{i}_fm_sy__'
            _to_sx_, _to_sy_ = f'__rel{i}_to_sx__', f'__rel{i}_to_sy__'
            if _fm_sx_ not in self.df.columns: continue
            _dsq_ = self.__segmentDistSqExpr__(_px_, _py_, _fm_sx_, _fm_sy_, _to_sx_, _to_sy_)
            _hits_ = self.df.filter(
                pl.col(_fm_sx_).is_not_null() & pl.col(_to_sx_).is_not_null() & (_dsq_ <= _r2_)
            )
            _idx_.update(_hits_['__p2s_index__'].to_list())

        # (2) nodes within radius -> node names
        _nodes_ = set()
        if self.df_node is not None and len(self.df_node) > 0:
            _dfn_ = self.df_node.filter(
                (pl.col('__sx__').cast(pl.Float64) - _px_).pow(2) +
                (pl.col('__sy__').cast(pl.Float64) - _py_).pow(2) <= _r2_
            )
            for _nm_list_ in _dfn_['__nm__'].to_list():
                for _nm_ in (_nm_list_ if isinstance(_nm_list_, (list, set)) else [_nm_list_]):
                    _nodes_.add(str(_nm_))

        # (2b) node -> rows where the node is a source or destination in any relationship
        if _nodes_:
            _node_list_ = list(_nodes_)
            _pred_ = None
            for _rel_ in self.relationships:
                for _fld_ in (_rel_[0], _rel_[1]):
                    if _fld_ in self.df.columns:
                        _c_ = pl.col(_fld_).cast(pl.String).is_in(_node_list_)
                        _pred_ = _c_ if _pred_ is None else (_pred_ | _c_)
            if _pred_ is not None:
                _idx_.update(self.df.filter(_pred_)['__p2s_index__'].to_list())

        # (3) assemble the subset with the pristine input schema
        _out_  = self.df.filter(pl.col('__p2s_index__').is_in(list(_idx_)))
        _keep_ = [c for c in self.df_orig.columns if c in _out_.columns]
        return _out_.select(_keep_)

    def nodeColor(self, node: int | str) -> str | None:
        # color_nodes_final is keyed by the stringified node names (__nm__), but entitiesAtPoint()
        # / overlappingEntities() hand back the original pos keys -- which aren't strings when the
        # node ids are ints.  Fall back to the string form so those callers resolve a color.
        if node in self.color_nodes_final: return self.color_nodes_final[node]
        return self.color_nodes_final.get(str(node))

    def nodesWithColor(self, color: str) -> set:
        return {k for k, v in self.color_nodes_final.items() if v == color}

    def nodeShape(self, node: str) -> str:
        return 'circle'

    def nodesWithShape(self, shape: str) -> set:
        return set(self.color_nodes_final.keys()) if shape == 'circle' else set()

    _NODE_PATH_OPS_ = [pl.lit('M '), pl.col('__sx__') - 5, pl.lit(' '), pl.col('__sy__') - 5,
                       pl.lit(' l 10 0 l 0 10 l -10 0 z')]

    def __filterNodesBySelection__(self, my_selection: list | set) -> pl.DataFrame:
        _strs_ = {str(e) for e in my_selection}
        # empty_as_null= is explicit because polars 2.0 flips the default to False
        # (PLANNING R9).  Either setting gives the same rows here -- the is_in()
        # filter below drops nulls and empty lists alike -- so this is forward
        # compatibility, not a behavior change.  Needs polars >= 1.36.
        return (self.df_node.explode('__nm__', empty_as_null=False)
                            .filter(pl.col('__nm__').is_in(_strs_)))

    # maintain_order=True on both path builders below: without it Polars returns the unique
    # rows in arbitrary order, so the same positions produced a different string on each
    # call.  The view's param only pushes a *changed* value to the browser, so a refresh
    # that moved nothing re-sent every node's path segment, or did not, at random.
    def __createPathDescriptionForAllEntities__(self) -> str:
        return ' '.join(
            self.df_node.unique(['__sx__', '__sy__'], maintain_order=True)
                        .with_columns(pl.concat_str(*self._NODE_PATH_OPS_).alias('__svg__'))
                        ['__svg__']
        )

    def __createPathDescriptionOfSelectedEntities__(self, my_selection: list | set | None = None) -> str:
        _fallback_ = 'M -100 -100 l 10 0 l 0 10 l -10 0 l 0 -10 Z'
        if not my_selection:
            return _fallback_
        _df_ = self.__filterNodesBySelection__(my_selection)
        if len(_df_) == 0:
            return _fallback_
        return ' '.join(
            _df_.unique(['__sx__', '__sy__'], maintain_order=True)
                .with_columns(pl.concat_str(*self._NODE_PATH_OPS_).alias('__svg__'))
                ['__svg__']
        )

    #
    # __createSelectedLabels__() - label geometry for the interactive view's selection overlay
    #
    # The interactive counterpart of the node labels __renderNodes__ emits, and deliberately
    # not the same thing: a selection label is the COMPLETE name, wrapped over as many lines
    # as it takes, where a rendered node label stops at label_max_lines and ellipsizes.  Same
    # wrap function, called with (-1, False) instead.
    #
    # It returns data, not markup, because the view carries it in a param.Dict and the browser
    # builds the elements: a param.String would be run through panel's HTML sanitizer, which
    # stripped SVG to nothing under the old ReactiveHTML views, and going through the
    # sanitizer-exempt child path instead re-renders the subtree and destroys every JS-only
    # variable in the view (PLANNING.md U5).  Building the elements on the browser side also
    # means a node name reaches the DOM as textContent and can never be markup.
    #
    # max_nodes caps the SELECTION, not the number of labels drawn: past it nothing is
    # labeled at all, which is what the java original did at 100 (RTGraphPanel.
    # drawSelectedEntities).  A lasso around half the graph is not a request to read
    # anything, and the cap is what keeps it from becoming a wall of text.
    #
    def __createSelectedLabels__(self, my_selection: list | set | None = None,
                                 max_nodes: int = 32) -> dict:
        _empty_: dict = {'labels': []}
        if not my_selection or len(my_selection) > max_nodes: return _empty_
        _df_ = self.__filterNodesBySelection__(my_selection)
        if len(_df_) == 0: return _empty_

        # node_size as a name, for the vertical offset.  __renderNodes__ computes this
        # inline and leaves an unrecognized name (i.e. 'vary') a str, which is safe only
        # because a 'vary' render also carries a per-node __sz__ column that shadows it;
        # this returns a number for every input and prefers __sz__ wherever it exists.
        _sz_lu_  = {'small': 3, 'medium': 5, 'large': 7, 'nil': 0.5}
        if   isinstance(self.node_size, str): _sz_dflt_ = float(_sz_lu_.get(self.node_size, 5))
        elif self.node_size is None:          _sz_dflt_ = 5.0
        else:                                 _sz_dflt_ = float(self.node_size)
        _has_sz_ = '__sz__' in _df_.columns

        # node_labels renames a node for display.  __renderNodes__ also DROPS whatever the
        # dict does not name; this keeps the node's own name instead, because the overlay
        # exists to answer "what did I just select" and a selected node with no label
        # answers nothing.
        _label_map_ = ({str(k): str(v) for k, v in self.node_labels.items()}
                       if isinstance(self.node_labels, dict) and self.node_labels else {})
        _by_name_   = (self._labelLinesFor_([str(n) for n in _df_.filter(pl.col('__nodes__') == 1)['__first__'].to_list()])
                       if self._label_lines_ is not None else None)

        # One label per screen coordinate, ordered so the payload is stable across renders.
        _cols_  = ['__sx__', '__sy__', '__nodes__', '__first__'] + (['__sz__'] if _has_sz_ else [])
        _rows_  = _df_.unique(subset=['__sx__', '__sy__']).sort(['__sx__', '__sy__']).select(_cols_)
        _out_   = []
        for _row_ in _rows_.iter_rows(named=True):
            _sx_, _sy_ = _row_['__sx__'], _row_['__sy__']
            _sz_       = float(_row_['__sz__']) if _has_sz_ and _row_['__sz__'] is not None else _sz_dflt_
            # A collapsed coordinate draws one cloud glyph for several entities, so it gets
            # one summarizing label rather than the name of whichever entity sorted first.
            if _row_['__nodes__'] > 1:
                _label_ = f"{_row_['__nodes__']} nodes"
            elif _by_name_ is not None:
                # The overlay answers "what did I just select", so a node whose lines are
                # all empty still shows its own name.
                _label_ = ' '
            else:
                _label_ = _label_map_.get(_row_['__first__'], _row_['__first__'])
                if _label_.startswith(self.p2s.NULL_NODE_PREFIX):
                    _label_ = self.p2s.nullNodeDisplay(_label_)
            if not _label_: continue
            if _by_name_ is not None and _row_['__nodes__'] == 1:
                _lines_ = (self._expandRows_(_by_name_.get(_row_['__first__'], []), -1)[0]
                           or [self._truncateLine_(self._labelDisplay_(_row_['__first__']), self.label_line_width)])
            else:
                _lines_ = self._wrap_label_(_label_, self.label_line_width, -1, False)
            if not _lines_: continue
            _w_  = max(self.p2s.textLength(_l_, self.txt_h) for _l_ in _lines_)
            _y0_ = _sy_ + _sz_ + self.txt_h
            # Culled on the label's own ink box, exactly as __renderNodes__ culls the
            # rendered ones: text-anchor is middle, so it straddles __sx__, the first line
            # rises one txt_h above its baseline and each further line drops one below.
            if not self.__onCanvas__(_sx_ - _w_ / 2.0, _y0_ - self.txt_h,
                                     _sx_ + _w_ / 2.0, _y0_ + len(_lines_) * self.txt_h):
                continue
            _out_.append({'x': round(float(_sx_), 2), 'y': round(float(_y0_), 2),
                          'w': round(float(_w_), 2), 'lines': _lines_})
        if not _out_: return _empty_
        return {'labels': _out_, 'h': float(self.txt_h),
                'fg': self.p2s.colorTyped('label', 'defaultfg'),
                'bg': self.p2s.colorTyped('background', 'default')}

    def __moveSelectedEntities__(self, dxy: tuple, my_selection: set | None = None) -> dict:
        if not my_selection:
            return {}
        _updated_    = {}
        _str_to_key_ = {str(k): k for k in self.pos.keys()}
        _df_ = self.__filterNodesBySelection__(my_selection)
        for sx, sy, nm in _df_.select('__sx__', '__sy__', '__nm__').iter_rows():
            _key_ = _str_to_key_.get(nm, nm)
            self.pos[_key_] = (self.xT_inv(sx + dxy[0]), self.yT_inv(sy + dxy[1]))
            _updated_[_key_] = self.pos[_key_]
        self.invalidateRender()
        return _updated_

    def labelOnly(self, label_set: set | None) -> None:
        self.label_only = set(label_set) if label_set else set()
        self.invalidateRender()

    def drawNodeLabels(self, draw_node_labels: bool) -> None:
        self.draw_node_labels = draw_node_labels
        self.invalidateRender()

    def drawLinkLabels(self, draw_link_labels: bool) -> None:
        self.draw_link_labels = draw_link_labels
        self.invalidateRender()
