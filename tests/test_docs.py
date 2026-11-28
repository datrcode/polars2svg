"""docs/ is the mkdocs site published to GitHub Pages, and this file is its test.

The site builds from committed files: the docs.yml workflow runs `mkdocs build
--strict` and renders nothing, so every image on it is an SVG that someone ran
`docs/gen_examples.py` to produce and then committed.  Nothing re-rendered them,
so they went stale.  When this file was written, three of the nine
(xyp_scatter, smallp_facets, chordp_flows) no longer matched what the package
drew from the same code, and four code samples called package-level names as
`p2s.` attributes and raised AttributeError.  The README already had a test
(test_readme.py); the site had none.

Six properties:

1. **The committed SVGs are current.**  Every example is rendered again from
   docs/gen_examples.py and compared byte for byte with the file the site
   serves, the way an exact-SVG golden is compared.
2. **The example set is closed.**  Every SVG in docs/examples/ has a generator,
   every generated example is shown on some page, and every page's image is
   generated.
3. **Every code block runs.**  Each page's python blocks are executed in
   document order in one shared namespace, the way a reader works down the page.
   The namespace starts with only `p2s` and `pl`, which getting-started.md sets
   up for every page.  A block that uses data it does not build gets it from a
   collapsed `??? example "Data for this example"` block earlier on the same page.
   Those blocks are real code on the page, executed like the rest, so the reader
   can expand and copy them.
4. **The code beside each image draws that image.**  On a component page, the
   first top-level python block after an example image must (a) make the same
   p2s component calls as the generator function, with the same arguments, and
   (b) when the page is run top to bottom, evaluate to a component whose SVG is
   the committed file, apart from the random root id.  (a) gives a readable
   diff when a call drifts; (b) catches drift in the data as well.
5. **The names hold up.**  Every keyword passed to a p2s call or to a name
   imported from polars2svg is one the callee accepts.  Every `p2s.<name>` in
   the prose exists.  Every `from polars2svg import X` and `::: polars2svg.X`
   names something the package exports.

6. **The README gallery PNGs are current.**  They are Chrome screenshots, which
   CI cannot take, so each PNG records the SHA-256 of the SVG it was made from
   (docs/generate_images.py writes it).  The SVG is rendered again from
   gen_examples.GALLERY and its hash compared, which needs no browser.  The
   check is "this PNG was made from the SVG the package draws today", not a pixel
   comparison, because the pixels depend on Chrome and the machine.

docs/ is mirrored to production like the rest of the repo
(tools/diff_packaging_prod.sh lists it), so this test and the SVGs it checks
travel together.
"""
import ast
import functools
import importlib.util
import inspect
import logging
import os
import random
import re
import tempfile
import textwrap
import unittest
from collections.abc import Callable, Iterator
from types import ModuleType
from typing import Any, NamedTuple

import polars as pl
from polars2svg import Polars2SVG

_HERE_      = os.path.dirname(os.path.abspath(__file__))
_ROOT_      = os.path.dirname(_HERE_)
_DOCS_      = os.path.join(_ROOT_, 'docs')
_EXAMPLES_  = os.path.join(_DOCS_, 'examples')
_GENERATOR_ = os.path.join(_DOCS_, 'gen_examples.py')
_INIT_      = os.path.join(_ROOT_, 'polars2svg', '__init__.py')

_REGENERATE_ = '.venv/bin/python docs/gen_examples.py'
_RASTERIZE_  = '.venv/bin/python docs/generate_images.py'
_IMAGES_     = os.path.join(_DOCS_, 'images')
_README_     = os.path.join(_ROOT_, 'README.md')

_LOGGER_NAME_ = 'polars2svg_logger'


# --------------------------------------------------------------------------- helpers

@functools.cache
def _generator() -> ModuleType:
    """docs/gen_examples.py, imported once per process."""
    _spec_ = importlib.util.spec_from_file_location('_p2s_docs_gen_examples_', _GENERATOR_)
    assert _spec_ is not None and _spec_.loader is not None, f'cannot load {_GENERATOR_}'
    _mod_ = importlib.util.module_from_spec(_spec_)
    _spec_.loader.exec_module(_mod_)
    return _mod_


def _examples() -> dict[str, Callable[[], str]]:
    _table_: dict[str, Callable[[], str]] = _generator().EXAMPLES
    return _table_


def _gallery() -> dict[str, Callable[[], str]]:
    _table_: dict[str, Callable[[], str]] = _generator().GALLERY
    return _table_


def _pages() -> list[str]:
    """Every markdown page of the site, as a path relative to docs/, sorted."""
    _found_: list[str] = []
    for _dir_, _subdirs_, _files_ in os.walk(_DOCS_):
        _subdirs_[:] = sorted(_d_ for _d_ in _subdirs_ if _d_ != '__pycache__')
        _found_.extend(os.path.relpath(os.path.join(_dir_, _f_), _DOCS_)
                       for _f_ in _files_ if _f_.endswith('.md'))
    return sorted(_found_)


def _component_pages() -> list[str]:
    return [_p_ for _p_ in _pages()
            if _p_.startswith('components' + os.sep) and not _p_.endswith('index.md')]


def _read(rel: str) -> str:
    with open(os.path.join(_DOCS_, rel), encoding='utf-8') as _f_:
        return _f_.read()


class _Block(NamedTuple):
    line:     int     # 1-based line of the opening fence
    body:     str     # dedented to column 0
    indented: bool    # inside an admonition / collapsed block


def _code_blocks(md: str, lang: str = 'python') -> list[_Block]:
    """Every fenced block of `lang`, top-level or indented inside an admonition."""
    _blocks_: list[_Block]   = []
    _cur_:    list[str] | None = None
    _start_,  _indent_         = 0, ''
    for _i_, _line_ in enumerate(md.split('\n'), start=1):
        if _cur_ is None:
            _m_ = re.match(r'^(\s*)```(\w*)\s*$', _line_)
            if _m_ is not None and _m_.group(2) == lang:
                _cur_, _start_, _indent_ = [], _i_, _m_.group(1)
        elif _line_.strip() == '```':
            _blocks_.append(_Block(_start_, '\n'.join(_cur_), bool(_indent_)))
            _cur_ = None
        else:
            _cur_.append(_line_[len(_indent_):] if _line_.startswith(_indent_) else _line_.lstrip())
    return _blocks_


def _all_blocks() -> Iterator[tuple[str, int, str]]:
    """(page, line, body) for every python block on the site."""
    for _page_ in _pages():
        for _b_ in _code_blocks(_read(_page_)):
            yield _page_, _b_.line, _b_.body


def _p2s_calls(tree: ast.AST) -> list[ast.Call]:
    """Every `p2s.<name>(...)` call in `tree`, in source order."""
    _calls_ = [_n_ for _n_ in ast.walk(tree)
               if isinstance(_n_, ast.Call)
               and isinstance(_n_.func, ast.Attribute)
               and isinstance(_n_.func.value, ast.Name)
               and _n_.func.value.id == 'p2s']
    return sorted(_calls_, key=lambda _c_: (_c_.lineno, _c_.col_offset))


def _package_imports(tree: ast.AST) -> dict[str, str]:
    """{local name: exported name} for every `from polars2svg import X [as Y]`."""
    return {(_a_.asname or _a_.name): _a_.name
            for _n_ in ast.walk(tree)
            if isinstance(_n_, ast.ImportFrom) and _n_.module == 'polars2svg' and _n_.level == 0
            for _a_ in _n_.names}


def _package_calls(tree: ast.AST) -> list[tuple[ast.Call, str]]:
    """(call, exported name) for every call of a name the block imported from polars2svg."""
    _imported_ = _package_imports(tree)
    _calls_ = [(_n_, _imported_[_n_.func.id]) for _n_ in ast.walk(tree)
               if isinstance(_n_, ast.Call)
               and isinstance(_n_.func, ast.Name)
               and _n_.func.id in _imported_]
    return sorted(_calls_, key=lambda _c_: (_c_[0].lineno, _c_[0].col_offset))


def _signature_problem(target: Any, call: ast.Call) -> str | None:
    """Why `call`'s arguments cannot bind to `target`, or None when they can.

    A callee taking **kwargs accepts any keyword, so only its positional count
    and named parameters are checked -- the component factories, which all take
    **kwargs, are checked against their _VALID_KWARGS by the caller instead.
    """
    try:
        _sig_ = inspect.signature(target)
    except (TypeError, ValueError):
        return None
    _kws_        = [_k_.arg for _k_ in call.keywords if _k_.arg is not None]
    _positional_ = ([] if any(isinstance(_a_, ast.Starred) for _a_ in call.args)
                    else [None] * len(call.args))
    try:
        _sig_.bind_partial(*_positional_, **dict.fromkeys(_kws_))
    except TypeError as _e_:
        return str(_e_)
    return None


# A call reduced to what a reader copies: the method, the positional arguments and
# the keywords, each as an AST dump so formatting and quote style do not matter.
_CallShape = tuple[str, tuple[str, ...], dict[str, str]]


def _component_calls(tree: ast.AST, components: frozenset[str]) -> list[_CallShape]:
    return [(_c_.func.attr,                                       # type: ignore[attr-defined]
             tuple(ast.dump(_a_) for _a_ in _c_.args),
             {_k_.arg: ast.dump(_k_.value) for _k_ in _c_.keywords if _k_.arg is not None})
            for _c_ in _p2s_calls(tree)
            if _c_.func.attr in components]                       # type: ignore[attr-defined]


def _first_difference(committed: str, fresh: str) -> str:
    """Where two SVG strings part, with some context, for a failure message."""
    _i_ = next((_k_ for _k_, (_a_, _b_) in enumerate(zip(committed, fresh)) if _a_ != _b_),
               min(len(committed), len(fresh)))
    _lo_ = max(0, _i_ - 60)
    return (f'first difference at character {_i_} '
            f'(committed {len(committed)} chars, fresh {len(fresh)}):\n'
            f'  committed: ...{committed[_lo_:_i_ + 60]!r}\n'
            f'  fresh:     ...{fresh[_lo_:_i_ + 60]!r}')


def _without_root_id(svg: str) -> str:
    """`svg` with its root <svg id> (and every reference to it) replaced by a constant.

    Some components draw that id from the global random module, so it depends on
    what ran before the render. A page that builds literal data does not seed it,
    and should not have to.
    """
    _m_ = re.match(r'\s*<svg id="([^"]+)"', svg)
    return svg if _m_ is None else svg.replace(_m_.group(1), '__root__')


def _statically_exported() -> set[str]:
    """Every name polars2svg/__init__.py binds, guarded imports included.

    Static on purpose: mkdocstrings reads the package with griffe and never
    imports it, so a directive resolves when the name is bound in the source,
    whichever extras happen to be installed here.
    """
    with open(_INIT_, encoding='utf-8') as _f_:
        _tree_ = ast.parse(_f_.read())
    _names_: set[str] = set()
    for _n_ in ast.walk(_tree_):
        if isinstance(_n_, (ast.Import, ast.ImportFrom)):
            _names_.update((_a_.asname or _a_.name).split('.')[0] for _a_ in _n_.names)
        elif isinstance(_n_, (ast.FunctionDef, ast.ClassDef)):
            _names_.add(_n_.name)
        elif isinstance(_n_, ast.Name) and isinstance(_n_.ctx, ast.Store):
            _names_.add(_n_.id)
    return _names_


# --------------------------------------------------------------------------- page runner

class _BlockRun(NamedTuple):
    line:   int
    body:   str
    status: str    # 'ran' | 'skipped' | 'failed'
    value:  Any    # the block's final expression, when it ends in one
    detail: str    # why it failed or was skipped


def _exec_block(body: str, where: str, ns: dict[str, Any]) -> Any:
    """Run `body` in `ns` and return its final expression's value, as a notebook cell would."""
    _tree_ = ast.parse(body)
    _last_ = _tree_.body.pop() if _tree_.body and isinstance(_tree_.body[-1], ast.Expr) else None
    exec(compile(_tree_, where, 'exec'), ns)
    if _last_ is None:
        return None
    return eval(compile(ast.Expression(_last_.value), where, 'eval'), ns)


@functools.cache
def _run_page(page: str) -> tuple[_BlockRun, ...]:
    """Every python block on `page`, run in order in one namespace.

    The namespace starts with the getting-started set-up (`p2s`, `pl`) and nothing
    else.  It runs from a temporary working directory, so a block that saves a file
    saves it somewhere disposable, and the global RNG state and the package logger
    are put back afterwards: count-color.md configures the logger, and several
    pages seed `random`.

    A block that raises the package's own "install the extra" ImportError is
    skipped, as test_readme.py does.  Later blocks on that page that then fail
    with NameError are skipped with it, since the names they need were in the
    skipped block.  Any other exception is a failure.
    """
    _ns_: dict[str, Any] = {'__name__': '__docs__', 'p2s': Polars2SVG(), 'pl': pl}
    _runs_:   list[_BlockRun] = []
    _missing_extra_: str | None = None
    _logger_ = logging.getLogger(_LOGGER_NAME_)
    _level_, _handlers_ = _logger_.level, list(_logger_.handlers)
    _state_  = random.getstate()
    _cwd_    = os.getcwd()
    with tempfile.TemporaryDirectory() as _tmp_:
        os.chdir(_tmp_)
        try:
            for _b_ in _code_blocks(_read(page)):
                _where_ = f'docs/{page}:{_b_.line}'
                try:
                    _runs_.append(_BlockRun(_b_.line, _b_.body, 'ran',
                                            _exec_block(_b_.body, _where_, _ns_), ''))
                except ImportError as _e_:
                    if 'polars2svg[' in str(_e_):
                        _missing_extra_ = f'{_where_}: {_e_}'
                        _runs_.append(_BlockRun(_b_.line, _b_.body, 'skipped', None, str(_e_)))
                    else:
                        _runs_.append(_BlockRun(_b_.line, _b_.body, 'failed', None,
                                                f'ImportError: {_e_}'))
                except NameError as _e_:
                    if _missing_extra_ is not None:
                        _runs_.append(_BlockRun(_b_.line, _b_.body, 'skipped', None,
                                                f'{_e_}, after {_missing_extra_}'))
                    else:
                        _runs_.append(_BlockRun(_b_.line, _b_.body, 'failed', None,
                                                f'NameError: {_e_} -- define it in an earlier '
                                                f'block on this page (a collapsed '
                                                f'`??? example "Data for this example"` block '
                                                f'if it is only set-up)'))
                except Exception as _e_:
                    _runs_.append(_BlockRun(_b_.line, _b_.body, 'failed', None,
                                            f'{type(_e_).__name__}: {_e_}'))
        finally:
            os.chdir(_cwd_)
            random.setstate(_state_)
            _logger_.setLevel(_level_)
            _logger_.handlers[:] = _handlers_
    return tuple(_runs_)


def _page_images(page: str) -> list[tuple[int, str, _Block | None]]:
    """(line, example, the first top-level python block after it) for each image.

    Top-level only: a collapsed data block between the image and its snippet is
    set-up, not the call the image illustrates.
    """
    _md_     = _read(page)
    _blocks_ = [_b_ for _b_ in _code_blocks(_md_) if not _b_.indented]
    _images_ = [(_i_, _m_.group(1))
                for _i_, _line_ in enumerate(_md_.split('\n'), start=1)
                for _m_ in [re.search(r'!\[[^\]]*\]\(\.\./examples/([A-Za-z0-9_.\-]+\.svg)\)', _line_)]
                if _m_ is not None]
    _out_: list[tuple[int, str, _Block | None]] = []
    for _k_, (_line_, _name_) in enumerate(_images_):
        _until_ = _images_[_k_ + 1][0] if _k_ + 1 < len(_images_) else 10 ** 9
        _out_.append((_line_, _name_, next((_b_ for _b_ in _blocks_ if _line_ < _b_.line < _until_), None)))
    return _out_


# --------------------------------------------------------------------------- 1. current

class TestExamplesAreCurrent(unittest.TestCase):
    """Every committed example SVG is what the package renders today."""

    def test_committed_svgs_match_a_fresh_render(self) -> None:
        _state_ = random.getstate()
        try:
            for _name_, _maker_ in _examples().items():
                with self.subTest(example=_name_):
                    # Disturb the global RNG first: some components draw the root
                    # <svg id> from it, so a generator that does not seed it itself
                    # would pass or fail depending on which test ran before.
                    random.seed(f'not the generator seed: {_name_}')
                    _fresh_ = _maker_()
                    _path_  = os.path.join(_EXAMPLES_, _name_)
                    self.assertTrue(os.path.exists(_path_),
                                    f'docs/examples/{_name_} is generated but not committed: '
                                    f'run `{_REGENERATE_}`')
                    with open(_path_, encoding='utf-8') as _f_:
                        _committed_ = _f_.read()
                    self.assertTrue(
                        _fresh_ == _committed_,
                        f'docs/examples/{_name_} is stale -- the site shows an image the '
                        f'package no longer draws. Run `{_REGENERATE_}`, look at the '
                        f'change, and commit it; docs/ then goes to production with the '
                        f'next port.\n{_first_difference(_committed_, _fresh_)}',
                    )
        finally:
            random.setstate(_state_)

    def test_a_render_does_not_depend_on_what_ran_before(self) -> None:
        """Two renders from different RNG states are identical.

        The comparison above would catch an unseeded generator only by luck, on
        the day the global RNG state happened to differ from the regeneration run.
        """
        _state_ = random.getstate()
        try:
            for _name_, _maker_ in {**_examples(), **_gallery()}.items():
                with self.subTest(example=_name_):
                    random.seed(1)
                    _a_ = _maker_()
                    random.seed(2)
                    _b_ = _maker_()
                    self.assertTrue(_a_ == _b_,
                                    f'{_name_} renders differently from a different starting '
                                    f'RNG state: seed `random` at the top of its generator.\n'
                                    f'{_first_difference(_a_, _b_)}')
        finally:
            random.setstate(_state_)


# --------------------------------------------------------------------------- 6. gallery

class TestGalleryPngsAreCurrent(unittest.TestCase):
    """Each README gallery PNG was rasterized from the SVG the package draws today."""

    def test_each_png_records_the_svg_the_package_draws_today(self) -> None:
        from PIL import Image
        _gen_ = _generator()
        _state_ = random.getstate()
        try:
            for _name_, _maker_ in _gallery().items():
                with self.subTest(png=_name_):
                    random.seed(f'not the generator seed: {_name_}')
                    _expected_ = _gen_.svg_sha256(_maker_())
                    _path_ = os.path.join(_IMAGES_, _name_)
                    self.assertTrue(os.path.exists(_path_),
                                    f'docs/images/{_name_} is in GALLERY but not committed: '
                                    f'run `{_RASTERIZE_}` (needs Chrome)')
                    with Image.open(_path_) as _im_:
                        _recorded_ = getattr(_im_, 'text', {}).get(_gen_.PNG_SOURCE_KEY)
                    self.assertIsNotNone(
                        _recorded_,
                        f'docs/images/{_name_} carries no {_gen_.PNG_SOURCE_KEY} stamp, so '
                        f'nothing says what it was made from: run `{_RASTERIZE_}` (needs Chrome)',
                    )
                    self.assertEqual(
                        _recorded_, _expected_,
                        f'docs/images/{_name_} is stale -- the README (and the PyPI page) '
                        f'shows a chart the package no longer draws. Run `{_RASTERIZE_}` '
                        f'on a machine with Chrome, look at the change, and commit it.',
                    )
        finally:
            random.setstate(_state_)

    def test_gallery_set_is_closed(self) -> None:
        """Every PNG in docs/images/ is generated, and the README shows exactly those."""
        _generated_ = set(_gallery())
        _committed_ = {_f_ for _f_ in os.listdir(_IMAGES_) if _f_.endswith('.png')}
        self.assertEqual(sorted(_committed_ - _generated_), [],
                         'docs/images/ holds PNGs that GALLERY does not produce, so nothing '
                         'keeps them current: add them to GALLERY or delete them')
        with open(_README_, encoding='utf-8') as _f_:
            _shown_ = set(re.findall(r'docs/images/([A-Za-z0-9_.\-]+\.png)', _f_.read()))
        self.assertEqual(sorted(_shown_ - _generated_), [],
                         'README.md shows gallery PNGs that GALLERY does not produce')
        self.assertEqual(sorted(_generated_ - _shown_), [],
                         'GALLERY produces PNGs that README.md does not show')


# --------------------------------------------------------------------------- 2. closed

class TestExampleSetIsClosed(unittest.TestCase):

    def test_every_committed_svg_has_a_generator(self) -> None:
        _committed_ = {_f_ for _f_ in os.listdir(_EXAMPLES_) if _f_.endswith('.svg')}
        self.assertEqual(
            sorted(_committed_ - set(_examples())), [],
            'docs/examples/ holds SVGs that docs/gen_examples.py does not produce, so '
            'nothing keeps them current: add a generator to EXAMPLES or delete them',
        )

    def test_every_image_on_a_page_is_generated_and_every_example_is_shown(self) -> None:
        _shown_: dict[str, list[str]] = {}
        for _page_ in _pages():
            for _name_ in re.findall(r'examples/([A-Za-z0-9_.\-]+\.svg)', _read(_page_)):
                _shown_.setdefault(_name_, []).append(_page_)
        _generated_ = set(_examples())
        self.assertEqual(
            {_n_: _p_ for _n_, _p_ in sorted(_shown_.items()) if _n_ not in _generated_}, {},
            'pages show example SVGs that docs/gen_examples.py does not produce',
        )
        self.assertEqual(
            sorted(_generated_ - set(_shown_)), [],
            'docs/gen_examples.py produces examples no page shows',
        )


# --------------------------------------------------------------------------- 3. runs

class TestEveryBlockRuns(unittest.TestCase):

    def test_every_python_block_parses(self) -> None:
        _n_ = 0
        for _page_, _line_, _body_ in _all_blocks():
            with self.subTest(block=f'docs/{_page_}:{_line_}'):
                try:
                    ast.parse(_body_)
                except SyntaxError as _e_:
                    self.fail(f'docs/{_page_}:{_line_} is not valid Python: {_e_}')
            _n_ += 1
        self.assertGreater(_n_, 0, 'no ```python blocks found under docs/')

    def test_every_python_block_executes(self) -> None:
        _ran_, _skipped_ = 0, []
        for _page_ in _pages():
            for _run_ in _run_page(_page_):
                _where_ = f'docs/{_page_}:{_run_.line}'
                with self.subTest(block=_where_):
                    if _run_.status == 'failed':
                        self.fail(f'{_where_} -- a documented snippet raised {_run_.detail}\n\n'
                                  f'The block was:\n{_run_.body}')
                    elif _run_.status == 'skipped':
                        _skipped_.append(f'{_where_} ({_run_.detail})')
                    else:
                        _ran_ += 1
        self.assertGreater(_ran_, 0, f'no docs block ran; skipped: {_skipped_}')


# --------------------------------------------------------------------------- 4. snippets

class TestSnippetDrawsItsImage(unittest.TestCase):
    """The python block after each image on a component page draws that image."""

    def test_snippet_makes_the_generators_calls(self) -> None:
        _components_ = frozenset(Polars2SVG()._COMPONENT_KWARGS_)
        self.assertGreater(len(_component_pages()), 0, 'no component pages found under docs/components/')
        _compared_ = 0
        for _page_ in _component_pages():
            for _line_, _name_, _block_ in _page_images(_page_):
                with self.subTest(image=f'docs/{_page_}:{_line_} {_name_}'):
                    self.assertIsNotNone(_block_, f'no python block follows {_name_} on docs/{_page_}')
                    assert _block_ is not None
                    self.assertIn(_name_, _examples(), f'{_name_} has no generator')
                    _maker_  = _examples()[_name_]
                    _source_ = textwrap.dedent(inspect.getsource(_maker_))
                    _gen_    = _component_calls(ast.parse(_source_), _components_)
                    _shown_  = _component_calls(ast.parse(_block_.body), _components_)
                    self.assertGreater(len(_gen_), 0, f'{_maker_.__name__} makes no p2s component call')
                    self.assertEqual(
                        _shown_, _gen_,
                        f'the code beside {_name_} on docs/{_page_} is not the code that drew '
                        f'it ({_maker_.__name__} in docs/gen_examples.py). Make the two calls '
                        f'agree, then run `{_REGENERATE_}`.',
                    )
                    _compared_ += 1
        self.assertGreater(_compared_, 0, 'no example image on a component page was compared')

    def test_running_the_page_draws_the_committed_image(self) -> None:
        """The page, run top to bottom, reproduces the SVG it shows.

        This is what makes the data blocks honest: the call check above cannot see
        a data block that builds different rows from the generator's.
        """
        _compared_ = 0
        for _page_ in _component_pages():
            _runs_ = {_r_.line: _r_ for _r_ in _run_page(_page_)}
            for _line_, _name_, _block_ in _page_images(_page_):
                with self.subTest(image=f'docs/{_page_}:{_line_} {_name_}'):
                    self.assertIsNotNone(_block_, f'no python block follows {_name_} on docs/{_page_}')
                    assert _block_ is not None
                    _run_ = _runs_[_block_.line]
                    if _run_.status == 'skipped':
                        self.skipTest(_run_.detail)
                    self.assertEqual(_run_.status, 'ran',
                                     f'docs/{_page_}:{_block_.line} did not run: {_run_.detail}')
                    _svg_ = getattr(_run_.value, 'svg', None)
                    self.assertIsInstance(_svg_, str,
                                          f'docs/{_page_}:{_block_.line} does not end in the '
                                          f'component call that draws {_name_}')
                    assert isinstance(_svg_, str)
                    with open(os.path.join(_EXAMPLES_, _name_), encoding='utf-8') as _f_:
                        _committed_ = _f_.read()
                    _a_, _b_ = _without_root_id(_committed_), _without_root_id(_svg_)
                    self.assertTrue(
                        _a_ == _b_,
                        f'docs/{_page_}, run top to bottom, does not draw {_name_}: its data '
                        f'block or its call differs from {_examples()[_name_].__name__} in '
                        f'docs/gen_examples.py.\n{_first_difference(_a_, _b_)}',
                    )
                    _compared_ += 1
        self.assertGreater(_compared_, 0, 'no example image on a component page was compared')


# --------------------------------------------------------------------------- 5. names

class TestNamesResolve(unittest.TestCase):

    def test_calls_pass_only_accepted_arguments(self) -> None:
        """A renamed or removed parameter fails here with a precise message.

        Execution would catch most of these too, but it reports the first one per
        block, after any data error, and not at all for a block skipped for a
        missing extra.  Covers `p2s.<name>(...)` and calls of names imported from
        polars2svg (`FlowFieldBackground(...)`, `assertOutputContract(...)`).
        """
        import polars2svg
        _p2s_        = Polars2SVG()
        _components_ = _p2s_._COMPONENT_KWARGS_
        _problems_: list[str] = []
        _checked_ = 0
        for _page_, _line_, _body_ in _all_blocks():
            _tree_ = ast.parse(_body_)
            for _call_ in _p2s_calls(_tree_):
                _name_  = _call_.func.attr                        # type: ignore[attr-defined]
                _where_ = f'docs/{_page_}:{_line_ + _call_.lineno} p2s.{_name_}'
                if _name_ in _components_:
                    _kws_     = {_k_.arg for _k_ in _call_.keywords if _k_.arg is not None}
                    _unknown_ = sorted(_kws_ - _components_[_name_])
                    if _unknown_:
                        _problems_.append(f'{_where_}: not accepted: {_unknown_}')
                    _checked_ += 1
                    continue
                _target_ = getattr(_p2s_, _name_, None)
                if not callable(_target_):
                    continue    # a missing name is test_p2s_names_resolve's report
                _why_ = _signature_problem(_target_, _call_)
                if _why_ is not None:
                    _problems_.append(f'{_where_}: {_why_}')
                _checked_ += 1
            for _call_, _exported_ in _package_calls(_tree_):
                _target_ = getattr(polars2svg, _exported_, None)
                if not callable(_target_):
                    continue    # a missing or extra-guarded name is the import test's report
                _why_ = _signature_problem(_target_, _call_)
                if _why_ is not None:
                    _problems_.append(f'docs/{_page_}:{_line_ + _call_.lineno} {_exported_}: {_why_}')
                _checked_ += 1
        self.assertEqual(_problems_, [], 'docs code passes arguments the API does not accept')
        self.assertGreater(_checked_, 0, 'no p2s calls found in the docs code blocks')

    def test_p2s_names_resolve(self) -> None:
        """Every `p2s.<name>` on the site exists, in prose as well as code."""
        _p2s_ = Polars2SVG()
        _missing_: dict[str, list[str]] = {}
        _seen_ = 0
        for _page_ in _pages():
            for _name_ in sorted(set(re.findall(r'\bp2s\.([A-Za-z_][A-Za-z0-9_]*)', _read(_page_)))):
                _seen_ += 1
                if not hasattr(_p2s_, _name_):
                    _missing_.setdefault(_name_, []).append(f'docs/{_page_}')
        self.assertEqual(_missing_, {}, 'the docs name p2s.<name> that a Polars2SVG instance does not have')
        self.assertGreater(_seen_, 0, 'no p2s.<name> mentions found under docs/')

    def test_imports_from_the_package_resolve(self) -> None:
        """Every `from polars2svg import X` in a docs block names a real export.

        Checked against the source rather than the installed extras, the same way
        as the api.md directives: a name behind an extra's guard is still a name
        the package exports.
        """
        _exported_ = _statically_exported()
        _bad_: list[str] = []
        _seen_ = 0
        for _page_, _line_, _body_ in _all_blocks():
            for _name_ in _package_imports(ast.parse(_body_)).values():
                _seen_ += 1
                if _name_ not in _exported_:
                    _bad_.append(f'docs/{_page_}:{_line_} imports {_name_}')
        self.assertEqual(_bad_, [], 'the docs import names polars2svg does not export')
        self.assertGreater(_seen_, 0, 'no `from polars2svg import` lines found in the docs blocks')

    def test_api_directives_name_exported_objects(self) -> None:
        """Each `::: polars2svg.<name>` in api.md is bound in polars2svg/__init__.py.

        mkdocs --strict would catch a dead one too, but only in production's
        docs.yml job, after the push.
        """
        _exported_ = _statically_exported()
        _directives_ = re.findall(r'^:::\s+(\S+)\s*$', _read('api.md'), flags=re.MULTILINE)
        self.assertGreater(len(_directives_), 0, 'no ::: directives found in docs/api.md')
        _bad_: list[str] = []
        for _path_ in _directives_:
            _parts_ = _path_.split('.')
            if _parts_[0] != 'polars2svg' or len(_parts_) < 2:
                _bad_.append(f'{_path_}: not a polars2svg.<name> path')
            elif _parts_[1] not in _exported_ and not os.path.exists(
                    os.path.join(_ROOT_, 'polars2svg', f'{_parts_[1]}.py')):
                _bad_.append(f'{_path_}: {_parts_[1]} is neither bound in polars2svg/__init__.py '
                             f'nor a polars2svg submodule')
        self.assertEqual(_bad_, [], 'docs/api.md documents objects the package does not export')


if __name__ == '__main__':
    unittest.main()
