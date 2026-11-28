"""docs/ is the mkdocs site published to GitHub Pages, and this file is its test.

The site builds from committed files: the docs.yml workflow runs `mkdocs build
--strict` and renders nothing, so every image on it is an SVG that someone ran
`docs/gen_examples.py` to produce and then committed.  Nothing re-rendered them,
so they went stale.  When this file was written, three of the nine
(xyp_scatter, smallp_facets, chordp_flows) no longer matched what the package
drew from the same code.  The README already had a test (test_readme.py); the
site had none.

Four properties, one class each:

1. **The committed SVGs are current.**  Every example is rendered again and
   compared byte for byte with the file the site serves.  The renderer is the
   one in this checkout, so a rendering change fails here until the SVGs are
   regenerated, the way an exact-SVG golden would.
2. **The example set is closed.**  Every SVG in docs/examples/ has a generator,
   every generated example is shown on some page, and every page's image is
   generated.
3. **The code beside each image is the code that drew it.**  On a component page
   each example image is followed by a python block.  Its p2s component calls
   must match the generator function's call for call: the same positional
   arguments and the same keywords, with the same values.  The data set-up is not
   compared, since the pages abbreviate it; the call is what a reader copies.
4. **The code blocks hold up.**  Every block parses.  Every `p2s.<name>` in the
   prose or the code exists.  Every keyword passed to a p2s call is one the
   callee accepts.  Every `::: polars2svg.<name>` directive names something the
   package exports.  A block that needs nothing beyond `p2s` and `pl` (the page's
   standing set-up) is executed.  The rest are fragments that use a `df` or
   `template` set up elsewhere; those are checked statically but not run.

docs/ is mirrored to production like the rest of the repo
(tools/diff_packaging_prod.sh lists it), so this test and the SVGs it checks
travel together.
"""
import ast
import builtins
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
from typing import Any

import polars as pl
from polars2svg import Polars2SVG

_HERE_      = os.path.dirname(os.path.abspath(__file__))
_ROOT_      = os.path.dirname(_HERE_)
_DOCS_      = os.path.join(_ROOT_, 'docs')
_EXAMPLES_  = os.path.join(_DOCS_, 'examples')
_GENERATOR_ = os.path.join(_DOCS_, 'gen_examples.py')
_INIT_      = os.path.join(_ROOT_, 'polars2svg', '__init__.py')

_REGENERATE_ = '.venv/bin/python docs/gen_examples.py'

# Keywords a generator passes that the page's snippet deliberately leaves out, by
# example.  Each one has to be present in the generator call and absent from the
# page; otherwise the entry is stale and the test says so.  Keep this as short as
# the pages allow: every entry is a place where a reader's copy does not draw the
# image they are looking at.
_GENERATOR_ONLY_KWARGS_: dict[str, dict[str, str]] = {
    'linkp_network.svg': {
        'pos': 'pins the node layout so the image is reproducible; the page says so in a comment',
    },
}

# The names every docs page assumes are already defined: getting-started.md sets
# them up once (`import polars as pl`, `p2s = Polars2SVG()`) and the other pages
# build on that.
_PAGE_SETUP_NAMES_ = frozenset({'p2s', 'pl'})

# A floor, not a count.  The executor runs only the blocks that need no
# outside data, so this guards against the classification silently drifting
# until nothing runs.  Raise it when blocks are added; lowering it means a
# block stopped being runnable, and the page should be fixed instead.
_MIN_EXECUTED_BLOCKS_ = 7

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


def _pages() -> list[str]:
    """Every markdown page of the site, as a path relative to docs/, sorted."""
    _found_: list[str] = []
    for _dir_, _subdirs_, _files_ in os.walk(_DOCS_):
        _subdirs_[:] = sorted(_d_ for _d_ in _subdirs_ if _d_ != '__pycache__')
        _found_.extend(os.path.relpath(os.path.join(_dir_, _f_), _DOCS_)
                       for _f_ in _files_ if _f_.endswith('.md'))
    return sorted(_found_)


def _read(rel: str) -> str:
    with open(os.path.join(_DOCS_, rel), encoding='utf-8') as _f_:
        return _f_.read()


def _code_blocks(md: str, lang: str = 'python') -> list[tuple[int, str]]:
    """Every fenced block of `lang`, as (1-based opening-fence line, body)."""
    _blocks_: list[tuple[int, str]] = []
    _cur_:    list[str] | None      = None
    _start_:  int                   = 0
    for _i_, _line_ in enumerate(md.split('\n'), start=1):
        if _cur_ is None:
            _m_ = re.match(r'^```(\w*)\s*$', _line_)
            if _m_ is not None and _m_.group(1) == lang:
                _cur_, _start_ = [], _i_
        elif _line_.strip() == '```':
            _blocks_.append((_start_, '\n'.join(_cur_)))
            _cur_ = None
        else:
            _cur_.append(_line_)
    return _blocks_


def _all_blocks() -> Iterator[tuple[str, int, str]]:
    """(page, line, body) for every python block on the site."""
    for _page_ in _pages():
        for _line_, _body_ in _code_blocks(_read(_page_)):
            yield _page_, _line_, _body_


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


def _free_names(tree: ast.AST) -> set[str]:
    """Names a block reads but never binds, builtins excluded.

    Flow-insensitive on purpose: a name bound anywhere in the block counts as
    bound.  That is enough to tell a self-contained block from a fragment.
    """
    _bound_:  set[str] = set()
    _loaded_: set[str] = set()
    for _n_ in ast.walk(tree):
        if isinstance(_n_, ast.Name):
            (_loaded_ if isinstance(_n_.ctx, ast.Load) else _bound_).add(_n_.id)
        elif isinstance(_n_, (ast.Import, ast.ImportFrom)):
            _bound_.update((_a_.asname or _a_.name).split('.')[0] for _a_ in _n_.names)
        elif isinstance(_n_, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _bound_.add(_n_.name)
        elif isinstance(_n_, ast.arg):
            _bound_.add(_n_.arg)
    return _loaded_ - _bound_ - set(dir(builtins))


def _first_difference(committed: str, fresh: str) -> str:
    """Where two SVG strings part, with some context, for a failure message."""
    _i_ = next((_k_ for _k_, (_a_, _b_) in enumerate(zip(committed, fresh)) if _a_ != _b_),
               min(len(committed), len(fresh)))
    _lo_ = max(0, _i_ - 60)
    return (f'first difference at character {_i_} '
            f'(committed {len(committed)} chars, fresh {len(fresh)}):\n'
            f'  committed: ...{committed[_lo_:_i_ + 60]!r}\n'
            f'  fresh:     ...{fresh[_lo_:_i_ + 60]!r}')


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
            for _name_, _maker_ in _examples().items():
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


# --------------------------------------------------------------------------- 3. snippets

class TestSnippetMatchesItsImage(unittest.TestCase):
    """The python block after each image on a component page makes the image's calls."""

    _IMAGE_ = re.compile(r'!\[[^\]]*\]\(\.\./examples/([A-Za-z0-9_.\-]+\.svg)\)')

    def _page_images(self, page: str) -> list[tuple[int, str, str | None]]:
        """(line, example, the first python block after it or None) for each image."""
        _md_     = _read(page)
        _blocks_ = _code_blocks(_md_)
        _images_ = [(_i_, _m_.group(1))
                    for _i_, _line_ in enumerate(_md_.split('\n'), start=1)
                    for _m_ in [self._IMAGE_.search(_line_)] if _m_ is not None]
        _out_: list[tuple[int, str, str | None]] = []
        for _k_, (_line_, _name_) in enumerate(_images_):
            _until_ = _images_[_k_ + 1][0] if _k_ + 1 < len(_images_) else 10 ** 9
            _body_  = next((_b_ for _l_, _b_ in _blocks_ if _line_ < _l_ < _until_), None)
            _out_.append((_line_, _name_, _body_))
        return _out_

    def test_component_page_snippets_match_their_generators(self) -> None:
        _components_ = frozenset(Polars2SVG()._COMPONENT_KWARGS_)
        _pages_ = [_p_ for _p_ in _pages()
                   if _p_.startswith('components' + os.sep) and not _p_.endswith('index.md')]
        self.assertGreater(len(_pages_), 0, 'no component pages found under docs/components/')

        _compared_ = 0
        for _page_ in _pages_:
            for _line_, _name_, _body_ in self._page_images(_page_):
                with self.subTest(image=f'docs/{_page_}:{_line_} {_name_}'):
                    self.assertIsNotNone(_body_, f'no python block follows {_name_} on docs/{_page_}')
                    assert _body_ is not None
                    self.assertIn(_name_, _examples(), f'{_name_} has no generator')
                    _maker_  = _examples()[_name_]
                    _source_ = textwrap.dedent(inspect.getsource(_maker_))
                    _gen_    = _component_calls(ast.parse(_source_), _components_)
                    _shown_  = _component_calls(ast.parse(_body_), _components_)

                    for _kw_ in _GENERATOR_ONLY_KWARGS_.get(_name_, {}):
                        self.assertTrue(any(_kw_ in _c_[2] for _c_ in _gen_),
                                        f'_GENERATOR_ONLY_KWARGS_ lists {_kw_}= for {_name_}, '
                                        f'but {_maker_.__name__} no longer passes it')
                        self.assertFalse(any(_kw_ in _c_[2] for _c_ in _shown_),
                                         f'_GENERATOR_ONLY_KWARGS_ lists {_kw_}= for {_name_}, '
                                         f'but the page shows it now: drop the entry')
                    _dropped_ = set(_GENERATOR_ONLY_KWARGS_.get(_name_, {}))
                    _gen_ = [(_m_, _a_, {_k_: _v_ for _k_, _v_ in _kw_.items() if _k_ not in _dropped_})
                             for _m_, _a_, _kw_ in _gen_]

                    self.assertGreater(len(_gen_), 0, f'{_maker_.__name__} makes no p2s component call')
                    self.assertEqual(
                        _shown_, _gen_,
                        f'the code beside {_name_} on docs/{_page_} is not the code that drew '
                        f'it ({_maker_.__name__} in docs/gen_examples.py). Make the two calls '
                        f'agree, then run `{_REGENERATE_}`.',
                    )
                    _compared_ += 1
        self.assertGreater(_compared_, 0, 'no example image on a component page was compared')


# --------------------------------------------------------------------------- 4. blocks

class TestCodeBlocks(unittest.TestCase):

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

    def test_self_contained_blocks_execute(self) -> None:
        """Run every block that needs nothing beyond the page set-up names.

        Each runs in a fresh namespace holding only `p2s` and `pl`, from a
        temporary working directory, so a block cannot lean on another's leftovers
        and a block that writes a file writes it somewhere disposable.
        """
        _ran_:       list[str] = []
        _fragments_: list[str] = []
        _skipped_:   list[str] = []
        _logger_ = logging.getLogger(_LOGGER_NAME_)
        _cwd_    = os.getcwd()
        with tempfile.TemporaryDirectory() as _tmp_:
            os.chdir(_tmp_)
            try:
                for _page_, _line_, _body_ in _all_blocks():
                    _where_ = f'docs/{_page_}:{_line_}'
                    _tree_  = ast.parse(_body_)
                    _needs_ = _free_names(_tree_) - _PAGE_SETUP_NAMES_
                    if _needs_:
                        _fragments_.append(f'{_where_} needs {sorted(_needs_)}')
                        continue
                    _ns_: dict[str, Any] = {'__name__': '__docs__', 'p2s': Polars2SVG(), 'pl': pl}
                    # count-color.md's block configures the package logger; put it back
                    # so the rest of the suite is not left logging at INFO to stderr.
                    _level_, _handlers_ = _logger_.level, list(_logger_.handlers)
                    try:
                        exec(compile(_tree_, _where_, 'exec'), _ns_)
                        _ran_.append(_where_)
                    except ImportError as _e_:
                        # Same rule as test_readme.py: only the package's own "install
                        # the extra" error is a skip; any other ImportError is a bug.
                        if 'polars2svg[' not in str(_e_):
                            raise
                        _skipped_.append(f'{_where_} ({_e_})')
                    except Exception as _e_:
                        self.fail(f'{_where_} -- a documented snippet raised '
                                  f'{type(_e_).__name__}: {_e_}\n\nThe block was:\n{_body_}')
                    finally:
                        _logger_.setLevel(_level_)
                        _logger_.handlers[:] = _handlers_
            finally:
                os.chdir(_cwd_)

        self.assertGreaterEqual(
            len(_ran_) + len(_skipped_), _MIN_EXECUTED_BLOCKS_,
            f'only {len(_ran_)} docs block(s) ran ({_ran_}); the rest were classed as '
            f'fragments:\n  ' + '\n  '.join(_fragments_),
        )
        self.assertGreater(len(_ran_), 0, f'every runnable docs block was skipped: {_skipped_}')

    def test_calls_pass_only_accepted_arguments(self) -> None:
        """A renamed or removed parameter fails here, fragment or not.

        Covers `p2s.<name>(...)` and calls of names imported from polars2svg
        (`FlowFieldBackground(...)`, `assertOutputContract(...)`).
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
