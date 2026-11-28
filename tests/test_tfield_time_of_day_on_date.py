#
# A t-field whose level reads the time of day (PT_Hp, PT_DoW_Hp, ...) on a Date column.
#
# PLANNING.md §5 C-tfield-date-subday-histop-xyp: timep refused it by name, but every
# other path failed inside polars with "`hour` operation not supported for dtype `date`",
# naming neither the level nor the column.  Measured 2026-11-28 on twelve paths -- not only
# the histop / xyp / smallp the entry named, but piep, histop and timep count= / color=, and
# linkp's time= too.  Each now raises InvalidSpecError naming both, before any polars call.
#
import datetime as dt
import unittest

import polars as pl

from polars2svg import Polars2SVG
from polars2svg.exceptions import InvalidSpecError
from polars2svg.p2s_enums import _TIME_OF_DAY_PERIODIC_


_TIME_OF_DAY_ = ('PT_m_d_Hp', 'PT_DoW_Hp', 'PT_DoW_H_Mp', 'PT_d_Hp', 'PT_d_H_Mp', 'PT_Hp',
                 'PT_H_Mp', 'PT_H_M_Sp', 'PT_Mp', 'PT_M_Sp', 'PT_Sp')


class TestTimeOfDayTFieldOnDate(unittest.TestCase):
    def setUp(self) -> None:
        self.p2s = Polars2SVG()
        self.df  = pl.DataFrame({'d': [dt.date(2024, 1, 1) + dt.timedelta(days=_i_) for _i_ in range(60)],
                                 'v': list(range(60)),
                                 'g': ['a', 'b', 'c'] * 20,
                                 'h': ['x', 'y', 'z', 'w'] * 15})

    def paths(self, df: pl.DataFrame, tf: str) -> dict:
        '''Every place a component builds a t-field expression from a user's column.'''
        p2s = self.p2s
        return {
            'histop bin_by':  lambda: p2s.histop(df, tf),
            'histop color=':  lambda: p2s.histop(df, 'g', color=tf),
            'histop count=':  lambda: p2s.histop(df, 'g', count=tf),
            'xyp x':          lambda: p2s.xyp(df, x=tf, y='v'),
            'xyp y':          lambda: p2s.xyp(df, x='v', y=tf),
            'xyp color=':     lambda: p2s.xyp(df, x='v', y='v', color=tf),
            'smallp':         lambda: p2s.smallp(df, tf, p2s.histop(bin_by='g')),
            'piep color=':    lambda: p2s.piep(df, 'g', color=tf),
            'piep count=':    lambda: p2s.piep(df, 'g', count=tf),
            'timep color=':   lambda: p2s.timep(df, 'd', color=tf),
            'timep count=':   lambda: p2s.timep(df, 'd', count=tf),
            'linkp time=':    lambda: p2s.linkp(df, [('g', 'h')], time=tf),
        }

    def test_the_table_names_exactly_the_time_of_day_levels(self) -> None:
        self.assertEqual(sorted(_e_.name for _e_ in _TIME_OF_DAY_PERIODIC_), sorted(_TIME_OF_DAY_))

    def test_every_path_refuses_a_time_of_day_level_by_name(self) -> None:
        for _name_ in _TIME_OF_DAY_:
            _tf_ = self.p2s.tField('d', getattr(self.p2s, _name_))
            for _path_, _call_ in self.paths(self.df, _tf_).items():
                with self.subTest(level=_name_, path=_path_):
                    with self.assertRaises(InvalidSpecError) as _ctx_:
                        _call_()._repr_svg_()
                    self.assertIn(_name_, str(_ctx_.exception))
                    self.assertIn('"d" is a Date column', str(_ctx_.exception))

    def test_every_other_level_still_draws_on_a_date_column(self) -> None:
        # The rule is "a Date has no hour", not "refuse Date": the linear sub-day levels
        # truncate a Date harmlessly and keep working outside timep's time axis.
        _others_ = [_e_ for _e_ in list(self.p2s.TimeLinearTypeP) + list(self.p2s.TimePeriodicTypeP)
                    if _e_.name not in _TIME_OF_DAY_]
        self.assertEqual(len(_others_), 16)
        for _e_ in _others_:
            for _path_, _call_ in self.paths(self.df, self.p2s.tField('d', _e_)).items():
                with self.subTest(level=_e_.name, path=_path_):
                    self.assertTrue(_call_()._repr_svg_().startswith('<svg'))

    def test_a_datetime_column_takes_every_time_of_day_level(self) -> None:
        _dft_ = self.df.with_columns(pl.col('d').cast(pl.Datetime))
        for _name_ in _TIME_OF_DAY_:
            for _path_, _call_ in self.paths(_dft_, self.p2s.tField('d', getattr(self.p2s, _name_))).items():
                with self.subTest(level=_name_, path=_path_):
                    self.assertTrue(_call_()._repr_svg_().startswith('<svg'))


if __name__ == '__main__':
    unittest.main()
