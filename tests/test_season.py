"""财报季灯：系数、月末怎么认、灯提前定好以后不变、门槛、页面数据。"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import season as S

P = lambda s: pd.Period(s, "M")


class SeasonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.close = S.closes()
        cls.f = S.judge(S.features(cls.close))

    def test_frozen_coefficients_are_the_1932_2006_fit(self):
        coef, mean = S.fit(self.f)
        for k in (True, False):
            np.testing.assert_allclose(coef[k], S.COEF[k], atol=6e-7)
        self.assertAlmostEqual(mean, S.MEAN, delta=6e-7)

    def test_history_is_complete(self):
        idx = self.close.index
        self.assertEqual((str(idx[0]), len(idx)), ("1927-12", (idx[-1] - idx[0]).n + 1))      # 一个月不缺
        self.assertTrue((self.close > 0).all())
        self.assertAlmostEqual(self.close[P("2006-12")], 1418.30)
        self.assertAlmostEqual(self.close[P("2020-03")], 2584.59)

    def test_only_finished_months_are_added(self):
        end = self.close.index[-1]
        daily = lambda last: pd.Series(7000.0, pd.bdate_range((end + 1).start_time, last))
        m = end + 1
        last_bday = pd.bdate_range(m.start_time, m.end_time)[-1]
        n = len(self.close)
        self.assertEqual(len(S.closes(daily(last_bday - pd.offsets.BDay(1)))), n)             # 还差一个交易日
        s = S.closes(daily(last_bday))
        self.assertEqual((len(s), s.index[-1], s.iloc[-1]), (n + 1, m, 7000.0))
        self.assertEqual(len(S.closes(daily(last_bday)[:-1])), n)                             # 月底那天休市：下个月有了收盘才认
        nxt = pd.concat([daily(last_bday)[:-1], pd.Series(7100.0, [last_bday + pd.offsets.BDay(1)])])
        self.assertEqual(S.closes(nxt).index[-1], m)
        gap = pd.Series(7000.0, pd.bdate_range((end + 2).start_time, (end + 3).end_time))     # 中间缺一个月就停
        self.assertEqual(S.closes(gap).index[-1], end)
        old = pd.Series(1.0, pd.bdate_range("2020-01-01", "2020-03-31"))                      # 仓库里已有的月份不被改写
        pd.testing.assert_series_equal(S.closes(old), self.close)

    def test_signal_uses_the_last_four_finished_newsy_months(self):
        r = self.close.pct_change()
        want = r[[P("2025-01"), P("2025-04"), P("2025-07"), P("2025-10")]].sum()
        for m in ("2025-11", "2025-12", "2026-01"):
            self.assertAlmostEqual(self.f.x[P(m)], want)
        self.assertNotAlmostEqual(self.f.x[P("2026-02")], want)                               # 1 月一过就换新的
        z = self.f.x.shift(-1)                                                                # 到当月末为止已知的 x
        self.assertAlmostEqual(self.f.z[P("2026-01")], (z[P("2025-12")] - z[:P("2025-12")].mean()) / z[:P("2025-12")].std())

    def test_lights_never_change_after_they_are_set(self):
        for cut in ("1999-10", "2008-11", "2015-01", "2020-03", "2026-09"):
            g = S.judge(S.features(self.close[:cut]))
            newsy = P(cut) + 1
            while newsy.month not in S.NEWSY:
                newsy += 1
            self.assertEqual(g.index[-1], newsy)                                              # 排到下一个财报月
            pd.testing.assert_frame_equal(g[["x", "z", "forecast", "on"]], self.f.loc[:newsy, ["x", "z", "forecast", "on"]], check_dtype=False)

    def test_threshold(self):
        f = S.judge(pd.DataFrame({"newsy": [True, True, False, False, False], "z": [0.39, 0.41, 0.15, 0.17, np.nan]}))
        self.assertEqual([None if pd.isna(v) else bool(v) for v in f.on], [True, False, False, True, None])

    def test_known_readings(self):
        on = self.f.on
        self.assertEqual([bool(on[P(m)]) for m in ("2007-07", "2008-09", "2018-12", "2022-05", "2026-11", "2026-12", "2027-01")],
                         [False, False, False, False, True, True, False])
        lit = on.loc["2007-01":"2026-10"].astype(bool)
        self.assertEqual((len(lit), int(lit.sum())), (238, 137))

    def test_page_data(self):
        end = self.close.index[-1]
        days = pd.bdate_range("2005-01-03", end.end_time)
        px = pd.Series(np.exp(np.arange(len(days)) * 0.001), days)
        p = S.page_data(pd.Series(100.0, days), px)
        months = [r[0] for r in p["rows"]]
        self.assertEqual(months, [str(m) for m in pd.period_range("2005-01", months[-1], freq="M")])
        self.assertEqual(p["now"], str(end + 1))                                              # 月末收盘之后，看下个月的灯
        self.assertEqual(S.page_data(pd.Series(100.0, days[:-1]))["now"], str(end))
        self.assertTrue(all(r[1] in (0, 1) and len(r) == 5 for r in p["rows"]))
        self.assertEqual((p["stat"]["on"], p["stat"]["off"], p["stat"]["since"]), (29, 29, "2007-01"))
        self.assertEqual(p["stat"]["days_on"] + p["stat"]["days_off"], (days >= "2007-01-01").sum())


if __name__ == "__main__":
    unittest.main()
