"""读图口径（chart_eps）：核对规则、两期之间的纯修正、和正文口径的衔接。"""
import math
import sys
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chart_eps as C
from analyze import time_roll


def bars(first, values, height=lambda v: 0.5 - v / 1000):
    return {first + i: (v, height(v)) for i, v in enumerate(values)}


class CheckTests(unittest.TestCase):
    OK = [102.3, 118.1, 119.0, 133.5, 161.5, 163.1, 139.7, 208.5, 219.2, 243.0]     # 2016 ~ 2025

    def test_accepts_consistent_reading(self):
        self.assertIsNone(C.check(bars(2016, self.OK), date(2024, 6, 7)))
        self.assertIsNone(C.check(bars(2016, self.OK), date(2025, 1, 3)))    # 1 月初还没有明年那根
        self.assertIsNone(C.check(bars(2016, self.OK), date(2023, 12, 15)))  # 年底画到后年

    def test_rejects_misread_digit_missing_year_and_wrong_span(self):
        wrong = bars(2016, self.OK)
        wrong[2023] = (279.2, wrong[2023][1])                                # 219.2 读成 279.2，标签高度没变
        self.assertIn("2023", C.check(wrong, date(2024, 6, 7)))
        gap = bars(2016, self.OK)
        del gap[2020]
        self.assertIn("年份不全", C.check(gap, date(2024, 6, 7)))
        self.assertIn("最后一年", C.check(bars(2016, self.OK), date(2026, 6, 5)))
        self.assertIn("年份不全", C.check({}, date(2026, 6, 5)))


class StepTests(unittest.TestCase):
    T = pd.Timestamp("2026-07-03")

    def test_unchanged_estimates_mean_no_revision(self):
        v = {2025: 270.0, 2026: 300.0, 2027: 345.0}
        self.assertEqual(C.step(self.T, v, v), 0)

    def test_uniform_revision_is_recovered_whatever_the_weights(self):
        then = {2026: 300.0, 2027: 345.0}
        now = {k: x * 1.01 for k, x in then.items()}
        self.assertAlmostEqual(C.step(self.T, now, then), math.log(1.01))

    def test_year_without_next_year_bar_uses_current_year_only(self):
        s = C.step(pd.Timestamp("2027-01-08"), {2026: 365.0, 2027: 430.0}, {2026: 366.0, 2027: 428.0, 2028: 480.0})
        self.assertAlmostEqual(s, math.log(430 / 428))
        self.assertIsNone(C.step(self.T, {2025: 270.0}, {2025: 270.0}))


class ChainTests(unittest.TestCase):
    """十周、每周真实上修 0.3%；正文 EPS 带四舍五入噪声，图上的数是准的。"""

    def setUp(self):
        self.grid = pd.date_range("2026-03-06", periods=10, freq="W-FRI")
        self.roll = time_roll(self.grid, pd.Series(0.15, self.grid))
        cum = self.roll.fillna(0).cumsum()
        self.true = pd.Series(300 * np.exp(0.003 * np.arange(10) + cum.values), self.grid)
        noise = np.array([0, .002, -.002, .0015, -.001, .0005, -.002, .001, -.0015, .002])
        self.text = self.true * np.exp(noise)
        self.charts = {f"{t:%Y-%m-%d}": {2026: 300 * math.exp(0.003 * i), 2027: 345 * math.exp(0.003 * i)} for i, t in enumerate(self.grid)}

    def pure(self, s):
        return (np.log(s).diff() - self.roll).iloc[1:]

    def test_no_charts_returns_text_unchanged(self):
        pd.testing.assert_series_equal(C.chain(self.text, self.roll, {}), self.text, check_freq=False)

    def test_weeks_before_first_chart_stay_on_text_and_later_weeks_follow_the_chart(self):
        charts = dict(list(self.charts.items())[3:])
        out = C.chain(self.text, self.roll, charts)
        np.testing.assert_allclose(out.iloc[:4], self.text.iloc[:4])
        np.testing.assert_allclose(self.pure(out).iloc[3:], 0.003, atol=1e-9)

    def test_missing_chart_week_uses_text_and_its_error_does_not_accumulate(self):
        gone = f"{self.grid[5]:%Y-%m-%d}"
        out = C.chain(self.text, self.roll, {k: v for k, v in self.charts.items() if k != gone})
        self.assertAlmostEqual(math.log(out.iloc[5] / out.iloc[4]), math.log(self.text.iloc[5] / self.text.iloc[4]))
        self.assertAlmostEqual(math.log(out.iloc[6] / out.iloc[4]), math.log(self.true.iloc[6] / self.true.iloc[4]))

    def test_no_report_week_stays_empty(self):
        text, gone = self.text.copy(), f"{self.grid[4]:%Y-%m-%d}"
        text.iloc[4] = np.nan
        out = C.chain(text, self.roll, {k: v for k, v in self.charts.items() if k != gone})
        self.assertTrue(math.isnan(out.iloc[4]))
        self.assertAlmostEqual(math.log(out.iloc[5] / out.iloc[3]), math.log(self.true.iloc[5] / self.true.iloc[3]))

    def test_chart_reported_before_text_extends_the_grid(self):
        out = C.chain(self.text.iloc[:-1], self.roll, self.charts)
        self.assertEqual(out.index[-1], self.grid[-1])
        self.assertAlmostEqual(self.pure(out).iloc[-1], 0.003)

    def test_misprinted_chart_is_ignored_for_that_week_only(self):
        """2018-10-19 那样：柱状图整体印高 1.5%，正文没动，下一期又回来。"""
        bad = f"{self.grid[5]:%Y-%m-%d}"
        charts = {**self.charts, bad: {k: v * 1.015 for k, v in self.charts[bad].items()}}
        out = C.chain(self.text, self.roll, charts)
        self.assertLess(abs(math.log(out.iloc[5] / self.true.iloc[5])), 0.006)
        self.assertAlmostEqual(math.log(out.iloc[6] / out.iloc[4]), math.log(self.true.iloc[6] / self.true.iloc[4]))

    def test_future_charts_do_not_change_earlier_weeks(self):
        early = C.chain(self.text, self.roll, dict(list(self.charts.items())[:7]))
        full = C.chain(self.text, self.roll, self.charts)
        pd.testing.assert_series_equal(early.iloc[:7], full.iloc[:7], check_freq=False)


class DataTests(unittest.TestCase):
    def test_shipped_file_is_complete_and_smooth(self):
        d = C.load()
        self.assertGreaterEqual(len(d), 455)
        for day, v in d.items():
            self.assertIn(int(day[:4]), v, day)
            if day[5:7] != "01":
                self.assertIn(int(day[:4]) + 1, v, day)
        c = C.by_friday()
        t = sorted(c)
        s = [C.step(b, c[b], c[a]) for a, b in zip(t, t[1:])]
        back = [f"{t[i + 1]:%Y-%m-%d}" for i in range(len(s) - 1) if abs(s[i]) > .01 and abs(s[i + 1]) > .01 and s[i] * s[i + 1] < 0]
        self.assertEqual(back, [], "单周跳 1% 以上、下一周又跳回来，多半是图印错了")


if __name__ == "__main__":
    unittest.main()
