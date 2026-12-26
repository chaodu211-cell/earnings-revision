"""两盏灯：生效日、沿用、门槛。"""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lights as L

T = pd.Timestamp


class LightTests(unittest.TestCase):
    def setUp(self):
        self.days = pd.bdate_range("2025-01-01", "2026-06-30")
        self.px = pd.Series(100.0, self.days)       # 一直在一年高点

    def states(self, weekly):
        return L.states(self.px, weekly)

    def test_friday_report_takes_effect_on_the_next_trading_day(self):
        d = self.states([(T("2026-05-01"), 2.0, -1.0), (T("2026-05-08"), 2.0, 0.5), (T("2026-05-15"), 2.0, 0.0)])
        self.assertFalse(d.accel["2026-05-08"])
        self.assertTrue(d.accel["2026-05-11":"2026-05-15"].all())
        self.assertFalse(d.accel["2026-05-18":].any())      # 二阶导 0.00 不算 > 0
        self.assertEqual(L.segments(d.accel), [["2026-05-11", "2026-05-15"]])

    def test_top_light_needs_all_three_conditions(self):
        week = lambda x, a: self.states([(T("2026-05-01"), x, a)])
        self.assertTrue(week(1.0, -0.5).top["2026-05-04"])
        self.assertFalse(week(1.0, -0.49).top["2026-05-04"])
        self.assertFalse(week(0.0, -3.0).top["2026-05-04"])
        self.px["2026-05-04":] = 95.0                       # 离高点正好 5%
        self.assertFalse(week(1.0, -3.0).top["2026-05-04"])

    def test_missing_readings_carry_five_reports_then_go_dark(self):
        weeks = pd.date_range("2026-03-06", periods=8, freq="W-FRI")
        d = self.states([(weeks[0], 2.0, 1.0)] + [(w, None, None) for w in weeks[1:]])
        self.assertTrue(d.accel[weeks[5] + pd.Timedelta(days=3)])
        self.assertFalse(d.accel[weeks[6] + pd.Timedelta(days=3)])
        self.assertFalse(d.accel[:weeks[0]].any())

    def test_lights_go_dark_when_reports_stop_for_more_than_five_weeks(self):
        d = self.states([(T("2026-05-01"), 2.0, 1.0)])      # 之后再没有周报
        self.assertTrue(d.accel["2026-05-04":"2026-06-12"].all())       # 06-05 是停更的第 5 周
        self.assertFalse(d.accel["2026-06-15":].any())
        self.assertEqual(set(d.report["2026-05-04":]), {T("2026-05-01")})

    def test_page_now_uses_the_newest_report_before_it_has_a_trading_day(self):
        weekly = [(T("2025-01-03") + pd.Timedelta(weeks=k), 1.0, -1.0) for k in range(77)] + [(T("2026-06-26"), 1.0, 0.8)]
        p = L.page_data(self.px[:"2026-06-26"], weekly)
        self.assertTrue(p["now"]["accel"])
        self.assertFalse(p["now"]["top"])
        self.assertEqual((p["now"]["report"], p["now"]["close"], p["accel"]), ("2026-06-26", "2026-06-26", []))
        self.assertEqual(L.page_data(self.px, weekly)["accel"], [["2026-06-29", "2026-06-30"]])


if __name__ == "__main__":
    unittest.main()
