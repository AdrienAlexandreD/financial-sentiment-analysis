"""Calendriers de cotation et conservation des cours, sans appel réseau."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.market import MarketDataFetcher


class MarketDataTests(unittest.TestCase):
    def setUp(self):
        self.market = MarketDataFetcher()

    def test_calendar_union_is_independent_of_asset_order(self):
        a = pd.DataFrame({"Close": [110, 100]}, index=["2026-03-04", "2026-03-02"])
        b = pd.DataFrame({"Close": [10, 12, 6]}, index=pd.date_range("2026-03-02", periods=3))
        first = self.market.get_daily_returns({"A": a, "B": b})
        second = self.market.get_daily_returns({"B": b, "A": a})
        pd.testing.assert_frame_equal(first, second, check_like=True)
        self.assertEqual(len(first), 3)
        self.assertEqual(first.A_session.tolist(), [True, False, True])
        self.assertTrue(pd.isna(first.A_return[1]))
        self.assertAlmostEqual(first.A_return[2], 0.1)
        self.assertAlmostEqual(first.B_return[2], -0.5)

    def test_missing_quote_does_not_invent_zero_or_bridge_a_gap(self):
        data = pd.DataFrame(
            {"Close": [10, np.nan, 12, 0, 7]},
            index=pd.date_range("2026-03-02", periods=5),
        )
        result = self.market.get_daily_returns({"A": data})
        self.assertTrue(result.A_session.all())
        self.assertTrue(result.A_return.iloc[[0, 1, 2, 4]].isna().all())
        self.assertEqual(result.A_return[3], -1)

    def test_open_and_close_with_yahoo_double_headers(self):
        data = pd.DataFrame(
            [[98.5, 100.0], [101.5, 103.0]],
            columns=pd.MultiIndex.from_tuples([("Open", "^GSPC"), ("Close", "^GSPC")]),
            index=pd.date_range("2026-03-06", periods=2, freq="B", tz="America/New_York"),
        )
        result = self.market.get_daily_returns({"SP500": data})
        self.assertEqual(result.date.dt.strftime("%Y-%m-%d").tolist(), ["2026-03-06", "2026-03-09"])
        self.assertEqual(result.SP500_open.tolist(), [98.5, 101.5])
        self.assertEqual(result.SP500_close.tolist(), [100.0, 103.0])
        self.assertAlmostEqual(result.SP500_return[1], 0.03)

    def test_duplicated_dates_are_rejected(self):
        data = pd.DataFrame({"Close": [1, 2]}, index=["2026-03-02"] * 2)
        with self.assertRaises(ValueError):
            self.market.get_daily_returns({"A": data})

    @patch("src.market.yf.download")
    def test_failed_series_do_not_hide_available_quotes(self, download):
        good = pd.DataFrame({"Close": [42]}, index=["2026-03-02"])
        download.side_effect = [OSError(), pd.DataFrame(), good]
        data = self.market.fetch_data({"A": "a", "B": "b", "C": "c"})
        self.assertEqual(list(data), ["C"])
        self.assertEqual(len(self.market.summary), 3)
        self.assertEqual(sum("indisponible" in line for line in self.market.summary), 2)
        self.assertEqual(list(self.market.get_daily_returns({})), ["date"])

    def test_export_has_one_date_column_and_never_overwrites(self):
        data = pd.DataFrame({"Close": [1.0, 2.0]}, index=["2026-03-02", "2026-03-03"])
        result = self.market.get_daily_returns({"A": data})
        with tempfile.TemporaryDirectory() as output:
            path = Path(output) / "market.csv"
            self.market.save_data(result, path)
            self.assertEqual(list(pd.read_csv(path)), list(result))
            with self.assertRaises(FileExistsError):
                self.market.save_data(result, path)
