"""Calculs des corrélations, y compris les deux collectes originales de mars."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.correlator import SentimentMarketCorrelator


DATA = Path(__file__).resolve().parents[1] / "data"


def march_sample(day):
    headlines = pd.read_csv(DATA / "sentiment_scores" / f"sentiment_202603{day}.csv")
    daily = headlines.groupby("date", as_index=False).agg(
        mean_score=("numeric_score", "mean"),
        positive_pct=("label", lambda labels: (labels == "positive").mean()),
        negative_pct=("label", lambda labels: (labels == "negative").mean()),
    )
    market = pd.read_csv(DATA / "market_data" / f"market_202603{day}.csv")
    return daily, market


class CorrelatorTests(unittest.TestCase):
    def setUp(self):
        self.correlator = SentimentMarketCorrelator()

    def test_merge_does_not_change_input_and_rejects_duplicate_days(self):
        scores = pd.DataFrame({"date": ["2026-03-01", "2026-03-02"], "mean_score": [0, 1]})
        market = pd.DataFrame({"date": ["2026-03-02"], "SP500_return": [0.1]})
        original_scores, original_market = scores.copy(), market.copy()
        merged = self.correlator.merge_data(scores, market)
        self.assertEqual(len(merged), 1)
        pd.testing.assert_frame_equal(scores, original_scores)
        pd.testing.assert_frame_equal(market, original_market)
        with self.assertRaises(ValueError):
            self.correlator.merge_data(scores, pd.concat([market, market]))

    def test_no_common_dates_yield_empty_tables_with_stable_schema(self):
        scores = pd.DataFrame({"date": ["2026-03-01"], "mean_score": [0]})
        market = pd.DataFrame({"date": ["2026-03-02"], "SP500_return": [0.1]})
        self.assertTrue(self.correlator.merge_data(scores, market).empty)
        for table in (self.correlator.compute_correlations(),
                      self.correlator.compute_lagged_correlations()):
            self.assertTrue(table.empty)
            self.assertIn("status", table)
            self.assertIn("n_observations", table)

    def test_invalid_pairs_are_not_reported_as_negative_results(self):
        df = pd.DataFrame({
            "date": pd.date_range("2026-03-02", periods=6), "mean_score": [0] * 6,
            "A_return": range(6), "B_return": [1, np.inf, 3, 5, np.nan, 7],
        })
        same = self.correlator.compute_correlations(df)
        lag = self.correlator.compute_lagged_correlations(df, max_lag=1)
        self.assertEqual(same.n_observations.tolist(), [6, 4])
        self.assertEqual(lag.n_observations.tolist(), [5, 3])
        for table in (same, lag):
            self.assertEqual(table.status.iloc[0], "série constante")
            self.assertIn("moins de 5", table.status.iloc[1])
            self.assertTrue(table.significant.isna().all())
        self.assertTrue(same.pearson_corr.isna().all())
        self.assertTrue(lag.p_value_adj.isna().all())

    def test_lag_uses_only_the_calendar_of_the_asset(self):
        dates = pd.bdate_range("2026-03-02", periods=8)
        scores = pd.DataFrame({"date": dates, "mean_score": [1, 2, 99, 3, 4, 5, 6, 7]})
        market = pd.DataFrame({
            "date": dates, "A_session": [True, True, False, True, True, True, True, True],
            "A_return": [np.nan, 1, np.nan, 2, 3, 4, 5, 6], "B_return": range(8),
        })
        self.correlator.merge_data(scores, market)
        lag = self.correlator.compute_lagged_correlations(max_lag=1).set_index("market_metric")
        self.assertEqual(lag.loc["A_return", "n_observations"], 6)
        self.assertEqual(lag.loc["B_return", "n_observations"], 7)
        self.assertAlmostEqual(lag.loc["A_return", "correlation"], 1.0)

    def test_missing_headlines_keep_the_next_market_session(self):
        scores, market = march_sample(22)
        merged = self.correlator.merge_data(scores[scores.date != "2026-03-03"], market)
        lag = self.correlator.compute_lagged_correlations(merged, max_lag=1)
        row = lag[lag.market_metric == "SP500_return"].iloc[0]
        self.assertEqual(row.n_observations, 16)
        self.assertAlmostEqual(row.correlation, -0.4647023876133981)

    def test_march_22_reproduces_18_sessions_without_rounding(self):
        merged = self.correlator.merge_data(*march_sample(22))
        same = self.correlator.compute_correlations(merged)
        lag = self.correlator.compute_lagged_correlations(merged)
        self.assertEqual((len(merged), len(same), len(lag)), (18, 15, 25))
        row = same[(same.sentiment_metric == "mean_score") & (same.market_metric == "SP500_return")].iloc[0]
        self.assertAlmostEqual(row.pearson_corr, 0.3331388568264197)
        self.assertAlmostEqual(row.pearson_pvalue, 0.1767, places=4)
        delayed = lag[(lag.lag_days == 1) & (lag.market_metric == "SP500_return")].iloc[0]
        self.assertEqual(delayed.n_observations, 17)
        self.assertAlmostEqual(delayed.correlation, -0.3247645135061932)

    def test_march_21_bonferroni_over_all_25_lags(self):
        self.correlator.merge_data(*march_sample(21))
        results = self.correlator.compute_lagged_correlations()
        self.assertEqual((results.p_value < 0.05).sum(), 3)
        self.assertFalse(results.significant.any())
        np.testing.assert_allclose(results.p_value_adj, np.minimum(1, results.p_value * 25))

    def test_pearson_and_spearman_are_separate_families(self):
        data = pd.DataFrame({
            "mean_score": range(8),
            "A_return": [1, 2, 3, 4, 5, 6, 7, 1000],
            "B_return": [0, 1, 2, 3, 4, 5, 8, 6],
        })
        results = self.correlator.compute_correlations(data)
        self.assertFalse(results.significant.iloc[0])
        self.assertTrue(results.spearman_significant.iloc[0])
        for method in ("pearson", "spearman"):
            p = method + "_pvalue"
            np.testing.assert_allclose(results[p + "_adj"], np.minimum(1, results[p] * 2))
