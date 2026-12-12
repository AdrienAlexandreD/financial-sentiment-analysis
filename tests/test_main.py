import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import main


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_no_old_charts_reused_after_empty_merge(self):
        old = self.root / "previous"
        old.mkdir()
        (old / "sentiment_vs_market.png").write_bytes(b"old")
        scores = pd.DataFrame({"date": ["2026-03-02"], "numeric_score": [0.8], "label": "positive"})
        returns = pd.DataFrame({"date": ["2026-03-03"], "SP500_return": [0.01]})
        target = self.root / "new"
        with patch("main.collect", return_value=(scores, returns)):
            with self.assertRaisesRegex(main.InsufficientData, "date commune"):
                main.run(target)
            with self.assertRaises(FileExistsError):
                main.run(old)
        self.assertEqual((old / "sentiment_vs_market.png").read_bytes(), b"old")
        self.assertTrue((target / "ECHEC.txt").exists())
        self.assertFalse((target / "rapport.txt").exists())
        self.assertFalse(list(target.glob("*.png")))

    def test_constant_series_fails_with_explanation(self):
        scores = pd.DataFrame({
            "date": pd.date_range("2026-03-02", periods=6), "numeric_score": 0, "label": "neutral"
        })
        returns = pd.DataFrame({"date": scores.date, "SP500_return": range(6)})
        with patch("main.collect", return_value=(scores, returns)):
            with self.assertRaisesRegex(main.InsufficientData, "non constantes"):
                main.run(self.root / "constant")
        result = pd.read_csv(self.root / "constant" / "correlations.csv")
        self.assertEqual(result.status[0], "série constante")

    def test_only_lag_is_calculable(self):
        dates = pd.bdate_range("2026-03-02", periods=6)
        scores = pd.DataFrame({
            "date": dates[:5], "numeric_score": [0.5, 0.6, 0.7, 0.8, 0.9], "label": "positive"
        })
        market = pd.DataFrame({"date": dates, "SP500_return": [None, .1, .2, .4, .3, .5]})
        target = self.root / "lag"
        with patch("main.collect", return_value=(scores, market)):
            report = main.run(target)
        self.assertIn("Séance suivante · 5 paires", report)
        self.assertFalse((target / "correlation_heatmap.png").exists())

    def test_pre_open_uses_open_instead_of_previous_close(self):
        table = pd.DataFrame({
            "date": ["2026-03-04", "2026-03-05", "2026-03-06"],
            "morning_count": [1, 0, 3], "morning_score": [-0.5, None, 0.8],
            "SP500_open": [100, 105, None], "SP500_close": [105, 99, 98],
        })
        result = main.before_open(table)
        self.assertEqual(result.date.tolist(), ["2026-03-04"])
        self.assertAlmostEqual(result.intraday_change[0], 0.05)

    def test_partial_feed_is_flagged_even_if_the_rest_succeeds(self):
        scores = pd.read_csv(main.EXAMPLE / "scores.csv")
        market = pd.read_csv(main.EXAMPLE / "market.csv")
        target = self.root / "partial"
        with patch("src.scraper.NewsScraper") as scraper, patch("src.market.MarketDataFetcher") as quotes:
            scraper.return_value.unavailable = ["stock market"]
            scraper.return_value.summary = ["stock market — échec de la collecte (HTTP 429)"]
            scraper.return_value.fetch_headlines.return_value = scores
            quotes.return_value.fetch_data.return_value = {"SP500": object()}
            quotes.return_value.default_tickers = {"SP500": "^GSPC"}
            quotes.return_value.get_daily_returns.return_value = market
            with patch("main.SentimentAnalyzer.__init__", return_value=None), patch(
                "main.SentimentAnalyzer.analyze_dataframe", return_value=scores
            ):
                report = main.run(target)
        self.assertIn("Collecte partielle", report.splitlines()[1])
        self.assertIn("stock market", report.splitlines()[1])
        self.assertIn("HTTP 429", report)

    def test_offline_example(self):
        target = self.root / "example"
        with patch("main.collect", side_effect=AssertionError("Collecte inattendue")):
            report = main.run(target, example=True)
        for filename in ["daily.csv", "market.csv", "correlations.csv", "decalages.csv",
                         "avant_ouverture.csv", "rapport.txt", "correlation_heatmap.png",
                         "sentiment_timeline.png", "sentiment_vs_market.png", "sp500.png"]:
            self.assertGreater((target / filename).stat().st_size, 0)
        self.assertIn("S&P 500", report)
        self.assertNotIn("ECHEC", report)
        self.assertEqual(len(pd.read_csv(target / "correlations.csv")), 15)
        self.assertEqual(len(pd.read_csv(target / "decalages.csv")), 25)
        for name in ("daily.csv", "correlations.csv", "decalages.csv", "avant_ouverture.csv"):
            pd.testing.assert_frame_equal(
                pd.read_csv(target / name), pd.read_csv(main.EXAMPLE / name), atol=1e-10
            )
