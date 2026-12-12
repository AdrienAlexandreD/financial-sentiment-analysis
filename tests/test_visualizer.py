import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.correlator import SentimentMarketCorrelator
from src.visualizer import ResultVisualizer


class VisualizerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.viz = ResultVisualizer(self.out)
        self.daily = pd.DataFrame({
            "date": pd.date_range("2026-03-01", periods=8),
            "num_articles": [3, 1, 1, 1, 1, 1, 1, 2],
            "mean_score": np.arange(8) / 10,
            "positive_pct": 1.0,
            "negative_pct": 0.0,
            "neutral_pct": 0.0,
        })

    def test_timeline_has_bars_only_on_observed_dates(self):
        days = self.daily.iloc[[0, 3]]
        with patch.object(self.viz, "_save") as save:
            self.viz.plot_sentiment_timeline(days)
        figure, filename = save.call_args.args
        self.assertEqual(filename, "sentiment_timeline.png")
        upper, lower = figure.axes
        self.assertEqual(len(lower.patches), 3 * len(days))
        self.assertAlmostEqual(upper.patches[1].get_x() - upper.patches[0].get_x(), 3)

    def test_no_data_no_charts_and_explicit_warning(self):
        empty = pd.DataFrame()
        self.viz.plot_sentiment_timeline(empty)
        self.viz.plot_sentiment_vs_market(empty)
        self.viz.plot_correlation_heatmap(empty)
        text = self.viz.generate_report(self.daily, empty, empty, empty)
        self.assertIn("Aucune date commune", text)
        self.assertNotIn("sous le seuil", text)
        self.assertEqual(list(self.out.glob("*.png")), [])

    def test_flat_scores_do_not_create_a_trend_or_an_invalid_matrix(self):
        flat = self.daily.assign(mean_score=0, positive_pct=0, neutral_pct=1)
        merged = flat.assign(SP500_return=np.arange(8) / 100)
        results = SentimentMarketCorrelator().compute_correlations(merged)
        self.viz.plot_sentiment_vs_market(merged)
        self.viz.plot_correlation_heatmap(results)
        self.assertTrue((self.out / "sentiment_vs_market.png").is_file())
        self.assertFalse((self.out / "correlation_heatmap.png").exists())
        text = self.viz.generate_report(flat, results, None, merged)
        self.assertIn("calcul impossible", text)
        self.assertNotIn("nan", text.lower())

    def test_report_distinguishes_calendars_and_tests(self):
        # L'ordre est strictement croissant malgré une relation non linéaire.
        merged = self.daily.assign(
            SP500_return=[0, .01, .02, .03, .04, .05, .06, 3.0],
            VIX_return=[np.nan, .1, .2, .3, .4, .5, .6, np.inf],
        )
        correlator = SentimentMarketCorrelator()
        scores = correlator.compute_correlations(merged)
        lags = correlator.compute_lagged_correlations(merged)
        text = self.viz.generate_report(self.daily, scores, lags, merged, notes=["Essai local"])
        self.assertEqual(text, (self.out / "rapport.txt").read_text(encoding="utf-8"))
        self.assertIn("Essai local", text)
        self.assertIn("11 titres sur 8 jours", text)
        self.assertIn("VIX) · 6 titres sur 6 séances du 02/03/2026 au 07/03/2026", text)
        self.assertIn("Séance suivante · 7 paires", text)
        self.assertIn("Même jour, Spearman · 2 tests calculables sur 6 prévus, 2 sous", text)
        self.assertIn("Même jour, Pearson · 2 tests calculables sur 6 prévus, 1 sous", text)
        self.assertIn("Bonferroni", text)
        self.assertNotIn("pouvoir prédictif", text.lower())
        self.viz.plot_correlation_heatmap(scores)
        self.assertTrue((self.out / "correlation_heatmap.png").exists())
