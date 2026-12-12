import unittest

import pandas as pd

from src.sentiment import SentimentAnalyzer


def classifier(text, **kwargs):
    if isinstance(text, list):
        return [classifier(item)[0] for item in text]
    if text == "error":
        raise RuntimeError("Échec simulé")
    score = {"positive": 0.8, "negative": 0.7, "neutral": 0.9}.get(text, float("nan"))
    return [{"label": text, "score": score}]


class SentimentTests(unittest.TestCase):
    def setUp(self):
        self.model = SentimentAnalyzer(classifier=classifier)

    def test_sign_and_neutrality(self):
        self.assertEqual(self.model.analyze_headline("positive")["numeric_score"], 0.8)
        self.assertEqual(self.model.analyze_headline("negative")["numeric_score"], -0.7)
        self.assertEqual(self.model.analyze_headline("neutral")["numeric_score"], 0)
        self.assertEqual(self.model.analyze_headline("neutral")["confidence"], 0.9)

    def test_errors_are_reported_and_do_not_dilute_scores(self):
        titles = ["positive", "error", "unknown", " ", None, "error"]
        data = pd.DataFrame({"title": titles, "date": ["2026-03-02"] * 5 + ["2026-03-03"]})
        scored = self.model.analyze_dataframe(data)
        self.assertEqual(scored.numeric_score.isna().sum(), 5)
        self.assertTrue(scored.error.iloc[1:].str.len().gt(0).all())
        daily = self.model.get_daily_sentiment(scored)
        self.assertEqual(len(daily), 1)
        self.assertEqual(daily.num_articles[0], 1)
        self.assertAlmostEqual(daily.mean_score[0], 0.8)
        self.assertEqual(daily.neutral_pct[0], 0)
        self.assertEqual(daily.positive_pct[0], 1)

    def test_empty_or_invalid(self):
        for titles in ([], ["error"]):
            frame = pd.DataFrame({"title": titles, "date": ["2026-04-04"] * len(titles)})
            scored = self.model.analyze_dataframe(frame)
            self.assertTrue(self.model.get_daily_sentiment(scored).empty)

    def test_new_york_opening_boundary_and_dst(self):
        # Passage à l’heure d’été aux États-Unis le 8 mars 2026.
        data = pd.DataFrame({
            "title": ["positive", "negative", "negative", "positive", "neutral"],
            "date": ["2026-03-06"] * 2 + ["2026-03-09"] * 2 + ["2026-03-10"],
            "published_at": ["2026-03-06T14:29Z", "2026-03-06T14:30Z",
                             "2026-03-09T13:29Z", "2026-03-09T13:30Z", "2026-03-10T18:20Z"],
        })
        daily = self.model.get_daily_sentiment(self.model.analyze_dataframe(data))
        self.assertEqual(daily.morning_count.tolist(), [1, 1, 0])
        self.assertEqual(daily.morning_score[:2].tolist(), [0.8, -0.7])
        self.assertTrue(pd.isna(daily.morning_score.iloc[-1]))
        self.assertEqual(daily.num_articles.tolist(), [2, 2, 1])
