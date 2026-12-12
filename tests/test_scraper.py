"""Vérification hors ligne des requêtes et des règles de sélection."""

import unittest
from datetime import date, timedelta
from html import escape
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import requests

from src.scraper import NewsScraper


DAY = date(2026, 3, 21)
NOON = "Fri, 20 Mar 2026 16:00:00 GMT"


def feed(*rows):
    items = "".join(
        f"<item><title>{escape(title)}</title><source>{escape(source)}</source>"
        f"<pubDate>{stamp}</pubDate><link>https://example.org/{i}</link></item>"
        for i, (title, source, stamp) in enumerate(rows)
    )
    response = requests.Response()
    response.status_code = 200
    response._content = f"<rss><channel>{items}</channel></rss>".encode()
    return response


class ScraperTest(unittest.TestCase):
    def setUp(self):
        self.scraper = NewsScraper()
        self.scraper.QUERIES = ["S&P 500"]
        # Laisser requests construire l'URL, mais intercepter avant tout accès réseau.
        adapter = patch("requests.adapters.HTTPAdapter.send")
        self.send = adapter.start()
        self.addCleanup(adapter.stop)

    def test_request_preserves_ampersand_dates_and_timeout(self):
        self.send.return_value = feed(("S&P 500 slips - News", "News", NOON))
        titles = self.scraper.fetch_headlines(days_back=1, today=DAY)
        self.send.assert_called_once()
        request = self.send.call_args.args[0]
        params = parse_qs(urlsplit(request.url).query)
        self.assertEqual(params["q"], ["S&P 500 after:2026-03-19 before:2026-03-22"])
        self.assertEqual(params["gl"], ["US"])
        self.assertTrue(self.send.call_args.kwargs["timeout"])
        self.assertEqual(titles.title.tolist(), ["S&P 500 slips"])

    def test_completed_day_in_new_york(self):
        self.send.return_value = feed(
            ("Stocks A", "News", "Fri, 20 Mar 2026 03:59:59 GMT"),
            ("Stocks B", "News", "Fri, 20 Mar 2026 04:00:00 GMT"),
            ("Stocks C", "News", "Sat, 21 Mar 2026 01:00:00 GMT"),
            ("Stocks D", "News", "Sat, 21 Mar 2026 04:00:00 GMT"),
        )
        titles = self.scraper.fetch_headlines(days_back=1, today=DAY)
        self.assertEqual(titles.title.tolist(), ["Stocks B", "Stocks C"])
        self.assertEqual(titles.date.tolist(), [date(2026, 3, 20)] * 2)
        self.assertEqual(titles.published_at.iloc[1].hour, 21)
        self.assertEqual(titles.published_at.iloc[1].utcoffset(), timedelta(hours=-4))
        self.assertEqual(self.scraper.excluded.reason.tolist(), ["hors période"] * 2)

    def test_first_publication_keeps_provenance_by_local_day(self):
        self.scraper.QUERIES = ["S&P 500", "stock market"]
        self.send.side_effect = [
            feed(("Stocks rise - A", "A", NOON)),
            feed(
                ("Stocks rise - B", "B", "Fri, 20 Mar 2026 12:00:00 GMT"),
                ("Stocks rise - B", "B", "Thu, 19 Mar 2026 12:00:00 GMT"),
            ),
        ]
        titles = self.scraper.fetch_headlines(days_back=2, today=DAY)
        self.assertEqual(titles.title.tolist(), ["Stocks rise", "Stocks rise"])
        self.assertEqual(titles.source.tolist(), ["B", "B"])
        self.assertEqual(set(titles.iloc[1]["query"].split(" | ")), set(self.scraper.QUERIES))
        self.assertEqual(self.scraper.excluded.source.tolist(), ["A"])

    def test_no_topic_in_title_bad_date_missing_title(self):
        self.send.return_value = feed(
            ("A basketball game - Wall Street", "Wall Street", NOON),
            ("Stocks rise", "A", "not a date"),
            ("S&P 500 falls", "A", "Fri, 20 Mar 2026 11:00:00"),
            ("", "B", NOON),
        )
        titles = self.scraper.fetch_headlines(today=DAY)
        self.assertTrue(titles.empty)
        self.assertIn("date", titles.columns)
        self.assertEqual(len(self.scraper.excluded), 4)
        self.assertTrue(self.scraper.excluded.reason.notna().all())
        self.assertEqual(self.scraper.excluded.published_raw.iloc[1], "not a date")

    def test_empty_and_unavailable_feeds(self):
        failure = feed()
        failure.status_code = 503
        malformed = feed()
        malformed._content = b"<rss>"
        self.scraper.QUERIES = ["a", "b", "c", "d"]
        self.send.side_effect = [requests.Timeout(), failure, malformed, feed()]
        titles = self.scraper.fetch_headlines(today=DAY)
        self.assertTrue(titles.empty)
        self.assertEqual(len(self.scraper.summary), 4)
        self.assertEqual(self.scraper.unavailable, self.scraper.QUERIES)
        self.assertIn("HTTP 503", self.scraper.summary[1])
        self.assertTrue(all("échec" in line for line in self.scraper.summary[:3]))
        self.assertIn("aucun résultat", self.scraper.summary[-1])

    def test_partial_failure_keeps_successful_feed(self):
        self.scraper.QUERIES = ["stock market", "S&P 500"]
        self.send.side_effect = [requests.Timeout(), feed(("S&P 500 falls", "A", NOON))]
        titles = self.scraper.fetch_headlines(today=DAY)
        self.assertEqual(titles.title.tolist(), ["S&P 500 falls"])
        self.assertIn("stock market", self.scraper.summary[0])
        self.assertEqual(self.scraper.unavailable, ["stock market"])


if __name__ == "__main__":
    unittest.main()
