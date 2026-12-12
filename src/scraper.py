"""Collecte de titres anglophones dans les flux RSS de Google Actualités."""

import re
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

import pandas as pd
import requests


NEW_YORK = ZoneInfo("America/New_York")
RSS = "https://news.google.com/rss/search"
COLUMNS = ["title", "source", "date", "url", "published_at", "published_raw", "query"]

# Présélection explicite, appliquée au titre seul. Elle peut manquer des titres
# pertinents, d'où la conservation des exclusions pour relecture.
TOPICS = re.compile(
    r"\b(?:s\s*&\s*p|stocks?|equities|wall street|nasdaq|dow jones|dow|"
    r"russell 2000|bonds?|treasur(?:y|ies)|yields?|"
    r"federal reserve|fed|fomc|interest rates?|rate (?:cuts?|hikes?)|"
    r"inflation|deflation|cpi|pce|consumer prices?|gdp|econom(?:y|ic)|"
    r"recession|unemployment|jobs? (?:report|market|growth)|payrolls?|"
    r"layoffs?|jobless claims|labou?r market)\b",
    re.IGNORECASE,
)


class NewsScraper:
    QUERIES = [
        "stock market",
        "S&P 500",
        "Federal Reserve interest rates",
        "Wall Street economy",
        "inflation GDP jobs report",
    ]

    def __init__(self):
        self.summary = []
        self.unavailable = []
        self.excluded = pd.DataFrame(columns=COLUMNS + ["reason"])

    @staticmethod
    def _read_feed(query, start, end):
        # Le filtre exact se fait à New York. Une marge couvre les décalages
        # entre les dates interprétées par le moteur et l'heure locale.
        after = start - timedelta(days=1)
        before = end + timedelta(days=1)
        params = {
            "q": f"{query} after:{after} before:{before}",
            "hl": "en", "gl": "US", "ceid": "US:en",
        }
        # requests encode chaque valeur une seule fois, y compris le & de S&P.
        response = requests.get(RSS, params=params, timeout=(5, 15))
        response.raise_for_status()
        channel = ElementTree.fromstring(response.content).find("channel")
        if channel is None:
            raise ValueError("flux RSS sans canal")
        return channel.findall("item")

    @staticmethod
    def _parse_item(item, query):
        source = (item.findtext("source") or "").strip()
        title = (item.findtext("title") or "").strip()
        if source:
            title = title.removesuffix(f" - {source}")
        raw = (item.findtext("pubDate") or "").strip()
        try:
            stamp = parsedate_to_datetime(raw)
            published = stamp.astimezone(NEW_YORK) if stamp.tzinfo else None
        except (ValueError, TypeError, OverflowError):
            published = None
        return {
            "title": " ".join(title.split()),
            "source": source,
            "date": published.date() if published else None,
            "url": (item.findtext("link") or "").strip(),
            "published_at": published,
            "published_raw": raw,
            "query": query,
        }

    @staticmethod
    def _exclusion(row, start, end):
        if not row["title"]:
            return "titre absent"
        if row["date"] is None:
            return "date ou fuseau illisible"
        if not start <= row["date"] < end:
            return "hors période"
        if not TOPICS.search(row["title"]):
            return "aucun terme économique retenu"
        return None

    def fetch_headlines(self, days_back=25, *, today=None):
        """Couvre les derniers jours civils terminés à New York, hors jour en cours."""
        if days_back < 1:
            raise ValueError("Le nombre de jours doit être positif.")
        end = today or datetime.now(NEW_YORK).date()
        start = end - timedelta(days=days_back)
        self.summary = []
        self.unavailable = []
        candidates, excluded = [], []
        for query in self.QUERIES:
            try:
                items = self._read_feed(query, start, end)
            except (requests.RequestException, ElementTree.ParseError, ValueError) as exc:
                self.unavailable.append(query)
                response = getattr(exc, "response", None)
                reason = f"HTTP {response.status_code}" if response is not None else type(exc).__name__
                self.summary.append(f"{query} — échec de la collecte ({reason})")
                continue
            if not items:
                self.unavailable.append(query)
                self.summary.append(f"{query} — aucun résultat")
                continue
            count = 0
            for item in items:
                row = self._parse_item(item, query)
                reason = self._exclusion(row, start, end)
                if reason:
                    excluded.append({**row, "reason": reason})
                else:
                    candidates.append(row)
                    count += 1
            self.summary.append(
                f"{query} — {len(items)} reçus, {count} retenus avant dédoublonnage"
            )

        # Une reprise le même jour ne pèse qu'une fois. L'édition la plus
        # ancienne fournit l'heure, la source et le lien du titre retenu.
        first = {}
        for row in sorted(candidates, key=lambda x: x["published_at"].timestamp()):
            key = row["date"], row["title"].casefold()
            if key not in first:
                first[key] = row
                continue
            kept = first[key]
            if row["query"] not in kept["query"].split(" | "):
                kept["query"] += " | " + row["query"]
            excluded.append({**row, "reason": "titre déjà retenu ce jour"})

        self.excluded = pd.DataFrame(excluded, columns=COLUMNS + ["reason"])
        return pd.DataFrame(list(first.values()), columns=COLUMNS)

    @staticmethod
    def save_headlines(df, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, mode="x")
