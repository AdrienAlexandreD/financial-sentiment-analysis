"""Classement des titres par FinBERT et moyennes par jour de publication."""

import os
from math import isfinite
from pathlib import Path

import pandas as pd


MODEL = "ProsusAI/finbert"
REVISION = "4556d13015211d73dccd3fdd39d39232506f3e43"
SIGNS = {"positive": 1, "negative": -1, "neutral": 0}
SCORE_FIELDS = ["label", "confidence", "numeric_score", "error"]


def _failure(reason):
    # Un classement indisponible ne doit jamais compter comme un avis neutre.
    return {"label": None, "confidence": None, "numeric_score": None, "error": reason}


def _score(result):
    label = result["label"]
    confidence = float(result["score"])
    if label not in SIGNS or not isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("Classement FinBERT invalide")
    return {
        "label": label,
        "confidence": confidence,
        "numeric_score": SIGNS[label] * confidence,
        "error": "",
    }


class SentimentAnalyzer:
    def __init__(self, *, classifier=None):
        # La lecture de l’exemple et les tests n’ont pas besoin de PyTorch.
        if classifier is not None:
            self.nlp = classifier
            return

        # La révision publiée contient les poids PyTorch. Éviter la demande
        # automatique de conversion à un service externe de Hugging Face.
        os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
        from transformers import pipeline

        self.nlp = pipeline("sentiment-analysis", model=MODEL, revision=REVISION)

    def analyze_headline(self, headline):
        if not isinstance(headline, str) or not headline.strip():
            return _failure("Titre vide")
        try:
            return _score(self.nlp(headline, truncation=True, max_length=512)[0])
        except Exception as exc:
            return _failure(f"Classement impossible ({type(exc).__name__})")

    def analyze_dataframe(self, df):
        """Classe par lots, puis réessaie un par un si un lot échoue."""
        rows = []
        batch_size = 16
        for start in range(0, len(df), batch_size):
            batch = df["title"].iloc[start:start + batch_size].tolist()
            try:
                if not all(isinstance(t, str) and t.strip() for t in batch):
                    raise ValueError("Titre vide")
                predictions = self.nlp(batch, batch_size=batch_size, truncation=True, max_length=512)
                if len(predictions) != len(batch):
                    raise ValueError("Résultats incomplets")
                scores = [_score(item) for item in predictions]
            except Exception:
                scores = [self.analyze_headline(title) for title in batch]
            rows.extend(scores)

        scores = pd.DataFrame(rows, columns=SCORE_FIELDS)
        return pd.concat([df.reset_index(drop=True), scores], axis=1)

    @staticmethod
    def get_daily_sentiment(df):
        """Les jours sans classement valide sont absents plutôt que ramenés à zéro."""
        valid = df.loc[df["label"].isin(SIGNS) & df["numeric_score"].notna()].copy()
        daily = valid.groupby("date").agg(
            mean_score=("numeric_score", "mean"),
            median_score=("numeric_score", "median"),
            num_articles=("numeric_score", "count"),
            positive_pct=("label", lambda x: (x == "positive").mean()),
            negative_pct=("label", lambda x: (x == "negative").mean()),
            neutral_pct=("label", lambda x: (x == "neutral").mean()),
        )
        if "published_at" in valid:
            stamps = pd.to_datetime(valid["published_at"], utc=True, errors="coerce")
            local = stamps.dt.tz_convert("America/New_York")
            early = valid[local.dt.hour * 60 + local.dt.minute < 9 * 60 + 30]
            morning = early.groupby("date")["numeric_score"].agg(
                morning_score="mean", morning_count="count"
            )
            daily = daily.join(morning)
            daily["morning_count"] = daily["morning_count"].fillna(0).astype(int)
        return daily.reset_index()

    @staticmethod
    def save_results(df, filename):
        filename = Path(filename)
        filename.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(filename, index=False, mode="x")
        return filename
