"""Comparaisons exploratoires du ton de la presse et des variations de marché."""

import numpy as np
import pandas as pd
from scipy import stats


MIN_PAIRS = 5
SENTIMENT_METRICS = ("mean_score", "positive_pct", "negative_pct")


def _by_date(frame):
    """Copie les données et refuse les doublons qui gonfleraient les effectifs."""
    dates = pd.to_datetime(frame["date"]).dt.normalize()
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError("Il faut une seule observation par date, sans date manquante.")
    return frame.assign(date=dates).set_index("date").sort_index()


def _statistics(scores, returns, *, ranks=False):
    """Les deux séries sont indexées par la date des titres, même avec décalage."""
    pairs = pd.concat([scores, returns], axis=1, join="inner")
    pairs = pairs.replace([np.inf, -np.inf], np.nan).dropna()
    n = len(pairs)
    if n < MIN_PAIRS:
        return n, f"moins de {MIN_PAIRS} observations", None, None
    if (pairs.nunique() < 2).any():
        return n, "série constante", None, None

    x, y = pairs.to_numpy(dtype=float).T
    pearson = stats.pearsonr(x, y)
    spearman = stats.spearmanr(x, y) if ranks else None
    if not np.isfinite(pearson).all() or (ranks and not np.isfinite(spearman).all()):
        return n, "résultat non fini", None, None
    return n, "ok", pearson, spearman


def _bonferroni(results, probability, decision):
    """Chaque famille compte toutes les comparaisons prévues, même non calculables."""
    adjusted = (results[probability].astype(float) * len(results)).clip(upper=1.0)
    results[probability + "_adj"] = adjusted
    results[decision] = adjusted.astype("Float64") < 0.05


class SentimentMarketCorrelator:
    def __init__(self):
        self.merged_data = None
        self._market = None

    def merge_data(self, sentiment_daily, market_returns):
        """Conserve le calendrier complet pour les décalages et joint les dates communes."""
        scores = _by_date(sentiment_daily)
        self._market = _by_date(market_returns)
        self.merged_data = scores.join(self._market, how="inner").reset_index()
        return self.merged_data

    def compute_correlations(self, df=None):
        """Tests du jour même, avec une famille par méthode de corrélation."""
        if df is None:
            df = self.merged_data
        rows = []
        if df is not None and not df.empty:
            for score in SENTIMENT_METRICS:
                if score not in df:
                    continue
                for metric in df.filter(regex="_return$"):
                    n, status, pearson, spearman = _statistics(df[score], df[metric], ranks=True)
                    rows.append({
                        "sentiment_metric": score,
                        "market_metric": metric,
                        "pearson_corr": pearson.statistic if pearson else np.nan,
                        "pearson_pvalue": pearson.pvalue if pearson else np.nan,
                        "spearman_corr": spearman.statistic if spearman else np.nan,
                        "spearman_pvalue": spearman.pvalue if spearman else np.nan,
                        "n_observations": n,
                        "status": status,
                    })

        results = pd.DataFrame(rows, columns=[
            "sentiment_metric", "market_metric", "pearson_corr", "pearson_pvalue",
            "spearman_corr", "spearman_pvalue", "n_observations", "status",
        ])
        _bonferroni(results, "pearson_pvalue", "significant")
        _bonferroni(results, "spearman_pvalue", "spearman_significant")
        return results

    def compute_lagged_correlations(self, df=None, max_lag=5):
        """Décale les variations par séance de l'actif, avant de rejoindre les titres.

        Utiliser merge_data sur la même instance pour conserver les séances sans titres.
        En appel direct, df doit inclure toutes les séances avec ou sans score.
        """
        if df is None:
            df = self.merged_data
        rows = []
        if df is not None and not df.empty:
            joined = _by_date(df)
            market = self._market if self._market is not None else joined
            for metric in joined.filter(regex="_return$"):
                name = metric.removesuffix("_return")
                variations = market[metric]
                if f"{name}_session" in market:
                    variations = variations[market[f"{name}_session"].eq(True)]
                elif f"{name}_close" in market:
                    # Archives de mars, antérieures au champ de présence en séance.
                    variations = variations[market[f"{name}_close"].notna()]
                for lag in range(1, max_lag + 1):
                    future = variations.shift(-lag)
                    n, status, pearson, _ = _statistics(joined["mean_score"], future)
                    rows.append({
                        "lag_days": lag,
                        "market_metric": metric,
                        "correlation": pearson.statistic if pearson else np.nan,
                        "p_value": pearson.pvalue if pearson else np.nan,
                        "n_observations": n,
                        "status": status,
                    })

        results = pd.DataFrame(rows, columns=[
            "lag_days", "market_metric", "correlation", "p_value", "n_observations", "status",
        ])
        _bonferroni(results, "p_value", "significant")
        return results.sort_values("lag_days", kind="stable", ignore_index=True)
