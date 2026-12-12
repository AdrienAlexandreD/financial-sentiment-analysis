"""Comparer le ton quotidien des titres à des variations de marché."""

import argparse
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from src.correlator import SentimentMarketCorrelator
from src.sentiment import SentimentAnalyzer
from src.visualizer import ResultVisualizer


ROOT = Path(__file__).resolve().parent
EXAMPLE = ROOT / "examples" / "2026-12-12"


class InsufficientData(Exception):
    """Il manque des observations pour effectuer une comparaison."""


def collect(output, notes):
    from src.market import MarketDataFetcher
    from src.scraper import NewsScraper
    from src.sentiment import MODEL, REVISION

    print("Collecte des titres des 25 derniers jours terminés à New York…")
    scraper = NewsScraper()
    articles = scraper.fetch_headlines(days_back=25)
    notes.extend(scraper.summary)
    if scraper.unavailable:
        notes.append("Collecte partielle · recherches sans données : " + ", ".join(scraper.unavailable))
    scraper.excluded.to_csv(output / "exclusions.csv", index=False)
    if articles.empty:
        raise InsufficientData("Aucun titre exploitable après la collecte et le filtrage.")
    scraper.save_headlines(articles, output / "headlines.csv")
    notes.append(f"{len(articles)} titres retenus, {len(scraper.excluded)} entrées écartées.")

    market = MarketDataFetcher()
    prices = market.fetch_data(days_back=30)
    notes.extend(market.summary)
    missing = sorted(market.default_tickers.keys() - prices.keys())
    if missing:
        notes.append("Collecte partielle · cours indisponibles : " + ", ".join(missing))
    if not prices:
        raise InsufficientData("Aucun cours disponible auprès de Yahoo Finance.")
    returns = market.get_daily_returns(prices)
    market.save_data(returns, output / "market.csv")

    print(f"Classement de {len(articles)} titres avec FinBERT…")
    analyzer = SentimentAnalyzer()
    scored = analyzer.analyze_dataframe(articles)
    analyzer.save_results(scored, output / "scores.csv")
    errors = scored["numeric_score"].isna().sum()
    notes.append(f"Modèle {MODEL} (révision {REVISION}).")
    if errors:
        notes.append(f"Collecte partielle · {errors} titres non classés et exclus des moyennes.")
    return scored, returns


def before_open(merged):
    """Table descriptive pour les titres datés de minuit à 9 h 30 (exclu), à New York."""
    columns = ["date", "morning_count", "morning_score", "SP500_open", "SP500_close"]
    if not set(columns).issubset(merged):
        return pd.DataFrame()
    sample = merged[columns].replace([np.inf, -np.inf], np.nan).dropna()
    sample = sample[(sample["morning_count"] > 0) & (sample["SP500_open"] > 0)].copy()
    sample["intraday_change"] = sample["SP500_close"] / sample["SP500_open"] - 1
    return sample


def analyze(daily, returns, output, notes):
    if daily.empty:
        raise InsufficientData("Aucun classement valide. Consulter scores.csv.")
    daily.to_csv(output / "daily.csv", index=False)
    correlator = SentimentMarketCorrelator()
    merged = correlator.merge_data(daily, returns)
    if merged.empty:
        raise InsufficientData("Aucune date commune entre les titres et les cours.")

    same_day = correlator.compute_correlations()
    lagged = correlator.compute_lagged_correlations()
    same_day.to_csv(output / "correlations.csv", index=False)
    lagged.to_csv(output / "decalages.csv", index=False)
    if not any(table["status"].eq("ok").any() for table in (same_day, lagged)):
        raise InsufficientData(
            "Aucune comparaison calculable. Il faut au moins cinq paires valides "
            "et deux séries non constantes. Voir correlations.csv."
        )

    morning = before_open(merged)
    if not morning.empty:
        morning.to_csv(output / "avant_ouverture.csv", index=False)
        notes.extend([
            f"Avant l’ouverture à New York · {len(morning)} séances dans avant_ouverture.csv.",
            "Titres horodatés entre minuit et 9 h 29 inclus, puis variation entre ouverture",
            "et clôture. L’heure du flux peut différer de la première diffusion.",
        ])

    viz = ResultVisualizer(output)
    viz.plot_sp500(merged)
    viz.plot_sentiment_timeline(daily)
    viz.plot_sentiment_vs_market(merged)
    viz.plot_correlation_heatmap(same_day)
    return viz.generate_report(daily, same_day, lagged, merged, notes=notes)


def run(output, *, example=False):
    """Un nouveau dossier par exécution, y compris si une source est indisponible."""
    output.mkdir(parents=True, exist_ok=False)
    notes = []
    try:
        if example:
            scored = pd.read_csv(EXAMPLE / "scores.csv", float_precision="round_trip")
            returns = pd.read_csv(EXAMPLE / "market.csv", float_precision="round_trip")
            scored.to_csv(output / "scores.csv", index=False)
            returns.to_csv(output / "market.csv", index=False)
            notes.append(f"Exemple du {EXAMPLE.name}, à partir des classements et cours archivés.")
        else:
            scored, returns = collect(output, notes)
        daily = SentimentAnalyzer.get_daily_sentiment(scored)
        return analyze(daily, returns, output, notes)
    except Exception as error:
        failure = [f"Analyse interrompue · {error}", "Sorties incomplètes.", *notes]
        (output / "ECHEC.txt").write_text("\n".join(failure) + "\n", encoding="utf-8")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exemple", action="store_true", help="rejouer les données fournies hors ligne")
    args = parser.parse_args()
    output = ROOT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    print(f"Dossier de cette analyse : {output}")
    try:
        report = run(output, example=args.exemple)
    except Exception as error:
        print(f"Analyse interrompue · {error}", file=sys.stderr)
        return 1
    print(report)
    print(f"Rapport enregistré dans {output / 'rapport.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
