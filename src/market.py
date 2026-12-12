"""Cours quotidiens de Yahoo Finance et variations entre clôtures."""

from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf


def _price(frame, field):
    """Accepte les colonnes simples et les doubles en-têtes de yfinance."""
    values = frame[field]
    if isinstance(values, pd.DataFrame):
        if values.shape[1] != 1:
            raise ValueError(f"Plusieurs actifs dans la colonne {field}.")
        values = values.iloc[:, 0]
    return pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)


class MarketDataFetcher:
    def __init__(self):
        self.default_tickers = {
            "SP500": "^GSPC",
            "VIX": "^VIX",
            "TREASURY_10Y": "^TNX",
            "DXY": "DX-Y.NYB",
            "GOLD": "GC=F",
        }
        self.summary = []

    def fetch_data(self, tickers=None, days_back=30):
        """Exclut la journée en cours à New York, même après la clôture."""
        if days_back < 1:
            raise ValueError("La période doit couvrir au moins un jour.")
        if tickers is None:
            tickers = self.default_tickers

        end = datetime.now(ZoneInfo("America/New_York")).date()
        start = end - timedelta(days=days_back)
        self.summary = []
        all_data = {}
        for name, symbol in tickers.items():
            try:
                data = yf.download(
                    symbol,
                    start=start.isoformat(),
                    end=end.isoformat(),
                    auto_adjust=True,
                    progress=False,
                    timeout=15,
                )
                if data.empty or "Close" not in data or _price(data, "Close").isna().all():
                    message = f"{name} indisponible, aucune clôture exploitable."
                else:
                    all_data[name] = data
                    detail = "1 séance reçue" if len(data) == 1 else f"{len(data)} séances reçues"
                    message = f"{name} — {detail}."
            except Exception as error:
                message = f"{name} indisponible ({type(error).__name__})."
            self.summary.append(message)
            print(message)
        return all_data

    def get_daily_returns(self, market_data):
        """Calcule sur le calendrier propre à chaque actif, puis réunit les dates."""
        series = []
        for name, data in market_data.items():
            if data.empty:
                continue
            # Les étiquettes de séance de Yahoo sont des dates locales.
            index = pd.to_datetime(data.index).tz_localize(None).normalize()
            if index.hasnans or not index.is_unique:
                raise ValueError(f"Dates de cotation invalides ou dupliquées pour {name}.")
            prices = data.set_axis(index).sort_index()
            close = _price(prices, "Close")
            daily = pd.DataFrame(index=prices.index)
            daily[f"{name}_session"] = True
            if name == "SP500" and "Open" in prices:
                daily[f"{name}_open"] = _price(prices, "Open")
            daily[f"{name}_close"] = close
            # Une clôture manquante rend deux variations successives inconnues.
            daily[f"{name}_return"] = close.pct_change(fill_method=None).replace(
                [np.inf, -np.inf], np.nan
            )
            series.append(daily)

        if not series:
            return pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]")})
        returns = pd.concat(series, axis=1, join="outer", sort=True)
        for col in returns.filter(regex="_session$"):
            returns[col] = returns[col].notna()
        return returns.rename_axis("date").reset_index()

    def save_data(self, returns_df, filename):
        """Exige un nouveau chemin pour éviter d'écraser une collecte précédente."""
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        returns_df.to_csv(path, index=False, mode="x")
        return str(path)
