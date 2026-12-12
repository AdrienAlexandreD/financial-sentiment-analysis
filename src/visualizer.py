"""Restitution des observations quotidiennes et des comparaisons exploratoires."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import dates as mdates
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter


MARKETS = {
    "SP500_return": "S&P 500",
    "VIX_return": "Volatilité (VIX)",
    "TREASURY_10Y_return": "Taux à 10 ans",
    "DXY_return": "Dollar (DXY)",
    "GOLD_return": "Or",
}
SCORES = {
    "mean_score": "Score moyen",
    "positive_pct": "Part de titres positifs",
    "negative_pct": "Part de titres négatifs",
}
INK, BLUE, GREY, ORANGE = "#162F44", "#156981", "#D0DDE1", "#B74917"


def _number(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


def _quantity(count, unit):
    return f"{count} {unit}{'s' if count > 1 else ''}"


def _observations(merged):
    """Chaque actif a son propre calendrier et ses propres observations valides."""
    if merged is None or merged.empty:
        return
    for col in merged.filter(regex="_return$"):
        valid = np.isfinite(merged["mean_score"]) & np.isfinite(merged[col])
        yield col, merged.loc[valid]


def _sample(frame, unit):
    dates = pd.to_datetime(frame["date"])
    count = int(frame["num_articles"].sum())
    return (
        f"{_quantity(count, 'titre')} sur {_quantity(len(frame), unit)} "
        f"du {dates.min():%d/%m/%Y} au {dates.max():%d/%m/%Y} "
        f"· moyenne des scores journaliers {_number(frame['mean_score'].mean(), 4)}"
    )


def _sp500(results, *, lagged=False):
    """Un résultat descriptif même quand le test ne franchit pas le seuil."""
    horizon = "Séance suivante" if lagged else "Même séance"
    if results is not None and not results.empty:
        target = results["lag_days"].eq(1) if lagged else results["sentiment_metric"].eq("mean_score")
        rows = results[target & results["market_metric"].eq("SP500_return")]
        if not rows.empty:
            row = rows.iloc[0]
            label = f"{horizon} · {_quantity(row['n_observations'], 'paire')}"
            if row["status"] != "ok":
                return f"{label} · calcul impossible ({row['status']})."
            r = row["correlation" if lagged else "pearson_corr"]
            return f"{label} · corrélation de Pearson {_number(r, 3)}."
    return f"{horizon} · comparaison indisponible."


def _test_summary(results, label, adjusted, coefficient):
    if results is None or results.empty:
        return [f"{label} · aucune comparaison disponible."]
    valid = results[results["status"].eq("ok") & np.isfinite(results[adjusted])]
    selected = valid[valid[adjusted] < 0.05]
    if valid.empty:
        return [f"{label} · aucun test calculable sur les {len(results)} prévus."]
    lines = [
        f"{label} · {len(valid)} tests calculables sur {len(results)} prévus, "
        f"{len(selected)} sous le seuil de 5 % après correction."
    ]
    for row in selected.to_dict("records"):
        market = MARKETS.get(row["market_metric"], row["market_metric"])
        if "lag_days" in row:
            measure = f"Score moyen, décalage de {_quantity(row['lag_days'], 'séance')}"
        else:
            measure = SCORES[row["sentiment_metric"]]
        p = row[adjusted]
        probability = "< 0,001" if p < 0.001 else f"= {_number(p, 4)}"
        lines.append(
            f"  {measure} et {market} · {row['n_observations']} paires, "
            f"coefficient {_number(row[coefficient], 3)}, p ajustée {probability}"
        )
    return lines


def _style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors=INK)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GREY, linewidth=0.7)


class ResultVisualizer:
    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _save(self, fig, filename):
        fig.savefig(self.output_dir / filename, dpi=150, bbox_inches="tight")

    def plot_sentiment_timeline(self, daily_sentiment):
        """Une barre par date observée, sans relier les journées manquantes."""
        if daily_sentiment is None or daily_sentiment.empty:
            return

        dates = pd.to_datetime(daily_sentiment["date"])
        fig = Figure(figsize=(11, 6), layout="constrained")
        top, bottom = fig.subplots(2, 1, sharex=True)
        for ax in (top, bottom):
            _style(ax)
        scores = daily_sentiment["mean_score"]
        top.set_title("Ton moyen des titres par jour", loc="left", color=INK, weight="bold")
        top.bar(dates, scores, color=np.where(scores >= 0, BLUE, ORANGE))
        top.axhline(0, color=INK, linewidth=0.8)
        top.yaxis.set_major_formatter(lambda y, _: _number(y))

        bottom.set_title("Classement des titres", loc="left", color=INK, weight="bold")
        offset = np.zeros(len(dates))
        for col, label, color in (
            ("positive_pct", "Positif", BLUE),
            ("neutral_pct", "Neutre", GREY),
            ("negative_pct", "Négatif", ORANGE),
        ):
            shares = daily_sentiment[col].to_numpy()
            bottom.bar(dates, shares, bottom=offset, label=label, color=color)
            offset += shares
        bottom.set_ylim(0, 1)
        bottom.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        bottom.legend(loc="lower right", bbox_to_anchor=(1, 1), frameon=False, ncol=3)
        if (dates.max() - dates.min()).days < 9:
            bottom.set_xticks(dates)
        else:
            bottom.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=9))
        bottom.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m/%y"))
        self._save(fig, "sentiment_timeline.png")

    def plot_sp500(self, merged_data):
        """Montre les deux variations extrêmes de la période, sans choisir les dates à la main."""
        if "SP500_return" not in merged_data:
            return
        data = merged_data[["date", "mean_score", "SP500_return"]].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()
        if len(data) < 2 or data["SP500_return"].nunique() < 2:
            return
        dates = pd.to_datetime(data["date"])
        x, y = data["mean_score"], 100 * data["SP500_return"]
        fig = Figure(figsize=(10.5, 5.7), facecolor="#FDFCF9")
        fig.text(0.05, 0.9, "Le ton des titres et le S&P 500", fontsize=21,
                 fontfamily="serif", color=INK)
        fig.text(0.05, 0.83, f"{len(data)} séances du {dates.min():%d/%m/%Y} "
                 f"au {dates.max():%d/%m/%Y}   ·   Chaque point représente une séance.",
                 fontsize=12, color=INK)
        ax = fig.add_axes([0.11, 0.16, 0.84, 0.56], facecolor=fig.get_facecolor())
        _style(ax)
        ax.set_title("Variation depuis la clôture précédente", loc="left", color=INK, fontsize=11)
        ax.axhline(0, color=INK, lw=0.8)
        ax.axvline(0, color=INK, ls="--", lw=0.7)
        ax.scatter(x, y, color=BLUE, s=64, edgecolors="white", zorder=3)
        ax.margins(x=0.05, y=0.12)
        ax.xaxis.set_major_locator(MaxNLocator(7))
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.xaxis.set_major_formatter(lambda v, _: _number(v))
        ax.yaxis.set_major_formatter(lambda v, _: _number(v, 1) + " %")
        ax.set_xlabel("Score moyen des titres du jour", fontsize=12, color=INK, labelpad=10)
        for i in [y.idxmin(), y.idxmax()]:
            right = x[i] <= np.mean(ax.get_xlim())
            ax.scatter(x[i], y[i], color=ORANGE, marker="D", s=95, edgecolors="white", zorder=4)
            label = f"{dates[i]:%d/%m}    {y[i]:+.2f} %".replace(".", ",")
            ax.annotate(label, (x[i], y[i]), xytext=(16 if right else -16, 0),
                        textcoords="offset points", va="center", ha="left" if right else "right",
                        fontsize=12, color=ORANGE, weight="bold")
        self._save(fig, "sp500.png")

    def plot_sentiment_vs_market(self, merged_data):
        """Les points restent lisibles même si le score ne varie pas."""
        samples = [(col, data) for col, data in _observations(merged_data) if not data.empty]
        if not samples:
            return

        ncols = min(len(samples), 3)
        nrows = (len(samples) + ncols - 1) // ncols
        fig = Figure(figsize=(max(6, ncols * 4.2), nrows * 3.4 + 0.8), layout="constrained")
        axes = fig.subplots(nrows, ncols, squeeze=False).ravel()
        fig.suptitle("Ton des titres et marchés le même jour", color=INK, weight="bold")
        for ax, (col, data) in zip(axes, samples):
            _style(ax)
            ax.set_title(f"{MARKETS.get(col, col)} · {_quantity(len(data), 'séance')}", color=INK)
            ax.axhline(0, color=INK, linewidth=0.7)
            ax.scatter(data["mean_score"], data[col] * 100, s=36, color=BLUE, alpha=0.8)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.xaxis.set_major_formatter(lambda x, _: _number(x))
            ax.yaxis.set_major_formatter(lambda y, _: _number(y) + " %")
        if len(samples) < len(axes):
            for ax in axes[len(samples):]:
                ax.set_axis_off()
            axes[len(samples)].text(
                0.06, 0.54, "Chaque point représente une séance.\n\n"
                "La variation est exprimée en % de la\nclôture précédente. L’échelle verticale\n"
                "change selon l’indicateur.",
                color=INK, va="center", linespacing=1.5,
            )
        fig.supxlabel("Score moyen des titres du jour", fontsize=11, color=INK)
        fig.supylabel("Variation relative de l’indicateur", fontsize=11, color=INK)
        self._save(fig, "sentiment_vs_market.png")

    def plot_correlation_heatmap(self, correlation_results):
        if correlation_results is None or correlation_results.empty:
            return
        pivot = correlation_results.pivot(
            index="sentiment_metric", columns="market_metric", values="pearson_corr"
        )
        pivot = pivot.reindex(columns=correlation_results["market_metric"].unique())
        if not np.isfinite(pivot.to_numpy()).any():
            return

        palette = LinearSegmentedColormap.from_list("correlation", [ORANGE, "#FAFAF8", BLUE])
        fig = Figure(figsize=(max(8, 2 * len(pivot.columns) + 2), 4), layout="constrained")
        ax = fig.subplots()
        ax.set_title("Corrélations de Pearson le même jour", pad=15, color=INK, weight="bold")
        ax.imshow(pivot, cmap=palette, aspect="auto", vmin=-1, vmax=1)
        ax.set_xticks(range(len(pivot.columns)), [MARKETS.get(c, c) for c in pivot.columns])
        ax.set_yticks(range(len(pivot)), [SCORES.get(r, r) for r in pivot.index])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8, colors=INK)
        for (i, j), value in np.ndenumerate(pivot.to_numpy()):
            label = _number(value) if np.isfinite(value) else "—"
            ax.text(j, i, label, ha="center", va="center", weight="bold",
                    color="white" if abs(value) > 0.66 else INK)
        ax.set_xlabel(
            "Orange · sens opposés      Bleu · même sens      Tiret · calcul impossible",
            labelpad=16, color=INK,
        )
        self._save(fig, "correlation_heatmap.png")

    def generate_report(self, daily_sentiment, correlation_results, lagged_results, merged_data,
                        notes=None):
        """Distingue les jours de collecte des paires utilisées pour chaque indicateur."""
        warnings = [line for line in (notes or []) if line.startswith("Collecte partielle")]
        report = [
            "TON DES TITRES ET VARIATIONS DES MARCHÉS",
            *warnings,
            "",
            "Score moyen des titres et variation du S&P 500",
            _sp500(correlation_results),
            _sp500(lagged_results, lagged=True),
            "Un coefficient positif indique une tendance à évoluer dans le même sens.",
            "Une association ne démontre ni causalité ni capacité de prévision.",
            "Un titre peut commenter un mouvement déjà observé.",
            "",
            "Titres classés",
        ]
        if daily_sentiment is None or daily_sentiment.empty:
            report.append("Aucun titre classé.")
        else:
            report.append(_sample(daily_sentiment, "jour"))
        report.extend(["", "Séances avec un score et une variation disponibles le même jour"])
        samples = list(_observations(merged_data))
        if all(part.empty for _, part in samples):
            report.append("Aucune date commune exploitable entre les titres et les marchés.")
        for col, part in samples:
            detail = "Aucune séance exploitable" if part.empty else _sample(part, "séance")
            report.append(f"  {MARKETS.get(col, col)} · {detail}")

        report.extend([
            "", "Comparaisons exploratoires",
            "Pearson mesure le lien linéaire et Spearman compare les rangs.",
            "Les valeurs p de Spearman sont approximatives et fragiles sur de petits",
            "échantillons. Les séances successives peuvent aussi être dépendantes.",
            "La correction de Bonferroni tient compte du nombre de tests prévus",
            "dans chaque groupe. On retient les valeurs p ajustées inférieures à 5 %.",
            "",
        ])
        report.extend(_test_summary(correlation_results, "Même jour, Pearson",
                                    "pearson_pvalue_adj", "pearson_corr"))
        report.extend(_test_summary(correlation_results, "Même jour, Spearman",
                                    "spearman_pvalue_adj", "spearman_corr"))
        report.extend(_test_summary(lagged_results, "Séances suivantes, Pearson",
                                    "p_value_adj", "correlation"))
        if correlation_results is not None and not correlation_results.empty:
            report.append("Les tableaux correlations.csv et decalages.csv détaillent ces calculs.")
        if notes:
            report.extend(["", "Détails de l’analyse", *(n for n in notes if n not in warnings)])
        text = "\n".join(report) + "\n"
        (self.output_dir / "rapport.txt").write_text(text, encoding="utf-8")
        return text
