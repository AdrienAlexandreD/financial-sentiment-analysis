# Première expérience · mars 2026

[Retour au projet](../README.md) · [Expérience de décembre avec la collecte corrigée](../examples/2026-12-12/README.md)

Les graphiques de cette page utilisent les [classements du 22 mars](../data/sentiment_scores/sentiment_20260322.csv) et les [cours correspondants](../data/market_data/market_20260322.csv). Les données d’origine sont conservées pour comprendre les limites de cette première expérience.

Sur 441 entrées, 344 ont une date commune avec le S&P 500, soit 18 séances. La corrélation du jour même est de +0,33. À la séance suivante, elle est de −0,32 sur 17 paires. Ces chiffres sont trop incertains pour conclure à une relation durable.

![Les 4 et 18 mars, le score moyen est proche de −0,17 alors que les variations du S&P 500 sont de sens opposé.](ton-et-sp500-20260322.png)

## Ce que la première collecte a révélé

La recherche « S&P 500 » était tronquée à la lettre « S ». Le 20 mars, les deux seuls titres classés positifs portaient sur [une voiture](../data/sentiment_scores/sentiment_20260322.csv#L354) et [un match de basket](../data/sentiment_scores/sentiment_20260322.csv#L370). Le fichier ne conserve pas la requête d’origine de chaque titre. On ne peut donc pas déterminer exactement combien de résultats ont été affectés.

L’ancien programme conservait le nom du média dans le texte classé et perdait l’heure de publication. Les graphiques ont été recalculés à partir des scores archivés, sans reconstituer les heures manquantes ni modifier les titres après coup. La chronologie inclut les 26 jours de collecte, week-ends compris.

[Chronologie](sentiment_timeline.png) · [Les cinq indicateurs](sentiment_vs_market.png) · [Corrélations](correlation_heatmap.png)

Les archives du 21 et du 22 mars se chevauchent. Les additionner reviendrait à compter certaines observations deux fois. Les données de décembre portent sur une autre période et une sélection différente de titres. La différence entre les résultats ne peut donc pas être attribuée aux seules corrections du programme.
