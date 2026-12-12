# Le ton des titres du 17 novembre au 11 décembre 2026

[Retour au projet](../../README.md) · [Rapport complet](rapport.txt) · [Graphique du S&P 500](sp500.png)

La collecte du 12 décembre couvre les 25 derniers jours civils terminés à New York. Sur 463 entrées reçues, le programme a écarté 11 titres hors période, 23 sans terme économique reconnu et 14 doublons. FinBERT a classé les 415 titres restants. Parmi eux, 352 correspondent aux 18 séances du S&P 500.

## Deux titres du 9 décembre

Ces deux exemples reprennent les intitulés en anglais enregistrés dans le flux. Le README en donne une traduction abrégée.

| Média | Heure indiquée à New York | Titre | Classement |
|---|---|---|---|
| [Reuters](scores.csv#L290) | 5 h 56 | S&P 500 finishes near flat after Fed raises rates, flags more hikes | Négatif |
| [CNBC](scores.csv#L311) | 14 h 01 | Fed raises rates: What it means for your credit cards, mortgages, car loans and savings | Neutre |

L’heure associée au premier titre est antérieure à l’ouverture alors que sa formulation commente la clôture. Les données collectées ne contiennent pas l’historique des modifications. L’intitulé visible au moment de la collecte a donc pu différer de celui publié à l’origine.

## Du titre à la moyenne du jour

Les [cinq recherches](../../src/scraper.py) portent sur la Bourse, le S&P 500, la Réserve fédérale, Wall Street et les indicateurs économiques. Les flux sont en anglais et ciblent les États-Unis. Ils donnent une sélection limitée de titres, y compris de médias étrangers. Le filtre par mots-clés peut retenir des articles hors sujet et en écarter de pertinents.

Le nom du média est séparé du texte avant classement. Lorsqu’un même titre réapparaît le même jour, seule sa première occurrence est retenue. Les formulations différentes d’une même information peuvent compter plusieurs fois.

Le modèle [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert/tree/4556d13015211d73dccd3fdd39d39232506f3e43) attribue une catégorie et un score de confiance. La moyenne quotidienne inclut les titres neutres avec une valeur de zéro. Les échecs de classement sont exclus. Aucun ne s’est produit dans cet exemple.

![Les 25 moyennes quotidiennes et la répartition des trois catégories de titres, week-ends compris.](sentiment_timeline.png)

Le 17 novembre compte 4 titres et le 9 décembre en compte 83. Les deux jours ont le même poids dans la corrélation. Une moyenne fondée sur quelques titres peut être très sensible à un article.

## Trois comparaisons à distinguer

- **Même séance.** Le score moyen du jour est rapproché de la variation de l’indice entre la clôture précédente et celle du jour. Les titres publiés après la clôture font partie de cette moyenne.
- **Séance suivante.** La comparaison suit les dates de cotation de chaque indicateur, même quand les titres manquent pour une date intermédiaire. Les décalages d’une à cinq séances restent exploratoires.
- **Avant l’ouverture.** Un [tableau séparé](avant_ouverture.csv) rapproche le score des titres horodatés entre minuit et 9 h 30 exclu, heure de New York, de la variation entre ouverture et clôture. Sur les 200 titres concernés, 118 portent exactement l’heure de 3 h 00. Les heures du flux ne prouvent pas que ces formulations étaient disponibles avant l’ouverture.

## Lire les résultats

| Comparaison pour le S&P 500 | Paires | Corrélation de Pearson | Valeur p brute |
|---|---:|---:|---:|
| Même séance | 18 | −0,078 | 0,758 |
| Séance suivante | 17 | −0,406 | 0,106 |

Le programme effectue 15 comparaisons le jour même pour chaque méthode (Pearson et Spearman), puis 25 comparaisons décalées avec Pearson. La correction de Bonferroni est appliquée séparément à chacun de ces trois groupes. Aucune comparaison ne franchit le seuil de 5 % après correction. Les résultats restent fragiles sur une période courte, avec des jours potentiellement dépendants.

[Voir les cinq indicateurs](sentiment_vs_market.png) · [Voir la matrice des corrélations](correlation_heatmap.png)

## Refaire le calcul

La commande `python main.py --exemple` repart des [415 classements](scores.csv) et des [cours de Yahoo Finance](market.csv). Le fichier des classements indique les heures, les médias et les recherches associées. Les textes et les liens de la collecte complète restent dans le dossier local de l’exécution. Ce mode permet de reproduire les calculs à partir des scores enregistrés sans réinterroger les sources.

Les [moyennes quotidiennes](daily.csv), [comparaisons du même jour](correlations.csv) et [comparaisons décalées](decalages.csv) permettent de vérifier les résultats. Les variations sont enregistrées sous forme décimale. Une valeur de 0,01 correspond à une hausse de 1 %.
