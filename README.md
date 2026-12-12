# Le ton de la presse financière évolue-t-il avec la Bourse ?

Avec *Economic Sentiment Analyzer*, j’ai voulu comparer le ton des titres de presse en anglais aux variations du S&P 500, un indice boursier américain.

**Sur les 18 séances étudiées, aucun lien net ne se dégage.** Le 20 novembre 2026, les titres sont plutôt négatifs et l’indice perd 3,70 %. Le 23 novembre, le ton est encore un peu plus négatif et l’indice gagne 4,73 %. Ce sont les deux plus fortes variations de la période.

![Les 18 séances du 17 novembre au 11 décembre 2026. Les deux points orange correspondent à la plus forte hausse et à la plus forte baisse du S&P 500, toutes deux associées à des titres plutôt négatifs.](examples/2026-12-12/sp500.png)

## Que mesure le ton d’un titre ?

Le programme recueille des titres via Google Actualités. FinBERT, un modèle spécialisé dans les textes financiers, classe chaque titre en anglais. Voici deux exemples du 9 décembre 2026, en traduction abrégée.

| Média | Titre | Ton attribué par FinBERT |
|---|---|---|
| CNBC | La Fed relève ses taux. Quelles conséquences pour vos emprunts et votre épargne ? | Neutre |
| Reuters | Le S&P 500 clôture presque à l’équilibre après la hausse des taux de la Fed, qui en envisage d’autres | Négatif |

Le premier titre s’intéresse aux ménages. Le second décrit déjà la clôture du marché. **Qui réagit à qui ?** Un mouvement de Bourse peut lui-même donner le ton de la couverture médiatique.

## Peut-on se limiter aux titres parus avant l’ouverture ?

Pour [ce titre de Reuters](examples/2026-12-12/README.md#deux-titres-du-9-décembre), Google Actualités indique 5 h 56 à New York. Pourtant, le titre évoque la fin de la séance. Il est possible que l’article ait été mis à jour en conservant son heure de publication initiale.

Pour savoir ce que les lecteurs pouvaient réellement lire avant l’ouverture, je conserverais chaque matin une copie des titres tels qu’ils apparaissent à cet instant. C’est la prochaine amélioration que je testerais.

## Les données de l’expérience

Du 17 novembre au 11 décembre 2026, le programme a retenu **415 titres** après filtrage et suppression des doublons. Parmi eux, 352 correspondent aux 18 jours de cotation du S&P 500. Chaque point du graphique associe le score moyen des titres d’une journée à la variation de l’indice depuis la clôture précédente.

[Consulter les résultats et les limites de l’expérience](examples/2026-12-12/README.md) · [Lire le rapport](examples/2026-12-12/rapport.txt) · [Voir la première expérience de mars](results/README.md)

<details>
<summary>Comment lire les chiffres ?</summary>

Un titre neutre vaut zéro. Pour les autres, le signe indique le ton et la valeur absolue traduit la confiance du modèle dans ce classement. Un score de −0,80 ne mesure ni l’ampleur d’une baisse ni l’opinion des investisseurs.

| Variation du S&P 500 comparée au score du jour | Observations | Corrélation de Pearson |
|---|---:|---:|
| Le même jour | 18 | −0,08 |
| À la séance suivante | 17 | −0,41 |

Une corrélation proche de zéro indique ici que les deux séries évoluent peu ensemble de façon linéaire. La seconde estimation repose sur 17 observations seulement. Aucune des deux comparaisons ne permet de conclure que la presse influence le marché ou qu’elle permet de le prévoir.

</details>

<details>
<summary>Reproduire l’exemple ou lancer une nouvelle collecte</summary>

Avec Python 3.11, ouvrir un terminal dans le dossier contenant [main.py](main.py). Sous Windows avec PowerShell, les commandes suivantes recréent les résultats à partir des classements et des cours fournis. Après installation, cet exemple fonctionne hors ligne.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
.\.venv\Scripts\python.exe main.py --exemple
```

Pour interroger Google Actualités et Yahoo Finance sur une nouvelle période, installer les dépendances complètes. FinBERT est téléchargé au premier lancement.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Chaque exécution crée son propre dossier dans `runs/`. Le fichier `rapport.txt` accompagne les graphiques et les tableaux. En cas d’interruption, consulter `ECHEC.txt`. Les fichiers d’une collecte en ligne incluent les titres retenus et les exclusions motivées.

Sur macOS ou Linux, utiliser `python3` pour créer l’environnement et `.venv/bin/python` pour les commandes suivantes. Pour lancer les tests après installation complète, exécuter `python -m unittest discover -s tests` avec le Python de cet environnement.

</details>
