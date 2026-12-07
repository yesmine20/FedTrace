# Protocole d'évaluation (B1)

## 1. But
Fixer des règles de mesure communes à A et B, et calculer des notes de référence avant d'avoir le système fédéré. Ces notes servent à juger plus tard le système fédéré, les attaques et la défense robuste.

## 2. Données
| Fichier | Rôle |
|---|---|
| `data/clinic_1/clinic_1.csv` | entraînement de la clinique 1 |
| `data/clinic_2/clinic_2.csv` | entraînement de la clinique 2 |
| `data/clinic_3/clinic_3.csv` | entraînement de la clinique 3 |
| `data/test/test.csv` | test commun (2 780 patients) |

- Les groupes de patients (`source_group_id`) du test sont absents des 3 cliniques (vérifié par `tests/test_data_split.py`).
- 61 variables : toutes les colonnes sauf `case_pseudo`, `source_group_id`, `Diagnosis` et `clinic`.
- Le test n'est jamais utilisé pour entraîner, ni pour calculer la moyenne et l'écart-type de standardisation.

## 3. Mesures (`federation/metrics.py`)
- `accuracy_6` : part de bons diagnostics sur les 6 classes.
- `accuracy_normal` : « Normal contre maladie ». Une confusion entre deux maladies ne compte pas comme erreur ; confondre un sain avec un malade, si.
- Chaque expérience est répétée avec 5 graines (0 à 4). Résultat = moyenne ± écart-type.

Repères sur le test :
| Repère | accuracy_6 |
|---|---|
| Hasard sur 6 classes | 0,167 |
| Toujours répondre la classe majoritaire du test | 0,212 |

## 4. Références
Modèle utilisé : régression logistique de scikit-learn (famille softmax, comme le modèle de A, mais avec régularisation et optimiseur différents). À chaque graine, 80 % des lignes d'entraînement sont tirées au hasard.

| Modèle de référence entraîné sur | accuracy_6 | accuracy_normal |
|---|---|---|
| 3 cliniques réunies (centralisé) | 0,296 ± 0,010 | 1,000 ± 0,000 |
| Clinique 1 seule | 0,343 ± 0,008 | 0,999 ± 0,000 |
| Clinique 2 seule | 0,254 ± 0,008 | 0,985 ± 0,002 |
| Clinique 3 seule | 0,345 ± 0,008 | 0,980 ± 0,001 |

## 5. Analyse non-IID
Part de chaque diagnostic dans chaque clinique :

| Diagnostic | Clinique 1 | Clinique 2 | Clinique 3 | Moyenne |
|---|---|---|---|---|
| Autoimmune orchitis | 0,263 | 0,193 | 0,074 | 0,177 |
| Graves' disease | 0,104 | 0,327 | 0,046 | 0,159 |
| Normal | 0,148 | 0,220 | 0,151 | 0,173 |
| Rheumatoid arthritis | 0,195 | 0,099 | 0,207 | 0,167 |
| Sjögren syndrome | 0,144 | 0,073 | 0,222 | 0,146 |
| Systemic lupus erythematosus (SLE) | 0,146 | 0,089 | 0,301 | 0,178 |

Distance de variation totale à la moyenne (0 = identique à la moyenne) : clinique 1 = 0,115 ; clinique 2 = 0,231 ; clinique 3 = 0,238.

Conséquence pour la défense robuste (B3) : une clinique honnête peut s'éloigner beaucoup de la moyenne. Le seuil τ doit être calibré sur des rounds sans attaque, pour ne pas écarter une clinique honnête.

## 6. Seuils acceptables (proposition, à valider avec A)
| Situation | Mesure | Seuil |
|---|---|---|
| Fédération sans attaque | `accuracy_normal` | au moins 0,95 |
| Fédération sans attaque | `accuracy_6` | au-dessus de 0,212 |
| Agrégation robuste contre moyenne pondérée, sans attaque | les deux mesures | écart d'au plus 0,02 |
| Avec attaque, moyenne pondérée | `accuracy_6` | baisse nette (l'attaque fonctionne) |
| Avec attaque, agrégation robuste | les deux mesures | écart d'au plus 0,02 par rapport au cas sans attaque |

Le seuil de 0,02 est du même ordre que l'écart entre graines (environ 0,01) : en dessous, on ne peut pas affirmer qu'il y a une différence.

## 7. Lecture et limites
- Normal contre maladie est presque parfait partout (0,98 à 1,00). La classe Normal est répartie de façon assez homogène entre les cliniques (15 % à 22 %), ce qui peut l'expliquer, sans que ce soit démontré.
- Les 5 maladies se distinguent mal sur ce jeu de données synthétique : `accuracy_6` reste entre 0,25 et 0,35. Ce n'est pas une performance clinique.
- Observation non expliquée : la clinique 1 seule (0,343) fait mieux que le modèle sur les 3 cliniques réunies (0,296).
- Les références utilisent la régression logistique de scikit-learn, pas le modèle du projet. Elles donnent un ordre de grandeur, pas la valeur exacte.

## 8. Évaluation du modèle fédéré

Le serveur fédéré est maintenant présent. Le script de campagne lance les trois configurations pour chaque graine avec les mêmes rounds et paramètres. Le tableau de référence centralisé/local ci-dessus reste indicatif : le modèle et l'optimiseur ne sont pas identiques à ceux de la fédération.

```powershell
python -m measures.experiment_suite --seeds 0 1 2 3 4 --rounds 20 --strategy fedavg
```

La campagne conserve ses journaux et identifiants dans `offchain/runs/`, écrit `measures/comparaison.json` et ne remplace pas le fichier d'historique courant. Les graines, le nombre de rounds et la stratégie sont modifiables par options.

Les commandes du serveur acceptent `--no-anchor` (fédération seule), `--anchor-models-only` (modèles et métriques seulement) et le mode complet par défaut (contributions, modèles et porte de certification). Les métriques et poids fédérés doivent rester comparables entre les trois modes pour une même graine.

Le mode « modèles seuls » omet volontairement les écritures et les identifiants de contributions. Il sert à estimer le coût d'ancrer les modèles; sa provenance clinique est incomplète et l'interface le signale.

## 9. Reproduire les résultats
```
pip install -r requirements.txt
python measures/baselines.py
python -m pytest -q tests
```
Résultat attendu des tests : tous passent (`tests/test_data_split.py` et `tests/test_evaluation.py`).

## 10. Mesures du registre et de la provenance

Pour un run ancré, mesurer le volume et le temps de lecture de la provenance avec :

```powershell
python -m measures.ledger_metrics ledger/runs/<run_id>.jsonl
```

La sortie fournit la taille du registre, le nombre et la taille moyenne des blocs, la profondeur de provenance et son temps de reconstruction sur cette machine. Comparer des runs séparés pour les configurations suivantes :

| Configuration | Commande | Ce qu'elle mesure |
|---|---|---|
| Fédération seule | `python -m federation.server --no-anchor --seed 0` | Temps et métriques sans écriture au registre |
| Modèles ancrés | `python -m federation.server --anchor-models-only --seed 0` | Coût d'ancrage des modèles et métriques uniquement |
| Contributions et porte | `python -m federation.server --seed 0` | Chaîne complète locale, avant tout diagnostic |

Chaque commande crée un `run_id` distinct. Pour construire un résumé à partir de runs lancés manuellement, fournir leurs identifiants :

```powershell
python -m measures.compare_configurations `
  --none <run_sans_ancrage_seed0> <run_sans_ancrage_seed1> <run_sans_ancrage_seed2> <run_sans_ancrage_seed3> <run_sans_ancrage_seed4> `
  --models <run_modeles_seed0> <run_modeles_seed1> <run_modeles_seed2> <run_modeles_seed3> <run_modeles_seed4> `
  --full <run_complet_seed0> <run_complet_seed1> <run_complet_seed2> <run_complet_seed3> <run_complet_seed4> `
  --output measures/comparaison.json
```

Le rapport calcule moyenne et écart-type des métriques finales, du temps moyen par round et du volume du registre. Chaque historique expose aussi `contribution_anchor_ms`, `model_anchor_ms` et `round_wall_ms`; les mesures de latence locale incluent l'écriture disque et ne prédisent pas le coût d'un réseau blockchain. Préciser le nombre de rounds, le nombre de cliniques, la taille du modèle et l'état du poste avec les résultats. Aucune valeur n'est annoncée avant l'exécution de ces commandes.

## 11. Campagne exécutée le 27 novembre 2026

La campagne a été exécutée sur trois cliniques, 20 rounds, FedAvg, 5 époques locales, `lr=0.1`, `l2=0.1`, avec les graines 0 à 4. Les empreintes de modèle et métriques sont identiques entre les trois modes pour chaque graine : le registre ne change donc pas l'entraînement. La dispersion de précision est nulle dans cette campagne honnête, car le chemin FedAvg est déterministe pour ces données et paramètres; ces cinq runs ne démontrent pas une variabilité statistique.

La précision finale moyenne vaut `accuracy_6 = 0.3097 ± 0.0000` et `accuracy_normal = 0.9964 ± 0.0000` dans chaque mode. Le temps moyen par round observé était de 40.8 ms sans ancrage, 64.2 ms avec ancrage des seuls modèles et 126.4 ms en mode complet. Les fichiers de registre moyens étaient respectivement absents, 19.7 kB et 66.9 kB. En mode complet, l'ancrage des contributions a pris en moyenne 69.9 ms par round et celui du modèle 24.7 ms.

Sur cette machine et ce registre local, le mode complet a donc ajouté environ 85.6 ms par round par rapport à la fédération seule; ce coût n'est pas négligeable pour ce petit modèle. Il comprend la signature, la validation locale, les écritures durables et la chaîne JSONL. Il ne mesure pas une blockchain réseau. Les cinq registres complets ont chacun passé la vérification de chaîne; chacun contient 21 modèles et 60 contributions. Les modèles des deux modes ancrés lient aussi leur empreinte au contrat de prétraitement hors chaîne.

Le rapport détaillé, les identifiants des 15 runs et les mesures par graine sont conservés dans `measures/comparaison.json`; les historiques et journaux par exécution se trouvent sous `offchain/runs/`.
