# Audit et évaluation RF Soft Voting — FedTrace

Date : 2 décembre 2026. Cette note distingue l'état observé du projet, l'expérience mesurée et les limites de l'intégration.

## Résumé de décision

Le chemin RF est ajouté comme une famille de modèle distincte afin de préserver le classifieur historique et ses signatures. Les expériences utilisent trois clients simulés et une agrégation des probabilités. Sur le dataset externe, le Soft Voting pondéré atteint 82,85 % d'accuracy et 0,824 de F1 macro. Le modèle RF centralisé atteint 0,840 de F1 macro sur le même holdout. Le Soft Voting est donc une preuve de faisabilité fédérée, pas un gain de performance sur le centralisé.

Le nouveau dataset ne se raccorde pas directement aux six classes FedTrace : il possède sept labels, dont trois n'existent pas dans FedTrace et deux labels historiques absents du dataset externe. Aucun mapping ni fusion automatique n'est effectué. Les clients de l'expérience sont des partitions synthétiques : le classeur ne fournit pas l'hôpital, le site ni un identifiant patient.

## Audit FedTrace existant

- Le modèle est une régression logistique softmax, avec `W` de forme `(61, 6)` et `b` de forme `(6,)`.
- L'entraînement local est dans `federation/client.py`, à partir de `federation/model.py::train_local`.
- `federation/server.py` orchestre les rounds et implémente FedAvg et la médiane robuste. Les paramètres sérialisés sont des tableaux `W`/`b` dans NPZ.
- `fingerprint/model_hash` calcule l'empreinte des paramètres. Les records sont signés Ed25519 sur JSON canonique, puis ancrés dans le registre JSONL local ou envoyés à l'adaptateur Fabric.
- `verification/service.py::AuditService` vérifie la certification et produit le diagnostic. L'adaptateur Fabric ne constitue pas, à lui seul, un réseau Fabric.
- Les six classes historiques (`data/labels.json`) sont : Autoimmune orchitis, Graves' disease, Normal, Rheumatoid arthritis, Sjögren syndrome et Systemic lupus erythematosus (SLE).
- L'accuracy historique d'environ 30 % après cinq rounds est l'observation fournie pour la mission; elle n'a pas été recalculée pendant cette campagne.

## Audit du dataset externe

Source : [Harvard Dataverse, version 3, CC0-1.0](https://doi.org/10.7910/DVN/VM4OR3). Le projet d'origine et son notebook sont référencés sur [GitHub](https://github.com/nabilaHouam/autoimmune-disease-classification); l'article associé est [DOI 10.1016/j.dib.2025.111623](https://doi.org/10.1016/j.dib.2025.111623).

Le classeur contient 12 085 lignes, 14 variables d'entrée et la cible `Disease`. Il ne contient pas de colonne d'établissement ou d'identifiant patient. Il n'y a aucune ligne dupliquée exacte. L'expérience utilise une séparation stratifiée fixe train/test 80/20, seed 42 : 9 668 observations d'entraînement et 2 417 de test. Une séparation par patient ou établissement n'est pas vérifiable faute d'identifiants.

Variables numériques : `Age`, `ESR`, `CRP`, `RF`, `Anti-CCP`, `C3`, `C4`. Variables catégorielles : `Gender`, `HLA-B27`, `ANA`, `Anti-Ro`, `Anti-La`, `Anti-dsDNA`, `Anti-Sm`.

| Classe externe | Lignes |
| --- | ---: |
| Rheumatoid Arthritis | 2 848 |
| Ankylosing Spondylitis | 2 127 |
| Sjögren's Syndrome | 1 852 |
| Psoriatic Arthritis | 1 783 |
| Normal | 1 604 |
| Systemic Lupus Erythematosus | 1 355 |
| Reactive Arthritis | 516 |

Valeurs manquantes : `ESR` 1 088, `CRP` 2 417, `RF` 1 329, `Anti-CCP` 3 263, `C3` 1 692, `C4` 2 054, `HLA-B27` 1 934, `ANA` 3 746, `Anti-Ro` 2 900, `Anti-La` 3 021, `Anti-dsDNA` 4 713 et `Anti-Sm` 5 197. `Age` et `Gender` n'ont pas de valeur manquante.

### Compatibilité des labels

Concepts partagés : `Normal`, polyarthrite rhumatoïde, syndrome de Sjögren et lupus systémique. FedTrace seul : orchite auto-immune et maladie de Graves. Dataset externe seul : spondylarthrite ankylosante, arthrite psoriasique et arthrite réactionnelle. Les noms et la représentation des classes restent distincts; une fusion exige une décision métier explicite.

### Prétraitement et fuite de données

Le notebook externe décrit une imputation MICE des numériques, une catégorie `Missing` pour les variables catégorielles, un one-hot encoding et une forêt de 200 arbres. La référence notebook a été réexécutée sur le holdout de cette expérience. Les modèles RF comparatifs utilisent le prétraitement déterministe FedTrace : moyenne numérique calculée depuis les résumés train des clients, catégorie manquante explicite, vocabulaire catégoriel fixé et ordre de colonnes partagé.

La recherche d'hyperparamètres (`RandomizedSearchCV`, 8 configurations, 3 plis stratifiés) est ajustée uniquement sur le train. Les transformateurs des pipelines CV sont appris à l'intérieur des plis. Le test indépendant commun n'est utilisé qu'à l'évaluation. L'absence d'identifiants empêche d'exclure une fuite par patient ou par site; zéro doublon exact ne suffit pas à prouver l'indépendance clinique.

## Résultats mesurés

Holdout commun de 2 417 lignes, cinq graines de forêt (42–46). Les valeurs sont moyenne ± écart-type entre graines. La référence notebook MICE est rapportée à titre de comparaison et n'est pas une méthode fédérée.

| Modèle | Accuracy | Précision macro | Recall macro | F1 macro | Log-loss | Brier multiclasses | ECE (10 bins) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Référence notebook MICE + RF | 0,848 ± 0,002 | 0,854 ± 0,002 | 0,827 ± 0,002 | 0,837 ± 0,002 | 0,368 | 0,207 | 0,046 |
| RF centralisé optimisé | 0,842 ± 0,002 | 0,851 ± 0,002 | 0,832 ± 0,003 | 0,840 ± 0,003 | 0,333 | 0,202 | 0,018 |
| Soft Voting égal | 0,828 ± 0,002 | 0,851 ± 0,001 | 0,817 ± 0,003 | 0,826 ± 0,003 | 0,382 | 0,225 | 0,052 |
| Soft Voting pondéré par échantillons | 0,829 ± 0,002 | 0,853 ± 0,002 | 0,814 ± 0,002 | 0,824 ± 0,002 | 0,380 | 0,224 | 0,052 |

Métriques macro des trois modèles locaux : client 1 (accuracy 0,825, précision 0,852, recall 0,802, F1 0,816), client 2 (0,797, 0,841, 0,779, 0,776), client 3 (0,754, 0,834, 0,774, 0,771). Les partitions ont respectivement 3 385, 3 307 et 2 976 lignes et sont non-IID simulées par Dirichlet (`alpha=1.5`).

Recall moyen par classe pour le Soft Voting pondéré : Ankylosing Spondylitis 0,617; Normal 0,934; Psoriatic Arthritis 0,940; Reactive Arthritis 0,610; Rheumatoid Arthritis 0,882; Sjögren's Syndrome 0,749; Systemic Lupus Erythematosus 0,967. Les rappels faibles pour les deux classes les plus petites méritent une attention particulière.

La matrice de confusion complète par seed, les rapports de classification, les résultats par seed, les classes et les artefacts figurent dans `offchain/runs/rf_campaign_20261202/experiment_report.json`. Les visualisations sont `comparison_f1_macro.png`, `confusion_soft_voting.png` et `recall_by_class.png` dans le même run.

L'ECE et les pertes indiquent que le Soft Voting est moins bien calibré que le RF centralisé sur ce holdout. Aucun calibrateur n'a été appris. Une calibration par client ou après agrégation doit être évaluée sur des données de validation séparées avant de retenir les probabilités pour un usage ultérieur.

## Architecture RF ajoutée

1. Chaque partition cliente entraîne une forêt locale à partir du même schéma transformé.
2. Les exports sont des tableaux d'arbres NPZ chargés sans pickle; les métadonnées contiennent les classes et les colonnes.
3. Les probabilités de chaque modèle sont réalignées sur l'ordre canonique global avant l'agrégation.
4. Le vote pondéré utilise `n_samples / somme(n_samples)`. Les poids égaux sont également évalués.
5. Le manifeste global lie les classes, le prétraitement, les paramètres, les empreintes des arbres et les poids. Le hash SHA-256 est déterministe.
6. Les contributions et le modèle global sont signés avec une identité RF dédiée, puis ancrés dans le registre local JSONL. La porte de certification vérifie le hash du manifeste, chaque hash client, le contrat de prétraitement et les poids avant la prédiction.
7. L'interface accepte les variables RF, affiche les probabilités globales, le statut de certification et l'avertissement d'usage expérimental.

Une forêt n'a pas de tenseur de poids partageable comme le modèle softmax. Le prototype effectue un round complet de refit local par run; un nouveau run crée une nouvelle version traçable. La boucle RF n'implémente pas encore de plusieurs rounds dans un même run. Le coordinateur de simulation lit le dataset pour partitionner, entraîner les références centrales et calculer le holdout; cette exécution mono-machine n'apporte pas d'isolation réelle ni de confidentialité différentielle. Les signatures garantissent l'intégrité et l'origine des artefacts, pas leur confidentialité.

## Signatures et blockchain

Les clés historiques ne sont pas remplacées. L'audit a trouvé que plusieurs secrets privés historiques ne correspondent pas aux clés publiques historiques du registre. Le RF utilise de nouvelles identités dédiées `rf_simulated_client_N` et `rf_server` pour éviter de casser la vérification des anciennes signatures. Les schémas acceptent les identités RF et la stratégie `rf_soft_voting`; le service d'ancrage accepte une empreinte de manifeste ainsi qu'un signataire RF dédié.

Le dataset RF est ancré avec le backend JSONL local et sa chaîne vérifie correctement. Un premier chaincode JavaScript préparatoire et un dossier de configuration sont ajoutés sous `fabric/`. Le dépôt ne contenait pas de réseau Fabric ni d'API Gateway. Docker Desktop était installé mais son moteur n'était pas démarré; le cycle réseau/chaincode n'a donc pas été exécuté. Le chaincode n'a pas encore toutes les règles de cycle de rounds FedTrace et l'API HTTP attendue par l'adaptateur Python reste à relier. Aucun résultat de ce rapport n'est une transaction Fabric.

## Fichiers principaux

Ajouts : `federation/autoimmune.py`, `federation/random_forest.py`, `federation/rf_server.py`, `measures/autoimmune_experiments.py`, `crypto/setup_rf_members.py`, `scripts/fetch_autoimmune_dataset.py`, `tests/test_random_forest.py`, `fabric/chaincode/javascript/`, `fabric/connection.example.json` et le classeur externe sous `data/external/`.

Modifications : `app.py`, `verification/service.py`, `anchoring/service.py`, `anchoring/fabric_registry.py`, `docs/schemas/model.schema.json`, `docs/schemas/contribution.schema.json`, `README.md`, `requirements.txt` et `ledger/members.json`. Le code historique FedAvg/médiane et le diagnostic softmax restent disponibles.

## Vérifications et limites restantes

- `python -m pytest tests -q` : 96 réussis, 1 ignoré.
- Tests ciblés après l'ajustement du format de transaction de l'adaptateur : 7 réussis.
- `npm test` du chaincode : 2 réussis contre un stub du runtime Fabric; ce ne sont pas des tests d'un réseau Fabric.
- `py_compile` Python et `node --check` du chaincode : réussis.
- Le run RF complet a vérifié la chaîne JSONL, certifié le manifeste et produit une décision démonstrative ancrée à 7 classes.
- `pytest -q` à la racine collecte également `scripts/test_certification.py`, qui échoue à la collecte lorsqu'un ancien run codé en dur est absent. La suite `tests/` est verte.
- Restent à faire avant une démonstration multi-organisation : API Fabric Gateway, configuration réseau MSP/TLS/canal, règles de provenance et tests contre un réseau Fabric réellement lancé; rounds RF multiples dans un même run; validation par site/patient si ces identifiants deviennent disponibles; expérience de calibration.

La difficulté globale est moyenne à élevée pour l'intégration expérimentale et élevée pour Fabric en production. Le choix Soft Voting est simple à tester, mais les résultats mesurés ne surpassent pas le centralisé sur ce dataset.
