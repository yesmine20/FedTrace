# FedTrace

FedTrace est un prototype pédagogique d'apprentissage fédéré et d'audit de provenance pour des données synthétiques de maladies auto-immunes. Les clients cliniques sont des processus distincts sur une seule machine. Les données patients et les poids restent hors registre; seules des empreintes et des métadonnées signées sont ancrées.

## Démarrage

Depuis la racine du dépôt, avec Python et les paquets de `requirements.txt` installés :

```powershell
python -m pip install -r requirements.txt
python -m crypto.make_keys
python -m federation.server
streamlit run app.py
```

La première commande de clés initialise les quatre identités Ed25519 et une clé HMAC de pseudonymisation dans `secrets/`. Les clés privées ne sont pas versionnées. Le fichier public `ledger/members.json` est remplacé par les clés correspondant à cette installation, car les anciennes clés publiques du dépôt n'avaient pas leurs clés privées locales. Sauvegardez `secrets/` : sans elles, ces identités ne pourront plus signer.

Le serveur crée un répertoire indépendant pour chaque exécution sous `offchain/runs/<run_id>/` et un registre JSONL local sous `ledger/runs/<run_id>.jsonl`. Par défaut, la stratégie vient de `config.json`. Exemple pour comparer les agrégations :

```powershell
python -m federation.server --strategy fedavg --rounds 5
python -m federation.server --strategy robust_median --tau 1.3 --rounds 5
python -m federation.server --strategy fedavg --rounds 5 --anchor-models-only
python -m federation.server --strategy fedavg --rounds 5 --no-anchor
```

`--anchor-models-only` sert de configuration expérimentale intermédiaire : les modèles et leurs métriques sont ancrés, sans prétendre conserver la provenance des contributions. `--no-anchor` sert aux expériences qui ne doivent écrire aucune preuve. Une reprise sur checkpoint n'est actuellement permise qu'avec `--no-anchor`, car le prototype ne sait pas importer la certification d'un parent depuis un autre registre.

L'interface Streamlit montre l'état de la chaîne, les contributions, les modèles par round, les diagnostics et leur provenance. Elle prend un cas du jeu synthétique de test sans afficher son identifiant, sa classe réelle ou son groupe source. La porte vérifie l'empreinte du modèle avant de produire le diagnostic.

## Vérification et reprise

```powershell
python inspect_ledger.py ledger/runs/<run_id>.jsonl
python -m anchoring.replay --run-id <run_id>
python -m measures.ledger_metrics ledger/runs/<run_id>.jsonl
```

En cas d'indisponibilité du registre, la file SQLite est écrite avant l'appel et le round s'arrête avant l'agrégation ou la publication certifiée. Après rétablissement, la commande de reprise rejoue les enregistrements conservés. Le rejeu protège les preuves déjà reçues; le calcul fédéré interrompu doit être relancé comme une nouvelle exécution.

Les décisions suivent maintenant le même principe : le texte d'explication est sauvegardé hors chaîne et la décision signée est mise en file avant l'écriture au registre. L'interface ne révèle le résultat qu'après confirmation de l'ancrage. Si les tentatives automatiques sont épuisées, réactivez les échecs transitoires après avoir rétabli le registre :

```powershell
python -m anchoring.replay --run-id <run_id> --retry-failed
```

Les refus définitifs (signature, schéma ou règles métier) restent bloqués et doivent être diagnostiqués; l'option ne les réactive pas.

## Comparaison expérimentale

### Random Forest fédéré par Soft Voting

Le dataset externe est séparé du dataset historique de FedTrace. Il contient sept diagnostics (dont `Normal`), alors que le modèle historique possède six classes et un schéma différent. Ces modèles ne partagent donc ni les labels ni le jeu de test ; les scores historiques et externes ne sont pas une comparaison appariée. Le classeur Dataverse ne contient pas de colonne établissement ou patient. Les trois clients RF sont des partitions non-IID simulées, et ne représentent pas trois cliniques identifiées.

Pour lancer la recherche d'hyperparamètres et les évaluations sur un holdout stratifié commun aux variantes RF :

```powershell
python -m measures.autoimmune_experiments --clients 3 --search-iterations 8 --cv-folds 3
```

Le holdout (20 %, seed 42 par défaut) n'est pas utilisé pour sélectionner les hyperparamètres. La recherche CV et les imputers sont ajustés sur le train. Le rapport produit accuracy, précision/rappel/F1 macro, recall par classe, matrices de confusion, log-loss, Brier et ECE, ainsi que le protocole, le déséquilibre, les poids et les artefacts. Les métriques de calibration sont des diagnostics; elles ne calibrent pas les probabilités.

Un run RF comprend cinq rounds par défaut (réglables par `--rounds`). Au round 1, chaque client entraîne une forêt sur sa partition locale étiquetée. À partir du round 2, les probabilités globales agrégées du round précédent servent de professeur : elles produisent des pseudo-labels sur une réserve de caractéristiques locales dont les labels ont été cachés au code d'entraînement client. Seuls les exemples dont le score RF maximal est au moins 0,50 sont ajoutés à l'entraînement suivant, avec ce score comme poids d'échantillon. Ce seuil porte sur des probabilités RF non calibrées et reste une heuristique expérimentale. Chaque round réentraîne une forêt locale neuve; les modèles clients précédents ne s'accumulent pas. Le serveur combine les probabilités après alignement sur l'ordre canonique des sept classes, par médiane robuste (défaut) ou Soft Voting pondéré selon la configuration. Ce transfert de connaissances est une distillation fédérée : un global Soft Voting/médiane est un ensemble de prédicteurs, pas une forêt unique dont les arbres ou paramètres pourraient être copiés dans les clients.

Chaque round possède ses artefacts NPZ, métriques et manifeste global; le manifeste référence son round parent, son round professeur, les nombres de pseudo-labels et l'empreinte des forêts courantes. Les contributions signées indiquent le hash du modèle global parent. Seules les empreintes et métadonnées sont ancrées, jamais les données du pool local ou le holdout. En simulation mono-poste, le coordinateur expérimental lit toutefois les partitions pour l'entraînement et l'évaluation; ceci ne constitue pas une garantie d'isolation entre établissements. La sélection des hyperparamètres reste centralisée sur le train expérimental et doit être remplacée ou explicitement assumée avant un déploiement multi-sites réellement privé.

Cette continuité s'applique aux rounds d'un même run. Un nouveau run est une nouvelle expérience, repart au round 1 des partitions locales et crée sa propre racine r000; il ne reprend pas implicitement un modèle certifié d'un autre run. Une reprise inter-run devrait être une fonction explicite de chargement et de validation du certificat parent, qui n'est pas incluse ici.

Le contrôle de certification RF vérifie le manifeste, les empreintes des artefacts locaux, le contrat de prétraitement et les poids Soft Voting avant la prédiction. L'ancrage RF utilise une identité dédiée `rf_server`; créez les identités de démonstration sans régénérer les clés historiques :

```powershell
python -m crypto.setup_rf_members
```

Le service Fabric reste un adaptateur vers une API locale compatible avec `anchoring.fabric_registry`. Aucun réseau Fabric n'était présent au début de cette intégration. Docker Desktop n'étant pas démarré dans l'environnement d'audit, le déploiement du chaincode et les transactions réelles restent à vérifier; le registre JSONL de test ne doit pas être présenté comme Fabric.

Pour produire la comparaison reproductible des trois configurations (cinq graines, vingt rounds), lancer :

```powershell
python -m measures.experiment_suite --seeds 0 1 2 3 4 --rounds 20 --strategy fedavg
```

Chaque run est conservé dans `offchain/runs/` avec son journal. Le rapport agrégé est écrit dans `measures/comparaison.json`. Cette commande ne remplace pas `measures/federation_history.json`.

## Périmètre technique

- Fédérations simulées sur trois clients; FedAvg et médiane robuste avec rejet par distance.
- Empreintes déterministes SHA-256 v3 des poids et des explications.
- Signatures Ed25519 et contrôle de rôle; pseudonymes HMAC pour les décisions.
- Registre local append-only JSONL chaîné par hash, validateurs de schéma, liens métier et vérification d'intégrité.
- File durable SQLite, audit de provenance par décision et détection d'une explication modifiée.
- Les fichiers `.npz`, les rapports et les explications restent hors chaîne.

Le registre JSONL est un substitut local de développement, pas une blockchain distribuée ni un contrat intelligent déployé. La sélection d'une plateforme permissionnée/public et son intégration réseau restent une suite documentée dans `docs/choix_technologiques.md`. La fédération sur un seul poste ne fournit pas d'isolation réelle entre cliniques, et ce modèle synthétique n'est pas un outil médical.

## Dossiers utiles

- `federation/` : clients, modèle, stratégies et orchestration.
- `fingerprint/`, `crypto/` : empreintes, signatures et pseudonymes.
- `anchoring/`, `ledger/` : file de reprise et registre local.
- `verification/`, `app.py` : porte de certification, diagnostic et interface d'audit.
- `docs/` : cahier des charges fourni, choix, schémas, protocole et limites.
