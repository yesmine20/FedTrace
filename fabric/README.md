# Préparation Hyperledger Fabric

Ce dossier contient le premier chaincode FedTrace et les paramètres d'interface attendus. Il ne constitue pas un réseau Fabric opérationnel : l'API HTTP `anchoring.fabric_registry` doit encore être reliée à Fabric Gateway, et la topologie TLS/MSP, le canal, les certificats d'organisation et le lancement du chaincode doivent être générés pour l'installation cible.

`connection.example.json` fournit un squelette de profil Gateway. Remplacez les noms d'organisation, canal, certificats et endpoints selon le réseau déployé; les fichiers référencés sous `fabric/network/` ne sont volontairement pas inclus.

## Chaincode

`chaincode/javascript` stocke uniquement les enregistrements signés, leurs empreintes et les identifiants de transaction. Les artefacts RF, les caractéristiques patients et les probabilités ne vont pas sur le ledger. Les clés publiques Ed25519 sont enregistrées une fois par un administrateur MSP et les signatures sont vérifiées dans le chaincode. En production, les rôles d'identité Fabric et la politique d'endossement doivent aussi être limités aux organisations prévues.

Installation dans un réseau de développement déjà initialisé :

```powershell
Set-Location fabric/chaincode/javascript
npm install
npm test
```

Le cycle `package/install/approve/commit` dépend du canal et des peers; il ne peut pas être exécuté tant que la topologie et les identités MSP ne sont pas fournies. Docker Desktop doit être démarré.

## Contrat API requis par l'adaptateur Python

L'adaptateur `FabricRegistryAdapter` attend une API locale sur `http://localhost:3001` avec `POST /anchor`, `GET /health`, `GET /verify-model`, `GET /verify-decision`, `GET /provenance` et `GET /history`. `POST /anchor` doit appeler `AnchorRecord(canonical, signature)`, attendre la validation du commit, et retourner `transaction_id` (hexadécimal sur 64 caractères). Les routes de lecture doivent renvoyer les enregistrements signés exacts, sans transformer le contenu canonique.

Cette API Gateway Node.js n'est pas présente dans ce dépôt : elle reste le raccord à réaliser avec le réseau WSL. Son contrat HTTP côté Python est :

| Route | Fonction Fabric | Réponse minimale attendue |
|---|---|---|
| `GET /health` | Vérifie le canal et le chaincode | `{"fabric":{"ok":true,"message":"..."}}` |
| `POST /anchor` | `AnchorRecord(canonical, signature)` | `{"status":"ok","transaction_id":"<64 caractères hexadécimaux>"}` après commit validé |
| `GET /verify-model?model_hash=...` | `VerifyModel(modelHash)` | `{"result":"certified"}` si trouvé |
| `GET /verify-decision?decision_id=...` | `VerifyDecision(decisionId)` | `{"result":"verified"}` si trouvé |
| `GET /provenance?model_hash=...&run_id=...` | `GetProvenance(modelHash, runId)` | Objet JSON contenant `rounds` |
| `GET /history?key=...` | `GetHistory(runId, kind, businessId)` | `{"history":[...]}` ou `{"records":[...]}` |

Pour `/anchor`, le corps reçu est `{ "kind": "contribution|model|decision", "canonical": "<JSON canonique signé>", "signature": "<signature hex>" }`. L'API doit transmettre `canonical` et `signature` tels quels au chaincode. Le `key` de `/history` est préfixé par l'adaptateur avec le `run_id`; l'API doit le découper en identifiant de run, type d'enregistrement et identifiant métier. Les réponses d'erreur doivent être HTTP non-2xx avec un objet JSON `{ "error": "raison lisible" }`.

`AnchorRecord` vérifie la signature sur les octets canoniques exacts fournis par l'adaptateur Python; cela évite les divergences de formatage des nombres entre Python et JavaScript. Le contrat ne contrôle pas encore l'ordre round/parent ni la fermeture d'un round après ses contributions; ces règles doivent être finalisées et vérifiées avec les routes de provenance avant tout usage de certification.

## Random Forest et plusieurs rounds

Le flux RF signe les contributions comme `rf_simulated_client_1` à `rf_simulated_client_3` et les modèles comme `rf_server`. `python -m crypto.setup_rf_members` crée les clés applicatives locales et écrit `ledger/rf_fabric_registration.json`; cette étape **n'inscrit pas** ces clés dans Fabric. Un administrateur du canal doit appeler `RegisterMember(memberId, publicKeyHex, rolesJson)` pour les quatre membres avant un run RF ancré. Le serveur a le rôle `model`; chaque client a le rôle `contribution` (et `decision` si les clients signent des décisions).

Le run RF utilise cinq rounds par défaut. Au round 1, chaque client entraîne une forêt locale. À partir de r002, les probabilités agrégées du round précédent guident une distillation par pseudo-labels sur un pool local non étiqueté; chaque forêt cliente est réentraînée et remplacée à chaque round. Le serveur publie un manifeste des trois forêts courantes et ancre les contributions avant le modèle du round. La stratégie par défaut est `probability_median`, médiane coordonnée des probabilités alignées sur les **sept classes** du dataset externe. `soft_voting_sample_weighted` est disponible comme comparaison. Un global Soft Voting/médiane est un ensemble de prédicteurs, pas une forêt unique dont les paramètres pourraient être réinjectés comme dans FedAvg.

Exemple PowerShell une fois l'API et les membres prêts :

```powershell
python -m measures.autoimmune_experiments --clients 3 --rounds 5 `
  --aggregation probability_median --backend fabric `
  --fabric-url http://localhost:3001
```

Essai d'entraînement local sans Fabric ni clés (les détails, rappels par classe et matrices de confusion sont écrits dans le terminal) :

```powershell
python -m measures.autoimmune_experiments --clients 3 --rounds 2 `
  --search-iterations 2 --cv-folds 2 --model-seeds 42 `
  --aggregation probability_median --no-anchor
```

Ce mode vérifie l'entraînement local et les agrégations, mais ne valide pas la certification blockchain.

Les clés ledger Fabric doivent être préfixées par `run_id` (ou l'API doit isoler les runs autrement) afin que les racines `r000` de runs distincts ne se collisionnent pas. Les transactions d'ancrage doivent retourner `status: "ok"` et un `transaction_id` ou `block_hash` hexadécimal de 64 caractères. Les erreurs de refus de la passerelle sont conservées dans `last_error` de la file du run.

## Limite de validation dans cet environnement

Le dépôt ne contenait ni réseau Fabric ni chaincode au départ. Docker est installé, mais son moteur Linux n'était pas accessible pendant l'audit. Les tests Python de l'adaptateur restent distincts d'un test d'intégration réseau Fabric; aucun ancrage présenté par l'application ne doit être décrit comme une transaction Fabric tant que le réseau n'est pas lancé et vérifié.
