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

`AnchorRecord` vérifie la signature sur les octets canoniques exacts fournis par l'adaptateur Python; cela évite les divergences de formatage des nombres entre Python et JavaScript. Le contrat ne contrôle pas encore l'ordre round/parent ni la fermeture d'un round après ses contributions; ces règles doivent être finalisées et vérifiées avec les routes de provenance avant tout usage de certification.

## Limite de validation dans cet environnement

Le dépôt ne contenait ni réseau Fabric ni chaincode au départ. Docker est installé, mais son moteur Linux n'était pas accessible pendant l'audit. Les tests Python de l'adaptateur restent distincts d'un test d'intégration réseau Fabric; aucun ancrage présenté par l'application ne doit être décrit comme une transaction Fabric tant que le réseau n'est pas lancé et vérifié.
