# Choix technologiques FedTrace

## Décision

Pour le livrable exécutable de ce projet, le choix est le registre local append-only en JSON Lines. Cela suit la progression explicitement recommandée par le cahier des charges : valider les identités, les signatures, les règles métier, la provenance et la porte de certification sans dépendre d'une infrastructure. Le registre calcule un hash de bloc qui inclut le bloc précédent; chaque écriture est validée par schéma, signature et liens avec les rounds déjà inscrits.

Pour un déploiement entre cliniques, la cible retenue est Hyperledger Fabric, réseau permissionné. Son modèle MSP identifie les membres autorisés et leurs rôles, et le cycle de vie du chaincode fait approuver sa définition par les organisations du canal ([MSP](https://hyperledger-fabric.readthedocs.io/en/latest/membership/membership.html), [cycle de vie du chaincode](https://hyperledger-fabric.readthedocs.io/en/latest/chaincode_lifecycle.html)). Ces propriétés correspondent mieux à un consortium hospitalier qu'un registre public; l'administrateur et les politiques d'endossement deviennent des autorités de confiance à documenter.

Cette décision ne prétend pas fournir une preuve publique indépendante. Les membres et le stockage sont administrés sur la même machine. La sortie livrée est une démonstration de la logique d'ancrage, pas un contrat intelligent en production.

## Options étudiées

| Option | Ce qu'elle apporterait | Coût pour ce prototype | Décision |
|---|---|---|---|
| Registre local chaîné JSONL | Installation minimale, reproductibilité, tests simples, chaîne vérifiable hors ligne | Pas de consensus distribué ni de garantie contre l'administrateur du poste | Retenu comme première étape pédagogique |
| Hyperledger Fabric | Identités de membres, règles d'écriture partagées et historique consultable par le consortium | Déploiement, certificats, gestion des organisations et exploitation du réseau dépassent l'exécution locale immédiate | Cible retenue pour un port multi-organisation |
| Réseau public compatible EVM | Vérification par des tiers hors consortium | Métadonnées visibles, frais, gestion de comptes et coût de transaction; ces contraintes sont disproportionnées pour les données de démonstration | Non retenu |

## Ce que les enregistrements prouvent

Une contribution signée lie une clinique, un round, un volume déclaré, l'empreinte des poids locaux complets et l'empreinte du modèle parent. Le serveur ancre le modèle global après l'agrégation, avec la stratégie, les contributions retenues et écartées, les métriques et le round parent. Un diagnostic signé lie le modèle certifié au pseudonyme HMAC du cas, à la classe prédite, à sa probabilité et à l'empreinte du texte d'explication.

Les données des patients, les poids, les explications et les identifiants source ne sont pas inscrits dans le registre. Le fichier d'explication et les poids restent hors chaîne; leur empreinte peut être recalculée. Le hash protège l'intégrité, pas la confidentialité des métadonnées ni la qualité médicale.

## Gestion des identités

Chaque clinique et le serveur ont une paire de clés Ed25519. Les clés privées de développement sont stockées dans `secrets/`, exclu de Git; les clés publiques et les rôles autorisés sont dans `ledger/members.json`. Les contributions doivent être signées par la clinique correspondante. Les modèles doivent être signés par `server`. Les décisions sont signées par une clinique. La clé de pseudonymisation HMAC reste elle aussi hors Git.

La démonstration regroupe encore ces clés sur un seul poste. La non-répudiation n'est donc valable qu'à la condition de protéger ces fichiers; une installation réelle garderait la clé privée dans l'organisation qui signe. La rotation et la révocation ne sont pas implémentées.

## Coût et limites mesurables

Le coût des empreintes de poids croît avec leur nombre d'octets, mais la taille d'une empreinte reste de 32 octets. La taille d'un bloc ne dépend pas de la taille du modèle : elle dépend des métadonnées et des listes de contributions. Les fonctions de hash, de signature et de vérification sont locales; aucun coût réseau ou tarif blockchain n'est mesuré dans cette version.

La file SQLite conserve les écritures avant l'appel au registre. En cas d'échec, le round s'arrête avant l'agrégation certifiée et la commande `python -m anchoring.replay --run-id ID` rejoue la file après rétablissement. L'exécution fédérée interrompue n'est pas reprise au milieu du round; une nouvelle exécution produit un nouvel historique isolé.

## Suite de portage

Le mode `--anchor-models-only` est uniquement une configuration de mesure : ses modèles ne référencent aucune contribution et l'interface avertit que leur provenance clinique est absente. Le mode complet reste celui de la démonstration de bout en bout.

Un port vers un registre permissionné devra conserver les formats v3 des empreintes, les payloads signés et les règles de liens du registre. Seul l'adaptateur `LocalRegistryAdapter` devra être remplacé par un client de contrat/réseau. Il faudra ensuite mesurer le délai et le volume des transactions sur le réseau choisi, formaliser l'inscription et la révocation des membres, et vérifier qu'une panne ou une réorganisation ne fait jamais certifier un modèle dépourvu de ses contributions.

Cette version ne livre pas de réseau permissionné ni de contrat déployé; les opérations locales implémentent la même interface fonctionnelle pour la démonstration et les tests hors ligne.

## Contrat fonctionnel du registre

Le registre local met en œuvre les opérations prévues pour le futur chaincode :

- `anchor_contribution` : clinique émettrice, volume déclaré, empreinte de mise à jour et modèle parent; la signature et le rôle de la clinique sont vérifiés.
- `anchor_model` : empreinte, stratégie, métriques, contributions et résultat de l'agrégation; le serveur est le seul signataire autorisé et chaque référence est contrôlée.
- `anchor_decision` : pseudonyme, modèle certifié, classe, probabilité et empreinte d'explication; la signature d'une clinique est vérifiée.
- `verify_model` et `verify_decision` : recherche d'un enregistrement certifié.
- `get_provenance` : parcours des rounds parents et de leurs contributions.
- `get_history` : recherche chronologique d'une empreinte ou clé dans les enregistrements.

Ces fonctions sont exécutées par `ledger/local.py` et testées au niveau du contrat par `tests/ledger_contract_test.py`. Le chaincode Fabric et son réseau ne sont pas déployés dans cette version. Les schémas et payloads signés constituent le contrat de migration; l'adaptateur réseau devra préserver ces contrôles.
