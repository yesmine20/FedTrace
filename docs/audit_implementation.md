# Audit d'implémentation FedTrace

**Date : 27 novembre 2026**  
**Périmètre :** comparaison statique du dépôt avec le cahier des charges et le schéma de flux fournis.

## Conclusion

Le dépôt contient un prototype local cohérent de bout en bout : entraînement fédéré simulé, ancrage avant agrégation, certification du modèle, diagnostic démonstratif et remontée de provenance. Les empreintes, les signatures et les contrôles métier forment une chaîne d'audit vérifiable dans le registre JSONL local.

Deux lacunes d'intégrité ont été corrigées pendant cet audit. Les décisions diagnostiques écrivent désormais dans la file durable avant le registre, et l'interface attend la confirmation d'ancrage avant d'afficher le résultat. Chaque nouveau certificat de modèle lie également l'empreinte de ses poids à celle du prétraitement d'inférence hors chaîne; un prétraitement modifié bloque le diagnostic.

Le résultat reste un prototype pédagogique mono-poste. Il ne constitue ni un réseau blockchain distribué, ni un système clinique certifié. Le cahier des charges ne désigne aucune plateforme à déployer; le registre local est la première étape qu'il recommande.

## État par exigence

| Exigence | État dans le dépôt | Éléments principaux |
|---|---|---|
| Trois cliniques, plusieurs rounds et agrégation pondérée | Présent | `federation/server.py`, `federation/client.py` |
| Agrégation robuste et exclusion traçable | Présent | `federation/robust.py`, `federation/poisoning.py` |
| Empreintes déterministes des mises à jour et modèles | Présent | `fingerprint/__init__.py` |
| Contribution signée ancrée avant agrégation | Présent | `anchoring/service.py`, `federation/server.py` |
| Modèle, stratégie, métriques, exclusions et parent ancrés | Présent | `anchoring/service.py`, `docs/schemas/model.schema.json` |
| Identités, rôles et signatures non répudiables dans le prototype | Présent, sous réserve des clés locales | `crypto/`, `ledger/members.json` |
| File durable et rejeu des ancrages | Présent | `anchoring/queue.py`, `anchoring/replay.py` |
| Décision signée, pseudonyme et empreinte d'explication | Présent | `verification/service.py`, schéma de décision |
| Refus d'un modèle inconnu ou substitué | Présent | `verification/service.py`, `app.py` |
| Vérification d'une explication modifiée et provenance complète | Présent | `verification/service.py`, `ledger/local.py`, `app.py` |
| Interface d'audit des rounds, décisions et contributions | Présent | `app.py` |
| Comparatif multi-configuration et mesures reproductibles locales | Présent | `measures/experiment_suite.py`, `measures/comparaison.json` |
| Contrat fonctionnel local et tests de ses opérations | Présent | `ledger/local.py`, `tests/ledger_contract_test.py` |
| Réseau blockchain et chaincode Fabric déployés | Non inclus dans l'étape exécutable locale | Choix et interface de migration documentés dans `docs/choix_technologiques.md` |

## Limites à présenter lors de la démonstration

- Les trois cliniques sont des processus sur une seule machine et leurs jeux proviennent d'une cohorte synthétique partitionnée.
- Les clés privées des cliniques et du serveur sont réunies localement. La signature prouve l'usage d'une clé, pas l'identité réelle d'une organisation indépendante.
- Le registre JSONL vérifie l'intégrité et les liens métier, mais n'a ni consensus distribué, ni validation indépendante, ni garantie contre l'administrateur du poste.
- Les paramètres de confidentialité sont déclarés; aucun mécanisme de confidentialité différentielle n'est appliqué par défaut.
- Les résultats mesurent un jeu synthétique et ne constituent pas une validation médicale.
- La configuration « modèles seuls » est disponible pour mesurer les coûts, mais sa provenance clinique est volontairement absente.
- La reprise restaure les ancrages conservés, mais ne reprend pas un entraînement fédéré interrompu au milieu d'un round.
- Le coût d'ancrage local reste significatif pour ce petit modèle : la campagne observe environ 85,6 ms supplémentaires par round en mode complet par rapport au mode sans ancrage.

## Contrôle effectué

La campagne comparative complète a été exécutée; les cinq chaînes de chaque mode ancré et leurs empreintes de prétraitement ont été vérifiées. Les tests automatiques du dépôt sont indiqués séparément dans le compte rendu de finalisation.
