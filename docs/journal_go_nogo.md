## B5 — Déploiement sur Hyperledger Fabric : bilan GO / NO-GO

**Date :** 29 novembre 2026  
**Plateforme retenue :** Hyperledger Fabric  
**Canal :** `mychannel`  
**Chaincode :** `fedtrace`  
**Version déployée :** 1.1 — Sequence 3  
**Organisations :** Org1MSP et Org2MSP

### 1. Décision GO / NO-GO

**Décision : GO — poursuite de l'implémentation sur Hyperledger Fabric.**

Le réseau de test Fabric a été démarré avec succès. Le chaincode `fedtrace` a été déployé et validé sur le canal `mychannel`.

Les deux organisations, Org1MSP et Org2MSP, ont approuvé la définition du chaincode.

Le service Node.js expose les opérations d'ancrage et de vérification via une API HTTP sur le port 3001.

La décision est de conserver Hyperledger Fabric comme plateforme réelle du projet, sans basculer vers le registre local.

### 2. Vérification du fonctionnement de Fabric

La vérification de l'intégrité de la chaîne a été exécutée après les écritures du benchmark.

Commande utilisée :

```bash
peer chaincode query -C mychannel -n fedtrace -c '{"function":"VerifyChain","Args":[]}'
```

Résultat obtenu :

```json
{
  "ok": true,
  "bad_block_index": null,
  "message": ""
}
```

**Résultat : VALIDÉ.** Aucun bloc invalide n'a été détecté.

### 3. Benchmark : 100 écritures

Un benchmark de 100 décisions a été exécuté avec l'identifiant :

`20261129214905`

Les écritures ont été réalisées en trois lots successifs : 60, 16 et 24 transactions. Les identifiants des décisions utilisent un suffixe de trois chiffres (`001` à `100`).

Après les trois exécutions, une vérification individuelle des 100 décisions a été réalisée à l'aide de l'API `VerifyDecision`.

| Indicateur | Résultat |
|---|---:|
| Décisions demandées | 100 |
| Décisions retrouvées et vérifiées | 100 |
| Décisions manquantes | 0 |
| Latence moyenne pondérée | 2 371,99 ms |
| Temps cumulé des trois lots | 238,394 s |
| Débit global calculé | 0,419 transaction/s |

**Remarque méthodologique :** les mesures correspondent au regroupement de trois exécutions successives, et non à une campagne unique de 100 transactions. La latence moyenne est pondérée par le nombre de transactions de chaque lot. Le percentile 95 global n'a pas été recalculé, car les mesures individuelles des trois lots ne sont pas disponibles dans les résultats conservés.

### 4. Tests de refus et d'idempotence

Le script `refusal_tests.py` a été exécuté afin de vérifier les règles d'écriture du chaincode.

| Test | Scénario | Résultat |
|---|---|---|
| 1 | Modification d'une contribution après signature | OK — refus |
| 2 | Clinique signant pour une autre clinique | OK — refus |
| 3 | Signataire absent du registre des membres | OK — refus |
| 4 | Clinique tentant d'ancrer un modèle | OK — refus par validation du schéma |
| 5 | Modèle dont le parent n'est pas ancré | OK — refus |
| 6 | Deuxième racine `r000` différente | OK — refus |
| 7 | Décision référençant un modèle non ancré | OK — refus |
| 8 | Rejeu identique du modèle racine `r000` | OK — même `block_hash` |

**Résultat global : 8 / 8 contrôles réussis.**

Les tests 1 à 7 ont été refusés par le chaincode. Le test 8 a confirmé l'idempotence : le rejeu de `r000` à l'identique retourne le même `block_hash` sans créer de doublon.

### 5. Vérification finale après les tests

Après l'exécution des huit contrôles, la commande `VerifyChain` a été exécutée une nouvelle fois.

Résultat :

```json
{
  "ok": true,
  "bad_block_index": null,
  "message": ""
}
```

L'intégrité de la chaîne est donc toujours valide après le benchmark et les tests de refus et d'idempotence.

### 6. Bilan et conclusion

Les vérifications réalisées confirment les points suivants :

- Le réseau Hyperledger Fabric démarre et le chaincode est déployé sur `mychannel`.
- Les 100 décisions du benchmark sont retrouvées par l'opération `VerifyDecision`.
- Les opérations invalides testées sont refusées par la plateforme.
- Le rejeu identique de la racine `r000` ne crée pas de doublon.
- L'intégrité de la chaîne est confirmée avant et après les tests.

**Conclusion :** le point GO est confirmé pour l'utilisation de Hyperledger Fabric dans le prototype FedTrace. Les résultats du benchmark et des tests de validation sont conservés comme preuves de fonctionnement de la partie B5.

### 7. Points restant à vérifier pour la validation complète du projet

- [ ] Vérifier que les sept opérations de l'interface Fabric respectent exactement les formes de réponse du registre local.
- [ ] Rejouer la suite complète des tests de contrat A3 sans modification.
- [ ] Vérifier le démarrage du réseau et de l'application sur le poste de l'autre membre de l'équipe.
- [ ] Documenter les scénarios de démonstration et leurs captures d'écran.
- [ ] Transmettre les résultats du benchmark à la personne A pour intégration dans le rapport.
### 8. Test du contrat Fabric sur un canal isolé

Un canal de test séparé, `fedtrace-test`, a été créé afin d'exécuter les tests du contrat Fabric sans modifier les données du benchmark présentes sur `mychannel`.

Le chaincode `fedtrace` a été déployé sur ce canal avec les approbations d'Org1MSP et Org2MSP.

**Suite exécutée :** `tests/test_fabric_contract.py`

**Commande :**
```powershell
python -m pytest -v tests/test_fabric_contract.py
```

**Résultat :**
```text
1 passed, 13 warnings in 217.58s
```

Le test a validé :
- L'ancrage de la racine et son idempotence.
- L'ancrage et le rejeu d'une contribution.
- Le refus d'une contribution modifiée.
- L'ancrage et la vérification d'un modèle.
- L'ancrage et la vérification des décisions.
- La consultation de l'historique et de la provenance.
- Le refus des écritures non autorisées et des références invalides.
- La vérification de l'intégrité de la chaîne.

**Résultat : VALIDÉ.** Le test dédié au contrat Fabric passe intégralement sur le canal isolé `fedtrace-test`.

**Responsable :** Personne B — Implémentation Fabric.
