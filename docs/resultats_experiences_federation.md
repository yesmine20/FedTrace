# Résultats des expériences de fédération et d’attaques

**Date de compilation : 14 novembre 2026**  
**Périmètre :** continuations de la fédération à partir du checkpoint sain r2, rounds r3 à r5.

## 1. Protocole commun

Les branches comparées partent toutes du même fichier de poids :

```text
offchain/runs/20261113_164123_fedavg/r002/global_model.npz
```

Ce checkpoint est le modèle global sain après deux rounds. Il a été produit avec FedAvg, `lr=0.1`, `epochs=5`, `l2=0.1` et `seed=42`. Ses métriques à r2 sont `loss=1.5385`, `accuracy_6=0.295` et `accuracy_normal=0.964`.

Chaque expérience part d’une copie de ce checkpoint, exécute r3, r4 et r5, et conserve ses fichiers dans un dossier de run distinct. Lors des essais d’attaque, l’attaque est limitée à r3 : à r4 et r5, la clinique ciblée ne répète pas l’attaque, mais les cliniques repartent du modèle global précédent.

Paramètres communs des branches : trois cliniques, 11 032 exemples d’entraînement, 61 variables, `lr=0.1`, 5 époques locales, `l2=0.1`, graine 42. Les mesures ci-dessous sont celles imprimées par le serveur, arrondies.

## 2. Expériences FedAvg

| Branche | Round | Perte test | Accuracy 6 classes | Accuracy normal |
|---|---:|---:|---:|---:|
| Témoin sain | r3 | 1.5177 | 0.298 | 0.972 |
| Témoin sain | r4 | 1.5084 | 0.298 | 0.976 |
| Témoin sain | r5 | 1.5041 | 0.300 | 0.979 |
| Inversion des signes, clinic_3 | r3 | 1.5313 | 0.345 | 0.969 |
| Inversion des signes, clinic_3 | r4 | 1.5152 | 0.322 | 0.972 |
| Inversion des signes, clinic_3 | r5 | 1.5078 | 0.313 | 0.977 |
| Bruit gaussien, clinic_3 | r3 | 1.5184 | 0.290 | 0.971 |
| Bruit gaussien, clinic_3 | r4 | 1.5086 | 0.298 | 0.975 |
| Bruit gaussien, clinic_3 | r5 | 1.5040 | 0.304 | 0.978 |
| Inversion de 30 % des étiquettes, clinic_3 | r3 | 1.5243 | 0.307 | 0.973 |
| Inversion de 30 % des étiquettes, clinic_3 | r4 | 1.5118 | 0.292 | 0.976 |
| Inversion de 30 % des étiquettes, clinic_3 | r5 | 1.5061 | 0.292 | 0.979 |

### Lecture des résultats FedAvg

- **Inversion des signes :** la perte est supérieure au témoin aux trois rounds. `accuracy_6` est également supérieure au témoin dans ces runs ; les métriques donnent donc un effet mixte, et non une baisse uniforme de performance.
- **Bruit gaussien :** l’écart avec le témoin est faible. La perte est légèrement supérieure à r3 et r4, puis presque identique à r5. `accuracy_6` baisse à r3, rejoint le témoin à r4 et le dépasse légèrement à r5.
- **Inversion d’étiquettes :** la perte reste supérieure au témoin aux trois rounds. `accuracy_6` est supérieure à r3, puis inférieure à r4 et r5. Cet essai suggère un effet défavorable qui persiste après le round d’attaque, sans toucher toutes les métriques de la même façon.

Ces observations décrivent une exécution par scénario ; elles ne démontrent pas que le même effet se reproduira avec d’autres graines ou partitions.

## 3. Comparaison robuste avec τ = 1,3

| Branche | Round(s) | Résultat de rejet |
|---|---|---|
| Témoin robuste sans attaque | r3–r5 | Aucune clinique rejetée |
| Inversion des signes, clinic_3 | r3–r5 | Aucune clinique rejetée |
| Bruit gaussien, clinic_3 | r3–r5 | Aucune clinique rejetée |
| Inversion d’étiquettes, clinic_3 | r3–r5 | Aucune clinique rejetée |

Lorsque toutes les mises à jour sont conservées, les résultats métriques robustes sont les mêmes que ceux de FedAvg. Avec `τ=1.3`, l’agrégation robuste n’a donc pas écarté les contributions attaquées dans ces essais.

## 4. Comparaison robuste avec τ = 1,175

| Branche | Cible configurée | Rejet observé |
|---|---|---|
| Témoin robuste sans attaque | aucune | Aucun rejet à r3, r4 ou r5 |
| Inversion des signes | clinic_3 à r3 | `clinic_3` rejetée à r3 ; aucun rejet à r4–r5 |
| Bruit gaussien | clinic_3 à r3 | Aucun rejet à r3–r4 ; `clinic_2` rejetée à r5 |
| Inversion d’étiquettes | clinic_3 à r3 | `clinic_2` rejetée à r3 et r5 ; aucune clinique rejetée à r4 |
| Bruit gaussien exploratoire | clinic_2 à r3 | `clinic_2` rejetée à r3, r4 et r5 |

Le test gaussien configuré sur `clinic_2` est conservé comme essai exploratoire, mais il ne doit pas être confondu avec les comparaisons dont la clinique cible est `clinic_3`.

### Distances utilisées pour examiner τ

Le serveur rejette une contribution si sa distance à la médiane des mises à jour dépasse `τ × la médiane des distances`.

- Dans le témoin sain, le plus grand ratio observé parmi les distances de r3 à r5 est environ **1,1711** (clinic_2 à r5).
- Dans le run avec inversion des signes, le ratio de `clinic_3` à r3 est environ **1,1790**.
- Le seuil **1,175** se situe entre ces deux valeurs : il n’a provoqué aucun rejet dans le témoin sain observé et a rejeté `clinic_3` dans l’essai d’inversion des signes.
- Dans l’essai de bruit gaussien ciblant `clinic_3`, le ratio de cette contribution à r3 est environ **1,1627**, inférieur au seuil 1,175.
- Dans l’essai de label flip ciblant `clinic_3`, son ratio à r3 est **1,0** ; `clinic_2` est apparue plus éloignée et a été rejetée à certains rounds.

Ainsi, `τ=1.175` est **un seuil expérimental préliminaire**, pas un seuil validé en général. Il sépare l’inversion des signes dans les runs observés, mais ne sépare pas les contributions bruitée et label flip des variations honnêtes observées. Le rejet d’une autre clinique aux rounds r4/r5 montre également que l’agrégateur peut réagir à la géométrie des mises à jour sans identifier de façon fiable l’auteur d’une attaque. Comme ce candidat a été choisi après examen des distances du témoin et de l’essai attaqué, cette séparation n’est pas une validation indépendante du seuil.

## 5. Identifiants des runs

### Checkpoint et branches FedAvg

- Checkpoint sain r2 : `20261113_164123_fedavg`
- Témoin sain r3–r5 : `20261113_225652_604678_fedavg`
- Inversion des signes, clinic_3 : `20261113_230001_240847_fedavg_sign_inversion_clinic_3_r3-r3`
- Bruit gaussien, clinic_3 : `20261113_232235_666817_fedavg_gaussian_noise_clinic_3_r3-r3`
- Label flip, clinic_3 : `20261113_232506_042902_fedavg_label_flip_clinic_3_r3-r3`

### Branches robustes τ = 1,3

- Témoin sain : `20261114_000144_562444_robust_median_tau1.3`
- Inversion des signes, clinic_3 : `20261113_235526_057624_robust_median_tau1.3_sign_inversion_clinic_3_r3-r3`
- Bruit gaussien, clinic_3 : `20261113_235331_943743_robust_median_tau1.3_gaussian_noise_clinic_3_r3-r3`
- Label flip, clinic_3 : `20261113_235345_039170_robust_median_tau1.3_label_flip_clinic_3_r3-r3`

### Branches robustes τ = 1,175

- Témoin sain : `20261114_000959_724745_robust_median_tau1.175`
- Inversion des signes, clinic_3 : `20261114_000834_773763_robust_median_tau1.175_sign_inversion_clinic_3_r3-r3`
- Bruit gaussien exploratoire, clinic_2 : `20261114_001132_888502_robust_median_tau1.175_gaussian_noise_clinic_2_r3-r3`
- Label flip, clinic_3 : `20261114_001152_900662_robust_median_tau1.175_label_flip_clinic_3_r3-r3`
- Bruit gaussien, clinic_3 : `20261114_001323_139182_robust_median_tau1.175_gaussian_noise_clinic_3_r3-r3`

Chaque run conserve son `run_meta.json` et son `history.json` sous `offchain/runs/<run_id>/`. Un essai d’inversion des signes à τ=1,5 a été exclu de l’analyse principale, conformément à la décision de le refaire à τ=1,3.

## 6. Limites et suite

- Les comparaisons partent du même checkpoint et gardent les mêmes paramètres ; c’est une base contrôlée pour ces essais.
- Il n’y a qu’un checkpoint, une graine et une exécution par scénario. Les conclusions sont préliminaires.
- `accuracy_6` mesure la classification des six classes. `accuracy_normal` mesure la distinction normal/anormal ; cette dernière ne remplace pas la mesure à six classes.
- FedAvg conserve toutes les mises à jour. Les runs d’attaque FedAvg montrent donc l’effet de l’intégration de la contribution attaquée.
- L’agrégation robuste évaluée ici est une règle de distance à la médiane ; elle ne prouve pas l’intention malveillante. À `τ=1.175`, elle a rejeté l’inversion des signes dans l’essai observé, mais n’a pas rejeté correctement le bruit gaussien et le label flip ciblant `clinic_3` ; ces essais ont parfois conduit au rejet de `clinic_2`.
- Ces expériences historiques ont été lancées avant le branchement du registre local : elles décrivent les métriques de fédération et d’agrégation, sans preuve d'ancrage. Les nouvelles exécutions du serveur ancrent les contributions et les modèles dans un fichier JSONL indépendant par run.
- Les seuils robustes restent à examiner pour réduire les faux rejets et poursuivre les scénarios de défense. Les historiques existants servent de pièces de référence ; le fichier `measures/federation_history.json` ne contient que le résumé du dernier run.
