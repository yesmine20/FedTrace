# Format d'empreinte FedTrace — version v3 (GELÉ)

> **Règle :** ce format ne change plus. Toute modification de la sérialisation
> donne une nouvelle version (v4) ; v3 reste disponible pour vérifier les
> enregistrements déjà ancrés. Module unique : `fingerprint.py`, importé par tous
> (agent d'ancrage, porte de certification, provenance).

## Ce qui est haché

| Fonction | Objet | Moment |
|---|---|---|
| `update_hash(params)` | poids locaux **complets** d'une clinique (`W` 61×6, `b` 6), pas la différence avec le modèle global | après l'entraînement local, avant l'agrégation |
| `model_hash(params)` | poids du modèle global | après l'agrégation d'un round ; avant chaque diagnostic |
| `preprocessing_hash(metadata)` | variables ordonnées, classes, moyennes, écarts-types et effectif de référence | enregistré avec chaque certificat de modèle |
| `explanation_hash(text)` | texte de l'explication | à chaque diagnostic et à chaque contrôle |

On hache les **valeurs chargées**, jamais les octets d'un fichier `.npz`
(un ZIP contient des métadonnées qui peuvent varier). Les métadonnées
(clinique, `n_samples`, horodatage) ne sont **pas** dans l'empreinte : elles
sont dans l'enregistrement signé.

## Règles de canonicalisation (poids)

1. Noms de paramètres **triés** (`sorted`).
2. Type **strictement float64** ; tout autre type est refusé (`FingerprintError`).
3. **NaN et infini refusés.**
4. **-0.0 → +0.0** (sur une copie, l'entrée n'est pas modifiée).
5. Octets **float64 little-endian (`<f8`)**, tableau contigu, **ordre C**.
6. En-tête JSON : `[{"name", "type": "float64-le", "shape"}, ...]`,
   `sort_keys=True`, séparateurs `(",", ":")`, `ensure_ascii=True`.
7. Préfixe : `b"FedTrace <kind> v3\0"` + longueur de l'en-tête (8 octets, little-endian),
   où `<kind>` vaut `model` ou `update` (séparation de domaine).

Empreinte = `SHA-256(préfixe + en-tête + octets des tableaux)`, en hexadécimal
minuscule (64 caractères).

## Règles de canonicalisation (explication)

`SHA-256( NFC(texte).encode("utf-8") )`. Ni `strip`, ni minuscules : une retouche
d'espace ou de casse doit être détectée. Le fichier est écrit et relu en UTF-8
avec `newline=""` (`save_explanation` / `load_explanation`) pour éviter la
conversion des fins de ligne sous Windows.

## Règles de canonicalisation (prétraitement)

Les métadonnées complètes de `preprocess.json` sont sérialisées en JSON UTF-8,
avec les clés triées, les séparateurs compacts et les valeurs non finies
refusées. Le préfixe `FedTrace preprocessing v1\0` sépare ce domaine de celui
des empreintes de poids. Chaque modèle signé porte cette empreinte. Au
diagnostic, le service la recalcule avant toute inférence; une modification des
variables, des classes ou des paramètres de normalisation fait échouer la
certification.

## Vecteur de référence (poids de test sans aléatoire)

`W = (arange(366, float64).reshape(61, 6) - 180) / 100`,
`b = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6]`

| Empreinte | Valeur attendue |
|---|---|
| `model_hash` | `c64c9e9e2ee18ae2fa24a445e60933d71a39139478a26d3e90f527b7551d6a91` |
| `update_hash` | `b22d171b0c32e2627a5d4df6c7e5d201f9610ac0aa529278dbbc8ade8fd9cd5d` |
| `explanation_hash("Facteurs : ANA élevé")` | `48da2e8834a9f1a76ca1c260b252746e51e63f7b42eaec716648e9b056ad62c6` |

Vérifié sur Linux (génération) et Windows / Python 3.13 (tests de l'auteure).
À rejouer par la personne B (`pytest -k fingerprint`).

## Erreurs

Une seule classe, `FingerprintError`, qui hérite de `ValueError` **et** de
`TypeError` : l'agent d'ancrage peut l'attraper sous l'un ou l'autre nom.
Un NaN ou un type invalide est une erreur définitive : la file de reprise
ne doit pas la rejouer indéfiniment.

## Limites connues

- Une empreinte prouve l'**intégrité**, pas l'origine : l'origine vient de la
  signature (B2) et de l'ancrage dans le registre (A3).
- Le temps de calcul croît linéairement avec la taille du modèle ; la taille de
  l'empreinte, elle, est constante (32 octets).
- Le hachage est déterministe **à poids donnés**. Deux entraînements donnent les
  mêmes poids seulement avec les graines fixées (vérifié : round 1, graine 42,
  Windows).
