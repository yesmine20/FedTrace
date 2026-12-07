# Dataset externe utilisé par FedTrace RF

Source : [Rheumatic and autoimmune diseases dataset, Harvard Dataverse, DOI 10.7910/DVN/VM4OR3](https://doi.org/10.7910/DVN/VM4OR3), version 3. L'article associé est Mahdi, Jahani et Abd (2025), *Data in Brief* 60, 111623, DOI 10.1016/j.dib.2025.111623. La notice Dataverse déclare la licence CC0-1.0.

Le fichier attendu est `Rheumatic and Autoimmune Disease Dataset.xlsx`. Pour le récupérer avec son checksum épinglé :

```powershell
python -m scripts.fetch_autoimmune_dataset
```

Le fichier est anonymisé selon la notice de l'article. Il contient 12 085 lignes et les colonnes Age, Gender, ESR, CRP, RF, Anti-CCP, HLA-B27, ANA, Anti-Ro, Anti-La, Anti-dsDNA, Anti-Sm, C3, C4 et Disease. **Il ne contient aucun identifiant patient, établissement ou colonne de source.** Les quatre établissements de collecte cités dans l'article ne peuvent donc pas être attribués aux lignes. FedTrace répartit les lignes d'entraînement dans trois clients simulés et ne leur attribue aucun nom d'établissement.

La source complète, la version, la licence, le nom du fichier et son checksum sont consignés dans `dataset_manifest.json`. Les données restent hors chaîne.
