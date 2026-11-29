# Scénarios de démonstration FedTrace

## Préparation

Depuis la racine du projet, initialiser les identités si `secrets/` n'existe pas, lancer un run complet, puis ouvrir l'interface :

```powershell
python -m crypto.make_keys
python -m federation.server --strategy fedavg --rounds 5 --seed 42
streamlit run app.py
```

Dans l'interface, choisir le run créé. Les cas proviennent du jeu synthétique de test; les identifiants de source et la classe réelle ne sont pas affichés.

## Scénario nominal

Dans l'onglet « Rounds », montrer pour chaque round l'empreinte du modèle, sa stratégie, les métriques et les contributions ancrées. Dans « Diagnostic », sélectionner un cas et un modèle certifié, puis produire le résultat. La décision est signée et le texte de l'explication est conservé hors chaîne.

Dans « Provenance et intégrité », sélectionner la décision produite et remonter des contributions du modèle jusqu'au modèle parent initial. L'interface vérifie l'intégrité de la chaîne avant d'afficher les données.

## Modèle non certifié

Dans « Diagnostic », téléverser un fichier `.npz` d'un ancien run non ancré ou d'un autre run. La porte doit afficher « Modèle inconnu » et ne pas produire de diagnostic. Le fichier peut être choisi dans `offchain/runs/<autre_run>/r001/global_model.npz`.

## Explication altérée

Après un diagnostic ancré, modifier le fichier texte associé dans `offchain/runs/<run_id>/decisions/<decision_id>.txt` (par exemple ajouter une ligne). Dans « Provenance et intégrité », la vérification doit signaler que l'explication a été modifiée. Restaurer le fichier original après la démonstration si l'on souhaite retrouver une vérification valide.

## Clinique malveillante et défense robuste

Lancer une expérience FedAvg avec une inversion de mise à jour, puis la même attaque avec l'agrégateur robuste :

```powershell
python -m federation.server --strategy fedavg --rounds 5 --seed 42 --attack-type sign_inversion --attack-clinic clinic_3 --attack-start-round 1 --attack-strength 1
python -m federation.server --strategy robust_median --tau 1.175 --rounds 5 --seed 42 --attack-type sign_inversion --attack-clinic clinic_3 --attack-start-round 1 --attack-strength 1
```

Comparer dans `history.json` les métriques et les cliniques écartées. Le seuil robuste est expérimental : il peut aussi rejeter une contribution honnête; le résultat observé doit être présenté tel quel et non comme une garantie générale.

## Indisponibilité et rejeu

Les scénarios de panne du registre sont couverts par le faux registre déterministe et la file durable. Les tests d'agent démontrent l'arrêt, la reprise et le traitement d'un accusé perdu (`tests/test_agent.py`, `tests/test_queue.py`). En exécution réelle, les fichiers `.queue.db` persistent par run; après rétablissement du registre, rejouer avec `python -m anchoring.replay --run-id <run_id> --retry-failed` si des tentatives transitoires sont épuisées.

## Comparaison des coûts

Exécuter `python -m measures.experiment_suite --seeds 0 1 2 3 4 --rounds 20 --strategy fedavg`, puis présenter `measures/comparaison.json`. Les trois modes isolent le coût de fédération, l'ancrage des modèles, puis l'ancrage complet des contributions et modèles. Le registre utilisé est local; ces mesures ne sont pas des latences de blockchain distribuée.

## Temps de provenance A4

Pour mesurer la lecture d'une décision et la vérification de ses poids et de son explication à 1, 5, 10 et 20 rounds, exécuter :

```powershell
.\.venv\Scripts\python.exe -m measures.provenance_benchmark --repetitions 20
```

Le script crée quatre runs complets sur les données synthétiques, ancre une décision de démonstration par run et répète 20 fois la lecture de provenance. Il écrit les moyennes, médianes, minimums et maximums dans `measures/provenance_timings.json`. Les durées dépendent de la machine et du registre JSONL local.
