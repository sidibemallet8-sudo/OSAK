# OSAK

**OSAK (Optimized Structural Adaptation Kernel)** étudie l’apprentissage conjoint de la topologie, des opérateurs et de la profondeur computationnelle sur des ordinateurs modestes.

## Hypothèse centrale

Les données simples devraient activer moins de connexions et moins d’étapes que les données complexes. OSAK apprend une topologie dynamique, choisit des opérateurs contextuels et estime un critère d’arrêt.

## Architecture

1. `InputEncoder` produit une représentation commune.
2. `DynamicTopologyGenerator` crée une matrice de connexions sparse différentiable.
3. `AdaptiveOperatorEngine` sélectionne quatre opérateurs CPU légers.
4. `ComputationalController` fournit une probabilité d’arrêt.
5. `OSAK` produit les logits et une trace structurelle.

## Prototype initial

```bash
python -m pip install torch pytest
pytest -q
python examples/train_xor.py
```

Le modèle actuel est un démonstrateur, pas une architecture validée. Il ne permet pas encore de conclure qu’un réseau adaptatif est plus efficace qu’un Transformer ou un graphe statique.

## Etat scientifique

- Tests unitaires du passage avant et du gradient.
- Tâche XOR CPU en cours de validation.
- Aucune revendication de performance non mesurée.
- Résultats négatifs à conserver dans `experiments/results/`.

## Roadmap

- suppression douce des arrêts aléatoires au profit d’un arrêt différentiable stable
- coût FLOP explicite et sparse réel
- benchmark XOR, parité, copie et dépendances longues
- baselines Transformer, graphe statique et opérateurs fixes
- latence CPU Windows 10 et mémoire mesurées
- traçabilité complète des expériences

## Licence

MIT
