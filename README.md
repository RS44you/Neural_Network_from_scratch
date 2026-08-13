# Neural Network from scratch

Implémentation d'un réseau de neurones entièrement en Python, sans framework de deep learning (pas de PyTorch ni TensorFlow), pour comprendre et manipuler directement les mécanismes fondamentaux : propagation avant, calcul du coût, rétropropagation du gradient et descente de gradient.

Le réseau est entraîné et testé sur le dataset **MNIST** (images 28x28 de chiffres manuscrits, 0 à 9).

## Objectif

Ce projet a pour but pédagogique de réimplémenter "à la main" les briques d'un réseau de neurones classique :

- Neurones et couches entièrement paramétrables
- Fonctions d'activation (sigmoïde, ReLU)
- Calcul de la fonction de coût (erreur quadratique moyenne)
- Rétropropagation du gradient (backpropagation)
- Mise à jour des poids et biais par descente de gradient

Pour le détail mathématique complet (démonstrations des formules de rétropropagation, notations, etc.), voir [`docs/theorie.md`](docs/theorie.md).

## Structure du projet

```
.
├── neural_net/
  ├── network.py         # Classe principale du réseau de neurones
  ├── calculation.py     # Calculs liés à la propagation avant (forward pass)
  ├── gradients.py        # Calcul des gradients (rétropropagation)
  ├── activations.py     # Fonctions d'activation : sigma, deriv_sigma, relu, relu_prime
  └── data_utils.py       # Chargement et préparation des données (MNIST, one-hot, etc.)
├── docs/
│   └── theorie.md      # Explications mathématiques détaillées
├── train.py
├── test_model.py
└── README.md
```

## Fonctionnalités principales

- `load_file` : chargement du dataset depuis un fichier
- `convert_line_to_matrix` : conversion d'une image en vecteur/matrice exploitable
- `one_hot` : encodage one-hot des labels
- `save_matrix` : sauvegarde de résultats/paramètres
- `loss` : calcul de la fonction de coût

## Utilisation


train.py pour entrainer un modèle
test_model.py pour tester un modèle


## Prérequis

- Python 3.x
- csv, numpy, matplotlib, PIL, typing

## Ressources

Projet inspiré par :
- [3Blue1Brown — But what is a neural network?](https://www.youtube.com/watch?v=aircAruvnKk&list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)
- [Neural Networks and Deep Learning — Michael Nielsen](https://neuralnetworksanddeeplearning.com/chap1.html)
