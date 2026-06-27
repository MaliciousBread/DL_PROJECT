# Architectures de Deep Learning : Données Tabulaires, Spatiales et Séquentielles

Ce dépôt contient une implémentation complète *from scratch* de trois architectures fondamentales d'apprentissage profond (Deep Learning) en utilisant PyTorch. Le projet fait le lien entre les mathématiques théoriques et l'ingénierie logicielle pratique en passant de simples opérations sur les tenseurs à des pipelines de réseaux de neurones complexes conformes aux standards de l'industrie.

**Auteur :** Adnane Belayachi  
**Niveau :** 4ème Année d'Ingénierie  

## Prérequis Matériels
Ce projet est optimisé pour l'efficacité mémoire et l'exécution par lots (batchs). L'entraînement a été développé et profilé localement sur un GPU d'ordinateur portable NVIDIA RTX 5060. Un minimum de 4 Go de VRAM est recommandé pour exécuter les modèles Seq2Seq sans goulot d'étranglement de la mémoire.

## Structure du Projet
```text
deep_learning_project/
│
├── data/raw/                 # Ignoré par git (téléchargement de CIFAR/Fashion-MNIST/Corpus texte)
├── notebooks/
│   └── main_execution.ipynb  # Notebook principal d'exécution et de visualisation
├── results/                  # Cartes d'activation générées et métriques d'entraînement
└── src/
    ├── part1_mlp/            # MLP Orientés Objet pour les Données Tabulaires
    ├── part2_cnn/            # Opérations mathématiques pures et CNN LeNet pour les Données Spatiales
    └── part3_rnn/            # Architecture Seq2Seq (Encodeur-Décodeur GRU) pour la Traduction de Texte

