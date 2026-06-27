dataset description

    Le projet utilise trois jeux de données différents pour traiter des données tabulaires, spatiales et séquentielles.

    Pour les données tabulaires, le jeu de données "Wine Quality" (vin rouge) est utilisé pour effectuer des classifications.

    Pour les données spatiales, le projet utilise "Fashion-MNIST", constitué d'images en niveaux de gris d'articles de vêtements.

    Pour les données séquentielles, un jeu de données de traduction de phrases (Tatoeba) anglais-allemand est exploité pour entraîner un modèle Seq2Seq.

Dataset visualisation

    Les cartes d'activation (feature maps) de la première couche convolutive sont extraites et sauvegardées visuellement.

    Une figure générée compare l'image originale du vêtement avec les résultats de 6 filtres différents, illustrant comment le réseau extrait les caractéristiques spatiales.

Preprocessing

    Données tabulaires : Les caractéristiques sont isolées des étiquettes de qualité, divisées en ensembles d'entraînement, de validation et de test, puis normalisées à l'aide de la fonction StandardScaler de la bibliothèque scikit-learn.

    Images (spatiales) : Les images Fashion-MNIST sont converties en tenseurs et leurs valeurs de pixels sont normalisées dans la plage [-1, 1] via transforms.Normalize((0.5,), (0.5,)).

    Texte (séquentielles) : Le texte subit un nettoyage rigoureux : conversion Unicode vers ASCII, mise en minuscules, et suppression des caractères spéciaux tout en conservant la ponctuation et les trémas allemands. Les séquences sont limitées à une longueur maximale de 15 mots pour économiser la mémoire GPU, avec un ajout dynamique de padding via une fonction collate_fn personnalisée.

Model definition

    mlp : Le perceptron multicouche est implémenté sous deux formes : un modèle séquentiel standard (nn.Sequential) et une classe orientée objet personnalisée (CustomMLP héritant de nn.Module) utilisant des couches linéaires (nn.Linear) et des fonctions d'activation ReLU.

    cnn : L'architecture spatiale utilise un ModifiableLeNet personnalisable qui permet d'activer ou désactiver des convolutions 1x1 et de basculer entre un pooling de type "max" ou "average".

    rnn : Le modèle séquentiel utilise une architecture Encodeur-Décodeur classique. L'EncoderRNN crée un vecteur de contexte avec une couche d'Embedding et une couche GRU, tandis que le DecoderRNN utilise également un GRU et une couche linéaire pour prédire les mots cibles.

Model training

    Training loop : La boucle d'entraînement déplace les tenseurs vers le GPU, réinitialise les gradients de l'optimiseur Adam, effectue la propagation avant (forward), calcule la perte (généralement CrossEntropyLoss), et met à jour les poids via rétropropagation. Pour le RNN, le mécanisme de "Teacher Forcing" est appliqué avec une probabilité de 50% pour accélérer et stabiliser l'apprentissage.

    Validation : À chaque époque, les modèles sont basculés en mode évaluation (.eval()) avec les gradients bloqués (torch.no_grad()) pour calculer la perte et l'exactitude sur l'ensemble de validation sans mettre à jour les poids.

    Saving the model : Le système de sauvegarde garde la trace des meilleures performances obtenues sur l'ensemble de validation. Si le modèle s'améliore, l'état complet (state_dict) est sauvegardé sous format .pth dans le dossier results/saved_models/.

    Model evaluation : Différentes métriques de test sont calculées : le MLP utilise l'exactitude, la précision, le rappel et le score F1 ; le RNN de traduction est évalué en calculant mathématiquement le score BLEU sur un échantillon aléatoire.

    Confusion matrix : Pendant la phase finale d'évaluation du modèle MLP, une matrice de confusion complète est générée et affichée grâce à sklearn.metrics afin de cartographier la répartition exacte des prédictions réelles par rapport aux cibles.

synthesis of results

    Une série d'expériences met en évidence l'impact des stratégies d'initialisation de poids (Gaussienne, Constante et Xavier) sur la qualité de l'apprentissage du réseau.

    La comparaison directe entre l'architecture MLP et CNN appliquée au jeu de données visuel Fashion-MNIST prouve que le CNN est généralement plus performant car il préserve les relations spatiales qui sont perdues lors de l'aplatissement requis par le MLP.

    L'intégration d'une convolution modulaire 1x1 au sein de LeNet est également comparée à la ligne de base (baseline) pour en mesurer les avantages.

    Le traducteur Seq2Seq démontre une bonne maîtrise grammaticale en fournissant des traductions fonctionnelles de l'anglais vers l'allemand de phrases de test, validées globalement par la métrique automatisée BLEU.
