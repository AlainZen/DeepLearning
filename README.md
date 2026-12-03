# Classification d'images de déchets : MLP, CNN et transfer learning

## 1. Intro

On fait un modèle capable de reconnaître le type de déchet à partir d'une photo puis on justifie le choix de son architecture en la comparant à d'autres

## 2. Le dataset

C'est un dataset Kaggle avec 12 259 images et 10 classes.
Il était fourni en 3 versions des mêmes images (original, 256 et 384) on en a pris une seule sinon la même photo se retrouve dans le train et dans le test et aussi que ça devenait de plus en plus lourd pour la tablette du dada...

### 2.1 Exploration

Nombre d'images par classe :

- clothes : 1892
- glass : 1736
- plastic : 1597
- shoes : 1449
- cardboard : 1411
- paper : 1336
- metal : 930
- battery : 756
- biological : 699
- trash : 453

Les classes sont pas équilibrées, clothes a 4 fois plus d'images que trash. Du coup trash, biological et battery manquent de cas et le modèle les apprend moins bien. L'accuracy seule peut donc tromper et on regarde aussi le F1 macro (figure : explo_classes.png)

![Nombre d'images par classe](explo_classes.png)

### 2.2 Les images

Ce qu'on a vu sur les exemples (figure : explo_exemples.png)

- les fonds changent beaucoup, des produits sur fond blanc ou des objets par terre
- plein d'images ont des bandes grises pour les rendre carrées, peut-être que le modèle s'en sert comme indice mais on l'a pas testé
- certaines étiquettes sont bizarres, des briques de soupe dans cardboard et un plat cuisiné dans biological
- trash c'est un peu le fourre-tout et en plus c'est la plus petite classe

![Exemples d'images par classe](explo_exemples.png)

### 2.3 Découpage

On a séparé en train 70 % (8581 images), validation 15 % (1839) et test 15 % (1839) en gardant les mêmes proportions de classes partout

## 3. Les modèles

Images en 96x96, optimiseur Adam, learning rate 1e-3, batch de 16. On garde les meilleurs poids selon la validation

- MLP : la baseline, il aplatit l'image donc il perd sa structure (7 112 330 paramètres, 10 epochs)
- CNN : 3 conv et 3 max pool (156 074 paramètres, 10 epochs)
- CNN avec loss pondérée : le même mais les petites classes comptent plus dans la loss
- ResNet18 en transfer learning : pré-entraîné sur ImageNet, on gèle tout et on entraîne que la dernière couche (5 130 paramètres, 5 epochs)

## 4. Métriques

L'accuracy suffit pas avec des classes déséquilibrées donc on regarde aussi

- la précision : quand il prédit une classe, combien de fois il a raison
- le recall : sur les vrais exemples d'une classe, combien il en retrouve
- le F1 macro : la moyenne du F1 de chaque classe, toutes les classes comptent pareil

Exemple, le MLP a 38,9 % d'accuracy mais seulement 31,5 % de F1 macro parce qu'il prédit jamais trash

## 5. Résultats

Sur le test (accuracy puis F1 macro) :

- MLP : 0,389 et 0,315
- CNN : 0,694 et 0,669
- CNN pondéré : 0,671 et 0,657
- ResNet18 transfer : 0,741 et 0,730

Entre le MLP et le CNN on gagne environ 30 points avec 45 fois moins de paramètres, donc plus de paramètres ça veut pas dire meilleur, le CNN garde la structure de l'image. Le ResNet passe devant avec seulement 5 130 paramètres entraînés

Pondérer la loss aide pas, le recall de trash monte (0,397 à 0,574) mais la précision tombe (0,794 à 0,398) donc le F1 de trash baisse (0,529 à 0,470). On a aussi un début d'overfitting sur le CNN (train 0,763 et val 0,682)

## 6. Matrices de confusion

(figures : confusion_mlp.png, confusion_cnn.png, confusion_resnet18_transfer.png)

![Matrice de confusion MLP](confusion_mlp.png)

![Matrice de confusion CNN](confusion_cnn.png)

![Matrice de confusion ResNet18](confusion_resnet18_transfer.png)

- MLP : il prédit jamais trash et il répond plastic par défaut
- CNN : plastic pris pour cardboard (32), paper pris pour cardboard (30), glass pris pour plastic (27). Metal est la pire classe avec 55 bons sur 140
- ResNet : trash passe à 43 sur 68. Il reste glass pris pour metal (30), cardboard pris pour paper (24) et glass pris pour plastic (21)

Ce sont surtout des matières qui se ressemblent et des étiquettes pas claires

## 7. Conclusion

On garde le ResNet18 en transfer learning parce qu'il est meilleur sur toutes les métriques, même sur trash. Le CNN fait déjà un bon score pour sa taille

Limites : un seul entraînement par modèle donc les petits écarts sont pas fiables, peu d'epochs sur CPU, seulement 68 images de test pour trash et des images en 96x96. Pour aller plus loin on pourrait entraîner le CNN plus longtemps et dégeler le dernier bloc du ResNet
