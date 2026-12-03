<!--
Textes d'interprétation du notebook, insérés par scripts/build_notebook.py.
Un bloc par titre ANALYSE_n ; les sous-blocs (ANALYSE_5b...) sont facultatifs.
Ce commentaire, placé avant le premier titre, n'apparaît pas dans le notebook.
Après modification : scripts\run_notebook.bat --executer

Chaque bloc est placé juste après les cellules indiquées :
  ANALYSE_1 : contexte, classes et numérotation
  ANALYSE_2 : structure et nombre de fichiers
  ANALYSE_3 : format des images, répartition et déséquilibre des classes
  ANALYSE_3b : exemples d'images, images moyennes, intensité des pixels
  ANALYSE_3c : images en double
  ANALYSE_4 : transformations, découpage, fuite de données, mise à l'échelle
  ANALYSE_5 : variance expliquée et nombre de composantes nécessaires
  ANALYSE_5b : composantes affichées en images et reconstructions
  ANALYSE_5c : valeurs de k comparées
  ANALYSE_6 : modèle de référence, convergence et scores de validation
  ANALYSE_7 : tableau complet des configurations
  ANALYSE_7b : influence de k, de C, du blanchiment et de la pondération
  ANALYSE_7c : règle de sélection et configuration retenue
  ANALYSE_8 : organisation et comparaison des runs
  ANALYSE_9 : métriques globales et intervalles de confiance
  ANALYSE_9b : résultats par classe et matrices de confusion
  ANALYSE_9c : comparaison entre validation et test
  ANALYSE_10 : principales confusions et répartition des prédictions
  ANALYSE_10b : images bien et mal classées
  ANALYSE_10c : effet des doublons entre test et entraînement
  ANALYSE_11 : conclusion générale
-->

## ANALYSE_1

**Ce qu'il faut retenir.** Le problème est une classification à 7 classes sur des images 48x48 très petites, prises dans des conditions variées. Le hasard donne 14,3 % d'accuracy (1 chance sur 7). Un modèle qui répondrait toujours « joie », la classe la plus fréquente, obtiendrait 24,7 % d'accuracy sur le test, mais un macro-F1 d'environ 0,057 seulement. Ces deux repères servent de plancher pour juger nos résultats.

**Pourquoi le macro-F1.** Les classes sont très déséquilibrées (voir la section 3) : l'accuracy récompense surtout la classe « joie » et cache les échecs sur les classes rares. Le macro-F1 donne le même poids à chaque classe ; c'est la métrique de sélection de tout le projet. L'accuracy est donnée aussi, mais jamais seule.

**Numérotation des classes.** Le sujet numérote les classes dans un ordre (colère 0, dégoût 1, peur 2, joie 3, tristesse 4, surprise 5, neutre 6) qui n'est pas l'ordre alphabétique des dossiers utilisé par torchvision. Le projet applique une correspondance explicite, ce qui évite de mélanger « neutre », « tristesse » et « surprise » sans erreur visible.

**À propos des chiffres.** Les commentaires de ce notebook s'appuient sur l'exécution de référence de l'équipe (fichiers de `docs/resultats/`). Une réexécution sur la même machine redonne les mêmes scores à 0,001 près, mais sur une autre machine (par exemple Colab, avec d'autres versions de Python et de scikit-learn) les scores de validation se décalent d'environ 0,005. Les dix meilleures configurations étant à moins de 0,003 les unes des autres, la configuration retenue peut changer (par exemple `pca200_C0.01_cwnone` au lieu de `pca600_C1_cwnone`) et le macro-F1 de test varier de 0,01 à 0,02 ; les commentaires restent valables sur le fond (même ordre de grandeur, mêmes classes difficiles, mêmes confusions vers « joie »). Le mode rapide (50 images par classe) donne des chiffres sans valeur : dans ce cas les tableaux affichés ne correspondent pas aux valeurs citées dans le texte.

**Contraintes respectées.** Chaîne imposée : prétraitement PyTorch, PCA, régression logistique multinomiale (et rien d'autre), suivi MLflow, orchestration Airflow. Le jeu de test n'est utilisé qu'une seule fois, à la fin.

## ANALYSE_2

Le jeu est le FER2013 de Kaggle, rangé en un dossier par classe : 28 709 images pour l'apprentissage (`data/train`) et 7 178 pour le test (`data/test`), soit 35 887 images au total, ce qui correspond à la taille annoncée du jeu d'origine. Les sept dossiers existent dans les deux parties et aucun n'est vide. Le découpage entre train et test est celui du jeu : nous ne l'avons pas modifié, et le jeu de validation est pris uniquement dans `data/train` (section 4).

## ANALYSE_3

**Format.** Les 28 709 images d'apprentissage sont toutes en JPEG, de taille 48x48, en niveaux de gris. Aucune conversion de taille n'est nécessaire.

**Déséquilibre.** « Joie » représente 25,1 % du train (7 215 images) alors que « dégoût » n'en représente que 1,5 % (436 images) : un rapport de 16,5. Le test a la même répartition (rapport de 16,0), donc le jeu de test reflète fidèlement le jeu d'apprentissage. Trois conséquences pour la suite :

- Un modèle peut obtenir une bonne accuracy en privilégiant « joie », sans rien apprendre sur « dégoût ».
- Avec seulement 436 images (392 après découpage), la classe « dégoût » est très difficile à apprendre, et sa validation ne contient que 44 images : tout résultat sur cette classe est très bruité.
- Il faut regarder les scores classe par classe, et choisir un critère macro (macro-F1) plutôt que l'accuracy.

Cette analyse a été faite avant tout entraînement, comme le demande le sujet.

## ANALYSE_3b

Les images ne sont pas des portraits standardisés : on y voit des visages inclinés ou tournés, des mains devant la bouche, des lunettes, des enfants, des visages âgés, et même quelques illustrations. Cette variété explique en partie la difficulté du problème pour un modèle qui ne regarde que les pixels.

Du côté de l'intensité, la luminosité moyenne varie de 121 (tristesse) à 146 (surprise), pour une moyenne générale de 129,5, alors que l'écart-type à l'intérieur de chaque classe est d'environ 32. Le contraste moyen est presque identique d'une classe à l'autre (52 à 55). La luminosité apporte donc un signal faible, mais pas nul, que même un modèle linéaire peut exploiter, et il ne suffira pas à séparer les émotions.

Onze images sont uniformes (un seul niveau de gris). Elles ne représentent que 0,04 % du train et sont conservées telles quelles.

## ANALYSE_3c

**Doublons exacts.** Nous avons cherché les images identiques au pixel près. Dans le train, 1 035 groupes de copies regroupent 2 271 images (7,9 % du train). Parmi eux, 39 groupes (107 images) portent des étiquettes contradictoires : la même image est annotée avec deux émotions différentes. C'est une mesure directe du bruit d'annotation du jeu.

**Doublons entre test et apprentissage.** 568 images du test (7,9 %) existent aussi dans train ou validation. Elles ne sont pas réparties au hasard : 27,9 % des images de test « dégoût » et 27,9 % des images « surprise » sont dans ce cas (232 images pour « surprise »), contre 3 à 4 % pour « joie », « tristesse » et « neutre ».

**Ce que nous en avons fait.** Si des copies se retrouvaient à la fois dans l'apprentissage et dans la validation, la validation serait optimiste. Le découpage en train et validation garde donc ensemble toutes les copies d'une même image (section 4), et on vérifie qu'aucune image de validation n'est dans le train. Pour le test, que l'on ne peut pas modifier, on donne deux résultats : le test complet (officiel) et le test sans ces 568 doublons.

## ANALYSE_4

**Transformations.** Chaque image passe par `Grayscale`, `Resize` à 48x48 (sans effet ici, les images étant déjà à cette taille) puis `PILToTensor`, ce qui donne un tenseur 1x48x48 d'entiers ; il est ensuite aplati en un vecteur de 2 304 valeurs et divisé par 255 (valeurs entre 0 et 1). Aucune augmentation de données : avec une PCA et une régression logistique, elle apporterait peu et compliquerait la comparaison.

**Découpage.** La validation (2 871 images, environ 10 %) est un des dix plis d'une `StratifiedGroupKFold`. Stratifiée : les proportions de classes sont identiques entre train et validation (par exemple « joie » 25,13 % et 25,11 %). Groupée : toutes les copies d'une même image restent du même côté, ce qui supprime la fuite de données par doublons (0 image de validation présente dans le train). La graine est fixée à 42.

**Pas de fuite d'information.** La PCA est ajustée sur le train seul et appliquée ensuite à la validation. Il n'y a pas de standardisation pixel par pixel : tous les pixels sont dans la même unité, et la PCA centre les données avec la moyenne du train. Le jeu de test n'est pas chargé dans cette partie.

## ANALYSE_5

La PCA remplace les 2 304 pixels, très corrélés entre eux, par un petit nombre de composantes. La première composante explique à elle seule 28,8 % de la variance, les suivantes 9,8 %, 9,4 %, 5,5 %, puis de moins en moins.

| Composantes | Variance cumulée |
|---|---|
| 50 | 84,40 % |
| 100 | 89,75 % |
| 150 | 92,26 % |
| 200 | 93,81 % |

Pour atteindre 80 %, 90 %, 95 % et 99 % de la variance, il faut respectivement 32, 104, 257 et 899 composantes. La courbe monte vite puis devient très plate : les dernières centaines de composantes ne décrivent presque que du bruit fin.

**Attention.** La variance expliquée mesure ce qui varie le plus dans les images, pas ce qui sépare le mieux les émotions. Comme le montre la section suivante, les premières composantes décrivent surtout l'éclairage.

## ANALYSE_5b

**Composantes.** La première composante est presque uniforme : elle correspond à la luminosité globale de l'image (28,8 % de la variance). Les composantes 2 à 4 ressemblent à des gradients d'éclairage (un côté du visage plus clair, ou le haut plus clair que le bas). Les composantes de rang plus élevé (9, 10) font apparaître les zones des yeux et le contour du visage, qui ont davantage de rapport avec l'expression.

**Reconstructions.** Avec 50 composantes, les visages sont flous et l'expression est à peine lisible. Avec 100 composantes, les traits principaux (yeux, bouche, orientation de la tête) sont retrouvés. À 150 et 200 composantes, des détails comme les dents, les rides ou les sourcils reviennent, sans atteindre la netteté de l'original. On voit que le nombre de composantes agit directement sur l'information utile conservée, et pas seulement sur le bruit.

## ANALYSE_5c

Le sujet propose k = 50, 100, 150 et 200, ce qui couvre de 84 % à 94 % de variance. Nous avons gardé ces valeurs dans la grille de base. Comme la variance expliquée n'est pas le bon critère pour classer des émotions (section 5b), nous avons ajouté ensuite k = 300, 400 et 600, ainsi que les pixels bruts sans PCA (2 304 variables), pour vérifier si la grille de départ n'était pas trop étroite. Le choix de k est donc fait sur la validation, pas sur un seuil de variance fixé à l'avance.

## ANALYSE_6

**Le modèle de référence.** PCA à 200 composantes, régression logistique multinomiale, C = 1, solveur `lbfgs`. Il converge en 248 itérations (limite 1 000) et s'ajuste en environ 2 secondes.

| | Train | Validation |
|---|---|---|
| Accuracy | 0,391 | 0,371 |
| Macro-F1 | 0,316 | 0,297 |

**Lecture.** L'écart entre train et validation est faible : le modèle ne sur-apprend pas, il est limité par ce qu'un modèle linéaire sur des composantes de pixels peut exprimer. L'accuracy de 37 % est supérieure au hasard (14,3 %) et à la classe majoritaire (25 %), mais reste modeste.

**Par classe.** « Joie » est la mieux reconnue (rappel 0,70, F1 0,55), puis « surprise » (F1 0,46) et « neutre » (0,35). À l'opposé, « peur » a un rappel de 0,10 et « dégoût » de 0,07 (3 images sur 44 retrouvées). La matrice de confusion de validation montre que beaucoup d'images des autres classes sont rangées dans « joie ».

**Rôle de C.** C est l'inverse de la force de la régularisation L2 : plus C est petit, plus les coefficients sont contraints. Son effet est étudié à la section suivante.

## ANALYSE_7

Nous avons comparé 49 configurations sur la même validation, de la meilleure (macro-F1 de validation 0,3045) à la moins bonne (0,259). La grille de base du sujet compte 20 configurations (k de 50 à 200, C de 0,01 à 10), complétées par 5 essais avec classes pondérées et 24 essais d'extension (plus de composantes, PCA blanchie, pixels bruts). Les durées vont de 0,1 s (PCA blanchie) à 47 s (pixels bruts avec C = 1). Une seule configuration n'a pas convergé en 1 000 itérations : les pixels bruts avec C = 1, dont le score est donc à interpréter avec prudence.

## ANALYSE_7b

**Nombre de composantes k.** Avec le meilleur C pour chaque k, le macro-F1 de validation passe de 0,261 (k = 50) à 0,281 (100), 0,284 (150) et 0,297 (200) : le gain de 50 à 200 est d'environ 0,035, nettement supérieur au bruit de validation (de l'ordre de 0,01, voir la figure). Au-delà de 200 la courbe n'est plus monotone (0,277 à k = 300, 0,285 à 400, 0,305 à 600) : ces écarts restent proches du bruit. Les pixels bruts donnent 0,293, à peine moins que la PCA à 600 composantes (écart dans le bruit), pour un temps d'ajustement six fois plus long. La PCA réduit donc la dimension de 2 304 à 600 sans perte mesurable. L'écart entre le score d'apprentissage et celui de validation grandit avec k (0,366 contre 0,305 à k = 600), signe d'un début de sur-apprentissage.

**Régularisation C.** Pour k ≤ 150, C a un effet très faible (moins de 0,002 d'écart dès C = 0,1). Pour k grand, il compte davantage : à k = 200, C = 0,01 donne 0,284 contre 0,296 pour C = 1 ; à k = 600, C = 0,1 donne 0,288 contre 0,305 pour C = 1. Les valeurs C = 1 et C = 10 sont équivalentes.

**PCA blanchie.** À k = 200, le blanchiment donne le même score (0,296 contre 0,297) mais l'optimiseur converge en 16 itérations au lieu de 248 (0,2 s au lieu de 6,8 s). Le blanchiment améliore le conditionnement du problème, pas la qualité du modèle.

**Classes pondérées (`balanced`).** À k = 200 et C = 1, la pondération fait baisser le macro-F1 (0,280 contre 0,297) et l'accuracy (0,315 contre 0,371). Elle améliore pourtant fortement le rappel de « dégoût » (0,52 contre 0,07) et un peu celui de « colère » (0,20 contre 0,16), mais au prix d'un rappel de « joie » qui chute de 0,70 à 0,45. Le modèle déplace ses frontières sans avoir de meilleurs indices pour séparer les classes : il gagne d'un côté ce qu'il perd de l'autre. Le déséquilibre n'est donc pas le seul obstacle ; la faible expressivité du modèle l'est aussi.

## ANALYSE_7c

**Règle fixée avant de regarder le test.** Le critère est le macro-F1 de validation. Comme des écarts inférieurs à 0,003 sont du bruit, parmi les configurations à moins de 0,003 du meilleur nous prenons la plus simple (moins de composantes, puis C plus petit, classes non pondérées, sans blanchiment en cas d'égalité). Cette règle évite de choisir une configuration pour 0,0001 de mieux.

**Résultat.** Deux candidats : k = 600 avec C = 1 (0,3045) et k = 600 avec C = 10 (0,3020). La configuration retenue est `pca600_C1_cwnone`. Le modèle final est ensuite ré-entraîné sur train + validation (28 709 images) avec ces hyperparamètres, sans autre réglage.

**Limites du choix.** La valeur k = 600 est la plus grande essayée. Les pixels bruts (k = 2 304) ne font pas mieux (0,293), ce qui laisse penser qu'aller plus loin n'apporterait pas grand-chose. Un modèle à 200 composantes (0,297) aurait été un choix presque aussi bon et trois fois plus léger. Le sélectionné est le meilleur sur une seule validation de 2 871 images : son score est probablement légèrement optimiste (on a retenu le meilleur de 49). Enfin, deux exécutions complètes de la grille donnent des scores identiques à 0,001 près pour les modèles convergés, mais l'écart atteint 0,01 pour le modèle sans PCA qui n'a pas convergé.

## ANALYSE_8

**Organisation.** Toutes les expériences sont dans l'expérience MLflow `fer2013_pca_logreg` (51 runs) : 20 de la grille de base, 5 avec classes pondérées, 24 d'extension, 1 modèle final et 1 évaluation sur le test. Chaque run enregistre :

- les paramètres : nombre de composantes, blanchiment, C, pondération des classes, solveur, itérations maximales, graine, tailles d'apprentissage et de validation ;
- les métriques : accuracy et macro-F1 de train et de validation, précision et rappel macro, F1 et rappel par classe, durée, nombre d'itérations, convergence ;
- les artifacts : matrice de confusion et rapport de classification.

Les tags `phase` (grille, desequilibre, extension, final, evaluation) et `lot` (date du lancement) permettent de filtrer et de regrouper les runs.

**Comparaison.** Les captures ci-dessous montrent le tableau trié par macro-F1 de validation, la comparaison de plusieurs runs (même C, k différents) et le graphique de la métrique. On y retrouve la hausse du score avec k et l'équivalence entre les valeurs de C.

**Un exemple d'utilité réelle.** Lors d'un premier entraînement, le script a été lancé deux fois : chaque configuration est apparue en double dans MLflow, et le classement comptait les copies. C'est MLflow qui a rendu l'anomalie visible (52 runs au lieu de 26). Nous avons corrigé le code (une seule ligne par configuration dans le classement, avertissement au lancement, tags `lot`) puis réinitialisé la base. MLflow sert ici à comparer et à contrôler les expériences, pas seulement à produire des captures.

**Lancer l'interface.** `scripts\run_mlflow.bat`, puis http://127.0.0.1:5000.

## ANALYSE_9

Le jeu de test a été évalué une seule fois, avec le modèle final `pca600_C1_cwnone`. Les intervalles sont des intervalles de confiance à 95 % obtenus par bootstrap (1 000 tirages, graine 42).

| | Test complet (7 178) | Test sans doublons (6 610) |
|---|---|---|
| Accuracy | 0,376 [0,364 ; 0,387] | 0,365 [0,354 ; 0,377] |
| Macro-F1 | 0,307 [0,293 ; 0,319] | 0,280 [0,269 ; 0,290] |

**Lecture.** Notre accuracy vaut 1,5 fois celle de la classe majoritaire (24,7 %) et 2,6 fois le hasard ; le macro-F1 est environ cinq fois celui du modèle « toujours joie » (0,057). Les intervalles ont une largeur d'environ 0,025 : des écarts plus petits entre deux modèles ne seraient pas significatifs.

**Deux versions du résultat.** Le test complet est le résultat officiel, mais il contient 568 images déjà vues à l'apprentissage. Le test sans doublons est une mesure plus honnête de la capacité à généraliser : le macro-F1 y baisse de 0,027. Les deux intervalles ne se recouvrent pas pour le macro-F1, mais les deux jeux ne sont pas indépendants (le second est inclus dans le premier) : la différence est expliquée par les doublons, pas par un hasard d'échantillonnage. Nous retenons la version sans doublons comme estimation prudente.

## ANALYSE_9b

**Par classe (test complet).**

| Classe | Précision | Rappel | F1 |
|---|---|---|---|
| joie | 0,454 | 0,666 | 0,540 |
| surprise | 0,502 | 0,489 | 0,495 |
| neutre | 0,341 | 0,342 | 0,342 |
| tristesse | 0,295 | 0,288 | 0,291 |
| peur | 0,265 | 0,170 | 0,207 |
| colère | 0,240 | 0,156 | 0,189 |
| dégoût | 0,171 | 0,054 | 0,082 |

L'ordre est le même qu'en validation. Deux facteurs l'expliquent : la fréquence de la classe (joie 25 % des données, dégoût 1,5 %) et le caractère visuel de l'expression. Un grand sourire ou une bouche ouverte forment de larges motifs qu'un modèle linéaire sait capter ; les différences entre colère, peur et tristesse tiennent à des détails fins (sourcils, paupières) qui lui échappent.

**Sans doublons**, « surprise » passe de 0,495 à 0,417 de F1 et « dégoût » tombe à 0 : aucune des 80 images de dégoût n'est retrouvée. Sur le test complet, les 6 images de dégoût correctement classées sont toutes des doublons de l'apprentissage. Cette classe n'est, en pratique, pas apprise.

Les matrices de confusion (en nombres et normalisées par ligne) sont affichées ci-dessous : la diagonale est faible partout sauf pour « joie » et « surprise », et la colonne « joie » est la plus remplie.

## ANALYSE_9c

Sur le test complet, les scores sont très proches de la validation : macro-F1 de 0,307 contre 0,305 et accuracy de 0,376 contre 0,369 (écarts de 0,002 et 0,007). La sélection des hyperparamètres sur la validation n'a donc pas produit de surapprentissage global à la validation, ce qui est attendu avec un modèle aussi simple.

Les écarts classe par classe sont plus informatifs. Le F1 de « surprise » est de 0,417 en validation, 0,495 sur le test complet, mais 0,417 sur le test sans doublons : la validation, qui ne contient aucun doublon du train par construction, et le test sans doublons donnent exactement la même valeur, ce qui confirme que l'écart du test complet vient des doublons. Pour « dégoût », la validation donne 0,123 mais le test sans doublons 0 : avec seulement 44 images en validation, quatre images retrouvées suffisent à donner un F1 non nul, ce qui illustre le bruit sur cette classe. Cette seule classe explique 0,018 des 0,025 de baisse entre le macro-F1 de validation et celui du test sans doublons.

## ANALYSE_10

**Les erreurs vont presque toutes vers « joie ».** Les quatre confusions les plus fréquentes ont la même destination :

| Vraie classe | Prédite | Nombre | Part de la classe |
|---|---|---|---|
| tristesse | joie | 332 | 26,6 % |
| neutre | joie | 324 | 26,3 % |
| colère | joie | 315 | 32,9 % |
| peur | joie | 273 | 26,7 % |

Le modèle prédit « joie » 2 603 fois alors qu'il y a 1 774 images de joie (rapport de 1,47). À l'inverse, « colère » (0,65), « peur » (0,64) et surtout « dégoût » (0,32) sont sous-prédites. Quand le modèle hésite, il rend la classe la plus fréquente : un comportement classique d'un classifieur peu informé sur un jeu déséquilibré.

**Paires de classes.** Les paires les plus confondues dans les deux sens sont joie–tristesse (518 erreurs, 17 % des images des deux classes), joie–neutre (484), tristesse–neutre (452, la part la plus élevée avec 18 %) et colère–joie (423).

**Peur et surprise contre joie et tristesse.** On pourrait attendre que peur et surprise, qui partagent yeux écarquillés et bouche ouverte, soient les plus confondues entre elles. Ce n'est pas le cas : 202 confusions (11 % des images des deux classes) contre 518 (17 %) pour joie et tristesse. Les erreurs du modèle suivent d'abord la fréquence des classes, pas la ressemblance des expressions : « peur » est le plus souvent rangée dans « joie », « tristesse » ou « neutre ».

## ANALYSE_10b

**Erreurs fréquentes (figure des trois principales confusions).** Beaucoup de visages tristes classés « joie » ont la bouche ouverte, par exemple un bébé qui pleure ou une personne en train de crier : un motif de bouche ouverte et de dents ressemble à un sourire pour un modèle qui compare des gabarits de pixels. Les visages de colère classés « joie » montrent souvent les dents serrées. Parmi les images de « neutre » classées « joie », plusieurs ont un visage incliné ou une main devant la bouche. On remarque aussi, dans la ligne « colère », une image qui est une page de texte, sans visage : le jeu contient du bruit.

**Probabilités.** Ces erreurs sont presque toujours faites avec une probabilité moyenne ou faible (de 0,3 à 0,65) : le modèle hésite plutôt qu'il ne se trompe avec assurance.

**Erreurs à forte probabilité.** Les erreurs commises avec une probabilité de 0,9 à 0,99 sont intéressantes. Plusieurs visages étiquetés « peur » sont prédits « surprise » avec une probabilité de 0,92 à 0,99 : ils ont les yeux grands ouverts et la bouche ouverte, et un observateur humain y verrait aussi de la surprise. Il s'agit donc plus d'ambiguïté d'étiquettes que d'erreurs du modèle. D'autres erreurs confiantes concernent des images difficiles : visage très sombre, partiellement caché, ou vu de côté.

## ANALYSE_10c

**Effet des doublons.** Sur les 568 images du test qui existent aussi dans l'apprentissage, l'accuracy est de 0,502 contre 0,365 sur le reste, soit 0,137 de plus (et un macro-F1 de 0,411 contre 0,280). Cet avantage mesure ce que le modèle gagne à avoir vu l'image.

**Un avantage limité.** Même pour des images vues à l'apprentissage, le modèle n'est correct qu'une fois sur deux : il ne mémorise pas ses données d'entraînement, il est trop peu flexible pour cela. C'est une autre manière de constater que le modèle sous-apprend plutôt qu'il ne sur-apprend.

**Concentration.** Les doublons sont surtout des images de « surprise » (232 sur 568), avec une précision de 0,89 sur ces images, et de « dégoût » (31). Cela explique pourquoi ces deux classes sont les plus affectées par le retrait des doublons.

**Étiquettes contradictoires.** 16 images du test ont une étiquette différente de toutes leurs copies dans l'apprentissage. Aucun modèle ne peut les retrouver par mémorisation, et seules 2 d'entre elles sont prédites avec l'étiquette d'une copie. Ces cas confirment que les étiquettes de FER2013 sont bruitées et que la limite de ce qu'on peut obtenir est inférieure à 100 %, même pour un très bon modèle.

## ANALYSE_11

**Bilan chiffré.** Le modèle retenu (PCA à 600 composantes, régression logistique multinomiale avec C = 1, sans pondération des classes) atteint un macro-F1 de 0,305 en validation, de 0,307 sur le test complet et de 0,280 sur le test sans doublons (accuracy de 0,376 et 0,365). C'est environ cinq fois le macro-F1 du modèle « toujours joie » et 1,5 fois son accuracy, mais cela reste un niveau modeste.

**Ce que nous avons appris.**

- **PCA.** Passer de 50 à 200 composantes améliore nettement le score (environ 0,035 de macro-F1) ; au-delà, les écarts sont dans le bruit. Une PCA à 600 composantes fait au moins aussi bien que les pixels bruts (0,305 contre 0,293) avec quatre fois moins de variables et un ajustement six fois plus rapide. Le blanchiment accélère l'optimisation sans améliorer le modèle.
- **Régularisation.** C compte peu avec peu de composantes et davantage avec beaucoup ; C = 1 suffit.
- **Déséquilibre.** Pondérer les classes déplace les erreurs sans améliorer le macro-F1. Le modèle prend « joie » comme classe par défaut ; « dégoût » n'est pas apprise.
- **Données.** 7,9 % du test sont des doublons de l'apprentissage, ce qui gonfle le résultat officiel de 0,027 de macro-F1 ; les étiquettes sont bruitées (étiquettes contradictoires, images sans visage).
- **Méthode.** Découpage groupé pour éviter les fuites, critère macro-F1, règle de sélection fixée à l'avance, test utilisé une seule fois, intervalles de confiance, suivi MLflow de toutes les configurations.

**Limites.** Un modèle linéaire sur des composantes de pixels ne peut pas décrire la forme fine des sourcils ou des paupières, qui distinguent colère, peur et tristesse. Une seule validation (un pli sur dix) donne des scores bruités, surtout pour les classes rares. La valeur maximale de k essayée (600) est le choix retenu, même si les pixels bruts suggèrent un plateau. Aucune de ces limites n'a été corrigée en regardant le test.

**Pistes, hors du périmètre du sujet.** Utiliser des caractéristiques plus adaptées aux visages ou un réseau de neurones convolutif ; valider par validation croisée complète ; corriger le jeu d'étiquettes contradictoires.
