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

**À retenir.** Classification à 7 classes sur des images 48x48. Le hasard donne 14,3 % d'accuracy. Un modèle qui répond toujours « joie » obtient 24,7 % d'accuracy sur le test, mais seulement 0,057 de macro-F1 : ce sont nos deux planchers.

**Macro-F1.** Les classes sont très déséquilibrées : l'accuracy favorise « joie » et cache les échecs sur les classes rares. Le macro-F1 donne le même poids à chaque classe, c'est la métrique de sélection du projet. L'accuracy est donnée aussi, jamais seule.

**Numérotation.** Le sujet ordonne les classes autrement que l'ordre alphabétique de torchvision (colère 0, dégoût 1, peur 2, joie 3, tristesse 4, surprise 5, neutre 6). Une correspondance explicite évite de les mélanger.

**Chiffres.** Les commentaires s'appuient sur l'exécution de référence (`docs/resultats/`). Sur une autre machine (Colab, par exemple), les scores bougent un peu et la configuration retenue peut changer (`pca200_C0.01_cwnone` au lieu de `pca600_C1_cwnone`), avec 0,01 à 0,02 d'écart en macro-F1 de test. Le fond reste le même. En mode rapide (50 images par classe), les chiffres n'ont aucune valeur.

## ANALYSE_2

Le jeu est le FER2013 de Kaggle, un dossier par classe : 28 709 images d'apprentissage (`data/train`) et 7 178 de test (`data/test`), soit 35 887 au total, comme annoncé. Les sept classes sont présentes des deux côtés. Le découpage train / test est celui du jeu ; la validation est prise uniquement dans `data/train`.

## ANALYSE_3

**Format.** Toutes les images d'apprentissage sont des JPEG 48x48 en niveaux de gris : aucune conversion de taille.

**Déséquilibre.** « Joie » pèse 25,1 % du train (7 215 images), « dégoût » 1,5 % (436) : un rapport de 16,5. Le test a la même répartition (16,0). Conséquences :

- on peut avoir une bonne accuracy en privilégiant « joie » sans rien apprendre sur « dégoût » ;
- « dégoût » est très difficile à apprendre (392 images après découpage) et sa validation n'en compte que 44 : tout résultat sur cette classe est bruité ;
- il faut regarder les scores par classe et choisir un critère macro.

## ANALYSE_3b

Les images ne sont pas des portraits standardisés : visages inclinés, mains devant la bouche, lunettes, enfants, personnes âgées, quelques illustrations. Cette variété rend le problème difficile pour un modèle qui ne voit que des pixels.

La luminosité moyenne va de 121 (tristesse) à 146 (surprise), pour 129,5 en général et un écart-type d'environ 32 dans chaque classe. Le contraste est presque le même partout (52 à 55). La luminosité donne donc un signal faible, qui ne suffira pas à séparer les émotions. Onze images sont uniformes (0,04 % du train) ; elles sont gardées.

## ANALYSE_3c

**Doublons dans le train.** 1 035 groupes de copies exactes regroupent 2 271 images (7,9 % du train). Dans 39 groupes (107 images), la même image porte deux étiquettes différentes : mesure directe du bruit d'annotation.

**Doublons test / apprentissage.** 568 images du test (7,9 %) existent aussi dans le train ou la validation, surtout en « dégoût » et « surprise » (27,9 % de ces classes ; 232 images pour « surprise »), contre 3 à 4 % pour « joie », « tristesse » et « neutre ».

**Traitement.** Le découpage train / validation garde ensemble toutes les copies d'une image : la validation reste honnête (aucune image de validation dans le train, vérifié). Le test ne se modifie pas : on rapporte le test complet (officiel) et le test sans ces 568 doublons.

## ANALYSE_4

**Transformations.** `Grayscale`, `Resize` 48x48 (sans effet ici), `PILToTensor`, puis aplatissement en 2 304 valeurs divisées par 255. Pas d'augmentation de données : elle apporterait peu avec une PCA et une régression logistique.

**Découpage.** La validation (2 871 images, environ 10 %) est un pli d'une `StratifiedGroupKFold`. Stratifiée : mêmes proportions de classes que le train (« joie » 25,13 % et 25,11 %). Groupée : les copies d'une image restent du même côté. Graine 42.

**Pas de fuite.** La PCA est ajustée sur le train seul. Pas de standardisation pixel par pixel : tous les pixels ont la même unité, et la PCA centre avec la moyenne du train. Le test n'est pas chargé ici.

## ANALYSE_5

La PCA remplace les 2 304 pixels, très corrélés, par quelques composantes. La première explique 28,8 % de la variance, les suivantes 9,8 %, 9,4 % et 5,5 %.

| Composantes | Variance cumulée |
|---|---|
| 50 | 84,40 % |
| 100 | 89,75 % |
| 150 | 92,26 % |
| 200 | 93,81 % |

Pour 80 %, 90 %, 95 % et 99 % de variance, il faut 32, 104, 257 et 899 composantes. La courbe devient vite très plate : les dernières centaines de composantes décrivent surtout du bruit fin. Attention : la variance mesure ce qui varie le plus dans les images, pas ce qui sépare les émotions.

## ANALYSE_5b

**Composantes.** La première est presque uniforme : c'est la luminosité globale. Les composantes 2 à 4 ressemblent à des gradients d'éclairage. Vers les rangs 9 et 10 apparaissent les yeux et le contour du visage, plus proches de l'expression.

**Reconstructions.** À 50 composantes, les visages sont flous. À 100, les traits principaux reviennent (yeux, bouche, orientation). À 150 et 200, on retrouve des détails (dents, rides, sourcils) sans atteindre l'original.

## ANALYSE_5c

Le sujet propose k = 50, 100, 150 et 200 (84 % à 94 % de variance) ; la grille de base les garde. Comme la variance n'est pas le bon critère pour classer des émotions, nous avons ajouté k = 300, 400 et 600 et les pixels bruts (2 304 variables), pour vérifier que la grille n'était pas trop étroite. Le choix de k se fait sur la validation, pas sur un seuil de variance.

## ANALYSE_6

**Modèle de référence.** PCA à 200 composantes, régression logistique multinomiale, C = 1, solveur `lbfgs`. Il converge en 248 itérations (limite 1 000) et s'ajuste en environ 2 secondes.

| | Train | Validation |
|---|---|---|
| Accuracy | 0,391 | 0,371 |
| Macro-F1 | 0,316 | 0,297 |

**Lecture.** Peu d'écart entre train et validation : le modèle ne sur-apprend pas, il est limité par sa nature linéaire. 37 % d'accuracy bat le hasard (14,3 %) et la classe majoritaire (25 %), mais reste modeste.

**Par classe.** « Joie » est la mieux reconnue (rappel 0,70, F1 0,55), puis « surprise » (F1 0,46) et « neutre » (0,35). « Peur » a un rappel de 0,10 et « dégoût » de 0,07 (3 images sur 44). Beaucoup d'images des autres classes sont rangées dans « joie ».

C est l'inverse de la force de la régularisation L2 : plus il est petit, plus les coefficients sont contraints.

## ANALYSE_7

49 configurations sont comparées sur la même validation, de 0,3045 de macro-F1 pour la meilleure à 0,259 pour la moins bonne : 20 de la grille du sujet (k de 50 à 200, C de 0,01 à 10), 5 avec classes pondérées et 24 d'extension (plus de composantes, PCA blanchie, pixels bruts). Les durées vont de 0,1 s à 47 s. Une seule configuration n'a pas convergé en 1 000 itérations (pixels bruts, C = 1) : son score est à lire avec prudence.

## ANALYSE_7b

**Nombre de composantes.** Avec le meilleur C pour chaque k, le macro-F1 passe de 0,261 (k = 50) à 0,281, 0,284 et 0,297 (k = 200) : environ +0,035, au-dessus du bruit de validation (environ 0,01). Au-delà, la courbe n'est plus monotone (0,277 à k = 300, 0,285 à 400, 0,305 à 600) : ces écarts restent proches du bruit. Les pixels bruts font 0,293, à peine moins que 600 composantes, avec un ajustement six fois plus long. La PCA réduit donc 2 304 variables à 600 sans perte mesurable. L'écart entre train et validation grandit avec k (0,366 contre 0,305 à k = 600) : début de sur-apprentissage.

**Régularisation.** Pour k ≤ 150, C change peu le score (moins de 0,002 dès C = 0,1). Pour k grand, il compte plus : à k = 200, C = 0,01 donne 0,284 contre 0,296 pour C = 1 ; à k = 600, C = 0,1 donne 0,288 contre 0,305. C = 1 et C = 10 sont équivalents.

**PCA blanchie.** À k = 200, même score (0,296 contre 0,297), mais 16 itérations au lieu de 248 (0,2 s au lieu de 6,8 s). Le blanchiment améliore le conditionnement, pas la qualité.

**Classes pondérées.** À k = 200 et C = 1, le macro-F1 baisse (0,280 contre 0,297) ainsi que l'accuracy (0,315 contre 0,371). Le rappel de « dégoût » monte de 0,07 à 0,52 et celui de « colère » de 0,16 à 0,20, mais celui de « joie » tombe de 0,70 à 0,45. Le modèle déplace ses frontières sans meilleurs indices : le déséquilibre n'est pas le seul obstacle, la faible expressivité du modèle l'est aussi.

## ANALYSE_7c

**Règle fixée avant de regarder le test.** Critère : macro-F1 de validation. Les écarts de moins de 0,003 étant du bruit, on retient, parmi les configurations à moins de 0,003 du meilleur, la plus simple (moins de composantes, puis C plus petit, classes non pondérées, sans blanchiment).

**Résultat.** Deux candidats : k = 600 avec C = 1 (0,3045) et avec C = 10 (0,3020). Configuration retenue : `pca600_C1_cwnone`. Le modèle final est réentraîné sur train + validation (28 709 images), sans autre réglage.

**Limites.** k = 600 est la plus grande valeur essayée, mais les pixels bruts (0,293) suggèrent un plateau. Un modèle à 200 composantes (0,297) était presque aussi bon et trois fois plus léger. Le score retenu est le meilleur de 49 sur une seule validation de 2 871 images : il est probablement un peu optimiste. Enfin, deux exécutions complètes de la grille donnent les mêmes scores à 0,001 près pour les modèles convergés, et à 0,01 près pour le modèle sans PCA non convergé.

## ANALYSE_8

**Organisation.** Tout est dans l'expérience MLflow `fer2013_pca_logreg` (51 runs) : 20 de grille, 5 pondérées, 24 d'extension, 1 modèle final, 1 évaluation. Chaque run enregistre :

- les paramètres : composantes, blanchiment, C, pondération, solveur, itérations, graine, tailles des jeux ;
- les métriques : accuracy et macro-F1 (train, validation), précision et rappel macro, F1 par classe, durée, itérations, convergence ;
- les artifacts : matrice de confusion et rapport de classification.

Les tags `phase` et `lot` (date du lancement) servent à filtrer.

**Comparaison.** Les captures montrent le tableau trié par macro-F1, la comparaison de runs (même C, k différents) et le graphique de la métrique : le score monte avec k et les valeurs de C se valent.

**Utilité réelle.** Lors d'un premier entraînement, le script a été lancé deux fois : chaque configuration est apparue en double (52 runs au lieu de 26). C'est MLflow qui a rendu l'anomalie visible. Nous avons corrigé le code (une ligne par configuration dans le classement, avertissement au lancement, tags `lot`) et réinitialisé la base.

Interface : `scripts\run_mlflow.bat`, puis http://127.0.0.1:5000.

## ANALYSE_9

Le test a été évalué une seule fois, avec le modèle final `pca600_C1_cwnone`. Intervalles de confiance à 95 % par bootstrap (1 000 tirages, graine 42).

| | Test complet (7 178) | Test sans doublons (6 610) |
|---|---|---|
| Accuracy | 0,376 [0,364 ; 0,387] | 0,365 [0,354 ; 0,377] |
| Macro-F1 | 0,307 [0,293 ; 0,319] | 0,280 [0,269 ; 0,290] |

**Lecture.** L'accuracy vaut 1,5 fois celle de la classe majoritaire (24,7 %) et 2,6 fois le hasard ; le macro-F1 vaut environ cinq fois celui de « toujours joie » (0,057). Les intervalles font environ 0,025 de large : un écart plus petit entre deux modèles n'est pas significatif.

**Deux résultats.** Le test complet est le résultat officiel, mais il contient 568 images déjà vues. Sans elles, le macro-F1 baisse de 0,027. C'est un effet des doublons, pas du hasard : nous retenons la version sans doublons comme estimation prudente.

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

L'ordre est le même qu'en validation. Deux facteurs l'expliquent : la fréquence de la classe et la netteté de l'expression. Un grand sourire ou une bouche ouverte forment de larges motifs qu'un modèle linéaire capte ; colère, peur et tristesse tiennent à des détails fins (sourcils, paupières) qui lui échappent.

**Sans doublons**, « surprise » passe de 0,495 à 0,417 de F1 et « dégoût » tombe à 0 : aucune des 80 images n'est retrouvée. Les 6 images « dégoût » trouvées sur le test complet étaient toutes des doublons. Cette classe n'est pas apprise.

Sur les matrices de confusion ci-dessous, la diagonale est faible partout sauf pour « joie » et « surprise », et la colonne « joie » est la plus remplie.

## ANALYSE_9c

Sur le test complet, les scores sont proches de la validation : macro-F1 0,307 contre 0,305, accuracy 0,376 contre 0,369. Le réglage sur la validation n'a donc pas produit de surapprentissage notable.

Par classe, c'est plus parlant. Le F1 de « surprise » vaut 0,417 en validation (sans doublons par construction) et 0,417 sur le test sans doublons, mais 0,495 sur le test complet : l'écart vient bien des doublons. Pour « dégoût », la validation donne 0,123 et le test sans doublons 0 : avec 44 images, quelques images retrouvées suffisent à changer le F1, ce qui montre le bruit sur cette classe. Elle explique à elle seule 0,018 des 0,025 de baisse entre le macro-F1 de validation et celui du test sans doublons.

## ANALYSE_10

**Les erreurs vont presque toutes vers « joie ».**

| Vraie classe | Prédite | Nombre | Part de la classe |
|---|---|---|---|
| tristesse | joie | 332 | 26,6 % |
| neutre | joie | 324 | 26,3 % |
| colère | joie | 315 | 32,9 % |
| peur | joie | 273 | 26,7 % |

« Joie » est prédite 2 603 fois pour 1 774 images réelles (rapport 1,47). « Colère » (0,65), « peur » (0,64) et surtout « dégoût » (0,32) sont sous-prédites. Dans le doute, le modèle rend la classe la plus fréquente.

**Paires.** Les plus confondues dans les deux sens : joie–tristesse (518 erreurs, 17 %), joie–neutre (484), tristesse–neutre (452, 18 %) et colère–joie (423).

**Peur et surprise.** Elles partagent yeux écarquillés et bouche ouverte, mais ne sont confondues que 202 fois (11 %), contre 518 (17 %) pour joie et tristesse. Les erreurs suivent d'abord la fréquence des classes, pas la ressemblance des expressions.

## ANALYSE_10b

**Erreurs fréquentes.** Beaucoup de visages tristes classés « joie » ont la bouche ouverte (bébé qui pleure, personne qui crie) : pour un modèle qui compare des pixels, bouche ouverte et dents ressemblent à un sourire. Les visages de colère classés « joie » montrent souvent les dents serrées. Les « neutre » classés « joie » ont souvent le visage incliné ou une main devant la bouche. La ligne « colère » contient même une page de texte sans visage : le jeu est bruité. Ces erreurs se font avec une probabilité faible ou moyenne (0,3 à 0,65) : le modèle hésite plus qu'il ne se trompe avec assurance.

**Erreurs à forte probabilité** (0,9 à 0,99). Plusieurs visages étiquetés « peur » sont prédits « surprise » : yeux grands ouverts, bouche ouverte, un humain y verrait aussi de la surprise. C'est plus de l'ambiguïté d'étiquette qu'une erreur du modèle. D'autres sont des images très sombres, cachées ou de profil.

## ANALYSE_10c

**Effet des doublons.** Sur les 568 images du test déjà vues, l'accuracy est de 0,502 contre 0,365 sur le reste (+0,137) et le macro-F1 de 0,411 contre 0,280. C'est ce que gagne le modèle à avoir vu l'image.

**Avantage limité.** Même sur des images vues, il n'a juste qu'une fois sur deux : il ne mémorise pas, il est trop peu flexible. Le modèle sous-apprend plus qu'il ne sur-apprend.

**Concentration.** Ces doublons sont surtout des « surprise » (232 sur 568, précision de 0,89 sur ces images) et des « dégoût » (31) : ce sont les classes les plus touchées par leur retrait.

**Étiquettes contradictoires.** 16 images du test ont une étiquette différente de toutes leurs copies. Aucun modèle ne les retrouve par mémorisation, et 2 seulement sont prédites avec l'étiquette d'une copie. Les étiquettes de FER2013 sont bruitées : même un très bon modèle reste loin de 100 %.

## ANALYSE_11

**Bilan.** Le modèle retenu (PCA à 600 composantes, régression logistique multinomiale, C = 1, classes non pondérées) atteint un macro-F1 de 0,305 en validation, 0,307 sur le test complet et 0,280 sur le test sans doublons (accuracy 0,376 et 0,365). C'est environ cinq fois le macro-F1 de « toujours joie » et 1,5 fois son accuracy : un niveau modeste.

**Ce que nous avons appris.**

- **PCA.** De 50 à 200 composantes, le score progresse nettement (+0,035 de macro-F1) ; au-delà, c'est du bruit. 600 composantes font au moins aussi bien que les pixels bruts (0,305 contre 0,293), avec quatre fois moins de variables et un ajustement six fois plus rapide. Le blanchiment accélère l'optimisation sans améliorer le modèle.
- **Régularisation.** C compte peu avec peu de composantes, plus avec beaucoup ; C = 1 suffit.
- **Déséquilibre.** Pondérer les classes déplace les erreurs sans améliorer le macro-F1. « Joie » sert de classe par défaut ; « dégoût » n'est pas apprise.
- **Données.** 7,9 % du test sont des doublons de l'apprentissage, qui gonflent le macro-F1 officiel de 0,027 ; les étiquettes sont bruitées.
- **Méthode.** Découpage groupé, critère macro-F1, règle de sélection fixée à l'avance, test utilisé une fois, intervalles de confiance, suivi MLflow de toutes les configurations.

**Limites.** Un modèle linéaire sur des pixels ne décrit pas la forme fine des sourcils et des paupières. Une seule validation est bruitée, surtout pour les classes rares. k = 600 est la plus grande valeur essayée, même si les pixels bruts suggèrent un plateau. Aucune limite n'a été corrigée en regardant le test.

**Pistes, hors sujet.** Des caractéristiques adaptées aux visages ou un réseau convolutif ; une validation croisée complète ; la correction des étiquettes contradictoires.
