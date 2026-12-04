# Résultats du meilleur modèle

Les chiffres viennent des fichiers de [`resultats/`](resultats/), produits par le pipeline. L'analyse détaillée est dans le notebook (`notebooks/FER2013_ML.ipynb`).

## 1. Modèle retenu

| | |
|---|---|
| Configuration | `pca600_C1_cwnone` |
| Prétraitement | niveaux de gris, 48x48, 2 304 pixels divisés par 255 |
| PCA | 600 composantes, sans blanchiment, ajustée sur le train seul |
| Classifieur | régression logistique multinomiale, L2, **C = 1**, `lbfgs`, 1 000 itérations maximum (convergé en 512), classes non pondérées |
| Graine | 42 |
| Modèle final | réentraîné sur train + validation (28 709 images) |
| Sélection | macro-F1 de validation ; à moins de 0,003 du meilleur, la configuration la plus simple |

Deux candidats à moins de 0,003 : `pca600_C1_cwnone` (0,3045) et `pca600_C10_cwnone` (0,3020). C = 1 est le plus simple.

## 2. Scores

Intervalles de confiance à 95 % par bootstrap (1 000 tirages, graine 42). Le test a été évalué **une seule fois**.

| | Validation (2 871) | Test complet (7 178) | Test sans doublons (6 610) | Doublons seuls (568) |
|---|---:|---:|---:|---:|
| Accuracy | 0,369 | 0,376 [0,364 ; 0,387] | 0,365 [0,354 ; 0,377] | 0,502 |
| Macro-F1 | 0,305 | 0,307 [0,293 ; 0,319] | 0,280 [0,269 ; 0,290] | 0,411 |
| Macro précision | 0,318 | 0,324 | 0,282 | 0,519 |
| Macro rappel | 0,306 | 0,309 | 0,288 | 0,434 |
| F1 pondéré | | 0,356 | 0,344 | 0,519 |

Repères : hasard 14,3 % d'accuracy ; « toujours joie » 24,7 % d'accuracy et environ 0,057 de macro-F1.

Le test complet est le résultat officiel, mais il contient 568 images déjà vues à l'apprentissage. Le test sans doublons est l'estimation la plus prudente. Il confirme la validation pour l'accuracy ; le macro-F1 y baisse de 0,025, dont 0,018 viennent de la seule classe « dégoût » (44 images en validation, 80 sans doublons en test). Le reste tient au bruit d'une validation unique et au choix de la meilleure de 49 configurations.

## 3. Par classe

| Classe | Précision | Rappel | F1 | Support | F1 sans doublons | Support sans doublons |
|---|---:|---:|---:|---:|---:|---:|
| colère | 0,240 | 0,156 | 0,189 | 958 | 0,167 | 892 |
| dégoût | 0,171 | 0,054 | 0,082 | 111 | 0,000 | 80 |
| peur | 0,265 | 0,170 | 0,207 | 1 024 | 0,192 | 930 |
| joie | 0,454 | 0,666 | 0,540 | 1 774 | 0,544 | 1 717 |
| tristesse | 0,295 | 0,288 | 0,291 | 1 247 | 0,291 | 1 203 |
| surprise | 0,502 | 0,489 | 0,495 | 831 | 0,417 | 599 |
| neutre | 0,341 | 0,342 | 0,342 | 1 233 | 0,347 | 1 189 |

## 4. Confusions

- Les quatre premières vont toutes vers « joie » : tristesse → joie (332, 26,6 % de la classe), neutre → joie (324, 26,3 %), colère → joie (315, 32,9 %), peur → joie (273, 26,7 %).
- « Joie » est prédite 2 603 fois pour 1 774 images réelles (rapport 1,47) ; « colère » (0,65), « peur » (0,64) et « dégoût » (0,32) sont sous-prédites.
- Paires les plus confondues : joie–tristesse (518), joie–neutre (484), tristesse–neutre (452), colère–joie (423).
- Peur et surprise : 202 confusions (11 %), contre 518 (17 %) pour joie et tristesse.

![Matrice de confusion, test complet](figures/matrice_confusion_complet.png)

![Matrice de confusion, test sans doublons](figures/matrice_confusion_sans_doublons.png)

![Trois confusions les plus fréquentes](figures/exemples_confusions.png)

![Erreurs les plus sûres d'elles](figures/erreurs_confiantes.png)

## 5. Effet des doublons

- 568 images du test (7,9 %) existent aussi dans le train ou la validation : 232 « surprise », 94 « peur », 66 « colère », 57 « joie », 44 « tristesse », 44 « neutre », 31 « dégoût ».
- Accuracy de 0,502 sur ces images contre 0,365 sur le reste.
- Les 6 images « dégoût » trouvées sur le test complet sont toutes des doublons : sans doublons, aucune des 80 n'est retrouvée.
- 16 images du test ont une étiquette différente de toutes leurs copies : aucun modèle ne peut les retrouver par mémorisation.

## 6. Choix de la configuration

![Synthèse de la grille](figures/synthese_grille.png)

| Famille | Meilleure configuration | Macro-F1 de validation |
|---|---|---:|
| PCA simple | 600 composantes, C = 1 | 0,3045 |
| PCA simple | 200 composantes, C = 1 | 0,2965 |
| PCA blanchie | 200 composantes, C = 1 | 0,2956 |
| Pixels bruts (sans PCA) | C = 1 (non convergé) | 0,2926 |
| Classes pondérées | 600 composantes, C = 0,1 | 0,2870 |

Les 49 configurations sont dans [`resultats/resultats_grille.csv`](resultats/resultats_grille.csv).

## 7. Fichiers

| Fichier | Contenu |
|---|---|
| [`resultats/meilleure_config.json`](resultats/meilleure_config.json) | configuration retenue, métriques de validation, candidats, identifiants MLflow |
| [`resultats/modele_final.json`](resultats/modele_final.json) | paramètres du modèle final, données utilisées, temps d'ajustement |
| [`resultats/metriques_test.json`](resultats/metriques_test.json) | toutes les métriques du test (trois jeux, intervalles, par classe) |
| [`resultats/rapport_test.txt`](resultats/rapport_test.txt) | rapport complet de l'évaluation |
| [`resultats/resultats_grille.csv`](resultats/resultats_grille.csv) | les 49 configurations |
| [`resultats/synthese_grille.csv`](resultats/synthese_grille.csv) | meilleure ligne par famille et par nombre de composantes |
| [`figures/`](figures/), [`captures/`](captures/) | figures de l'analyse, captures MLflow et Airflow |

Le modèle entraîné (`models/modele_final.joblib`, 5,5 Mo environ) n'est pas versionné : `scripts\run_train.bat` le régénère. Les artifacts de l'évaluation sont dans l'expérience MLflow, run `evaluation_test`.

## 8. Reproduire

```bat
setup.bat 3.11
scripts\run_preprocess.bat
scripts\run_train.bat
scripts\run_evaluate.bat
```

Sur la même machine, les scores des modèles convergés sont reproduits à 0,001 près ; d'une machine à l'autre, ils peuvent bouger d'environ 0,005 et la configuration retenue peut changer. L'évaluation est refusée si elle a déjà été faite pour le même modèle final : relancer l'entraînement crée un nouveau modèle et la rendrait possible, ce qu'il faut éviter pour ne pas régler le modèle sur le test.
