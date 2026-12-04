# Reconnaissance d'émotions faciales (FER2013) : PCA + régression logistique

Projet de Machine Learning (M2, ECE Paris, Data Engineer App). Un pipeline complet, du prétraitement PyTorch à l'orchestration Airflow, qui classe des visages 48x48 en 7 émotions avec **une PCA suivie d'une régression logistique multinomiale** (aucun autre modèle). Les expériences sont suivies avec **MLflow**.

Équipe : Cyprien Berthelot, Mathis Verrier, Basile Herquelle.

[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MaiSlan/ML_ECE_Project/blob/main/notebooks/FER2013_ML.ipynb)

## Sommaire

1. [Dataset](#1-dataset)
2. [Architecture](#2-architecture)
3. [Installation](#3-installation)
4. [Lancer le pipeline en local](#4-lancer-le-pipeline-en-local)
5. [Notebook et Colab](#5-notebook-et-colab)
6. [MLflow](#6-mlflow)
7. [DAG Airflow](#7-dag-airflow)
8. [Résultats](#8-résultats)
9. [Choix méthodologiques et limites](#9-choix-méthodologiques-et-limites)
10. [Reproductibilité](#10-reproductibilité)
11. [Structure du dépôt](#11-structure-du-dépôt)

## 1. Dataset

[FER2013 (Kaggle, `msambare/fer2013`)](https://www.kaggle.com/datasets/msambare/fer2013) : 35 887 images 48x48 en niveaux de gris, un dossier par classe. Les données ne sont pas dans le dépôt : elles vont dans `data/train/<classe>/` et `data/test/<classe>/` (ou dans le dossier de `FER2013_DATA_DIR`).

| Classe | Train | Test |
|---|---:|---:|
| colère (angry) | 3 995 | 958 |
| dégoût (disgust) | 436 | 111 |
| peur (fear) | 4 097 | 1 024 |
| joie (happy) | 7 215 | 1 774 |
| tristesse (sad) | 4 830 | 1 247 |
| surprise | 3 171 | 831 |
| neutre (neutral) | 4 965 | 1 233 |
| **Total** | **28 709** | **7 178** |

Trois particularités, repérées avant tout entraînement :

- **Déséquilibre** : « joie » est 16,5 fois plus fréquente que « dégoût ». La métrique de sélection est donc le **macro-F1**, pas l'accuracy.
- **Doublons** : 2 271 images du train appartiennent à des groupes de copies exactes (dont 107 avec des étiquettes contradictoires), et **568 images du test (7,9 %) existent aussi dans le train ou la validation**.
- **Étiquettes bruitées** : émotions ambiguës, quelques images sans visage.

## 2. Architecture

```
data/train, data/test
        │
 preprocessing.py   niveaux de gris → 48x48 → tenseur PyTorch → 2 304 pixels /255
        │           découpage train / validation (StratifiedGroupKFold, groupes = doublons exacts)
 pca_analyse.py     PCA ajustée sur le train seul : variance, composantes, reconstructions
        │
 train.py           grille (k, C) + classes pondérées + extension (k jusqu'à 600, PCA blanchie,
        │           pixels bruts) → une run MLflow par configuration
        │           sélection sur le macro-F1 de validation → modèle final (train + validation)
        │
 evaluate.py        évaluation sur le test, une seule fois : intervalles de confiance,
                    matrices de confusion, analyse des erreurs → run MLflow « evaluation_test »
```

Le code est dans `src/fer2013/` (`config`, `preprocessing`, `doublons`, `pca_analyse`, `suivi`, `train`, `evaluate`). Le notebook et le DAG n'ont pas de logique propre : ils appellent ces modules. Les scripts `.bat` sont des raccourcis Windows vers `python -m fer2013.<module>`.

## 3. Installation

Dépendances : `requirements.txt` (torch, torchvision, numpy, pandas, scikit-learn, matplotlib, Pillow, mlflow, joblib) et `requirements-dev.txt` (+ jupyterlab, ipykernel, nbformat). Airflow n'est que dans l'image Docker (Airflow 3.4.0, Python 3.11). Python 3.10 à 3.13 ; testé de bout en bout avec **3.11** (recommandé).

```bat
git clone https://github.com/MaiSlan/ML_ECE_Project.git
cd ML_ECE_Project
setup.bat 3.11
```

`setup.bat` crée `.venv`, installe les dépendances, enregistre un noyau Jupyter « Python (FER2013) » et lance `scripts\check_env.py` (une dizaine de minutes, relançable sans risque). Placer ensuite les données dans `data\train\` et `data\test\`.

Sous Linux ou macOS : `python -m venv .venv && source .venv/bin/activate`, `pip install -r requirements-dev.txt`, `export PYTHONPATH=src`, puis `python -m fer2013.preprocessing`.

## 4. Lancer le pipeline en local

Depuis la racine du projet. `--limit-per-class 50` donne un essai rapide (sorties séparées).

| Étape | Commande | Durée* |
|---|---|---|
| Prétraitement (cache) | `scripts\run_preprocess.bat` | 9 min, puis instantané |
| Analyse de la PCA | `scripts\run_pca.bat` | quelques secondes |
| Entraînement : grille, sélection, modèle final | `scripts\run_train.bat` | 5 à 7 min |
| Évaluation finale **(une seule fois)** | `scripts\run_evaluate.bat` | 10 s |
| Tout enchaîner | `scripts\run_pipeline.bat` | 7 à 16 min |
| Interface MLflow / notebook | `scripts\run_mlflow.bat` / `scripts\run_notebook.bat` | |

\* Portable de 8 Go de RAM, 8 threads.

- **Le test n'est évalué qu'une fois.** Une seconde évaluation du même modèle est refusée (code 3) sauf avec `--reevaluer`. `run_pipeline.bat` réentraîne un modèle : ne l'utiliser pour une évaluation réelle que si l'équipe est d'accord.
- `run_train.bat tout --reprendre` reprend après une interruption ; sans `--reprendre`, toutes les runs sont recréées (le classement garde la plus récente de chaque configuration). `--sans-baseline-brute` saute les modèles sur pixels bruts, les plus lents.
- Réinitialiser le suivi (rare) : arrêter MLflow, puis `Remove-Item -Recurse -Force mlflow.db, mlartifacts` dans PowerShell.

## 5. Notebook et Colab

`notebooks/FER2013_ML.ipynb` suit les 11 sections du sujet (contexte, dataset, exploration, préparation, PCA, entraînement, optimisation, MLflow, évaluation, analyse des erreurs, conclusion). Il est généré par `scripts/build_notebook.py` à partir de `notebooks/analyses.md` et livré avec ses sorties.

**En local** : `scripts\run_notebook.bat` ouvre JupyterLab ; `--executer` reconstruit et exécute le notebook sans interface ; `--smoke --executer` fait un essai rapide. Le notebook affiche alors les résultats déjà enregistrés et ne relance ni l'entraînement long ni l'évaluation du test (drapeaux `RECALCULER` et `MODE_RAPIDE` en tête).

**Sur Colab** : cliquer sur le badge (le dépôt doit rester public). La première cellule clone le dépôt, installe les dépendances et règle les chemins. Une session neuve n'a aucun résultat : le notebook lance donc tout le pipeline, puis évalue le test une seule fois. À choisir avant « Exécuter tout » :

- `MODE_RAPIDE = True` : 50 images par classe, quelques minutes, chiffres sans valeur (sert à vérifier que tout s'exécute) ;
- `MODE_RAPIDE = False` (défaut) : données complètes, plusieurs dizaines de minutes.

Après un changement de ce réglage, redémarrer l'environnement d'exécution. Les données sont téléchargées avec `kagglehub` ; en cas d'échec, déposer `archive.zip` (ou `train/` et `test/`) dans `/content`. Les chiffres commentés viennent de l'exécution de référence (`docs/resultats/`) : sur Colab, ils peuvent différer (voir section 10).

## 6. MLflow

`scripts\run_mlflow.bat` ouvre http://127.0.0.1:5000 (base `mlflow.db` et dossier `mlartifacts/`, hors de Git). L'expérience `fer2013_pca_logreg` contient 51 runs : 20 de grille, 5 à classes pondérées, 24 d'extension, 1 modèle final, 1 évaluation. Chaque run enregistre les paramètres (composantes, blanchiment, C, pondération, solveur, itérations, graine), les métriques (accuracy, macro-F1, précision, rappel, F1 par classe, durée, convergence) et des artifacts (matrice de confusion, rapport). Les tags `phase` et `lot` permettent de filtrer. Dans l'interface : onglet **Runs**, trier par `val_macro_f1`, cocher des runs, **Compare**.

| Runs triés par macro-F1 | Comparaison de runs |
|---|---|
| ![Tableau](docs/captures/mlflow_01_table.png) | ![Comparaison](docs/captures/mlflow_02_comparaison.png) |

| Graphique du macro-F1 | Run du modèle final |
|---|---|
| ![Graphique](docs/captures/mlflow_03_graphique.png) | ![Modèle final](docs/captures/mlflow_04_run_final.png) |

| Run d'évaluation sur le test | Artifacts de l'évaluation |
|---|---|
| ![Évaluation](docs/captures/mlflow_05_evaluation.png) | ![Artifacts](docs/captures/mlflow_05b_artefacts.png) |

## 7. DAG Airflow

Le DAG `dags/fer2013_pipeline.py` lance, tâche par tâche, les mêmes commandes que les scripts locaux :

```
verifier_donnees → preprocessing → analyse_pca → grille → desequilibre → extension
                 → selectionner → entrainer_final → evaluer_test → resume
```

Airflow tourne dans Docker (Docker Desktop démarré, au moins 4 Go de mémoire pour WSL, environ 10 Go de disque) avec un conteneur MLflow séparé. Tout passe par `docker_airflow.bat` :

```bat
docker_airflow.bat check     :: Docker, mémoire, disque, ports 8080 et 5000
docker_airflow.bat build     :: construit l'image (première fois, ~5 min)
docker_airflow.bat up        :: démarre Airflow et MLflow
docker_airflow.bat trigger   :: lance le DAG (ou « Déclencher » dans l'interface)
docker_airflow.bat test      :: exécute le DAG sans interface
docker_airflow.bat down      :: arrête tout, résultats conservés
docker_airflow.bat reset     :: supprime conteneurs et volumes du projet (confirmation)
```

Airflow : http://localhost:8080 (`admin` / `admin`, accès local seulement). MLflow du conteneur : http://localhost:5000, expérience `fer2013_airflow` (arrêter `run_mlflow.bat` avant, même port). `data/` est monté en lecture seule.

| Paramètre | Défaut | Rôle |
|---|---|---|
| `limit_per_class` | 50 | images par classe (vide : toutes) |
| `sans_baseline_brute` | oui | saute les modèles sur pixels bruts |
| `reprendre` | oui | saute les configurations déjà terminées |
| `evaluer_test` | **non** | n'ouvre le test que si demandé |
| `reevaluer` | non | autorise une seconde évaluation |

Par défaut, le DAG travaille sur un échantillon et écrit dans des volumes Docker : les vrais `models/`, `evaluation/` et `mlflow.db` ne sont pas touchés. Si le test a déjà été évalué, `evaluer_test` est « ignorée », pas en échec. Un essai complet à 50 images par classe dure environ 2 minutes. Le DAG n'a pas été testé sur les données complètes dans Docker (mémoire limitée à environ 2,3 Go) ; l'entraînement réel se fait avec les scripts `.bat`.

| Graphe du DAG | Exécution réussie |
|---|---|
| ![Graphe](docs/captures/airflow_01_graph.png) | ![Exécution](docs/captures/airflow_02_run.png) |

![MLflow du conteneur](docs/captures/airflow_03_mlflow_airflow.png)

Cette dernière capture montre les runs créées par le DAG (50 images par classe) : leurs scores n'ont pas de valeur, elles prouvent le lien entre le DAG et le pipeline.

## 8. Résultats

**Modèle retenu : `pca600_C1_cwnone`** : PCA à 600 composantes, régression logistique multinomiale, C = 1, sans pondération des classes, solveur `lbfgs`, graine 42, réentraîné sur train + validation (28 709 images). Sélection : macro-F1 de validation le plus élevé ; à moins de 0,003, la configuration la plus simple. Détails et fichiers : [`docs/RESULTATS.md`](docs/RESULTATS.md).

| | Validation (2 871) | Test complet (7 178) | Test sans doublons (6 610) |
|---|---:|---:|---:|
| Accuracy | 0,369 | 0,376 [0,364 ; 0,387] | 0,365 [0,354 ; 0,377] |
| Macro-F1 | 0,305 | 0,307 [0,293 ; 0,319] | 0,280 [0,269 ; 0,290] |

Intervalles de confiance à 95 % par bootstrap (1 000 tirages, graine 42). Repères : hasard 14,3 % d'accuracy ; « toujours joie » : 24,7 % d'accuracy, macro-F1 d'environ 0,057.

| Classe | F1 (test complet) | F1 (sans doublons) | Rappel (test complet) |
|---|---:|---:|---:|
| joie | 0,540 | 0,544 | 0,666 |
| surprise | 0,495 | 0,417 | 0,489 |
| neutre | 0,342 | 0,347 | 0,342 |
| tristesse | 0,291 | 0,291 | 0,288 |
| peur | 0,207 | 0,192 | 0,170 |
| colère | 0,189 | 0,167 | 0,156 |
| dégoût | 0,082 | 0,000 | 0,054 |

**Ce que montrent les 49 configurations comparées**

- **PCA** : de 50 à 200 composantes, le macro-F1 gagne environ 0,035 (0,261 → 0,297). Au-delà, les écarts sont dans le bruit de validation (environ 0,01) : 0,305 à 600 composantes contre 0,293 sur pixels bruts, avec quatre fois moins de variables et un ajustement six fois plus rapide.
- **Régularisation** : C compte peu avec peu de composantes, davantage avec beaucoup ; C = 1 suffit.
- **PCA blanchie** : même score, mais convergence en 16 itérations au lieu de 248 (meilleur conditionnement, pas meilleure qualité).
- **Classes pondérées** : le rappel de « dégoût » passe de 0,07 à 0,52 (200 composantes), mais celui de « joie » tombe de 0,70 à 0,45 et le macro-F1 baisse.

![Synthèse de la grille](docs/figures/synthese_grille.png)

**Erreurs.** Presque toutes vont vers « joie », la classe la plus fréquente (prédite 2 603 fois pour 1 774 images réelles). Les quatre premières confusions : tristesse → joie (332), neutre → joie (324), colère → joie (315), peur → joie (273). Peur et surprise ne sont confondues que 202 fois (11 % de leurs images), contre 518 fois (17 %) pour joie et tristesse. Les erreurs les plus sûres d'elles sont souvent des visages « peur » qu'un humain jugerait surpris : une ambiguïté d'étiquette autant qu'une erreur du modèle.

| Matrice de confusion (test complet) | Matrice de confusion (sans doublons) |
|---|---|
| ![Matrice complète](docs/figures/matrice_confusion_complet.png) | ![Matrice sans doublons](docs/figures/matrice_confusion_sans_doublons.png) |

**Doublons.** Sur les 568 images du test déjà vues à l'apprentissage, l'accuracy est de 0,50 contre 0,365 sur les autres. Elles sont surtout « surprise » (232) et « dégoût » (31). Les 6 images « dégoût » trouvées sur le test complet sont toutes des doublons : sans eux, cette classe n'est pas apprise.

## 9. Choix méthodologiques et limites

**Choix**

- **Pas de fuite de données.** Découpage train / validation par `StratifiedGroupKFold`, groupes = copies exactes (0 image de validation dans le train). PCA ajustée sur le train seul.
- **Test utilisé une fois.** Seul `evaluate.py` le charge, après le choix du modèle ; une seconde évaluation est refusée.
- **Deux versions du résultat.** Test complet (officiel) et test sans les 568 doublons, avec scores par classe et intervalles de confiance.
- **Règle de sélection fixée à l'avance** : macro-F1 de validation, puis configuration la plus simple à moins de 0,003.

**Limites**

- Un modèle linéaire sur des composantes de pixels ne capte pas la forme fine des sourcils et des paupières : le macro-F1 plafonne vers 0,30.
- Une seule validation (2 871 images) est bruitée, surtout pour les classes rares (44 images « dégoût »). « Dégoût » n'est pas apprise de façon utilisable.
- Le maximum essayé (600 composantes) est celui retenu ; les pixels bruts ne font pas mieux, ce qui suggère un plateau, sans l'avoir exploré plus loin.
- Certains modèles sur pixels bruts n'ont pas convergé en 1 000 itérations : leurs scores sont à lire avec prudence.
- Les quasi-doublons ne sont pas traités. Le DAG n'a pas été testé sur les données complètes.

## 10. Reproductibilité

Graine 42, cache de prétraitement déterministe, versions de bibliothèques enregistrées dans `data/processed/meta.json`. Machine de référence : Windows, Python 3.11.5, torch 2.15, scikit-learn 1.9.1, 8 Go de RAM, 8 threads. Les résultats de référence sont dans [`docs/resultats/`](docs/resultats/).

Sur la même machine, deux exécutions donnent des scores identiques à 0,001 près pour les modèles convergés. Sur une autre machine (par exemple Colab, autres versions de Python et de scikit-learn), les scores de validation se décalent d'environ 0,005. Les dix meilleures configurations étant à moins de 0,003 l'une de l'autre, la configuration retenue peut changer : sur Colab, `pca200_C0.01_cwnone`, avec un macro-F1 de test de 0,29 au lieu de 0,31 et le même niveau de performance. Les chiffres de ce rapport sont ceux de la machine de référence.

## 11. Structure du dépôt

```
.
├── README.md, requirements.txt, requirements-dev.txt
├── setup.bat, docker_airflow.bat
├── src/fer2013/              code du pipeline
├── scripts/                  .bat de lancement, check_env.py, build_notebook.py
├── notebooks/                FER2013_ML.ipynb et analyses.md
├── dags/fer2013_pipeline.py  DAG Airflow
├── docker/                   Dockerfile, docker-compose.yml, scripts du conteneur
└── docs/                     RESULTATS.md, resultats/ (métriques, grille), figures/, captures/
```

Hors de Git (régénérables) : `data/`, `models/`, `evaluation/`, `mlflow.db`, `mlartifacts/`, `.venv/`.
