# Reconnaissance d'émotions faciales (FER2013) : PCA + régression logistique

Projet de Machine Learning (M2). Un pipeline complet, du prétraitement PyTorch à l'orchestration Airflow, qui classe des visages 48x48 en 7 émotions avec **une PCA suivie d'une régression logistique multinomiale** (aucun autre modèle), les expériences étant suivies avec **MLflow**.

Classe de Machine Learning ECE Paris. Data Engineer App.

Équipe : Cyprien Berthelot, Mathis Verrier, Basile Herquelle.

[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MaiSlan/ML_ECE_Project/blob/main/notebooks/FER2013_ML.ipynb)

## Sommaire

1. [Objectif](#1-objectif)
2. [Dataset](#2-dataset)
3. [Architecture du pipeline](#3-architecture-du-pipeline)
4. [Dépendances](#4-dépendances)
5. [Installation](#5-installation)
6. [Lancer le pipeline en local](#6-lancer-le-pipeline-en-local)
7. [Lancer le notebook](#7-lancer-le-notebook)
8. [Lancer MLflow](#8-lancer-mlflow)
9. [Utiliser le DAG Airflow](#9-utiliser-le-dag-airflow)
10. [Principaux résultats](#10-principaux-résultats)
11. [Choix méthodologiques](#11-choix-méthodologiques)
12. [Limites](#12-limites)
13. [Reproductibilité](#13-reproductibilité)
14. [Structure du dépôt](#14-structure-du-dépôt)

---

## 1. Objectif

Reconnaître l'émotion d'un visage (colère, dégoût, peur, joie, tristesse, surprise, neutre) à partir d'images 48x48 en niveaux de gris, en restant dans un cadre imposé :

- prétraitement avec PyTorch (`torchvision`) ;
- réduction de dimension par **PCA** ;
- classification par **régression logistique multinomiale** uniquement ;
- suivi des expériences avec **MLflow** ;
- orchestration du pipeline avec **Apache Airflow**.

La question de fond est de savoir jusqu'où l'on peut aller avec un modèle simple, et pourquoi il se trompe. Le projet insiste donc sur la comparaison objective de configurations, sur une évaluation honnête (jeu de test utilisé une seule fois, intervalles de confiance, scores par classe) et sur l'analyse des erreurs.

## 2. Dataset

[FER2013 (Kaggle, `msambare/fer2013`)](https://www.kaggle.com/datasets/msambare/fer2013) : 35 887 images JPEG 48x48 en niveaux de gris, rangées en un dossier par classe.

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

Particularités mises en évidence avant tout entraînement :

- **Fort déséquilibre** : « joie » est 16,5 fois plus fréquente que « dégoût ». L'accuracy seule est trompeuse : la métrique de sélection est le **macro-F1**.
- **Images en double** : 2 271 images du train appartiennent à des groupes de copies exactes (dont 107 avec des étiquettes contradictoires), et **568 images du test (7,9 %) existent aussi dans le train ou la validation**. Elles sont traitées explicitement (voir la section 11).
- **Étiquettes bruitées** : ambiguïtés entre émotions, quelques images sans visage.

Les données ne sont pas dans le dépôt. Le dossier attendu est `data/train/<classe>/` et `data/test/<classe>/` (classes : `angry, disgust, fear, happy, neutral, sad, surprise`).

## 3. Architecture du pipeline

```
data/train, data/test
        │
        ▼
 preprocessing.py   Grayscale → Resize 48x48 → tenseur PyTorch → vecteur de 2304 pixels /255
        │           découpage train / validation (StratifiedGroupKFold, groupes = doublons exacts)
        │           cache data/processed/  ·  test_en_double (568 images marquées)
        ▼
 pca_analyse.py     PCA ajustée sur le train seul : variance, composantes, reconstructions
        ▼
 train.py           grille (k, C) + classes pondérées + extension (k jusqu'à 600, PCA blanchie,
        │           pixels bruts)  →  une run MLflow par configuration
        │           sélection sur le macro-F1 de validation  →  modèle final (train + validation)
        ▼
 evaluate.py        évaluation sur le test, une seule fois : test complet, test sans doublons,
                    doublons seuls, intervalles de confiance, matrices de confusion,
                    analyse des erreurs  →  une run MLflow « evaluation_test »
```

| Module (`src/fer2013/`) | Rôle |
|---|---|
| `config.py` | chemins, graine (42), correspondance des classes du sujet |
| `preprocessing.py` | chargement PyTorch, découpage, cache |
| `doublons.py` | détection des images identiques, groupes, marquage du test |
| `pca_analyse.py` | analyse de la PCA et figures |
| `suivi.py` | enregistrement des runs MLflow, lecture des runs terminés |
| `train.py` | grille, sélection, modèle final, figure de synthèse |
| `evaluate.py` | évaluation finale et analyse des erreurs |

Le notebook (`notebooks/FER2013_ML.ipynb`) et le DAG (`dags/fer2013_pipeline.py`) n'ont pas de logique propre : ils appellent ces mêmes modules. Les scripts `.bat` sont des raccourcis Windows vers `python -m fer2013.<module>`.

## 4. Dépendances

| Usage | Bibliothèques |
|---|---|
| Pipeline (`requirements.txt`) | torch, torchvision, numpy, pandas, scikit-learn, matplotlib, Pillow, mlflow, joblib |
| Notebook (`requirements-dev.txt`) | + jupyterlab, ipykernel, nbformat |
| Airflow | uniquement dans l'image Docker (Airflow 3.4.0, Python 3.11), pas dans `requirements.txt` |

- Python **3.10 à 3.13** ; l'ensemble a été testé de bout en bout avec **Python 3.11** (recommandé).
- `requirements.txt` ne donne que des bornes basses (`>=`) pour fonctionner sur plusieurs versions de Python. Les versions utilisées pour les résultats ci-dessous sont enregistrées dans `data/processed/meta.json` après le prétraitement.
- Aucune autre bibliothèque de modélisation que celles du sujet n'est utilisée.
- Docker Desktop n'est nécessaire que pour Airflow.

## 5. Installation

Windows, depuis une invite de commandes (`cmd`) ou PowerShell, à la racine du projet :

```bat
git clone https://github.com/MaiSlan/ML_ECE_Project.git
cd ML_ECE_Project
setup.bat 3.11
```

`setup.bat` crée l'environnement virtuel `.venv`, installe les dépendances, enregistre un noyau Jupyter « Python (FER2013) » et lance `scripts\check_env.py`. Il dure une dizaine de minutes la première fois, et peut être relancé sans risque. Sans argument il choisit lui-même une version de Python installée (3.12, 3.11, 3.13, puis 3.10).

Placer ensuite les données dans `data\train\` et `data\test\` (voir la section 2). Pour un dossier ailleurs : variable d'environnement `FER2013_DATA_DIR`.

Sous Linux ou macOS, les `.bat` ne s'appliquent pas, mais les modules sont indépendants du système (ils tournent sous Linux dans l'image Docker) :

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
export PYTHONPATH=src
python -m fer2013.preprocessing
```

## 6. Lancer le pipeline en local

Tous les scripts se lancent depuis la racine du projet. Ajouter `--limit-per-class 50` pour un **essai rapide** (50 images par classe, sorties séparées).

| Étape | Commande | Durée indicative* |
|---|---|---|
| Prétraitement, cache | `scripts\run_preprocess.bat` | 9 min la 1re fois, puis instantané |
| Analyse de la PCA | `scripts\run_pca.bat` | quelques secondes |
| Entraînement : grille, sélection, modèle final | `scripts\run_train.bat` | 5 à 7 min |
| Reprise après interruption | `scripts\run_train.bat tout --reprendre` | selon l'avancement |
| Évaluation finale **(une seule fois)** | `scripts\run_evaluate.bat` | 10 s |
| Tout enchaîner | `scripts\run_pipeline.bat` | ~7 min si le cache existe, ~16 min sinon |
| Interface MLflow | `scripts\run_mlflow.bat` | |
| Notebook | `scripts\run_notebook.bat` | |

\* Portable de 8 Go de RAM, `OMP_NUM_THREADS` à 8 (réglé par les scripts s'il n'est pas défini).

Points importants :

- **Le jeu de test est évalué une seule fois.** Une seconde évaluation du même modèle est refusée (code de sortie 3) sauf avec `--reevaluer`. `run_pipeline.bat` réentraîne un modèle : ne l'utiliser pour une évaluation réelle que si l'équipe est d'accord.
- `run_train.bat` accepte aussi les sous-commandes `grille`, `desequilibre`, `extension`, `selectionner`, `final`, `figure`, et `--sans-baseline-brute` pour ne pas entraîner les modèles sur pixels bruts (les plus lents).
- Relancer `run_train.bat` **sans** `--reprendre` recrée toutes les runs ; le classement ne garde que la plus récente de chaque configuration et un avertissement est affiché.
- Réinitialiser complètement le suivi (rare, avant un entraînement définitif) :
  ```powershell
  Remove-Item -Recurse -Force mlflow.db, mlartifacts
  ```
  Arrêter d'abord l'interface MLflow, qui verrouille la base.

## 7. Lancer le notebook

`notebooks/FER2013_ML.ipynb` suit les 11 sections du sujet : contexte, dataset, exploration, préparation, PCA, entraînement, optimisation, MLflow, évaluation, analyse des erreurs, conclusion. Le texte d'analyse est dans `notebooks/analyses.md` ; le notebook est généré par `scripts/build_notebook.py` et livré avec ses sorties.

**En local**

```bat
scripts\run_notebook.bat              :: ouvre JupyterLab
scripts\run_notebook.bat --executer   :: reconstruit et exécute le notebook, sans interface
scripts\run_notebook.bat --smoke --executer   :: essai rapide, dans un dossier isolé
```

En local, le notebook affiche les résultats déjà enregistrés (grille, évaluation sur le test) et ne relance ni l'entraînement long, ni l'évaluation du test. Les drapeaux `RECALCULER` et `MODE_RAPIDE` sont au début du notebook.

**Sur Google Colab** : cliquer sur le badge en haut de ce fichier (le dépôt doit rester public ; un compte Google est nécessaire pour exécuter les cellules). La première cellule détecte Colab, clone le dépôt, installe les dépendances et règle les chemins. Une session neuve ne contient aucun résultat : le notebook lance donc tout le pipeline (entraînement, puis une seule évaluation sur le test). Deux modes, à choisir dans la première cellule avant « Exécuter tout » :

- `MODE_RAPIDE = True` : 50 images par classe, quelques minutes ; les chiffres ne sont pas représentatifs, ce mode sert à vérifier que tout s'exécute ;
- `MODE_RAPIDE = False` (défaut) : données complètes ; plus long que sur un PC de bureau, prévoir plusieurs dizaines de minutes.

Si l'on change ce réglage après une première exécution, redémarrer l'environnement d'exécution avant de relancer. Les chiffres commentés dans le texte du notebook viennent de l'exécution de référence (`docs/resultats/`) : une réexécution peut donner de légères différences. Le jeu de données est téléchargé avec `kagglehub` ; si ce téléchargement échoue, déposer `archive.zip` (ou les dossiers `train/` et `test/`) dans le dossier `/content` de Colab.

## 8. Lancer MLflow

```bat
scripts\run_mlflow.bat
```

Puis ouvrir http://127.0.0.1:5000 (équivalent de `mlflow ui`, avec le stockage du projet : base SQLite `mlflow.db` et dossier `mlartifacts/`, tous deux hors de Git).

L'expérience `fer2013_pca_logreg` contient 51 runs : 20 de la grille de base, 5 avec classes pondérées, 24 d'extension, 1 modèle final et 1 évaluation sur le test. Chaque run enregistre les paramètres (nombre de composantes, blanchiment, C, pondération, solveur, itérations maximales, graine), les métriques (accuracy, macro-F1, précision et rappel, F1 par classe, durée, convergence) et des artifacts (matrice de confusion, rapport de classification). Les tags `phase` et `lot` permettent de filtrer.

Dans l'interface : onglet **Runs**, vue tableau, trier par `val_macro_f1`, cocher des runs puis **Compare**.

| Tableau des runs triés par macro-F1 | Comparaison de plusieurs runs |
|---|---|
| ![Tableau](docs/captures/mlflow_01_table.png) | ![Comparaison](docs/captures/mlflow_02_comparaison.png) |

| Graphique du macro-F1 | Run du modèle final |
|---|---|
| ![Graphique](docs/captures/mlflow_03_graphique.png) | ![Modèle final](docs/captures/mlflow_04_run_final.png) |

| Run d'évaluation sur le test | Artifacts de l'évaluation |
|---|---|
| ![Évaluation](docs/captures/mlflow_05_evaluation.png) | ![Artifacts](docs/captures/mlflow_05b_artefacts.png) |

## 9. Utiliser le DAG Airflow

Le DAG `dags/fer2013_pipeline.py` enchaîne les étapes du vrai pipeline : chaque tâche lance la même commande `python -m fer2013.<module>` que les scripts locaux.

```
verifier_donnees → preprocessing → analyse_pca → grille → desequilibre → extension
                 → selectionner → entrainer_final → evaluer_test → resume
```

Airflow s'exécute dans Docker (Docker Desktop doit être démarré, avec au moins 4 Go de mémoire pour WSL ; il faut environ 10 Go de disque pour l'image). Un conteneur Airflow (mode `standalone`, SQLite) et un conteneur serveur MLflow sont lancés avec `docker_airflow.bat` :

```bat
docker_airflow.bat check      :: Docker, mémoire, disque, ports 8080 et 5000
docker_airflow.bat build      :: construit l'image (première fois seulement, ~5 min)
docker_airflow.bat up         :: démarre Airflow et MLflow
docker_airflow.bat trigger    :: lance le DAG (ou bouton « Déclencher » dans l'interface)
docker_airflow.bat status
docker_airflow.bat logs airflow
docker_airflow.bat test       :: exécute le DAG sans interface et affiche l'état des tâches
docker_airflow.bat down       :: arrête tout, résultats conservés
docker_airflow.bat reset      :: supprime conteneurs et volumes du projet (confirmation demandée)
```

- Interface Airflow : http://localhost:8080 (identifiant de développement `admin` / `admin`, ports ouverts sur `127.0.0.1` seulement).
- MLflow du conteneur : http://localhost:5000, expérience `fer2013_airflow`. Arrêter `run_mlflow.bat` avant, le port est le même.
- Le dossier `data/` est monté en lecture seule ; le code et le DAG sont montés depuis le projet (pas de reconstruction pour modifier le code).

**Paramètres du DAG** (formulaire du déclenchement) :

| Paramètre | Défaut | Rôle |
|---|---|---|
| `limit_per_class` | 50 | images par classe (vide : toutes les données) |
| `sans_baseline_brute` | oui | saute les modèles sur pixels bruts |
| `reprendre` | oui | saute les configurations déjà terminées |
| `evaluer_test` | **non** | n'ouvre le jeu de test que si demandé |
| `reevaluer` | non | autorise une seconde évaluation |

**Sécurité des résultats.** Par défaut le DAG travaille sur un échantillon et écrit dans des volumes Docker et dans l'expérience `fer2013_airflow` : les vrais dossiers `models/`, `evaluation/` et `mlflow.db` de l'équipe ne sont pas modifiés. Si l'évaluation a déjà été faite, la tâche `evaluer_test` est marquée « ignorée » avec un rappel, pas en échec. Un essai de bout en bout (50 images par classe) dure environ 2 minutes.

| Graphe du DAG | Exécution réussie (`evaluer_test` ignorée par défaut) |
|---|---|
| ![Graphe](docs/captures/airflow_01_graph.png) | ![Exécution](docs/captures/airflow_02_run.png) |

![MLflow du conteneur](docs/captures/airflow_03_mlflow_airflow.png)

Cette capture montre les runs créées par le DAG dans MLflow, sur 50 images par classe : leurs scores n'ont pas de valeur et ne servent qu'à prouver le lien entre le DAG et le pipeline. L'exécution du DAG sur les données complètes n'a pas été testée dans Docker (mémoire limitée à environ 2,3 Go) ; l'entraînement réel se fait avec les scripts `.bat`.

## 10. Principaux résultats

**Modèle retenu : `pca600_C1_cwnone`** : PCA à 600 composantes, régression logistique multinomiale avec C = 1, sans pondération des classes, solveur `lbfgs`, graine 42. Le modèle final est réentraîné sur train + validation (28 709 images). Sélection : macro-F1 de validation le plus élevé, ex æquo (à 0,003 près) départagés en faveur de la configuration la plus simple. Détails et fichiers : [`docs/RESULTATS.md`](docs/RESULTATS.md).

| | Validation | Test complet (7 178) | Test sans doublons (6 610) |
|---|---:|---:|---:|
| Accuracy | 0,369 | 0,376 [0,364 ; 0,387] | 0,365 [0,354 ; 0,377] |
| Macro-F1 | 0,305 | 0,307 [0,293 ; 0,319] | 0,280 [0,269 ; 0,290] |

Intervalles de confiance à 95 % par bootstrap (1 000 tirages, graine 42). Repères : le hasard donne 14,3 % d'accuracy ; un modèle qui répondrait toujours « joie » obtient 24,7 % d'accuracy et un macro-F1 d'environ 0,057.

| Classe | F1 (test complet) | F1 (test sans doublons) | Rappel (test complet) |
|---|---:|---:|---:|
| joie | 0,540 | 0,544 | 0,666 |
| surprise | 0,495 | 0,417 | 0,489 |
| neutre | 0,342 | 0,347 | 0,342 |
| tristesse | 0,291 | 0,291 | 0,288 |
| peur | 0,207 | 0,192 | 0,170 |
| colère | 0,189 | 0,167 | 0,156 |
| dégoût | 0,082 | 0,000 | 0,054 |

**Ce que montrent les expériences (49 configurations comparées sur la validation)**

- **PCA** : passer de 50 à 200 composantes améliore le macro-F1 d'environ 0,035 (0,261 → 0,297). Au-delà, les écarts restent dans le bruit de validation (environ 0,01) : 0,305 à 600 composantes contre 0,293 sur les pixels bruts, avec quatre fois moins de variables et un ajustement six fois plus rapide.
- **Régularisation** : C compte peu avec peu de composantes et davantage avec beaucoup ; C = 1 suffit.
- **PCA blanchie** : même score, mais convergence en 16 itérations au lieu de 248 : un gain de conditionnement, pas de qualité.
- **Classes pondérées** : le rappel de « dégoût » passe de 0,07 à 0,52 à 200 composantes, mais celui de « joie » tombe de 0,70 à 0,45 et le macro-F1 baisse.

![Synthèse de la grille](docs/figures/synthese_grille.png)

**Erreurs** : presque toutes vont vers « joie », la classe la plus fréquente (prédite 2 603 fois pour 1 774 images réelles). Les quatre confusions les plus fréquentes sont tristesse → joie (332), neutre → joie (324), colère → joie (315) et peur → joie (273). Peur et surprise, qu'on attendrait très confondues, ne le sont que 202 fois (11 % de leurs images), contre 518 fois (17 %) pour joie et tristesse. Les erreurs commises avec une forte probabilité sont souvent des visages « peur » qu'un humain jugerait surpris : une ambiguïté d'étiquette autant qu'une erreur du modèle.

| Matrice de confusion (test complet) | Matrice de confusion (sans doublons) |
|---|---|
| ![Matrice complète](docs/figures/matrice_confusion_complet.png) | ![Matrice sans doublons](docs/figures/matrice_confusion_sans_doublons.png) |

**Effet des doublons** : sur les 568 images du test déjà vues à l'apprentissage, l'accuracy est de 0,50, contre 0,365 sur les autres. Ces images sont surtout des « surprise » (232) et des « dégoût » (31). Les 6 images « dégoût » correctement classées sur le test complet sont toutes des doublons : sans eux, la classe n'est pas apprise.

L'analyse complète, section par section, est dans le notebook.

## 11. Choix méthodologiques

- **Pas de fuite de données.** Le découpage train / validation est une `StratifiedGroupKFold` dont les groupes sont les copies exactes d'une image : aucune image de validation n'est dans le train (0 vérifié). La PCA est ajustée sur le train seul.
- **Test utilisé une seule fois.** Le jeu de test n'est chargé que par `evaluate.py`, après le choix du modèle ; l'entraînement n'ouvre jamais ses fichiers (contrôlé par un test automatique). Une seconde évaluation est refusée sauf demande explicite.
- **Deux versions du résultat.** Le test complet (officiel) et le test sans les 568 doublons sont rapportés, avec les scores par classe et des intervalles de confiance, jamais l'accuracy seule.
- **Critère et règle de sélection fixés à l'avance.** Macro-F1 de validation ; parmi les configurations à moins de 0,003 du meilleur, la plus simple est retenue.
- **Reproductibilité.** Graine 42 partout, cache de prétraitement déterministe, versions de bibliothèques enregistrées. Deux exécutions complètes sur la même machine donnent des scores identiques à 0,001 près pour les modèles convergés. Sur une autre machine (par exemple Colab, avec d'autres versions de Python et de scikit-learn), les scores de validation de la grille se décalent d'environ 0,005 ; comme les dix meilleures configurations sont à moins de 0,003 les unes des autres, la configuration retenue peut alors changer (observé sur Colab : `pca200_C0.01_cwnone`, macro-F1 de test 0,29 au lieu de 0,31) sans que le niveau de performance change.

## 12. Limites

- Un modèle linéaire sur des composantes de pixels ne décrit pas la forme fine des sourcils et des paupières, qui distinguent colère, peur et tristesse : le macro-F1 plafonne autour de 0,30.
- Une seule validation (un pli sur dix, 2 871 images) donne des scores bruités, surtout pour les classes rares (44 images « dégoût »). La classe « dégoût » n'est pas apprise de façon utilisable.
- La valeur maximale de composantes essayée (600) est celle retenue. Les pixels bruts (2 304 variables) ne font pas mieux, ce qui suggère un plateau, mais cela n'a pas été exploré plus loin.
- Les modèles sur pixels bruts avec C = 0,1 ou 1 n'ont pas tous convergé en 1 000 itérations ; leurs scores sont à lire avec prudence.
- Les quasi-doublons (images très proches mais non identiques) ne sont pas traités.
- Le DAG n'a pas été testé sur les données complètes dans Docker.

## 13. Reproductibilité

- Les résultats de référence (configuration retenue, métriques de test, grille complète) sont conservés dans [`docs/resultats/`](docs/resultats/).
- Machine de référence : Windows, Python 3.11.5, torch 2.15, scikit-learn 1.9.1, 8 Go de RAM, 8 threads de calcul.
- Les temps de calcul et les scores varient avec le nombre de threads et les versions de Python et de scikit-learn (de l'ordre de 0,001 sur une même machine, jusqu'à 0,005 en validation et 0,02 en macro-F1 de test d'une machine à l'autre, à cause d'un changement possible de configuration retenue). Les chiffres de référence du rapport sont ceux de `docs/resultats/`.

## 14. Structure du dépôt

```
.
├── README.md
├── requirements.txt, requirements-dev.txt
├── setup.bat                        installation (.venv, dépendances, vérifications)
├── docker_airflow.bat               Airflow et MLflow dans Docker
├── src/fer2013/                     code du pipeline (voir section 3)
├── scripts/                         run_preprocess, run_pca, run_train, run_evaluate,
│                                    run_pipeline, run_mlflow, run_notebook (.bat), check_env.py,
│                                    build_notebook.py
├── notebooks/                       FER2013_ML.ipynb et analyses.md
├── dags/fer2013_pipeline.py         DAG Airflow
├── docker/                          Dockerfile, docker-compose.yml, scripts du conteneur
└── docs/
    ├── RESULTATS.md                 résultats du meilleur modèle
    ├── resultats/                   configuration retenue, métriques, grille complète
    ├── figures/                     figures de l'analyse
    └── captures/                    captures MLflow et Airflow
```

Hors de Git : `data/`, `data/processed/`, `models/`, `evaluation/`, `mlflow.db`, `mlartifacts/`, `.venv/` (régénérables avec les commandes ci-dessus).
