# MM-CTR Challenge – Task 2 : Multimodal CTR Prediction

> Projet **web_mining** – prédiction du taux de clic (CTR) de micro-vidéos à partir de l'historique des utilisateurs et d'embeddings multimodaux (texte + image) des items.
> Compétition : *WWW 2025 EReL@MIR Workshop – Multimodal CTR Prediction Challenge*, Task 2, plateforme [Codabench #5372](https://www.codabench.org/competitions/5372/).

**Auteur :** `À COMPLÉTER (nom, prénom)` · **Module / encadrant :** `À COMPLÉTER` · **Année :** `À COMPLÉTER`

---

## Table des matières

1. [Résumé](#1-résumé)
2. [Contexte : la compétition et la Task 2](#2-contexte--la-compétition-et-la-task-2)
3. [Les données](#3-les-données)
4. [Structure du dépôt](#4-structure-du-dépôt)
5. [Environnement et reproduction](#5-environnement-et-reproduction)
6. [Pipeline du notebook, cellule par cellule](#6-pipeline-du-notebook-cellule-par-cellule)
7. [Prétraitement des données](#7-prétraitement-des-données)
8. [Modèles](#8-modèles)
9. [Entraînement et évaluation](#9-entraînement-et-évaluation)
10. [Résultats et journal des expériences](#10-résultats-et-journal-des-expériences)
11. [Problèmes rencontrés et leçons](#11-problèmes-rencontrés-et-leçons)
12. [Format de soumission Codabench](#12-format-de-soumission-codabench)
13. [Conformité aux règles de la Task 2](#13-conformité-aux-règles-de-la-task-2)
14. [Limites et pistes d'amélioration](#14-limites-et-pistes-damélioration)
15. [Références](#15-références)
16. [Licence et usage des données](#16-licence-et-usage-des-données)

---

## 1. Résumé

L'objectif est de prédire, pour un couple *(utilisateur, vidéo candidate)*, la probabilité que l'utilisateur clique sur la vidéo (**pCTR**). Le modèle exploite :

- l'**historique** des vidéos récemment consultées par l'utilisateur,
- un **embedding multimodal figé** (128 dimensions) par vidéo, fourni par les organisateurs,
- les **tags** de la vidéo et deux features catégorielles (`likes_level`, `views_level`).

Le modèle est évalué par l'**AUC**. Le projet est entièrement exécutable sur **Google Colab (GPU T4)**.

**Résultats principaux** (détails en section 10) :

| Étape | AUC validation | Score Codabench |
|---|---|---|
| Baseline « popularité de l'item » (diagnostic) | 0,7008 | – |
| V1 – modèle simple, 500 000 lignes | 0,6546 | 0,6517 |
| V2 – architecture inspirée de la 1re place, jeu complet | 0,7153 | **0,7150** |

---

## 2. Contexte : la compétition et la Task 2

Le challenge propose deux tâches autour d'un même jeu de données de recommandation de micro-vidéos (MicroLens) :

- **Task 1 – Multimodal Item Embedding** : produire soi-même les embeddings d'items à partir du texte et des images.
- **Task 2 – Multimodal CTR Prediction** *(tâche réalisée ici)* : les embeddings multimodaux sont **fournis** ; il faut construire le meilleur **modèle de prédiction de CTR**.

Dans la Task 2, on peut modifier l'architecture du modèle et ses hyperparamètres. Les contraintes (résumées d'après la page officielle du challenge, à vérifier auprès de l'encadrant) : un **seul réseau de neurones** (ni arbres de décision, ni ensemble de modèles), **pas de modification des features d'entrée**, pas de gros modèle pré-entraîné utilisé directement pour la prédiction, et respect du **découpage de données fourni**.

**Métrique : AUC** (aire sous la courbe ROC). 0,5 correspond au hasard, 1,0 à une séparation parfaite des clics et des non-clics.

---

## 3. Les données

Version utilisée : **`MicroLens_1M_x2`**, téléchargée depuis ModelScope (`reczoo/MicroLens_1M_x2`).

> ⚠️ Les données ne sont **pas** versionnées dans ce dépôt (taille ≈ 866 Mo compressées, usage réservé à la recherche). Voir la section 5 pour les télécharger.

### 3.1 Fichiers

| Fichier | Lignes | Contenu |
|---|---|---|
| `train.parquet` | 6 155 540 | interactions d'entraînement, avec label |
| `valid.parquet` | 340 220 | interactions de validation, avec label |
| `test_unlabeled.parquet` | 343 025 | interactions de test, **sans** label (à prédire) |
| `item_info.parquet` | 91 718 | embeddings 128-d et tags des items (la ligne `item_id = 0` sert de padding) |
| `item_raw_feature.parquet` | 91 717 | textes et embeddings bruts (BERT 768-d, CLIP-RN50 1024-d), **non utilisés** en Task 2 |

### 3.2 Colonnes des interactions

| Colonne | Type | Rôle |
|---|---|---|
| `user_id` | int | identifiant utilisateur (non utilisé par défaut) |
| `item_id` | int | vidéo candidate (cible) |
| `timestamp` | int | date de l'interaction en millisecondes (**exclue** des features, voir section 11) |
| `hist_seq` | liste de 50 int | historique des items consultés, complété par des 0 à gauche, du plus ancien au plus récent |
| `hist_seq_ts` | liste de 50 int | dates des items de l'historique (non utilisée) |
| `label` | 0/1 | clic ou non (absent/NaN dans le test) |
| `likes_level`, `views_level` | int (≈ 11 valeurs) | niveaux de popularité de la vidéo |

### 3.3 Chiffres clés observés (cellule de diagnostic)

- Taux de clics : **0,2000** exactement, en train comme en validation (négatifs générés, ratio 1 positif pour 4 négatifs).
- Items de validation vus au moins une fois dans le train : **99,9 %**.
- Longueur moyenne de l'historique conservé (20 derniers items) : **9,4 / 20**, aucun historique vide.
- La vidéo cible n'apparaît **jamais** dans l'historique (0,0 %).
- **Baseline « popularité de l'item »** (taux de clic de l'item estimé sur le train, lissé) : AUC validation = **0,7008**. C'est le point de repère : un modèle qui n'exploite pas l'historique ne fait guère mieux.

---

## 4. Structure du dépôt

```
web-mining-mmctr/
├── README.md                     ← ce fichier
├── .gitignore                    ← exclut données, checkpoints, soumissions
├── notebooks/
│   └── MMCTR_Task2_v3.ipynb      ← notebook complet Colab
└── logs/
    └── experiments.csv           ← journal des expériences (AUC, hyperparamètres)
```

Organisation côté **Google Drive** (non versionnée) :

```
MyDrive/web_mining/
├── notebooks/      notebooks Colab
├── dataset/        données téléchargées (une seule fois)
├── checkpoints/    meilleurs modèles (.pt)
├── submissions/    fichiers de soumission (.zip)
└── logs/           experiments.csv
```

---

## 5. Environnement et reproduction

### Prérequis

- Compte Google (Colab + Drive), environ **5 Go** libres sur le Drive.
- Runtime Colab avec **GPU T4** (Exécution → Modifier le type d'exécution).
- Librairies : `torch`, `numpy`, `pandas`, `pyarrow`, `scikit-learn`, `modelscope` (le notebook installe celles qui manquent).

### Étapes

1. Ouvrir `notebooks/MMCTR_Task2_v3.ipynb` dans Colab (bouton « Open in Colab » en haut du notebook).
2. Activer le GPU T4.
3. Lancer la cellule 1 (installation, montage du Drive, création des dossiers `web_mining/…`).
4. Mettre `DOWNLOAD = True` dans la cellule 2 **la première fois uniquement** : elle télécharge le dataset avec
   ```bash
   modelscope download --dataset reczoo/MicroLens_1M_x2 --local_dir /content/drive/MyDrive/web_mining/dataset
   ```
   puis remettre `DOWNLOAD = False`.
5. Exécuter les cellules **dans l'ordre**. Après un crash ou un redémarrage de session, relancer **tout depuis la cellule 1**.
6. En fin de notebook, le fichier `prediction.zip` est généré, copié dans `submissions/` et téléchargé, prêt pour Codabench.

### Temps et ressources (T4, jeu complet)

| Étape | Durée observée |
|---|---|
| Chargement des 6,1 M de lignes (par morceaux) | ≈ 25 à 40 s |
| Une époque d'entraînement | ≈ 480 à 590 s (≈ 8 à 10 min) |
| Mémoire des historiques d'entraînement | ≈ 492 Mo |

---

## 6. Pipeline du notebook, cellule par cellule

| N° | Rôle |
|---|---|
| 1 | Installation, montage du Drive, création des dossiers, graine aléatoire, détection du GPU |
| 2 | Téléchargement du dataset depuis ModelScope (une seule fois) |
| 3 | Décompression des `.zip` et liste des fichiers |
| 4 | Inspection légère (schéma et 3 premières lignes par fichier, **sans** tout charger en RAM) |
| 5 | Configuration : détection automatique des colonnes, paramètres (`MAXLEN`, etc.) |
| 5b | Contrôle de l'historique : ordre chronologique et absence de fuite du futur |
| 6 | Construction des matrices d'items (embeddings, tags) et fonctions de prétraitement |
| 7 | Chargement des données **par morceaux** directement en tableaux numpy compacts |
| 8 | Diagnostics : popularité, présence de la cible dans l'historique, signal de l'historique |
| 9 | Définition du modèle |
| 10 | Entraînement avec arrêt anticipé, sauvegarde du meilleur modèle, journal des expériences |
| 11 | Prédiction sur le test, création du `prediction.zip`, vérifications et téléchargement |

---

## 7. Prétraitement des données

- **Lecture par morceaux** (200 000 lignes) avec PyArrow : chaque morceau est converti immédiatement en tableaux `int32`, pour ne pas saturer la RAM de Colab (une première version chargeait tout dans pandas et plantait).
- **Index des items** : les `item_id` sont ramenés à des indices contigus ; l'indice **0 est réservé au padding / item inconnu**. La ligne `item_id = 0` de `item_info.parquet` est exclue de la table.
- **Historique** : seuls les **20 items les plus récents** (`MAXLEN = 20`) sont conservés. Le résultat est une matrice `(n, 20)` alignée à droite, complétée par des 0 à gauche.
- **Embeddings multimodaux** : matrice `(91 718, 128)` **gelée** (non entraînée). La ligne 0 est nulle.
- **Tags** : jusqu'à 5 tags par item, dans une matrice `(91 718, 5)` ; un embedding de tags appris est moyenné (en ignorant le padding).
- **Features catégorielles** : `likes_level` et `views_level`, encodées par un dictionnaire commun train/valid/test (11 valeurs chacune + 1 pour l'inconnu).
- **`timestamp` exclu** : ses ≈ 1,37 million de valeurs distinctes en faisaient un faux « catégoriel » (voir section 11).
- **Test** : lu **intégralement et dans l'ordre d'origine**, car le notateur compare les prédictions par position de ligne.

---

## 8. Modèles

### 8.1 V1 – modèle simple (référence)

Encodeur Transformer sur l'historique, attention dirigée par la cible (de type DIN), couches de croisement DCN-v2 et MLP. Entraîné sur 500 000 lignes seulement, 2 époques.

### 8.2 V2 – architecture inspirée de la solution classée 1re du challenge

Inspirée du [rapport de la 1re place](https://arxiv.org/abs/2505.03543) (code : <https://github.com/pinskyrobin/WWW2025_MMCTR>) :

1. **Table d'items** : concaténation `[embedding d'ID appris (64) ‖ embedding multimodal figé (128) ‖ tags poolés (16)]`.
2. **Transformer conditionné par la cible** : chaque item de l'historique est concaténé à l'item cible puis projeté (`d_model = 128`) ; 2 couches d'encodeur, 4 têtes, encodage positionnel appris.
3. **Résumé de la séquence** : concaténation des **k = 16 dernières sorties** (les plus récentes) et d'un **max-pooling** sur les positions valides.
4. **Features additionnelles** : embeddings de `likes_level` et `views_level`, embedding de la cible.
5. **Normalisation** `LayerNorm`, puis **DCN-v2** (3 couches de croisement) **en parallèle** d'un **MLP profond** (1024-512-256).
6. **Tête finale** (64-32-1) → logit ; la sigmoïde donne le pCTR.

Hyperparamètres : `batch = 512`, `lr = 5e-4`, AdamW sans weight decay, dropout 0,2, mixed precision (fp16).

### 8.3 V3 – V2 régularisé avec similarités explicites

Réponse au surapprentissage observé (AUC d'entraînement 0,88 contre 0,70 en validation) :

| Changement | Valeur V2 → V3 | Raison |
|---|---|---|
| Dimension des embeddings d'ID | 64 → 32 | moins de capacité de mémorisation |
| Dropout sur les embeddings d'ID | 0 → 0,1 | forcer l'usage des embeddings multimodaux |
| Dropout des couches | 0,2 → 0,3 | régularisation |
| Taille du MLP profond | 1024-512-256 → 512-256-128 | moins de paramètres |
| `k` (dernières sorties gardées) | 16 → 8 | moins de dimensions à croiser |
| Weight decay | 0 → 0,02 | régularisation |
| **Similarités cosinus explicites** cible ↔ historique | ajoutées | signal qui généralise (embeddings figés) |
| Learning rate | constant → **warmup + cosinus** | éviter la mémorisation en fin d'entraînement |
| **EMA des poids** (0,9995) | ajoutée | stabilité et meilleure AUC ; reste un seul réseau |
| Époques | 6 → 4 | l'AUC de validation plafonnait dès l'époque 2–4 |

**Similarités explicites** : pour chaque position de l'historique, le cosinus entre l'embedding de l'item cible et celui de l'item historique est calculé (une fois avec les embeddings multimodaux figés, une fois avec les embeddings d'ID appris), puis résumé (valeur par position, maximum, moyenne) et ajouté aux features.

---

## 9. Entraînement et évaluation

- **Fonction de perte** : entropie croisée binaire sur logits.
- **Optimiseur** : AdamW, écrêtage du gradient à 5,0, mixed precision avec `GradScaler`.
- **Garde anti-NaN** : un lot dont la perte n'est pas finie est ignoré.
- **Validation** : AUC sur `valid.parquet` complet (340 220 lignes), à chaque époque ; AUC d'entraînement sur un échantillon de 100 000 lignes pour suivre le surapprentissage.
- **Arrêt anticipé** (`patience = 2`) et **arrêt propre** après `max_minutes` pour ne pas dépasser la limite de session Colab.
- **Sauvegarde** : le meilleur modèle selon l'AUC de validation est enregistré dans `checkpoints/<nom>_best.pt`.
- **Journal** : chaque entraînement ajoute une ligne à `logs/experiments.csv` (date, nom, AUC, hyperparamètres).

---

## 10. Résultats et journal des expériences

Le **score Codabench suit l'AUC de validation à ± 0,001** (0,7153 → 0,7150), ce qui indique que la validation est un bon indicateur du test.

| # | Version | Modification principale | AUC validation | Score Codabench |
|---|---|---|---|---|
| 0 | Baseline popularité | taux de clic de l'item (diagnostic, sans apprentissage) | 0,7008 | – |
| 1 | V1 | modèle simple, 500 000 lignes, 2 époques | 0,6546 | 0,6517 (soumission 1071843) |
| 2 | V2 | architecture type 1re place, 6,1 M de lignes ; `timestamp` encore utilisé comme catégorie | **0,7153** (époque 2) | **0,7150** (soumission 1074367) |
| 3 | V2 sans `timestamp` + `LayerNorm` | catégories réduites à `likes_level`, `views_level` ; modèle stabilisé | 0,7144 (époque 4) | non soumis |
| 4 | V3 | régularisation, similarités cosinus, lr cosinus, EMA | `À COMPLÉTER` | `À COMPLÉTER` |

### Courbes d'entraînement observées

**V2** (1re exécution) : AUC valid 0,7111 → **0,7153** → 0,7146, puis divergence (perte `NaN`) à l'époque 4.

**Run 3** (sans `timestamp`) :

| Époque | AUC train | AUC valid |
|---|---|---|
| 1 | 0,7272 | 0,7072 |
| 2 | 0,7405 | 0,7074 |
| 3 | 0,7626 | 0,7142 |
| 4 | 0,7933 | **0,7144** |
| 5 | 0,8371 | 0,7088 |
| 6 | 0,8853 | 0,6971 |

Lecture : l'AUC de validation plafonne vers 0,714–0,715 puis **chute** alors que celle d'entraînement monte : surapprentissage net après l'époque 4. C'est le point de départ de la V3.

**Classement Codabench :** `À COMPLÉTER (rang et date)`

---

## 11. Problèmes rencontrés et leçons

1. **Plantage mémoire (RAM)** : lire tout le train (6,1 M de lignes avec listes) dans pandas dépasse les ≈ 12 Go de Colab. → Lecture par morceaux et conversion immédiate en numpy.
2. **Soumission échouée** : le notateur cherchait `prediction.csv` et ne le trouvait pas. → Le fichier doit s'appeler exactement `prediction.csv` et se trouver **à la racine** du zip. Le log d'erreur a aussi montré que le notateur lit la **dernière colonne** et se fie à l'**ordre des lignes** (les `ID` ne servent pas). Un premier essai dans une mauvaise phase de soumission a également échoué.
3. **`timestamp` pris pour une catégorie** : la détection automatique des features a créé ≈ 1,37 M d'embeddings (un par date). Le modèle mémorisait les lignes d'entraînement, et les dates du test, quasi toutes nouvelles, injectaient du bruit. → Exclusion des colonnes de temps.
4. **Divergence (`NaN`)** : perte `NaN` à l'époque 4, puis toutes les prédictions invalides. → `LayerNorm` avant les couches de croisement, prédiction en float32, garde sur les lots à perte non finie.
5. **Surapprentissage rapide** : l'AUC de validation plafonne dès l'époque 2 à 4 pendant que celle d'entraînement monte. → Régularisation (V3), arrêt anticipé, EMA, learning rate décroissant.
6. **Écart avec les scores de la littérature** : le rapport de la 1re place annonce environ 0,98, sur la **version officielle** du jeu de données. Ici, le jeu `x2` est différent (6,16 M de lignes d'entraînement et 343 025 lignes de test, contre ≈ 3,6 M et ≈ 380 000 annoncés) : **les scores ne sont pas comparables**.

---

## 12. Format de soumission Codabench

```
prediction.zip
└── prediction.csv          ← à la racine du zip, pas de sous-dossier
```

`prediction.csv` :

```csv
ID,Label
0,0.093839
1,0.217510
2,0.406416
...
```

- une ligne d'en-tête, puis **une ligne par ligne du test, dans l'ordre d'origine** (343 025 lignes) ;
- la **dernière colonne** contient le pCTR, compris entre 0 et 1 ;
- aucune valeur manquante ;
- la cellule 11 du notebook génère et vérifie ce fichier automatiquement.

Limite observée : 5 soumissions par jour.

---

## 13. Conformité aux règles de la Task 2

| Règle | Respect dans ce projet |
|---|---|
| Un seul réseau de neurones, pas d'arbres ni d'ensemble | Oui : un modèle unique. L'EMA est une moyenne des poids d'un même réseau, pas un ensemble de modèles. |
| Pas de modification des features d'entrée | Utilisation des colonnes fournies (historique, item, tags, `likes_level`, `views_level`, embeddings 128-d). `hist_seq_ts` et les embeddings bruts ne sont **pas** utilisés. |
| Pas de gros modèle pré-entraîné pour la prédiction | Oui : les embeddings multimodaux sont fournis et figés. |
| Découpage des données fourni | Oui : entraînement sur `train`, sélection du modèle sur `valid`, aucun entraînement sur `valid` ni sur `test`. |

> Les règles ci-dessus sont une synthèse de la page officielle ; en cas de doute, la formulation de l'encadrant fait foi.

---

## 14. Limites et pistes d'amélioration

**Limites**

- Le gain apporté par l'historique reste faible : le modèle dépasse peu la baseline de popularité (0,715 contre 0,701).
- Seuls les 20 derniers items de l'historique (sur 50) sont utilisés.
- Aucune recherche systématique d'hyperparamètres (un changement à la fois, avec peu d'essais).

**Pistes**

- Régularisation plus forte (`dropout`, `id_drop`, `wd`) ou `id_dim` plus petit, si le surapprentissage persiste.
- Historique plus long (`MAXLEN = 30` ou `50`).
- Variantes de `k`, du nombre de couches Transformer et de couches de croisement.
- Entraîner sur train + valid pour le fichier final, moyenner plusieurs graines, utiliser `hist_seq_ts` : **à valider avec l'encadrant**, car cela peut sortir du cadre de la Task 2.

---

## 15. Références

- Rapport de la 1re place : *1st Place Solution of WWW 2025 EReL@MIR Workshop Multimodal CTR Prediction Challenge* – <https://arxiv.org/abs/2505.03543> (code : <https://github.com/pinskyrobin/WWW2025_MMCTR>).
- Page du challenge : <https://erel-mir.github.io/challenge/mmctr-track2/>
- Compétition Codabench : <https://www.codabench.org/competitions/5372/>
- Jeu de données : MicroLens, *A Content-Driven Micro-Video Recommendation Dataset at Scale* ; version `MicroLens_1M_x2` sur ModelScope : <https://modelscope.cn/datasets/reczoo/MicroLens_1M_x2>
- Méthodes utilisées : DIN (Deep Interest Network), DCN-v2 (Deep & Cross Network v2), Transformer.

---

## 16. Licence et usage des données

- Le **code** de ce dépôt est fourni dans un cadre pédagogique. `À COMPLÉTER : licence (ex. MIT) ou « tous droits réservés ».`
- Les **données** MicroLens sont réservées à un **usage de recherche** : elles ne sont ni incluses ni redistribuées ici. Le `.gitignore` exclut `dataset/`, `checkpoints/`, `submissions/`, `*.parquet`, `*.zip` et `*.pt`.
- Les idées d'architecture de la V2 s'inspirent du rapport de la 1re place, cité ci-dessus.
