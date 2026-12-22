# Fiche des Données (Dataset Card) — DermaMNIST

## 1. Informations Générales

* **Nom du jeu de données :** DermaMNIST (issu de la collection MedMNIST+ / HAM10000)
* **Modalité médicale :** Dermatoscopie (images RGB de lésions cutanées pigmentées)
* **Source :** [DermaMNIST](https://www.kaggle.com/datasets/flyt007/dermamnist)
* **Résolution des images :** `64 × 64` (ou `128 × 128`) pixels en 3 canaux (RGB)

## 2. Structure Locale des Dossiers

Le jeu de données suit la hiérarchie standard `ImageFolder` (les noms des sous-dossiers servent directement d'étiquettes de classe) :

```text
data/dermamnist/
├── train/
│   ├── actinic_keratoses_and_intraepithelial_carcinoma/
│   ├── basal_cell_carcinoma/
│   ├── benign_keratosis-like_lesions/
│   ├── dermatofibroma/
│   ├── melanoma/
│   ├── melanocytic_nevi/
│   └── vascular_lesions/
├── val/
|   ├── actinic_keratoses_and_intraepithelial_carcinoma/
│   ├── basal_cell_carcinoma/
│   ├── benign_keratosis-like_lesions/
│   ├── dermatofibroma/
│   ├── melanoma/
│   ├── melanocytic_nevi/
│   └── vascular_lesions/
└── test/
    ├── actinic_keratoses_and_intraepithelial_carcinoma/
    ├── basal_cell_carcinoma/
    ├── benign_keratosis-like_lesions/
    ├── dermatofibroma/
    ├── melanoma/
    ├── melanocytic_nevi/
    └── vascular_lesions/
```

## 3. Description des 7 Classes et Répartition (Splits)

Le découpage officiel (`train` / `val` / `test`) est strictement conservé afin d'éviter data leakage.

| ID | Nom du dossier (Classe) | Description clinique | Train | Val | Test | Total |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **0** | `actinic_keratoses` | Kératoses actiniques et carcinome intraépithélial | 228 | 33 | 66 | 327 |
| **1** | `basal_cell_carcinoma` | Carcinome basocellulaire | 359 | 52 | 103 | 514 |
| **2** | `benign_keratosis` | Lésions bénignes de type kératose | 769 | 110 | 220 | 1099 |
| **3** | `dermatofibroma` | Dermatofibrome (**Classe rare**) | 80 | 12 | 23 | 115 |
| **4** | `melanocytic_nevi` | Nævus mélanocytaires (**Classe majoritaire**) | 4693 | 671 | 1341 | 6705 |
| **5** | `melanoma` | Mélanome | 779 | 111 | 223 | 1113 |
| **6** | `vascular_lesions` | Lésions vasculaires (**Classe rare**) | 99 | 14 | 23 | 136 |
| **Total** | | | **7 007** | **1 003** | **1 999** | **10 009** |

## 4. Règles d'Utilisation et Protocole Expérimental

1. **Sous-échantillonnage initial :** Pour les premiers tests de prototypage (CVAE / GAN conditionnel), l'entraînement peut être limité à un sous-ensemble de **5 000 à 10 000 images** issues de `train/`.
2. **Suivi des classes rares :** Le jeu présente un fort déséquilibre de classes (dominé par `melanocytic_nevi`). Les performances du classifieur seront mesurées séparément sur les classes rares (`dermatofibroma`, `vascular_lesions`).
3. **Intégrité des splits :** Les images synthétiques générées par nos modèles seront uniquement ajoutées au jeu `train/`. Les ensembles `val/` et `test/` restent 100 % réels et intacts pour garantir la validité du protocole  *Train on Synthetic, Test on Real*.
