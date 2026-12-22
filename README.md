# Images médicales synthétiques — DermaMNIST (128×128)

**EMSI - Rabat | IA Générative Visuelle (5IADATA 4) | Année universitaire 2026–2027**
**Réalisé par :** Hadarbach Med Reda, Cheikh Souad, Laachir Haddi

---

## Objectif du projet

Ce projet étudie la **génération conditionnelle d'images médicales synthétiques** $p(x \mid y)$ à partir du jeu de données dermatoscopique **DermaMNIST** (redimensionné en $128 \times 128$, 7 classes pathologiques). L'objectif est double :

1. Comparer deux familles de modèles génératifs conditionnels — un **CVAE** (densité approchée explicite) et un **cGAN** (densité implicite) — sur la génération de lésions contrôlées par classe.
2. Évaluer rigoureusement leur utilité réelle sur une tâche de classification en aval via le protocole **TSTR** (*Train on Synthetic, Test on Real*), en portant une attention particulière aux classes rares (*dermatofibroma* et *vascular\_lesions*), tout en contrôlant le risque de mémorisation par distance au plus proche voisin.

> **Avertissement :** Ce projet est strictement académique et expérimental. Les images générées sont destinées à la recherche et à l'augmentation de données uniquement, et ne doivent en aucun cas être utilisées pour un diagnostic clinique.

---

## 📂 Structure du dépôt

```text
.
├── notebooks/
│   └── configs                         # Fichier de configuration des packages 
├── notebooks/
│   ├── 01_donnees.ipynb                # Audit d'intégrité et distribution des classes DermaMNIST
│   ├── 02_baseline_classifier.ipynb    # Entraînement du classificateur de référence (ResNet18)
│   ├── 03_train_cvae.ipynb             # Entraînement du CVAE convolutionnel stabilisé (128×128)
│   ├── 04_train_cgan.ipynb             # Entraînement du cGAN à discriminateur par projection (128×128)
│   └── 05_eval_tstr_and_privacy.ipynb  # Protocole TSTR, augmentation rare & distance Nearest-Neighbor
├── demo/
│   ├── config.py                       # Chemins, hyperparamètres et noms des classes
│   ├── models.py                       # Architectures ConvCVAE et CondGenerator128
│   ├── inference.py                    # Chargement des poids, génération et filigranage IA
│   └── app.py                          # Interface interactive Gradio
├── results/
│   ├── baseline/                       # Métriques, courbes et matrice de confusion ResNet18
│   ├── cvae/                           # grilles conditionnelles CVAE
│   ├── cgan/                           # grilles conditionnelles cGAN
│   └── tstr_privacy/                   # tstr_summary.csv & privacy_nn_distances.csv
└── README.md
```

---

## 📊 Données : DermaMNIST ($10\,015$ images RGB)

Les images natives ($224 \times 224$) sont redimensionnées à la volée en $128 \times 128$ sans fuite de données entre partitions :

| ID | Classe | Train | Val | Test | Total | % Train |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 0 | `actinic_keratoses_and_intraepithelial_carcinoma` | 228 | 33 | 66 | 327 | 3,25 % |
| 1 | `basal_cell_carcinoma` | 359 | 52 | 103 | 514 | 5,12 % |
| 2 | `benign_keratosis-like_lesions` | 769 | 110 | 220 | 1 099 | 10,97 % |
| 3 | `dermatofibroma` *(classe rare)* | 80 | 12 | 23 | 115 | 1,14 % |
| 4 | `melanocytic_nevi` *(majoritaire)* | 4 693 | 671 | 1 341 | 6 705 | 66,98 % |
| 5 | `melanoma` | 779 | 111 | 223 | 1 113 | 11,12 % |
| 6 | `vascular_lesions` *(classe rare)* | 99 | 14 | 29 | 142 | 1,41 % |
| | **Total** | **7 007** | **1 003** | **2 005** | **10 015** | **100,00 %** |

---

## Modèles et stabilisation

* **Baseline (`ResNet18`) :** Entraîné à partir de zéro (`weights=None`) pendant 10 époques (`AdamW`, `lr=1e-3`, `CosineAnnealingLR`). Meilleur modèle sélectionné selon le **Macro-F1** de validation.
* **CVAE (`ConvCVAE`) :** Conditionné par vecteur *one-hot* (7 classes), pixels dans $[0, 1]$ (`Sigmoid`). Stabilisé à $128 \times 128$ via `GroupNorm`, `Upsample(bilinear) + Conv2d`, bornage de $\mu$ et $\log \sigma^2$ dans $[-10, 10]$, perte de reconstruction moyennée par pixel (`0.5 * MSE + 0.5 * L1`), $\beta_{\max} = 0.005$ et écrêtage des gradients.
* **cGAN (`CondGenerator128` / `CondDiscriminator128`) :** Pixels normalisés dans $[-1, 1]$ (`Tanh`), discriminateur par projection stabilisé avec **normalisation spectrale** (`spectral_norm`), `InstanceNorm2d` et *one-sided label smoothing* ($0.9$).

---

## Résultats principaux (jeu de test réel, $128 \times 128$)

### 1. Comparaison TRTR vs TSTR

| Scénario | Exactitude (Accuracy) | Macro-F1 | F1 `dermatofibroma` | F1 `vascular_lesions` |
| :--- | :---: | :---: | :---: | :---: |
| **`Real_Only (TRTR)`** | **0,7835** | **0,5560** | **0,1600** | **0,8364** |
| **`TSTR_CVAE`** | 0,5147 | 0,2471 | 0,1147 | 0,0390 |
| **`TSTR_cGAN`** | 0,5591 | 0,1722 | 0,0000 | 0,0833 |

> Le classificateur de référence (`Real_Only`) illustre fortement le déséquilibre : malgré une exactitude de 78,35 % (portée par `melanocytic_nevi`), le rappel sur `dermatofibroma` plafonne à **0,0870** (F1 = 0,1600). En **TSTR pur**, le cGAN obtient une exactitude globale légèrement supérieure au CVAE (0,5591 vs 0,5147), tandis que le CVAE préserve un meilleur équilibre inter-classes (Macro-F1 de **0,2471** vs **0,1722**), notamment sur `dermatofibroma`.

---

## Lancer la démonstration interactive (Gradio)

L'application `demo/` permet de choisir le modèle (`CVAE` ou `cGAN`), la classe dermatologique et le nombre d'images à générer, avec un **filigrane visible** (`SYNTHÉTIQUE / IA`).

```bash
# Installer les dépendances
pip install configs/requirements.txt

# Lancer l'interface
python demo/app.py
```

---

## Perspectives

* Remplacer ou compléter CVAE/cGAN par un modèle de **diffusion latente conditionnelle (LDM)** pour améliorer la fidélité des textures sans effondrement modal.
* Ajouter des métriques perceptuelles de distribution (**FID**, *Precision/Recall*) et une validation qualitative par des dermatologues.
* Étendre le pipeline à la résolution native $224 \times 224$ et intégrer la **confidentialité différentielle (DP-SGD)**.
