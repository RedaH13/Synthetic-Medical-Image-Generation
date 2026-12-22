# Model Card — Générateurs d'images médicales synthétiques (DermaMNIST 128×128)

## 1. Informations générales

* **Projet :** Images médicales synthétiques — Générer des images contrôlées et tester leur utilité
* **Modèles couverts :**
  1. `ResNet18` (classificateur de référence sur données réelles / *baseline*)
  2. `ConvCVAE` (auto-encodeur variationnel conditionnel à densité approchée explicite)
  3. `CondGenerator128` / `CondDiscriminator128` (cGAN à discriminateur par projection)
* **Date :** Décembre 2026

---

## 2. Usage prévu et usages hors périmètre

### Usages prévus

* **Recherche académique et pédagogie :** étude comparative de modèles génératifs conditionnels ($p(x \mid y)$) sur un jeu de données médical public anonymisé.
* **Augmentation de données synthétiques :** exploration de la génération ciblée de classes rares (*dermatofibroma*, *vascular_lesions*) pour atténuer le déséquilibre lors de l'entraînement d'un classificateur.
* **Démonstration interactive :** génération contrôlée via `demo/app.py` (Gradio) avec filigranage visible systématique (`SYNTHÉTIQUE / IA`).

### Usages hors périmètre (interdits)

* **Diagnostic clinique :** ces modèles ne doivent en aucun cas être utilisés pour poser un diagnostic médical, orienter un traitement ou remplacer un dermatologue.
* **Diffusion sans marquage :** les images générées ne doivent pas être diffusées comme des photographies réelles de patients ni intégrées à un dossier médical.

---

## 3. Données d'entraînement

* **Jeu de données :** DermaMNIST (MedMNIST+, issu de HAM10000), **10 015 images RGB** (format natif $224 \times 224$, redimensionnées à la volée en $128 \times 128$).
* **Partitionnement strict (sans fuite de données) :**
  * `train` : 7 007 images (~70 %)
  * `val` : 1 003 images (~10 %)
  * `test` : 2 005 images (~20 %)
* **Déséquilibre sévère :** la classe majoritaire `melanocytic_nevi` (ID 4) représente 66,98 % de l'ensemble d'entraînement, contre 1,14 % pour `dermatofibroma` (ID 3, 80 images) et 1,41 % pour `vascular_lesions` (ID 6, 99 images).
* **Prétraitements :** retournements horizontaux/verticaux aléatoires uniquement sur `train` ; normalisation $[0, 1]$ pour `ResNet18` et `CVAE`, $[-1, 1]$ pour `cGAN`.

---

## 4. Architectures et choix de stabilisation

| Modèle | Rôle | Plage pixels | Mécanismes clés |
| :--- | :--- | :--- | :--- |
| **`ResNet18`** | Classificateur de référence (TRTR / TSTR) | $[0, 1]$ | Entraîné *from scratch*, `AdamW` ($\text{lr}=10^{-3}$), sélectionné sur le **Macro-F1** de validation. |
| **`ConvCVAE`** | Générateur conditionnel (ELBO) | $[0, 1]$ (`Sigmoid`) | Conditionnement *one-hot* (7 classes), `GroupNorm`, `Upsample(bilinear) + Conv2d`, bornage $\mu, \log\sigma^2 \in [-10, 10]$, perte hybride `0.5*MSE + 0.5*L1` moyennée par pixel, $\beta_{\max}=0{,}005$, *gradient clipping* ($1{,}0$). |
| **`cGAN`** | Générateur conditionnel (adversarial) | $[-1, 1]$ (`Tanh`) | Plongement de classe (`nn.Embedding`), discriminateur par projection, `spectral_norm`, `InstanceNorm2d`, *one-sided label smoothing* ($0{,}9$). |

---

## 5. Évaluation quantitative (jeu de test réel, $128 \times 128$)

| Scénario | Exactitude (Accuracy) | Macro-F1 | F1 `dermatofibroma` | F1 `vascular_lesions` |
| :--- | :---: | :---: | :---: | :---: |
| **`Real_Only (TRTR)`** | **0,7835** | **0,5560** | **0,1600** | **0,8364** |
| **`TSTR_CVAE`** | 0,5147 | 0,2471 | 0,1147 | 0,0390 |
| **`TSTR_cGAN`** | 0,5591 | 0,1722 | 0,0000 | 0,0833 |

### Interprétation

* Le modèle de référence (`Real_Only`) souffre fortement du déséquilibre : le rappel sur `dermatofibroma` n'est que de 0,0870 (2/23 cas détectés).
* En **TSTR pur** (entraînement exclusif sur images synthétiques), le **cGAN** atteint une exactitude globale légèrement supérieure (0,5591 vs 0,5147), tandis que le **CVAE** conserve une meilleure couverture inter-classes (Macro-F1 de 0,2471 vs 0,1722), notamment sur `dermatofibroma`.

---

## 6. Confidentialité, biais et limites

* **Risque de mémorisation :** avec seulement 80 images pour `dermatofibroma` et 99 pour `vascular_lesions`, un générateur peut recopier des exemples réels. Le script `05_eval_tstr_and_privacy.ipynb` mesure la distance euclidienne $L_2$ minimale (*Nearest-Neighbor*) entre les images synthétiques et le jeu d'entraînement réel (`results/tstr_privacy/privacy_nn_distances.csv`).
* **Biais de représentation :** les modèles reproduisent et peuvent amplifier les biais démographiques, colorimétriques et de déséquilibre présents dans DermaMNIST (ex. sous-représentation de certains phototypes ou lésions atypiques).
* **Limites visuelles :** le redimensionnement en $128 \times 128$ fait perdre des micro-textures dermatoscopiques fines ; le CVAE tend à lisser les contours et le cGAN reste exposé à l'effondrement modal sur les classes rares.
* **Traçabilité :** toute image générée via la démonstration interactive comporte un bandeau noir et un filigrane blanc visible `SYNTHÉTIQUE / IA`.

---

## 7. Recommandations pour les travaux futurs

* Évaluer des **modèles de diffusion latente conditionnelle (LDM)** pour améliorer le réalisme des textures sans effondrement modal.
* Intégrer des métriques de distribution (FID, Precision/Recall) et une évaluation qualitative par des cliniciens.
* Appliquer la **confidentialité différentielle (`DP-SGD`)** pour fournir des garanties mathématiques sur la protection des données patients.
