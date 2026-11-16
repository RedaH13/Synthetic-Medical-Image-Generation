# Projet 2 : Images Médicales Synthétiques

## Présentation

Ce projet vise à générer des images médicales synthétiques hautement contrôlées (via étiquettes ou masques) et à évaluer rigoureusement si leur ajout à un jeu de données améliore les performances de détection.

**Modèles implémentés :**

* **CVAE (Conditional Variational Autoencoder) :** Génère des variantes d'images autour d'une classe de maladie spécifique.
* **GAN Conditionnel :** Génère des images conditionnées par une étiquette précise.

**Protocole d'évaluation :**
L'évaluation repose sur la méthode **TSTR (Train on Synthetic, Test on Real)** : un classifieur est entraîné exclusivement sur nos images synthétiques, puis testé sur des données patients réelles pour prouver l'utilité statistique de la génération.

**Contraintes matérielles :**
L'ensemble du pipeline d'entraînement et d'inférence est optimisé pour s'exécuter sous une limite stricte de **12 Go de VRAM** (Google Colab / Kaggle).

## Structure du Dépôt

* `configs/` : Paramètres des expériences.
* `data/` : Scripts de téléchargement et fiches de données (Dataset cards).
* `demo/` : Application interactive et Courte video.
* `docs/` : Licences, éthique et documentation des modèles.
* `notebooks/` : Notebooks numérotés : données, baseline, modèle, évaluation, démo.
* `reports/` : Rapport final.
* `results/` : Figures, tableaux et exemples générés.
* `src/` : Code source réutilisable du projet.

## Installation

```bash
git clone https://github.com/RedaH13/IA-Visual-Sujet2
cd IA-Visual-Sujet2
pip install -r configs/requirements.txt
```

## Commandes de Lancement

```bash
python cmd .......
```

## Résultats Principaux
