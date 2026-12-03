# Multimodal CTR Prediction Challenge (WWW 2025 — EReL@MIR)

Bonjour tout le monde ! Je m'appelle **Marième Diop**, étudiante en **Master 2 BDSI (Big Data et Systèmes Intelligents)**.  
Dans le cadre de notre cours de **Web Analytics**, notre professeur nous a demandé de participer à la compétition internationale **MM-CTR Challenge (WWW 2025)** et d'y apporter notre propre contribution architecturale.

* **Identifiant Codabench :** `mareme-diop` (Soumission officielle `#1078403`)
* **Métrique d'évaluation :** `AUC_Task1&2` (évaluée sur 100 % du Test Set — `343 025` échantillons)

---

## 1. Vue d'ensemble & Contribution Personnelle

Ce projet implémente un pipeline complet en cascade (**Tâche 1 → Tâche 2**) sur le jeu de données **MicroLens-1M-x2** (`91 717` vidéos), construit à partir du framework [FuxiCTR](https://github.com).

Afin de respecter les contraintes matérielles d'un GPU T4 (12 Go RAM) et les règles strictes de la compétition (modèle neuronal unique sans ensemble ni arbres de décision), nous avons :
1. **Optimisé le chargement mémoire :** Extraction par blocs (*row groups* via PyArrow) de **50 % du jeu d'entraînement** (`3 145 728` interactions) tout en conservant **100 % des jeux de validation (`340 220`) et de test (`343 025`)**.
2. **Reproduit la Baseline des organisateurs (`DIN` + PCA 128D) :** Modèle *Deep Interest Network* utilisant l'attention locale sur l'historique utilisateur.
3. **Conçu une architecture personnalisée en deux étapes (`Multimodal AE` + `DIN_Cross`) :**
   * **Tâche 1 (Embeddings Multimodaux 128D) :** Normalisation **L2** préalable des vecteurs bruts texte (**BERT 768D**) et image (**CLIP-RN50 1024D**) suivie d'un **Autoencodeur de fusion non-linéaire** (`Linear → LayerNorm → GELU`, perte de reconstruction MSE = `0.000174`).
   * **Tâche 2 (Modèle CTR `DIN_Cross`) :** Enrichissement de l'attention cible DIN avec un **produit d'Hadamard** (`cible ⊙ historique`), une **CrossNet résiduelle à 2 couches** et des activations adaptatives **Dice**.

---

## 2. Pipeline de Bout en Bout (Graphical Abstract)

![Graphical Abstract](graphical_abstract%20.png)

---

## 3. Résultats Expérimentaux

| Modèle | Tâche 1 (Embeddings 128D) | Paramètres | Val AUC | Val LogLoss | Prédictions Test (`Task1&2`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Modèle 1 : DIN (Baseline)** | PCA Linéaire (128D) | 8,34 M | **0.7334** | 0.4506 | 343 025 (100 %) — Soumis (`#1078403`) |
| **Modèle 2 : DIN_Cross (Personnalisé)** | Autoencodeur L2 + GELU | 8,87 M | 0.7284 | **0.4456** | 343 025 (100 %) |

### Analyse comparative
* **Meilleure calibration des probabilités (`DIN_Cross`) :** La combinaison de la fusion non-linéaire et des interactions croisées réduit la **LogLoss de `0.4506` à `0.4456`**.
* **Compromis biais-variance (`DIN` Baseline) :** Sur 50 % du jeu d'entraînement, le modèle de référence conserve le meilleur classement pur (**Val AUC = `0.7334`**) grâce à sa plus faible complexité paramétrique.

---

## 4. Structure du Dépôt

* `MM_CTR_Challenge .ipynb` — Notebook Google Colab complet contenant le prétraitement des données, l'entraînement de la Tâche 1 et des modèles CTR (Tâche 2), les métriques de validation et les sorties d'inférence sur le Test Set.
* `graphical_abstract .png` — Schéma visuel illustrant l'architecture de bout en bout.
* `README.md` — Documentation complète du projet et synthèse des résultats.
