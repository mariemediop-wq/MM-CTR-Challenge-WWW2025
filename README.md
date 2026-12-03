# Multimodal CTR Prediction Challenge (WWW 2025 — EReL@MIR)

Bonjour tout le monde ! Je m'appelle **Marième Diop**, étudiante en **Master 2 BDSI (Big Data et Systèmes Intelligents)**.  
Dans le cadre de notre cours de **Web Analytics**, notre professeur nous a demandé de participer à la compétition internationale **MM-CTR Challenge (WWW 2025)** et d'y apporter notre propre contribution architecturale.

* **Identifiant Codabench :** `mareme-diop` (Soumission officielle `#1078403`)
* **Métrique d'évaluation :** `AUC_Task1&2` (évaluée sur 100 % du Test Set — `343 025` échantillons)

---

## 1. But de la Compétition

L'objectif du **Multimodal Click-Through Rate (MM-CTR) Prediction Challenge** (organisé lors du workshop *EReL@MIR* de la conférence *The Web Conference — WWW 2025*) est de **prédire la probabilité qu'un utilisateur clique sur une vidéo courte recommandée**, en combinant ses préférences comportementales passées avec le contenu multimodal de la vidéo (titre textuel et image de couverture).

Pour répondre aux contraintes industrielles de passage à l'échelle, la compétition impose une **approche en cascade en deux sous-tâches** :
* **Tâche 1 (Multimodal Item Embedding) :** Apprendre et fusionner les représentations textuelles et visuelles de chaque vidéo dans un vecteur compact de **128 dimensions**.
* **Tâche 2 (Multimodal CTR Prediction) :** Concevoir un modèle neuronal unique (sans ensemble de modèles ni arbres de décision) qui exploite ces embeddings multimodaux et l'historique utilisateur pour prédire avec précision le taux de clic (`pCTR`).

---

## 2. Notre Contribution Personnelle & Approche Technique

Sur le jeu de données **MicroLens-1M-x2** (`91 717` vidéos), construit à partir du framework [FuxiCTR](https://github.com), nous avons mené les étapes suivantes :

1. **Optimisation mémoire sur GPU T4 (12 Go RAM) :** Lecture par blocs (*row groups* via PyArrow) pour extraire **50 % du jeu d'entraînement** (`3 145 728` interactions) tout en conservant **100 % des jeux de validation (`340 220`) et de test (`343 025`)**.
2. **Reproduction de la Baseline des organisateurs (`DIN` + PCA 128D) :** Modèle *Deep Interest Network* utilisant l'attention locale sur l'historique utilisateur.
3. **Architecture personnalisée en cascade (`Multimodal AE` + `DIN_Cross`) :**
   * **Tâche 1 :** Normalisation **L2** préalable des vecteurs bruts texte (**BERT 768D**) et image (**CLIP-RN50 1024D**) suivie d'un **Autoencodeur de fusion non-linéaire** (`Linear → LayerNorm → GELU`, perte de reconstruction MSE = `0.000174`).
   * **Tâche 2 :** Création du modèle hybride **`DIN_Cross`**, qui enrichit l'attention cible DIN avec un **produit d'Hadamard** (`cible ⊙ historique`), une **CrossNet résiduelle à 2 couches** et des activations adaptatives **Dice**.

---

## 3. Pipeline de Bout en Bout (Graphical Abstract)

![Graphical Abstract](graphical_abstract%20.png)

---

## 4. Résultats Expérimentaux

| Modèle | Tâche 1 (Embeddings 128D) | Paramètres | Val AUC | Val LogLoss | Prédictions Test (`Task1&2`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Modèle 1 : DIN (Baseline)** | PCA Linéaire (128D) | 8,34 M | **0.7334** | 0.4506 | 343 025 (100 %) — Soumis (`#1078403`) |
| **Modèle 2 : DIN_Cross (Personnalisé)** | Autoencodeur L2 + GELU | 8,87 M | 0.7284 | **0.4456** | 343 025 (100 %) |

### Analyse comparative
* **Meilleure calibration des probabilités (`DIN_Cross`) :** La combinaison de la fusion non-linéaire et des interactions croisées réduit la **LogLoss de `0.4506` à `0.4456`**.
* **Compromis biais-variance (`DIN` Baseline) :** Sur 50 % du jeu d'entraînement, le modèle de référence conserve le meilleur classement pur (**Val AUC = `0.7334`**) grâce à sa plus faible complexité paramétrique.

---

## 5. Structure du Dépôt

* `MM_CTR_Challenge .ipynb` — Notebook Google Colab complet contenant le prétraitement des données, l'entraînement de la Tâche 1 et des modèles CTR (Tâche 2), les métriques de validation et les sorties d'inférence sur le Test Set.
* `graphical_abstract .png` — Schéma visuel illustrant l'architecture de bout en bout.
* `README.md` — Documentation complète du projet et synthèse des résultats.
