# Réseaux de neurones artificiels (ANN et MLP) — Étude expérimentale sur le dataset Iris

- **Auteur :** Abajja Mohammed
- **Formation :** Master IDIA — Faculté des Sciences et Techniques de Tanger (FST Tanger)
- **Encadrant :** Prof. Mostafa EZZIYYANI
- **Dépôt GitHub :** https://github.com/abajjamohammed/ANN-MLP-PROJECT

---

## Description du projet

Ce projet propose une étude expérimentale complète des réseaux de neurones artificiels, d'un réseau linéaire à une seule couche (**ANN**) jusqu'au perceptron multicouche (**MLP**) implémenté en **NumPy**, appliqués à la classification des trois espèces d'Iris (*Setosa*, *Versicolor*, *Virginica*).

### Contenu du dépôt
- `projet_ann_mlp_iris.ipynb` : Notebook Jupyter complet, commenté et exécutable (`SEED = 42`).
- `iris_dataset.csv` : Jeu de données Iris exporté (150 observations, 4 features, 3 classes).
- `requirements.txt` : Liste des dépendances Python nécessaires.
- `README.md` : Instructions d'installation, d'exécution et résumé des résultats.

---

## Structure du Notebook

1. **Chargement et reproductibilité** : Importation des bibliothèques, graine fixe (`SEED = 42`), chargement via `sklearn.datasets.load_iris()`.
2. **Qualité, exploration et prétraitement** : Détection de doublon (1 doublon conservé), graphiques exploratoires, découpage stratifié **70 % Train / 15 % Validation / 15 % Test** (105 / 22 / 23) et standardisation (`StandardScaler`) ajustée uniquement sur Train.
3. **Partie A — ANN à une seule couche** : Modèle `4 → 3` (Sigmoid, Binary Cross-Entropy, 15 paramètres), suivi des courbes Train/Val Loss et analyse des erreurs sur Test.
4. **Partie B — Fonctions d'activation** : Moteur MLP modulaire en NumPy (`Softmax` + `Categorical Cross-Entropy`) et comparaison contrôlée de **Sigmoid, Tanh, ReLU, Leaky ReLU et ELU**.
5. **Partie C — Initialisation et hyperparamètres** : Initialisations (*Zero* pour le problème de symétrie, *Random*, *Xavier*, *He*), variabilité selon la *seed*, étude du *learning rate* (`0.001, 0.01, 0.1, 0.5`), optimiseurs (*SGD*, *RMSprop*, *Adam*), *batch size* et régularisation (*L2*, *Dropout*, *Early Stopping*).
6. **Partie D — MLP et non-linéarité** : Comparaison de `0, 1, 2, 3` couches cachées, démonstration sur le problème **XOR** et visualisation des frontières de décision en 2D sur Iris.
7. **Partie E — Underfitting, bon ajustement et overfitting** : Diagnostic sur Iris et simulation visuelle sur données bruitées (`make_moons`) avec correction par L2 + Dropout.
8. **Partie F — Évaluation finale sur Test** : Matrices de confusion, métriques One-vs-Rest (`Accuracy, Precision, Recall, Specificity, F1-score`), courbes ROC (AUC) et Precision–Recall (AP), et export de `iris_dataset.csv`.

---

## Installation et exécution

### 1. Cloner le dépôt
```bash
git clone https://github.com/abajjamohammed/ANN-MLP-PROJECT.git
cd ANN-MLP-PROJECT
```

### 2. Créer un environnement virtuel et installer les dépendances
```bash
python -m venv .venv
```

* **Sous Windows (PowerShell / CMD) :**
```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

* **Sous Linux / macOS :**
```bash
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Exécuter le notebook
Ouvrir `projet_ann_mlp_iris.ipynb` dans **VS Code** (avec l'extension Jupyter) ou lancer :
```bash
jupyter notebook projet_ann_mlp_iris.ipynb
```
Puis exécuter toutes les cellules de haut en bas (**Run All**).

---

## Principaux résultats obtenus (Test Set, 23 observations)

| Modèle / Expérience | Accuracy Test | Observation principale |
| :--- | :---: | :--- |
| **ANN à 1 couche** (`Sigmoid`, 15 params) | **82,61 %** | 4 confusions entre *Versicolor* et *Virginica* (frontière linéaire). |
| **MLP `[16, 8]` — Sigmoid** (`SGD, lr=0.05`) | 69,57 % | Saturation du gradient sur 2 couches cachées. |
| **MLP `[16, 8]` — Tanh / ReLU / Leaky ReLU / ELU** | **100,00 %** | `ReLU` la plus rapide (79,7 ms) ; `ELU` plus basse Loss Test (`0,0918`). |
| **Initialisation `zero`** (`ReLU`) | 30,43 % | Problème de symétrie : poids bloqués à `0.0000`. |
| **MLP Final `[16, 8]`** (`ELU`, `He`, `Adam`, `L2=0.05`, `EarlyStop`) | **100,00 %** | `Precision = 1.0`, `Recall = 1.0`, `Specificity = 1.0`, `F1 = 1.0`, `AUC = 1.000`. |