# NLP – Classification multi-label des types de vulnérabilités (CWE)

Projet intégrateur NLP & Text Mining. À partir de la **description** d'une vulnérabilité (NVD), le modèle doit
prédire **les types de faiblesse (CWE)** qu'elle contient. Une description peut avoir plusieurs CWE :
c'est une classification **multi-label** (100 classes = 99 CWE avec au moins 30 exemples + `CWE-Other`).

## Structure

```
nlp/
├── data/
│   ├── raw/          nvd_vulnerabilities_20000_clean.csv   (corpus B brut, 20 000 CVE)
│   ├── interim/      cleaned.csv, train/val/test.csv, labels.json, corpus_A_unlabeled.csv   (sortie du 03)
│   ├── processed/    train/val/test.csv, corpus_A.csv, preprocessing_config.json             (sortie du 04)
│   └── features/  matrices BoW, TF-IDF, Word2Vec… (sortie des 05a et 05b, régénérable, non versionné)
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_data_cleaning.ipynb
│   ├── 04_text_preprocessing.ipynb
│   ├── 05a_representations_classiques.ipynb
│   └── 05b_representations_contextuelles.ipynb
├── reports/figures/  graphiques enregistrés par les notebooks
└── requirements.txt
```

## Pipeline

| # | Étape | Notebook | Sortie |
|---|---|---|---|
| 01 | Collecte (API NVD 2.0, 20 000 CVE) | `01_data_collection.ipynb` | `data/raw/` |
| 02 | Exploration des données (EDA) | `02_eda.ipynb` | figures `eda_*` |
| 03 | Nettoyage des données + étiquettes + découpage 70/15/15 | `03_data_cleaning.ipynb` | `data/interim/` |
| 04 | Prétraitement du texte (comparaison de pipelines) | `04_text_preprocessing.ipynb` | `data/processed/` |
| 05a | Représentations classiques (BoW, TF-IDF, Word2Vec, FastText, GloVe, Doc2Vec) | `05a_representations_classiques.ipynb` | `data/features/` (non versionné) |
| 05b | Représentations contextuelles (BERT, SBERT, ELMo) + comparaison des 9 méthodes | `05b_representations_contextuelles.ipynb` | `data/features/` (non versionné) |
| 06 | Modèles (ML classique, RNN/LSTM/GRU, BERT) + application au Corpus A | à venir | |
| 07 | Évaluation | à venir | |

**Corpus A** (non étiqueté) : 783 descriptions NVD sans CWE (surtout statut « Received »), mises de côté au 03.

## Données produites

- `data/interim/*.csv` : colonne `labels` = CWE séparés par `|` (ex. `CWE-79|CWE-94`).
- `data/processed/*.csv` : en plus, `text_tfidf` (texte fortement prétraité, pour BoW / TF-IDF / Word2Vec…)
  et `text_bert` (nettoyage léger, pour les Transformers).

## Installation

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Exécuter les notebooks dans l'ordre (01 → 02 → 03 → 04 → 05a → 05b ; le 01 recharge le CSV existant sauf si `RUN_COLLECTION = True`, clé d'API facultative dans la variable `NVD_API_KEY`) depuis le dossier `notebooks/` ou la racine du projet.

Sans carte graphique, le notebook 05b prend plusieurs heures la première fois (BERT et ELMo), puis recharge les vecteurs
enregistrés dans `data/features/`. Il télécharge BERT (~440 Mo), SBERT (~90 Mo) et ELMo (374 Mo).
