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
│   ├── processed/corpus_A_predictions.csv   CWE prédits pour le Corpus A (sortie du 08)
│   ├── features/  matrices BoW, TF-IDF, Word2Vec… (sortie des 05a et 05b, régénérable, non versionné)
│   └── models/    modèles entraînés et probabilités (sortie des 06a à 06c, non versionné)
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_data_cleaning.ipynb
│   ├── 04_text_preprocessing.ipynb
│   ├── 05a_representations_classiques.ipynb
│   ├── 05b_representations_contextuelles.ipynb
│   ├── 06a_regression_logistique.ipynb
│   ├── 06b_lstm.ipynb
│   ├── 06c_bert_finetuning.ipynb   (exécuté sur Google Colab, GPU T4)
│   ├── 07_evaluation.ipynb
│   └── 08_corpus_A.ipynb
├── reports/
│   ├── figures/                     graphiques enregistrés par les notebooks
│   ├── rapport_projet_nlp_cwe.pdf   rapport final
│   └── rapport_projet_nlp_cwe.docx  rapport final (Word)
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
| 06a | Régression logistique + TF-IDF (1-2 grammes) | `06a_regression_logistique.ipynb` | `data/models/lr*` |
| 06b | LSTM bidirectionnel + Word2Vec | `06b_lstm.ipynb` | `data/models/lstm*` |
| 06c | BERT fine-tuné (Google Colab) | `06c_bert_finetuning.ipynb` | `data/models/bert*` |
| 07 | Choix du modèle (validation) et évaluation finale (test) | `07_evaluation.ipynb` | `data/models/final.json`, figures `evaluation_*` |
| 08 | Application du modèle final au Corpus A | `08_corpus_A.ipynb` | `data/processed/corpus_A_predictions.csv` |

## Résultats

Modèle final choisi sur la validation (critère : F1 macro) : **BERT fine-tuné**.

| Test (2 708 descriptions) | F1 macro | F1 micro | Exactement juste |
|---|---|---|---|
| **BERT fine-tuné** | **0,668** | **0,747** | **69,9 %** |
| Régression logistique + TF-IDF | 0,652 | 0,727 | 67,4 % |
| BiLSTM + Word2Vec | 0,618 | 0,712 | 66,5 % |

L'écart de F1 macro entre BERT et la régression logistique n'est pas significatif (bootstrap, intervalle à 95 % : −0,009 à +0,041).

**Corpus A** (non étiqueté) : 783 descriptions NVD sans CWE (surtout statut « Received »), mises de côté au 03.

## Rapport et présentation

- Rapport final : `reports/rapport_projet_nlp_cwe.pdf` (et `.docx`), 19 pages : collecte, exploration, nettoyage, prétraitement, représentations, modèles, résultats, erreurs, Corpus A, limites.
- Présentation orale : 15 diapositives avec notes de l'orateur.
- Le sens des 100 classes (nom officiel MITRE, explication, famille) est dans `03_data_cleaning.ipynb`, section 5 bis.

## Données produites

- `data/interim/*.csv` : colonne `labels` = CWE séparés par `|` (ex. `CWE-79|CWE-94`).
- `data/processed/*.csv` : en plus, `text_tfidf` (texte fortement prétraité, pour BoW / TF-IDF / Word2Vec…)
  et `text_bert` (nettoyage léger, pour les Transformers).

## Installation

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Exécuter les notebooks dans l'ordre (01 → 02 → 03 → 04 → 05a → 05b → 06a → 06b → 06c → 07 → 08 ; le 01 recharge le CSV existant sauf si `RUN_COLLECTION = True`, clé d'API facultative dans la variable `NVD_API_KEY`) depuis le dossier `notebooks/` ou la racine du projet.

Sans carte graphique, le notebook 05b prend plusieurs heures la première fois (BERT et ELMo), puis recharge les vecteurs
enregistrés dans `data/features/`. Il télécharge BERT (~440 Mo), SBERT (~90 Mo) et ELMo (374 Mo).

Le notebook **06c** (BERT fine-tuné) est prévu pour **Google Colab** (*Exécution → Modifier le type d'exécution → GPU T4*,
puis *Tout exécuter*, environ 20 minutes) : il récupère les données depuis GitHub et télécharge `bert_resultats.zip`,
à décompresser dans `data/models/` (le graphique va dans `reports/figures/`). Sur un PC sans carte graphique, compter plus de
2 h 30 par époque. Le **06b** (LSTM) a pris environ 12 heures sur le processeur de ce PC.
