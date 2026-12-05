# NLP – Classification automatique des vulnérabilités

À partir de la description d'une vulnérabilité (NVD), prédire automatiquement son type, sa classification (CWE),
son score de sévérité, son niveau de risque (Rating) et récupérer son identifiant CVE.

## Pipeline

| # | Étape | Notebook |
|---|---|---|
| 01 | Collecte des données (NVD API, 20 000 CVE) | – |
| 02 | Exploration des données (EDA) | `02_eda.ipynb` |
| 03 | Nettoyage des données | `03_data_cleaning.ipynb` |
| 04 | Prétraitement du texte | `04_text_preprocessing.ipynb` |
| 05 | Feature engineering | à venir |
| 06 | Entraînement | à venir |
| 07 | Évaluation | à venir |
| 08 | Inférence | à venir |

## Installation

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Placer `nvd_vulnerabilities_20000_clean.csv` dans `data/` (ou dans le dossier Téléchargements),
puis exécuter les notebooks dans l'ordre. Le dossier `data/` n'est pas versionné : il est régénéré par les notebooks.
