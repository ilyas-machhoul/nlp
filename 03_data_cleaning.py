# %% [markdown]
# # 03 – Data Cleaning
#
# **Pipeline du projet :** 01 Collecte → 02 EDA → **03 Data Cleaning** → 04 Text Preprocessing →
# 05 Feature Engineering → 06 Entraînement → 07 Évaluation → 08 Inférence
#
# **Rôle de cette étape :** nettoyer les **enregistrements** (les lignes), sans toucher au contenu du texte.
# - labels manquants ;
# - enregistrements incohérents ;
# - normalisation des cibles (Rating, CWE, famille) ;
# - doublons ;
# - découpage train / val / test (fait ici pour que l'étape 04 compare ses pipelines sur **les mêmes données**).
#
# Le texte (`description`) sort de cette étape **tel qu'il est entré**. Sa transformation est l'objet du notebook 04.
#
# **Entrée :** `nvd_vulnerabilities_20000_clean.csv` · **Sorties :** `data/interim/cleaned.csv`, `train.csv`, `val.csv`, `test.csv`
# · **Code :** `src/cleaning.py`
#
# | Décision (issue de l'EDA) | Choix |
# |---|---|
# | Seuils de sévérité | Seuils CVSS officiels : 0 / 0,1–3,9 / 4–6,9 / 7–8,9 / 9–10 |
# | Informative | Gérée par règle (score = 0) : le classifieur apprend 4 classes |
# | Descriptions identiques à labels différents | Score = médiane du groupe, CWE = union |
# | Découpage | 70 / 15 / 15, stratifié sur le Rating |

# %%
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path("src").resolve()))
import cleaning as cl

warnings.filterwarnings("ignore")
pd.set_option("display.max_colwidth", 140)
sns.set_theme(style="whitegrid")
RANDOM_STATE = 42

CANDIDATES = [Path("data/nvd_vulnerabilities_20000_clean.csv"),
              Path.home() / "Downloads" / "nvd_vulnerabilities_20000_clean.csv"]
DATA_PATH = next((p for p in CANDIDATES if p.exists()), CANDIDATES[0])
OUT_DIR = Path("data/interim")
OUT_DIR.mkdir(parents=True, exist_ok=True)

funnel = []
def log_step(name, frame):
    funnel.append({"étape": name, "lignes": len(frame)})
    print(f"{name:50s} {len(frame):>7,} lignes")

# %% [markdown]
# ## 1. Chargement

# %%
raw = pd.read_csv(DATA_PATH, encoding="utf-8")
raw["published_date"] = pd.to_datetime(raw["published_date"], errors="coerce")
raw["last_modified"] = pd.to_datetime(raw["last_modified"], errors="coerce")
raw["cvss_version"] = raw["cvss_version"].map(lambda v: f"{v:.1f}" if pd.notna(v) else np.nan)
log_step("Dataset brut", raw)
raw.head(3)

# %% [markdown]
# ## 2. Labels manquants

# %%
lab = raw[["cvss_score", "severity", "cvss_version", "cwe_id"]].isna()
missing = pd.DataFrame({"manquants": lab.sum(), "%": (lab.mean() * 100).round(2)})
missing.loc["score ET CWE"] = [(lab["cvss_score"] & lab["cwe_id"]).sum(),
                               round((lab["cvss_score"] & lab["cwe_id"]).mean() * 100, 2)]
missing

# %%
by_status = pd.DataFrame({
    "lignes": raw["vuln_status"].value_counts(),
    "% sans score": raw.groupby("vuln_status")["cvss_score"].apply(lambda s: s.isna().mean() * 100).round(1),
    "% sans CWE": raw.groupby("vuln_status")["cwe_id"].apply(lambda s: s.isna().mean() * 100).round(1),
}).sort_values("lignes", ascending=False)
by_status

# %% [markdown]
# **Décisions :**
# - **CVE `Rejected`** → supprimés : 100 % sans label, et leur texte (« Rejected reason: … ») ne décrit pas une vulnérabilité.
# - **Lignes sans score ET sans CWE** → supprimées : aucune cible à apprendre.
# - **Lignes avec une seule des deux cibles** → **gardées** : une ligne sans score mais avec CWE sert à apprendre
#   le type. Des colonnes `has_score` / `has_cwe` indiqueront quelle cible est disponible.

# %%
df = raw[raw["vuln_status"] != "Rejected"].copy()
log_step("– CVE rejetés", df)

no_target = df["cvss_score"].isna() & df["cwe_id"].isna()
df = df[~no_target].copy()
log_step("– lignes sans aucune cible (ni score ni CWE)", df)

# %% [markdown]
# ## 3. Enregistrements incohérents

# %%
CVE_RE = re.compile(r"^CVE-\d{4}-\d{4,}$")
sev_from_score = df["cvss_score"].map(cl.score_to_rating)
checks = {
    "Identifiant CVE mal formé": (~df["cve_id"].str.match(CVE_RE)).sum(),
    "Identifiant CVE dupliqué": df["cve_id"].duplicated().sum(),
    "Score hors [0, 10]": ((df["cvss_score"] < 0) | (df["cvss_score"] > 10)).sum(),
    "Score présent mais sévérité absente (ou l'inverse)": (df["cvss_score"].isna() != df["severity"].isna()).sum(),
    "Score présent mais version CVSS absente": (df["cvss_score"].notna() & df["cvss_version"].isna()).sum(),
    "Sévérité incohérente avec le score": (df["severity"].notna()
                                           & (df["severity"].map(cl.SEVERITY_TO_RATING) != sev_from_score)).sum(),
    "Date de modification < date de publication": (df["last_modified"] < df["published_date"]).sum(),
    "Date invalide": (df["published_date"].isna() | df["last_modified"].isna()).sum(),
    "CWE non standard (NVD-CWE-noinfo / Other)": df["cwe_id"].fillna("").str.contains("NVD-CWE").sum(),
    "Description vide": (df["description"].fillna("").str.strip() == "").sum(),
    "Description de moins de 5 mots": (df["description"].str.split().str.len() < 5).sum(),
}
pd.Series(checks, name="nombre").to_frame()

# %%
print("Descriptions de moins de 5 mots :", df.loc[df["description"].str.split().str.len() < 5, "description"].tolist())

# %% [markdown]
# **Décisions :**
# - Les contrôles d'identifiants, de scores, de dates et de cohérence score ↔ sévérité sont **tous à 0** : rien à corriger.
# - `NVD-CWE-noinfo` → traité comme « pas de CWE » (fait au §4).
# - Descriptions de moins de 5 mots (« temporary redacted ») → supprimées : texte inexploitable.

# %%
df = df[df["description"].str.split().str.len() >= 5].copy()
log_step("– descriptions de moins de 5 mots", df)

# %% [markdown]
# ## 4. Normalisation des cibles
# - `rating` : recalculé à partir du score avec les seuils officiels (identique à `severity`, vérifié ci-dessus).
# - `cwe_list` : liste de CWE (multi-label), sans `NVD-CWE-noinfo`.
# - `vuln_family` : famille de vulnérabilité à partir des CWE (cible « type »).

# %%
df["rating"] = df["cvss_score"].map(cl.score_to_rating)
df["cwe_list"] = df["cwe_id"].map(cl.parse_cwe)
print("Lignes dont le CWE devient vide (NVD-CWE-noinfo seul) :",
      (df["cwe_id"].notna() & (df["cwe_list"].str.len() == 0)).sum())

# %% [markdown]
# ## 5. Doublons
# Deux niveaux :
# 1. **Même CVE** répété → 0 cas (vérifié au §3).
# 2. **Même description** sous plusieurs CVE (gabarits Adobe, Microsoft, IBM…).
#
# Pour comparer les descriptions, on utilise une **clé** qui ignore seulement les différences invisibles
# (entités HTML, Unicode, espaces, casse). Le texte lui-même n'est pas modifié.

# %%
df["dup_key"] = df["description"].map(cl.duplicate_key)
grp = df.groupby("dup_key")
sizes = grp.size()
dup_summary = {
    "Descriptions répétées (groupes)": (sizes > 1).sum(),
    "Lignes concernées": sizes[sizes > 1].sum(),
    "…dont doublons stricts (texte brut identique)": df["description"].duplicated(keep=False).sum(),
    "Groupes avec plusieurs ratings différents": (grp["rating"].nunique() > 1).sum(),
    "Groupes avec plusieurs scores différents": (grp["cvss_score"].nunique() > 1).sum(),
    "Groupes avec plusieurs CWE différents": (grp["cwe_id"].nunique() > 1).sum(),
}
pd.Series(dup_summary, name="nombre").to_frame()

# %%
top = sizes[sizes > 1].sort_values(ascending=False).head(8)
pd.DataFrame({"occurrences": top.values,
              "ratings": [", ".join(sorted(grp.get_group(k)["rating"].dropna().unique())) for k in top.index],
              "description": [grp.get_group(k)["description"].iloc[0][:110] + "…" for k in top.index]})

# %%
example = grp["rating"].nunique().sort_values(ascending=False).index[0]
print("Exemple de groupe avec des labels contradictoires :")
df.loc[df["dup_key"] == example, ["cve_id", "cvss_score", "rating", "cwe_id"]]

# %% [markdown]
# **Décision :** on **fusionne** chaque groupe en une seule ligne :
# score = **médiane**, rating recalculé, CWE = **union**, tous les CVE gardés dans `cve_ids`.
# Bonus : un même texte ne pourra plus se trouver à la fois dans le train et dans le test.

# %%
clean = cl.merge_duplicates(df)
log_step("– fusion des descriptions identiques", clean)
print("\nLe groupe d'exemple après fusion :")
clean.loc[clean["description"].map(cl.duplicate_key) == example,
          ["cve_id", "n_duplicates", "cvss_score", "rating", "cwe_list"]]

# %%
clean["rating_cls"] = clean["rating"].where(clean["rating"] != "Informative")
clean["has_score"] = clean["cvss_score"].notna()
clean["has_cwe"] = clean["n_cwe"] > 0
print("Informative (gérée par règle) :", (clean["rating"] == "Informative").sum())
print("Avec score :", clean["has_score"].sum(), "| avec CWE :", clean["has_cwe"].sum(),
      "| les deux :", (clean["has_score"] & clean["has_cwe"]).sum())

# %% [markdown]
# ## 6. Contrôles finaux

# %%
final_checks = {
    "Lignes sans aucune cible": (~clean["has_score"] & ~clean["has_cwe"]).sum(),
    "Descriptions en double": clean["description"].map(cl.duplicate_key).duplicated().sum(),
    "CVE en double (cve_ids)": clean["cve_ids"].str.split("|").explode().duplicated().sum(),
    "Rating incohérent avec le score": (clean["rating"].fillna("-")
                                        != clean["cvss_score"].map(cl.score_to_rating).fillna("-")).sum(),
    "CVE rejetés restants": (clean["vuln_status"] == "Rejected").sum(),
}
pd.Series(final_checks, name="nombre").to_frame()

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
before = raw["severity"].map(cl.SEVERITY_TO_RATING).value_counts().reindex(cl.RATING_ORDER).fillna(0)
after = clean["rating"].value_counts().reindex(cl.RATING_ORDER).fillna(0)
pd.DataFrame({"avant": before, "après": after}).plot.bar(ax=axes[0], rot=0, color=["#8c8c8c", "#4c9be8"])
axes[0].set_title("Rating avant / après nettoyage")
pd.DataFrame(funnel).set_index("étape")["lignes"].plot.barh(ax=axes[1], color="#f28c38")
axes[1].invert_yaxis(); axes[1].set_title("Lignes restantes à chaque étape")
for i, v in enumerate(pd.DataFrame(funnel)["lignes"]):
    axes[1].text(v, i, f" {v:,}", va="center")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 7. Découpage train / validation / test (70 / 15 / 15)
# Stratifié sur le Rating. Pour la stratification seulement : Informative (5 cas) est regroupée avec Low
# et les lignes sans score forment leur propre groupe.
#
# Le découpage est fait **ici** pour que le notebook 04 compare ses pipelines de prétraitement
# sur exactement les mêmes lignes.

# %%
strat = clean["rating"].replace({"Informative": "Low"}).fillna("Sans score")
train_idx, temp_idx = train_test_split(clean.index, test_size=0.30, stratify=strat, random_state=RANDOM_STATE)
val_idx, test_idx = train_test_split(temp_idx, test_size=0.50, stratify=strat.loc[temp_idx], random_state=RANDOM_STATE)
clean.loc[train_idx, "split"] = "train"
clean.loc[val_idx, "split"] = "val"
clean.loc[test_idx, "split"] = "test"

dist = (pd.crosstab(clean["rating"].fillna("Sans score"), clean["split"], normalize="columns") * 100) \
    .reindex(index=cl.RATING_ORDER + ["Sans score"], columns=["train", "val", "test"]).round(2)
print(clean["split"].value_counts().reindex(["train", "val", "test"]).to_string(), "\n")
dist

# %%
cves = {s: set(clean.loc[clean["split"] == s, "cve_ids"].str.split("|").explode()) for s in ["train", "val", "test"]}
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    print(f"CVE communs {a} ∩ {b} : {len(cves[a] & cves[b])}")

# %% [markdown]
# ## 8. Sauvegarde

# %%
COLUMNS = ["cve_id", "cve_ids", "n_duplicates", "description", "cvss_score", "rating", "rating_cls",
           "cvss_version", "cwe_list", "n_cwe", "vuln_family", "has_score", "has_cwe",
           "vuln_status", "published_date", "last_modified", "split"]
out = clean[COLUMNS].copy()
out["cwe_list"] = out["cwe_list"].str.join("|")
out.to_csv(OUT_DIR / "cleaned.csv", index=False)
for s in ["train", "val", "test"]:
    out[out["split"] == s].drop(columns="split").to_csv(OUT_DIR / f"{s}.csv", index=False)
    print(f"{OUT_DIR / f'{s}.csv'} : {(out['split'] == s).sum():,} lignes")
print(f"{OUT_DIR / 'cleaned.csv'} : {len(out):,} lignes")

# %% [markdown]
# ## Synthèse
#
# | Étape | Résultat |
# |---|---|
# | Labels manquants | 394 CVE rejetés et 529 lignes sans aucune cible supprimés ; lignes à cible partielle gardées |
# | Enregistrements incohérents | Aucun problème d'identifiant, de score, de date ou de cohérence score ↔ sévérité ; `NVD-CWE-noinfo` → pas de CWE ; 1 texte inexploitable retiré |
# | Cibles | Rating recalculé (seuils officiels), `rating_cls` à 4 classes, CWE en liste, famille de vulnérabilité |
# | Doublons | Descriptions identiques fusionnées (score médian, union des CWE) |
# | Découpage | 70/15/15 stratifié, aucun CVE commun entre les parties |
#
# Les chiffres exacts sont dans les cellules ci-dessus.
# **Suite :** notebook `04_text_preprocessing.ipynb`, qui transforme le texte et compare plusieurs pipelines.
