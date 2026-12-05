# %% [markdown]
# # EDA – Base de vulnérabilités NVD (20 000 CVE)
#
# **Objectif du projet :** à partir de la description textuelle d'une vulnérabilité, prédire automatiquement
# son **type**, sa **classification (CWE)**, son **score de sévérité**, son **niveau de risque (Rating)** et
# récupérer son **identifiant CVE**.
#
# **Objectif de ce notebook :** comprendre le dataset avant toute modélisation.
#
# | # | Section |
# |---|---------|
# | 0 | Configuration et chargement |
# | 1 | Aperçu général |
# | 2 | Qualité des données (manquants, doublons, formats) |
# | 3 | Statut des vulnérabilités (`vuln_status`) |
# | 4 | Cibles : score CVSS et Rating – **vérification des seuils** |
# | 5 | Classification CWE et types de vulnérabilités |
# | 6 | Analyse des descriptions (texte) |
# | 7 | Relations entre variables |
# | 8 | Analyse temporelle |
# | 9 | Base exploitable pour la modélisation |
# | 10 | Synthèse et recommandations |

# %% [markdown]
# ## 0. Configuration et chargement

# %%
# Dépendances : pip install pandas numpy matplotlib seaborn scikit-learn
# Optionnel     : pip install wordcloud
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, ENGLISH_STOP_WORDS

warnings.filterwarnings("ignore")
pd.set_option("display.max_colwidth", 120)
pd.set_option("display.max_columns", 50)
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.figsize"] = (10, 5)
plt.rcParams["figure.dpi"] = 100

# Chemin du dataset : on cherche d'abord dans ./data, sinon dans Téléchargements
CANDIDATES = [
    Path("data/nvd_vulnerabilities_20000_clean.csv"),
    Path.home() / "Downloads" / "nvd_vulnerabilities_20000_clean.csv",
]
DATA_PATH = next((p for p in CANDIDATES if p.exists()), CANDIDATES[0])
print("Dataset :", DATA_PATH)

# Ordre logique des niveaux de sévérité (NVD) et correspondance avec nos 5 niveaux projet
SEVERITY_ORDER = ["NONE", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
SEVERITY_TO_RATING = {"NONE": "Informative", "LOW": "Low", "MEDIUM": "Medium",
                      "HIGH": "High", "CRITICAL": "Critical"}
RATING_ORDER = ["Informative", "Low", "Medium", "High", "Critical"]
RATING_COLORS = {"Informative": "#8c8c8c", "Low": "#4c9be8", "Medium": "#f2c14e",
                 "High": "#f28c38", "Critical": "#d64541"}

# %%
df = pd.read_csv(DATA_PATH, encoding="utf-8")
df["published_date"] = pd.to_datetime(df["published_date"], errors="coerce")
df["last_modified"] = pd.to_datetime(df["last_modified"], errors="coerce")
df["cvss_version"] = df["cvss_version"].astype("string")
print(f"{df.shape[0]:,} lignes × {df.shape[1]} colonnes")

# %% [markdown]
# ## 1. Aperçu général

# %%
df.head()

# %%
df.info(memory_usage="deep")

# %%
# Description rapide de chaque colonne
overview = pd.DataFrame({
    "type": df.dtypes.astype(str),
    "non_nuls": df.notna().sum(),
    "nuls": df.isna().sum(),
    "% nuls": (df.isna().mean() * 100).round(2),
    "valeurs_uniques": df.nunique(),
    "exemple": df.iloc[0],
})
overview

# %%
df.describe(include="all").T

# %% [markdown]
# ## 2. Qualité des données
# ### 2.1 Valeurs manquantes

# %%
missing = df.isna().sum().sort_values(ascending=False)
missing = missing[missing > 0]
ax = missing.plot.barh(color="#d64541")
ax.set_title("Valeurs manquantes par colonne")
ax.set_xlabel("Nombre de lignes")
for i, v in enumerate(missing.values):
    ax.text(v, i, f" {v} ({v / len(df):.1%})", va="center")
plt.tight_layout(); plt.show()

# %%
# Les manquants de score / sévérité / version arrivent-ils ensemble ?
m = df[["cvss_score", "severity", "cvss_version", "cwe_id"]].isna()
print("Lignes sans score :", m["cvss_score"].sum())
print("…dont sans severity aussi :", (m["cvss_score"] & m["severity"]).sum())
print("…dont sans cvss_version aussi :", (m["cvss_score"] & m["cvss_version"]).sum())
print("Lignes sans CWE :", m["cwe_id"].sum())
print("Lignes sans score ET sans CWE :", (m["cvss_score"] & m["cwe_id"]).sum())

# %% [markdown]
# ### 2.2 Identifiants CVE (format et doublons)

# %%
CVE_RE = re.compile(r"^CVE-\d{4}-\d{4,}$")
valid_cve = df["cve_id"].astype(str).str.match(CVE_RE)
print("CVE au format valide :", valid_cve.sum(), "/", len(df))
print("CVE mal formés :", (~valid_cve).sum())
print("CVE dupliqués :", df["cve_id"].duplicated().sum())

df["cve_year"] = df["cve_id"].str.slice(4, 8).astype(int)
df["cve_year"].value_counts().sort_index().plot.bar(color="#4c9be8", title="Année contenue dans l'identifiant CVE")
plt.yscale("log"); plt.ylabel("Nombre (échelle log)"); plt.tight_layout(); plt.show()

# %% [markdown]
# ### 2.3 Descriptions dupliquées
# Deux CVE différents peuvent avoir **exactement** le même texte (gabarits d'éditeurs, CVE rejetés…).
# C'est important : si deux textes identiques ont des scores différents, le modèle ne pourra pas les distinguer.

# %%
dup_mask = df["description"].duplicated(keep=False)
print("Lignes dont la description apparaît plusieurs fois :", dup_mask.sum())
print("Groupes de descriptions identiques :", df.loc[dup_mask, "description"].nunique())

top_dups = (df.loc[dup_mask, "description"].value_counts().head(10)
            .rename_axis("description").reset_index(name="occurrences"))
top_dups["description"] = top_dups["description"].str.slice(0, 110) + "…"
top_dups

# %%
# Doublons de texte avec des labels contradictoires (parmi les lignes notées)
scored = df.dropna(subset=["cvss_score"])
conflicts = scored.groupby("description").agg(n=("cve_id", "size"),
                                              n_severity=("severity", "nunique"),
                                              n_score=("cvss_score", "nunique"),
                                              n_cwe=("cwe_id", "nunique"))
conflicts = conflicts[conflicts["n"] > 1]
print("Groupes de textes dupliqués (notés) :", len(conflicts))
print("…avec plusieurs sévérités différentes :", (conflicts["n_severity"] > 1).sum())
print("…avec plusieurs scores différents     :", (conflicts["n_score"] > 1).sum())
print("…avec plusieurs CWE différents        :", (conflicts["n_cwe"] > 1).sum())

ex = conflicts[conflicts["n_severity"] > 1].sort_values("n", ascending=False).head(3).index
scored[scored["description"].isin(ex)][["cve_id", "cvss_score", "severity", "cvss_version", "cwe_id", "description"]] \
    .sort_values("description").head(12)

# %% [markdown]
# ### 2.4 Cohérence des valeurs numériques et des dates

# %%
print("Score min / max :", df["cvss_score"].min(), "/", df["cvss_score"].max())
print("Scores hors [0, 10] :", ((df["cvss_score"] < 0) | (df["cvss_score"] > 10)).sum())
print("Dates de publication invalides :", df["published_date"].isna().sum())
print("Dates de modification invalides :", df["last_modified"].isna().sum())
print("Modification antérieure à la publication :", (df["last_modified"] < df["published_date"]).sum())
print("Période de publication :", df["published_date"].min(), "→", df["published_date"].max())

# %% [markdown]
# ## 3. Statut des vulnérabilités (`vuln_status`)
# Le statut NVD indique où en est l'analyse. Les CVE **Rejected** ne sont pas de vraies vulnérabilités.

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
status_counts = df["vuln_status"].value_counts()
status_counts.plot.barh(ax=axes[0], color="#4c9be8")
axes[0].set_title("Répartition des statuts"); axes[0].invert_yaxis()
for i, v in enumerate(status_counts.values):
    axes[0].text(v, i, f" {v}", va="center")

status_x = pd.DataFrame({
    "% sans score": df.groupby("vuln_status")["cvss_score"].apply(lambda s: s.isna().mean() * 100),
    "% sans CWE": df.groupby("vuln_status")["cwe_id"].apply(lambda s: s.isna().mean() * 100),
}).loc[status_counts.index]
status_x.plot.barh(ax=axes[1], color=["#d64541", "#f2c14e"])
axes[1].set_title("Part des manquants selon le statut (%)"); axes[1].invert_yaxis()
plt.tight_layout(); plt.show()
status_x.round(1)

# %%
print("Exemples de descriptions 'Rejected' :")
df.loc[df["vuln_status"] == "Rejected", "description"].str.slice(0, 100).value_counts().head(5)

# %% [markdown]
# ## 4. Cibles : score CVSS et Rating
# ### 4.1 Distribution du score

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.histplot(df["cvss_score"].dropna(), bins=np.arange(0, 10.6, 0.5), ax=axes[0], color="#4c9be8")
axes[0].set_title("Distribution du score CVSS")
for t in [4, 7, 9]:
    axes[0].axvline(t, ls="--", c="grey", lw=1)
df["cvss_score"].round(1).value_counts().sort_values(ascending=False).head(15).sort_index() \
    .plot.bar(ax=axes[1], color="#f28c38", title="15 scores les plus fréquents")
plt.tight_layout(); plt.show()
df["cvss_score"].describe().round(2)

# %% [markdown]
# ### 4.2 Distribution du Rating (sévérité) et déséquilibre des classes

# %%
df["rating"] = df["severity"].map(SEVERITY_TO_RATING)
rating_counts = df["rating"].value_counts().reindex(RATING_ORDER).fillna(0).astype(int)

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(rating_counts.index, rating_counts.values, color=[RATING_COLORS[r] for r in rating_counts.index])
for b, v in zip(bars, rating_counts.values):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v}\n({v / rating_counts.sum():.1%})", ha="center", va="bottom")
ax.set_title("Répartition des Ratings (lignes notées)"); ax.set_ylabel("Nombre")
plt.tight_layout(); plt.show()

print("Ratio classe majoritaire / minoritaire :",
      round(rating_counts.max() / max(rating_counts[rating_counts > 0].min(), 1), 1))

# %% [markdown]
# ### 4.3 Vérification des seuils score ↔ Rating
# Hypothèse de départ du projet : Informative 0–2, Low 2–4, Medium 4–6, High 6–8, Critical 8–10.
# On regarde les bornes **réellement observées** dans les données.

# %%
thresholds = (df.dropna(subset=["cvss_score"])
              .groupby("severity")["cvss_score"]
              .agg(["count", "min", "max", "mean", "median"])
              .reindex(SEVERITY_ORDER))
thresholds["rating_projet"] = thresholds.index.map(SEVERITY_TO_RATING)
thresholds.round(2)

# %%
plt.figure(figsize=(10, 5))
sns.stripplot(data=df.dropna(subset=["cvss_score"]), x="cvss_score", y="rating", order=RATING_ORDER,
              hue="rating", palette=RATING_COLORS, size=2.5, alpha=0.4, jitter=0.3, legend=False)
for t in [0.1, 4, 7, 9]:
    plt.axvline(t, ls="--", c="black", lw=1)
plt.title("Score vs Rating – lignes pointillées = seuils CVSS officiels (0.1 / 4.0 / 7.0 / 9.0)")
plt.tight_layout(); plt.show()

# %%
def rating_cvss(score):
    """Seuils CVSS v3/v4 officiels (ceux du NVD)."""
    if pd.isna(score): return np.nan
    if score == 0: return "Informative"
    if score < 4: return "Low"
    if score < 7: return "Medium"
    if score < 9: return "High"
    return "Critical"

def rating_hypothese(score):
    """Seuils supposés au départ du projet (pas de 2 points)."""
    if pd.isna(score): return np.nan
    for borne, label in [(2, "Informative"), (4, "Low"), (6, "Medium"), (8, "High")]:
        if score < borne: return label
    return "Critical"

s = df.dropna(subset=["cvss_score"])
acc_cvss = (s["cvss_score"].map(rating_cvss) == s["rating"]).mean()
acc_hyp = (s["cvss_score"].map(rating_hypothese) == s["rating"]).mean()
print(f"Accord avec les seuils CVSS officiels : {acc_cvss:.2%}")
print(f"Accord avec les seuils supposés (0-2-4-6-8-10) : {acc_hyp:.2%}")
pd.crosstab(s["cvss_score"].map(rating_hypothese).rename("seuils supposés"),
            s["rating"].rename("rating réel")).reindex(index=RATING_ORDER, columns=RATING_ORDER).fillna(0).astype(int)

# %% [markdown]
# ### 4.4 Version CVSS
# Le dataset mélange CVSS 3.0, 3.1 et 4.0. Les échelles de sévérité sont les mêmes,
# mais le calcul du score diffère : à garder en tête pour la régression du score.

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
df["cvss_version"].value_counts(dropna=False).plot.bar(ax=axes[0], color="#4c9be8", title="Version CVSS")
sns.boxplot(data=df.dropna(subset=["cvss_score"]), x="cvss_version", y="cvss_score", ax=axes[1],
            order=sorted(df["cvss_version"].dropna().unique()))
axes[1].set_title("Score par version CVSS")
plt.tight_layout(); plt.show()
pd.crosstab(df["cvss_version"], df["rating"], normalize="index").reindex(columns=RATING_ORDER).mul(100).round(1)

# %% [markdown]
# ## 5. Classification CWE et types de vulnérabilités
# `cwe_id` peut contenir **plusieurs** CWE séparés par `|` → problème **multi-label**.

# %%
df["cwe_list"] = df["cwe_id"].fillna("").apply(lambda x: [c for c in x.split("|") if c])
df["n_cwe"] = df["cwe_list"].str.len()
print(df["n_cwe"].value_counts().sort_index().rename("nb de CWE par CVE"))

cwe_exploded = df.explode("cwe_list").dropna(subset=["cwe_list"])
cwe_counts = cwe_exploded["cwe_list"].value_counts()
print("\nCWE distincts :", cwe_counts.size)
print("Valeurs non standard :", [c for c in cwe_counts.index if not re.match(r"^CWE-\d+$", c)])

# %%
CWE_NAMES = {
    "CWE-79": "Cross-site Scripting (XSS)", "CWE-862": "Missing Authorization", "CWE-416": "Use After Free",
    "CWE-863": "Incorrect Authorization", "CWE-22": "Path Traversal", "CWE-639": "IDOR (user-controlled key)",
    "CWE-284": "Improper Access Control", "CWE-89": "SQL Injection", "CWE-918": "SSRF",
    "CWE-122": "Heap-based Buffer Overflow", "CWE-200": "Information Exposure", "CWE-125": "Out-of-bounds Read",
    "CWE-787": "Out-of-bounds Write", "CWE-306": "Missing Authentication", "CWE-78": "OS Command Injection",
    "CWE-770": "Resource Allocation w/o Limits", "CWE-502": "Deserialization of Untrusted Data",
    "CWE-287": "Improper Authentication", "CWE-352": "CSRF", "CWE-20": "Improper Input Validation",
    "CWE-269": "Improper Privilege Management", "CWE-476": "NULL Pointer Dereference",
    "CWE-400": "Uncontrolled Resource Consumption", "CWE-94": "Code Injection",
    "CWE-121": "Stack-based Buffer Overflow", "CWE-190": "Integer Overflow", "CWE-434": "Unrestricted File Upload",
    "CWE-601": "Open Redirect", "CWE-362": "Race Condition", "CWE-295": "Improper Certificate Validation",
    "CWE-798": "Hard-coded Credentials", "CWE-120": "Classic Buffer Overflow", "CWE-119": "Memory Buffer Errors",
    "CWE-77": "Command Injection", "CWE-611": "XXE", "CWE-1321": "Prototype Pollution",
    "CWE-532": "Sensitive Info in Log", "CWE-312": "Cleartext Storage", "CWE-319": "Cleartext Transmission",
    "CWE-327": "Broken Crypto Algorithm", "CWE-401": "Memory Leak", "CWE-415": "Double Free",
    "CWE-617": "Reachable Assertion", "CWE-835": "Infinite Loop", "CWE-1333": "ReDoS",
    "CWE-285": "Improper Authorization", "CWE-732": "Incorrect Permission Assignment", "CWE-74": "Injection",
    "CWE-88": "Argument Injection", "CWE-59": "Link Following", "CWE-345": "Insufficient Data Authenticity",
    "CWE-347": "Improper Signature Verification", "CWE-290": "Auth Bypass by Spoofing",
    "CWE-913": "Dynamic Code Resources Control", "CWE-915": "Mass Assignment", "CWE-1188": "Insecure Default",
    "CWE-668": "Exposure to Wrong Sphere", "CWE-276": "Incorrect Default Permissions",
    "CWE-427": "Uncontrolled Search Path", "CWE-426": "Untrusted Search Path", "CWE-117": "Log Injection",
    "CWE-80": "Basic XSS", "CWE-1236": "CSV Injection", "CWE-613": "Insufficient Session Expiration",
    "CWE-384": "Session Fixation", "CWE-307": "Brute Force", "CWE-521": "Weak Password Requirements",
    "CWE-330": "Insufficient Randomness", "CWE-916": "Weak Password Hash", "CWE-203": "Observable Discrepancy",
    "CWE-209": "Error Message Info Exposure", "CWE-1021": "Clickjacking", "CWE-829": "Untrusted Functionality Inclusion",
    "CWE-98": "PHP File Inclusion", "CWE-73": "External Control of File Name", "CWE-191": "Integer Underflow",
    "CWE-674": "Uncontrolled Recursion", "CWE-704": "Type Confusion", "CWE-843": "Type Confusion (access)",
    "CWE-693": "Protection Mechanism Failure", "CWE-451": "UI Misrepresentation", "CWE-346": "Origin Validation Error",
    "CWE-522": "Insufficiently Protected Credentials", "CWE-248": "Uncaught Exception", "CWE-441": "Confused Deputy (proxy)",
    "CWE-822": "Untrusted Pointer Dereference", "CWE-126": "Buffer Over-read", "CWE-754": "Unchecked Unusual Condition",
    "CWE-116": "Improper Output Encoding", "CWE-93": "CRLF Injection", "CWE-184": "Incomplete Denylist",
    "CWE-470": "Unsafe Reflection",
    "CWE-noinfo": "No info", "NVD-CWE-noinfo": "No info (NVD)", "NVD-CWE-Other": "Other (NVD)",
}
top_cwe = cwe_counts.head(25).rename_axis("cwe").reset_index(name="count")
top_cwe["nom"] = top_cwe["cwe"].map(CWE_NAMES).fillna("?")
top_cwe["label"] = top_cwe["cwe"] + " – " + top_cwe["nom"]

plt.figure(figsize=(10, 8))
sns.barplot(data=top_cwe, y="label", x="count", color="#4c9be8")
plt.title("Top 25 CWE (une CVE peut compter plusieurs fois)"); plt.xlabel("Occurrences"); plt.ylabel("")
plt.tight_layout(); plt.show()

# %%
# Longue traîne : combien de CWE faut-il pour couvrir X % des occurrences ?
cum = cwe_counts.cumsum() / cwe_counts.sum()
for p in [0.5, 0.8, 0.9, 0.95]:
    print(f"{p:.0%} des occurrences couvertes par les {int((cum < p).sum()) + 1} premiers CWE")
print("CWE avec moins de 10 occurrences :", (cwe_counts < 10).sum(), "/", cwe_counts.size)
print("CWE vus une seule fois :", (cwe_counts == 1).sum())

plt.plot(np.arange(1, len(cum) + 1), cum.values, color="#d64541")
plt.xscale("log"); plt.xlabel("Nombre de CWE (rang, log)"); plt.ylabel("Couverture cumulée")
plt.title("Courbe de couverture des CWE (longue traîne)"); plt.tight_layout(); plt.show()

# %% [markdown]
# ### 5.1 Regroupement en grandes familles (« type de vulnérabilité »)
# ~450 CWE c'est trop pour un classifieur. On propose un regroupement en familles lisibles.
# **Ce mapping est une première proposition, à valider ensemble.**

# %%
FAMILIES = {
    "XSS": ["CWE-79", "CWE-80", "CWE-83", "CWE-87"],
    "Injection SQL": ["CWE-89", "CWE-564"],
    "Injection de commande / code": ["CWE-77", "CWE-78", "CWE-94", "CWE-95", "CWE-88", "CWE-74", "CWE-917",
                                     "CWE-1336", "CWE-98", "CWE-1236", "CWE-117", "CWE-113", "CWE-91", "CWE-943",
                                     "CWE-93", "CWE-116", "CWE-470", "CWE-1321", "CWE-829"],
    "Contrôle d'accès / autorisation": ["CWE-862", "CWE-863", "CWE-639", "CWE-284", "CWE-285", "CWE-269",
                                        "CWE-732", "CWE-276", "CWE-266", "CWE-250", "CWE-915", "CWE-913"],
    "Authentification / session": ["CWE-287", "CWE-306", "CWE-290", "CWE-307", "CWE-798", "CWE-521",
                                   "CWE-613", "CWE-384", "CWE-640", "CWE-288", "CWE-1390", "CWE-294", "CWE-620",
                                   "CWE-522"],
    "Corruption mémoire": ["CWE-416", "CWE-122", "CWE-125", "CWE-787", "CWE-121", "CWE-120", "CWE-119",
                           "CWE-190", "CWE-191", "CWE-415", "CWE-476", "CWE-401", "CWE-704", "CWE-843",
                           "CWE-131", "CWE-129", "CWE-680", "CWE-457", "CWE-908", "CWE-824", "CWE-193", "CWE-786",
                           "CWE-822", "CWE-126", "CWE-127", "CWE-124", "CWE-123"],
    "Path traversal / fichiers": ["CWE-22", "CWE-23", "CWE-36", "CWE-59", "CWE-73", "CWE-434", "CWE-427",
                                  "CWE-426", "CWE-61", "CWE-552"],
    "SSRF / redirection": ["CWE-918", "CWE-601", "CWE-441"],
    "Fuite d'information": ["CWE-200", "CWE-532", "CWE-312", "CWE-319", "CWE-209", "CWE-203", "CWE-668",
                            "CWE-359", "CWE-497", "CWE-538", "CWE-201", "CWE-215"],
    "Déni de service / ressources": ["CWE-400", "CWE-770", "CWE-835", "CWE-674", "CWE-1333", "CWE-617",
                                     "CWE-404", "CWE-772", "CWE-789", "CWE-407", "CWE-834", "CWE-248", "CWE-754"],
    "Désérialisation / XXE": ["CWE-502", "CWE-611", "CWE-776"],
    "CSRF / origine / UI": ["CWE-352", "CWE-1021", "CWE-346", "CWE-451"],
    "Cryptographie / certificats": ["CWE-295", "CWE-327", "CWE-326", "CWE-330", "CWE-338", "CWE-916",
                                    "CWE-347", "CWE-345", "CWE-354", "CWE-328", "CWE-321", "CWE-311", "CWE-297"],
    "Validation d'entrée (générique)": ["CWE-20", "CWE-1287", "CWE-1284", "CWE-184", "CWE-693"],
    "Concurrence": ["CWE-362", "CWE-367", "CWE-364", "CWE-366"],
}
CWE_TO_FAMILY = {c: fam for fam, cwes in FAMILIES.items() for c in cwes}

def family_of(cwes):
    if not cwes:
        return "Inconnu (pas de CWE)"
    for c in cwes:                     # on prend la première famille connue
        if c in CWE_TO_FAMILY:
            return CWE_TO_FAMILY[c]
    return "Autre"

df["vuln_family"] = df["cwe_list"].apply(family_of)
fam_counts = df["vuln_family"].value_counts()
plt.figure(figsize=(10, 7))
fam_counts.plot.barh(color="#4c9be8").invert_yaxis()
for i, v in enumerate(fam_counts.values):
    plt.text(v, i, f" {v} ({v / len(df):.1%})", va="center")
plt.title("Répartition par famille de vulnérabilité"); plt.tight_layout(); plt.show()

print("CWE non couverts par le mapping (les plus fréquents) :")
other_cwes = df.loc[df["vuln_family"] == "Autre", "cwe_list"].explode().value_counts().head(15)
other_cwes.rename(lambda c: f"{c} – {CWE_NAMES.get(c, '?')}")

# %% [markdown]
# ### 5.2 Sévérité par type de vulnérabilité

# %%
fam_sev = pd.crosstab(df["vuln_family"], df["rating"], normalize="index").reindex(columns=RATING_ORDER).fillna(0)
fam_order = df.groupby("vuln_family")["cvss_score"].mean().sort_values(ascending=False).index
fam_sev = fam_sev.reindex(fam_order).dropna(how="all").drop(index="Inconnu (pas de CWE)", errors="ignore")

fig, axes = plt.subplots(1, 2, figsize=(17, 7), gridspec_kw={"width_ratios": [3, 2]})
fam_sev.mul(100).plot.barh(stacked=True, ax=axes[0], color=[RATING_COLORS[r] for r in RATING_ORDER])
axes[0].invert_yaxis(); axes[0].set_xlabel("%"); axes[0].set_title("Répartition des Ratings par famille")
axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=5, fontsize=9, frameon=False)
order = fam_sev.index
sns.boxplot(data=df[df["vuln_family"].isin(order)], y="vuln_family", x="cvss_score", order=order, ax=axes[1],
            color="#f2c14e", fliersize=1)
axes[1].set_ylabel(""); axes[1].set_yticklabels([]); axes[1].set_title("Score CVSS par famille")
plt.tight_layout(); plt.show()

# %%
top15 = cwe_counts.head(15).index
heat = pd.crosstab(cwe_exploded["cwe_list"], cwe_exploded["severity"].map(SEVERITY_TO_RATING), normalize="index") \
    .reindex(index=top15, columns=RATING_ORDER).fillna(0)
heat.index = [f"{c} – {CWE_NAMES.get(c, '?')}" for c in heat.index]
plt.figure(figsize=(10, 7))
sns.heatmap(heat * 100, annot=True, fmt=".0f", cmap="Reds", cbar_kws={"label": "%"})
plt.title("Rating (%) pour les 15 CWE les plus fréquents"); plt.ylabel(""); plt.xlabel("")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 6. Analyse des descriptions (texte)
# ### 6.1 Longueur des descriptions

# %%
df["n_chars"] = df["description"].str.len()
df["n_words"] = df["description"].str.split().str.len()
df["n_sentences"] = df["description"].str.count(r"[.!?](\s|$)").clip(lower=1)
# Estimation grossière : ~1,3 token sous-mot par mot pour un tokenizer type BERT
df["n_tokens_est"] = (df["n_words"] * 1.3).round().astype(int)

df[["n_chars", "n_words", "n_sentences", "n_tokens_est"]].describe(percentiles=[.25, .5, .75, .9, .95, .99]).round(1)

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.histplot(df["n_words"], bins=80, ax=axes[0], color="#4c9be8")
axes[0].axvline(df["n_words"].median(), c="red", ls="--", label=f"médiane = {df['n_words'].median():.0f}")
axes[0].set_title("Nombre de mots par description"); axes[0].legend()
sns.histplot(df["n_tokens_est"], bins=80, ax=axes[1], color="#f28c38", log_scale=(False, True))
axes[1].axvline(512, c="red", ls="--", label="limite 512 tokens (BERT)")
axes[1].set_title("Tokens estimés (échelle log)"); axes[1].legend()
plt.tight_layout(); plt.show()

for lim in [128, 256, 512]:
    print(f"Descriptions > {lim} tokens estimés : {(df['n_tokens_est'] > lim).mean():.2%}")

# %%
# (Optionnel) Comptage exact avec un vrai tokenizer – nécessite `pip install transformers` + téléchargement
USE_HF_TOKENIZER = False
if USE_HF_TOKENIZER:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    df["n_tokens"] = [len(t) for t in tok(df["description"].tolist(), add_special_tokens=True)["input_ids"]]
    print(df["n_tokens"].describe(percentiles=[.5, .9, .95, .99]))
    print("> 512 tokens :", (df["n_tokens"] > 512).mean())

# %% [markdown]
# ### 6.2 Bruit et éléments particuliers dans le texte

# %%
PATTERNS = {
    "URL": r"https?://\S+",
    "Balise HTML": r"<\/?[a-zA-Z][^>]*>",
    "Saut de ligne": r"\n",
    "Mention d'un CVE": r"CVE-\d{4}-\d{4,}",
    "Mention d'un CWE": r"CWE-\d+",
    "Numéro de version": r"\b\d+\.\d+(\.\d+)*\b",
    "Chemin de fichier": r"(\w+/)+\w+\.\w+",
    "Code inline (`...`)": r"`[^`]+`",
    "Caractères non ASCII": r"[^\x00-\x7F]",
    "Rejected reason": r"^Rejected reason",
}
noise = pd.DataFrame({name: df["description"].str.contains(p, regex=True) for name, p in PATTERNS.items()})
noise_summary = pd.DataFrame({"nb": noise.sum(), "%": (noise.mean() * 100).round(2)}).sort_values("nb", ascending=False)
noise_summary

# %%
# CVE mentionnés dans le texte : est-ce le même que cve_id ? (utile pour l'extraction automatique du CVE)
mentions = df["description"].str.findall(r"CVE-\d{4}-\d{4,}")
has_m = mentions.str.len() > 0
same = [cid in m for cid, m in zip(df.loc[has_m, "cve_id"], mentions[has_m])]
print("Descriptions mentionnant un CVE :", has_m.sum())
print("…dont leur propre CVE :", sum(same), "| …dont un autre CVE :", has_m.sum() - sum(same))

# %%
# Langue : part de caractères alphabétiques ASCII (indicateur simple pour repérer un texte non anglais)
ascii_ratio = df["description"].apply(lambda t: sum(c.isascii() for c in t) / max(len(t), 1))
print("Descriptions avec < 95 % de caractères ASCII :", (ascii_ratio < 0.95).sum())
df.loc[ascii_ratio < 0.95, "description"].str.slice(0, 120).head(5)

# %% [markdown]
# ### 6.3 Gabarits d'écriture (débuts de phrases)
# Beaucoup de CNA (Linux kernel, Oracle, WordPress/Patchstack, VulDB…) utilisent des formulations types.

# %%
starts = df["description"].str.split().str[:4].str.join(" ")
starts.value_counts().head(20).to_frame("occurrences")

# %% [markdown]
# ### 6.4 Vocabulaire : mots et bigrammes fréquents

# %%
CUSTOM_STOP = list(ENGLISH_STOP_WORDS.union({"vulnerability", "vulnerabilities", "allows", "allow", "version",
                                              "versions", "prior", "issue", "fixed", "affected", "affects", "via",
                                              "attacker", "attackers", "user", "users", "use", "used", "does"}))
texts = df.loc[df["vuln_status"] != "Rejected", "description"]

def top_ngrams(corpus, ngram=(1, 1), n=25, stop=CUSTOM_STOP):
    cv = CountVectorizer(ngram_range=ngram, stop_words=stop, min_df=5, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9_\-]+\b")
    X = cv.fit_transform(corpus)
    freqs = np.asarray(X.sum(axis=0)).ravel()
    vocab = np.array(cv.get_feature_names_out())
    idx = freqs.argsort()[::-1][:n]
    return pd.Series(freqs[idx], index=vocab[idx]), len(vocab)

uni, vocab_size = top_ngrams(texts, (1, 1))
bi, _ = top_ngrams(texts, (2, 2))
print("Taille du vocabulaire (min_df=5) :", vocab_size)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
uni.sort_values().plot.barh(ax=axes[0], color="#4c9be8", title="Top 25 mots")
bi.sort_values().plot.barh(ax=axes[1], color="#f28c38", title="Top 25 bigrammes")
plt.tight_layout(); plt.show()

# %%
try:
    from wordcloud import WordCloud
    wc = WordCloud(width=1200, height=500, background_color="white", stopwords=set(CUSTOM_STOP),
                   max_words=150, colormap="viridis").generate(" ".join(texts.sample(5000, random_state=0)))
    plt.figure(figsize=(14, 6)); plt.imshow(wc); plt.axis("off"); plt.title("Nuage de mots"); plt.show()
except ImportError:
    print("wordcloud non installé (pip install wordcloud) – cellule ignorée.")

# %% [markdown]
# ### 6.5 Termes discriminants par Rating et par famille (TF-IDF)
# Si chaque classe a un vocabulaire caractéristique, c'est bon signe pour la classification.

# %%
lab = df[(df["vuln_status"] != "Rejected") & df["rating"].notna()].copy()
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_df=0.5, stop_words=CUSTOM_STOP, sublinear_tf=True,
                        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9_\-]+\b")
X = tfidf.fit_transform(lab["description"])
terms = np.array(tfidf.get_feature_names_out())
global_mean = np.asarray(X.mean(axis=0)).ravel()

def distinctive_terms(labels, classes, n=12):
    out = {}
    for c in classes:
        mask = (labels == c).values
        if mask.sum() == 0:
            continue
        diff = np.asarray(X[mask].mean(axis=0)).ravel() - global_mean
        out[f"{c} (n={mask.sum()})"] = terms[diff.argsort()[::-1][:n]]
    return pd.DataFrame(out)

distinctive_terms(lab["rating"], RATING_ORDER)

# %%
fams = [f for f in fam_counts.index if f not in ("Autre", "Inconnu (pas de CWE)")][:10]
distinctive_terms(lab["vuln_family"], fams, n=10).T

# %% [markdown]
# ## 7. Relations entre variables

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.boxplot(data=lab, x="rating", y="n_words", order=[r for r in RATING_ORDER if r in lab["rating"].unique()],
            palette=RATING_COLORS, ax=axes[0], fliersize=1)
axes[0].set_yscale("log"); axes[0].set_title("Longueur de la description selon le Rating")
sns.scatterplot(data=lab.sample(min(4000, len(lab)), random_state=0), x="n_words", y="cvss_score",
                alpha=0.25, s=10, ax=axes[1])
axes[1].set_xscale("log"); axes[1].set_title("Score vs nombre de mots")
plt.tight_layout(); plt.show()

num = lab[["cvss_score", "n_chars", "n_words", "n_sentences", "n_cwe"]]
print("Corrélation de Spearman avec le score :")
num.corr(method="spearman")["cvss_score"].drop("cvss_score").round(3)

# %%
# Statut × Rating
pd.crosstab(lab["vuln_status"], lab["rating"], normalize="index").reindex(columns=RATING_ORDER).mul(100).round(1)

# %% [markdown]
# ## 8. Analyse temporelle

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
daily = df.set_index("published_date").resample("D")["cve_id"].count()
daily.plot(ax=axes[0], color="#4c9be8", title="CVE publiés par jour")
axes[0].axhline(daily.mean(), ls="--", c="red", lw=1)
weekly_sev = (df.dropna(subset=["rating"]).set_index("published_date")
              .groupby([pd.Grouper(freq="W"), "rating"]).size().unstack().reindex(columns=RATING_ORDER).fillna(0))
weekly_sev.div(weekly_sev.sum(axis=1), axis=0).mul(100).plot.area(ax=axes[1], color=[RATING_COLORS[r] for r in RATING_ORDER])
axes[1].set_title("Part des Ratings par semaine (%)"); axes[1].legend(fontsize=8, loc="lower left")
plt.tight_layout(); plt.show()

df["days_to_update"] = (df["last_modified"] - df["published_date"]).dt.total_seconds() / 86400
print("Délai publication → dernière modification (jours) :")
df["days_to_update"].describe().round(2)

# %% [markdown]
# ## 9. Base exploitable pour la modélisation
# On retire ce qui ne peut pas servir à l'apprentissage supervisé et on regarde ce qui reste par cible.

# %%
steps = [("Dataset brut", df)]
d = df[df["vuln_status"] != "Rejected"]; steps.append(("– CVE rejetés", d))
d_sev = d.dropna(subset=["cvss_score"]); steps.append(("– sans score / Rating", d_sev))
d_sev_dedup = d_sev.drop_duplicates(subset=["description", "cvss_score", "severity"])
steps.append(("– doublons exacts (texte + label)", d_sev_dedup))
funnel = pd.DataFrame({"étape": [s[0] for s in steps], "lignes": [len(s[1]) for s in steps]})
funnel["% du brut"] = (funnel["lignes"] / len(df) * 100).round(1)
print("Base pour Score / Rating :"); display(funnel)

d_cwe = d[d["n_cwe"] > 0]
print(f"\nBase pour CWE / type : {len(d_cwe):,} lignes ({len(d_cwe) / len(df):.1%})")
print(f"  dont multi-CWE : {(d_cwe['n_cwe'] > 1).sum():,}")
print(f"Base avec TOUTES les cibles : {len(d_sev_dedup[d_sev_dedup['n_cwe'] > 0]):,} lignes")

print("\nRépartition finale des Ratings :")
(d_sev_dedup["rating"].value_counts().reindex(RATING_ORDER).fillna(0).astype(int)
 .to_frame("n").assign(pct=lambda x: (x["n"] / x["n"].sum() * 100).round(2)))

# %%
# Sauvegarde du dataset enrichi (colonnes calculées) pour l'étape suivante (prétraitement / modélisation)
SAVE = True
if SAVE:
    out = Path("data/processed"); out.mkdir(parents=True, exist_ok=True)
    cols = ["cve_id", "description", "published_date", "last_modified", "cwe_id", "cwe_list", "n_cwe",
            "vuln_family", "cvss_score", "severity", "rating", "cvss_version", "vuln_status",
            "n_chars", "n_words", "n_tokens_est"]
    df[cols].assign(cwe_list=df["cwe_list"].str.join("|")).to_csv(out / "nvd_eda_enriched.csv", index=False)
    print("Sauvegardé :", out / "nvd_eda_enriched.csv")

# %% [markdown]
# ## 10. Synthèse et recommandations
#
# *(Chiffres issus de l'exécution sur `nvd_vulnerabilities_20000_clean.csv` – à relire après chaque ré-exécution.)*
#
# **Structure**
# - 20 000 CVE, 9 colonnes, aucun identifiant CVE dupliqué ni mal formé, aucune date invalide.
#   Publications du 28/09/2026 au 27/11/2026.
#
# **Seuils de sévérité – point important**
# - Les données suivent à **100 %** les **seuils CVSS officiels**, pas le découpage 0-2-4-6-8-10 supposé au départ
#   (qui ne colle qu'à 61,6 % des lignes) :
#   `NONE = 0` · `LOW 0.1–3.9` · `MEDIUM 4.0–6.9` · `HIGH 7.0–8.9` · `CRITICAL 9.0–10.0`.
# - Le niveau **Informative** correspond à `NONE` dans le NVD : seulement **5 cas** → quasi inexistant.
#
# **Qualité**
# - 1 007 lignes (5 %) sans score / sévérité / version (toujours les trois ensemble) : les 394 CVE **Rejected**
#   et ~19 % des **Received** (pas encore analysés).
# - 1 176 lignes sans CWE (mêmes statuts) ; `NVD-CWE-noinfo` (5 cas) est à traiter comme une absence de CWE.
# - Les CVE **Rejected** n'ont qu'un texte « Rejected reason: … » → à exclure.
# - 1 757 lignes partagent leur description avec une autre (468 textes : gabarits Adobe, Microsoft, IBM, CVE rejetés).
#   Parmi les textes dupliqués notés : 59 ont des sévérités différentes, 152 des scores différents
#   → bruit d'étiquetage, à dédupliquer et à garder dans le même pli lors du split train/test.
#
# **Cibles**
# - Rating très déséquilibré : Medium 42 %, High 42 %, Critical 9 %, Low 6,5 %, Informative 0,03 %
#   → pondération des classes et split stratifié nécessaires.
# - 3 versions CVSS (3.1 : 62 %, 4.0 : 37 %, 3.0 : 1 %) : mêmes seuils, mais calcul du score différent.
# - CWE : 454 codes distincts, longue traîne (15 CWE = 50 % des occurrences, 101 vus une seule fois),
#   10,5 % de CVE multi-CWE → regrouper en **familles** (proposition section 5.1) pour la cible « type ».
#
# **Texte**
# - Descriptions courtes : médiane 51 mots (~66 tokens), 95 % sous 154 mots ; seulement 0,3 % dépassent 512 tokens
#   → un modèle type BERT convient, la troncature est rare.
# - Bruit limité : sauts de ligne 13 %, balises HTML 1,3 %, URLs 0,8 % → nettoyage léger.
#   Les numéros de version (70 %) et chemins de fichiers (10 %) sont du bruit pour la sévérité.
# - Forts gabarits par éditeur (« In the Linux kernel… », « Vulnerability in the Oracle… », « Improper Neutralization… ») :
#   risque que le modèle apprenne l'éditeur plutôt que la vulnérabilité.
# - Vocabulaire très discriminant par famille (overflow, scripting, injection, traversal…) → la cible « type » s'annonce facile.
#   Pour la sévérité les signaux sont plus diffus (« unauthenticated », « remote », « code execution » ↔ Critical).
# - La longueur du texte n'est pas corrélée au score (Spearman ≈ -0,06).
# - Le CVE n'est cité que dans 1,2 % des textes (et souvent un *autre* CVE) → l'identifiant doit venir de la base
#   (`cve_id`), pas du modèle NLP.
#
# **Base exploitable** : 18 236 lignes pour Score/Rating (après exclusion Rejected, sans label, doublons exacts),
# 18 824 pour le CWE.
#
# **Prochaines étapes proposées**
# 1. Valider ensemble les seuils officiels et le traitement du niveau Informative.
# 2. Valider le regroupement CWE → familles.
# 3. Prétraitement : exclusion Rejected/sans label, nettoyage léger, déduplication, split stratifié.
# 4. Baseline TF-IDF + régression logistique, puis modèle spécialisé sécurité (ex. SecBERT / SecureBERT).
