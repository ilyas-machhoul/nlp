# %% [markdown]
# # 04 – Text Preprocessing
#
# **Pipeline du projet :** 01 Collecte → 02 EDA → 03 Data Cleaning → **04 Text Preprocessing** →
# 05 Feature Engineering → 06 Entraînement → 07 Évaluation → 08 Inférence
#
# **Rôle de cette étape :** transformer le **contenu** des descriptions, et **comparer** plusieurs façons de le faire.
#
# **Entrée :** `data/interim/{train,val,test}.csv` (sortie du notebook 03, texte brut)
# **Sorties :** `data/processed/{train,val,test}.csv` avec `text_bert` et `text_tfidf`, et `preprocessing_config.json`
# **Code :** `src/text_preprocessing.py`
#
# Les étapes, chacune activable / désactivable :
#
# | # | Étape | Exemple |
# |---|---|---|
# | 1 | Normalisation | `&amp;` → `&`, guillemets courbes, trames de pile `f+0x1f/0x60` retirées |
# | 2 | Retrait des fuites de la cible | « CVSS 3.1 Base Score 7.5 », « (Chromium security severity: High) » |
# | 3 | Retrait des phrases de remplissage | « In the Linux kernel, the following vulnerability has been resolved: » |
# | 4 | Masquage d'entités | versions → `versiontoken`, chemins → `pathtoken`, CVE → `cvetoken` |
# | 5 | Tokenisation | 3 tokeniseurs comparés |
# | 6 | Minuscules, ponctuation, nombres | |
# | 7 | Mots vides | négations conservées (`not`, `without`) |
# | 8 | Stemming **ou** lemmatisation | `attackers` → `attack` (stem) / `attacker` (lemme) |
#
# **Méthode de comparaison :** pour chaque pipeline, même modèle simple (TF-IDF + régression logistique),
# entraîné sur **train**, mesuré sur **val**. Le **test** n'est pas touché : il est réservé à l'évaluation finale (étape 07).

# %%
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error

sys.path.insert(0, str(Path("src").resolve()))
import text_preprocessing as tp
import cleaning as cl

warnings.filterwarnings("ignore")
pd.set_option("display.max_colwidth", 200)
sns.set_theme(style="whitegrid")

IN_DIR, OUT_DIR = Path("data/interim"), Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)
splits = {s: pd.read_csv(IN_DIR / f"{s}.csv") for s in ["train", "val", "test"]}
train, val = splits["train"], splits["val"]
for s, d in splits.items():
    print(f"{s:5s} : {len(d):,} lignes")

# %% [markdown]
# ## 1. Normalisation
# Entités HTML décodées, Unicode normalisé (NFKC, guillemets, tirets, espaces spéciaux),
# trames de pile du noyau retirées, espaces et sauts de ligne réduits.
# **Les balises `<...>` sont conservées** : dans ce dataset ce sont des marqueurs (`<TASK>`)
# ou des exemples d'attaque (`<script>`) qui font partie du sens.

# %%
d = train["description"]
norm = d.map(tp.normalize)
effects = {
    "Entités HTML (&amp; &lt; …)": (d.str.contains(r"&[a-z]+;|&#\d+;"), norm.str.contains(r"&[a-z]+;|&#\d+;")),
    "Guillemets / tirets typographiques": (d.str.contains("[‘’“”–—]"),
                                           norm.str.contains("[‘’“”–—]")),
    "Sauts de ligne": (d.str.contains("\n"), norm.str.contains("\n")),
    "Trames de pile (f+0x1f/0x60)": (d.str.contains(r"\+0x[0-9a-f]+/0x", case=False),
                                     norm.str.contains(r"\+0x[0-9a-f]+/0x", case=False)),
    "Balises <...> (conservées)": (d.str.contains(r"<[A-Za-z][^>]*>"), norm.str.contains(r"<[A-Za-z][^>]*>")),
}
pd.DataFrame({k: {"avant": a.sum(), "après": b.sum()} for k, (a, b) in effects.items()}).T

# %%
ex = d[d.str.contains(r"\+0x[0-9a-f]+/0x", case=False)].iloc[0]
print("[AVANT]", ex[:700].replace("\n", " ⏎ ")); print()
print("[APRÈS]", tp.normalize(ex)[:700])

# %% [markdown]
# ## 2. Fuites de la cible
# Certaines descriptions contiennent **déjà la réponse** (score CVSS, sévérité de l'éditeur).
# On les **extrait** dans des colonnes à part (utilisables comme règle en production), puis on les **retire** du texte.
# Le §9 montre ce qui se passe si on les laisse.

# %%
leaks = {s: pd.DataFrame([tp.extract_leaks(t) for t in df["description"]], index=df.index)
         for s, df in splits.items()}
all_df = pd.concat([pd.concat([splits[s], leaks[s]], axis=1) for s in splits])
print("Score CVSS écrit dans le texte :", all_df["cvss_score_in_text"].notna().sum())
print("Sévérité éditeur dans le texte  :", all_df["vendor_severity_in_text"].notna().sum())
m = all_df["cvss_score_in_text"].notna() & all_df["cvss_score"].notna()
print(f"Score du texte = score NVD : {(all_df.loc[m, 'cvss_score_in_text'] == all_df.loc[m, 'cvss_score']).mean():.1%}"
      f" sur {m.sum()} lignes -> fuite directe")
m = all_df["vendor_severity_in_text"].notna() & all_df["rating"].notna()
print(f"Sévérité éditeur = rating NVD : {(all_df.loc[m, 'vendor_severity_in_text'] == all_df.loc[m, 'rating']).mean():.1%}"
      f" sur {m.sum()} lignes -> corrélée, pas identique")

# %%
patterns = {
    "« Base Score »": r"Base\s*Score",
    "Vecteur CVSS": r"CVSS:\d\.\d/",
    "« CVSS Score of »": r"CVSS\s*Score of",
    "« security severity: »": r"security severity\s*:",
    "« X severity »": r"\b(?:critical|important|high|medium|moderate|low)[-\s]+severity\b",
    "« has evaluated the severity »": r"has evaluated the severity of",
}
no_leak = norm.map(tp.remove_leaks)
pd.DataFrame({"avant": {k: norm.str.contains(p, case=False).sum() for k, p in patterns.items()},
              "après": {k: no_leak.str.contains(p, case=False).sum() for k, p in patterns.items()}})

# %%
for pat in ["CVSS 3.1 Base Score", "Chromium security severity", "has evaluated the severity"]:
    t = tp.normalize(all_df.loc[all_df["description"].str.contains(pat), "description"].iloc[0])
    i = max(t.find(pat.split()[0]) - 150, 0)
    print("[AVANT]", t[i:i + 330]); print("[APRÈS]", tp.remove_leaks(t)[i:i + 230]); print()

# %% [markdown]
# ## 3. Phrases de remplissage

# %%
bp = {
    "In the Linux kernel, the following…": r"^In the Linux kernel, the following vulnerability has been resolved",
    "The vendor was contacted early…": r"The vendor was contacted early",
    "The project was informed…": r"The project was informed of the problem early",
    "The pull request … awaits acceptance": r"The pull request to fix this issue awaits acceptance",
    "Issue summary: / Impact summary:": r"Issue summary:|Impact summary:",
}
no_bp = no_leak.map(tp.remove_boilerplate)
pd.DataFrame({"avant": {k: no_leak.str.contains(p).sum() for k, p in bp.items()},
              "après": {k: no_bp.str.contains(p).sum() for k, p in bp.items()}})

# %% [markdown]
# ## 4. Masquage d'entités
# Les numéros de version, chemins, CVE… sont très nombreux et presque tous uniques : ils gonflent le vocabulaire
# sans rien dire sur le type ou la gravité. On les remplace par un marqueur commun.

# %%
masked = no_bp.map(tp.mask_entities)
markers = ["versiontoken", "pathtoken", "urltoken", "cvetoken", "cwetoken", "hextoken"]
pd.DataFrame({
    "textes concernés": {m: masked.str.contains(m).sum() for m in markers},
    "occurrences": {m: masked.str.count(m).sum() for m in markers},
}).sort_values("occurrences", ascending=False)

# %%
t = no_bp[no_bp.str.contains("/") & no_bp.str.contains(r"\d+\.\d+")].iloc[0]
print("[AVANT]", t[:450]); print(); print("[APRÈS]", tp.mask_entities(t)[:450])

# %% [markdown]
# ## 5. Tokenisation – comparaison de 3 tokeniseurs
# | Tokeniseur | Principe |
# |---|---|
# | `whitespace` | découpe sur les espaces (la ponctuation reste collée) |
# | `sklearn_regex` | mots de 2 caractères ou plus (défaut de scikit-learn) : coupe `use-after-free` en 3 |
# | `security_regex` | garde ensemble les mots composés (`use-after-free`), les identifiants (`tcp_close`, `file.js`) et les CVE |

# %%
sample = "Use-after-free in tcp_close() of net/ipv4/tcp.c (CVE-2026-12345) allows cross-site scripting via set_wzdgwMesh, v1.2.3."
pd.DataFrame({k: [" | ".join(tp.tokenize(sample, k))] for k in tp.TOKENIZERS}, index=["tokens"]).T

# %%
tok_stats = []
for name in tp.TOKENIZERS:
    toks = masked.map(lambda x: [w.lower() for w in tp.tokenize(x, name)])
    vocab = pd.Series([w for ts in toks for w in ts]).value_counts()
    tok_stats.append({"tokeniseur": name, "tokens / texte (moy.)": round(toks.str.len().mean(), 1),
                      "vocabulaire": len(vocab), "% mots vus 1 seule fois": round((vocab == 1).mean() * 100, 1),
                      "« use-after-free » gardé entier": int(vocab.get("use-after-free", 0)),
                      "« cross-site » gardé entier": int(vocab.get("cross-site", 0))})
pd.DataFrame(tok_stats).set_index("tokeniseur")

# %% [markdown]
# ## 6. Minuscules, ponctuation, nombres, mots vides

# %%
steps_cfg = [
    ("tokens bruts", dict(lowercase=False, drop_punct_numbers=False, stopwords=False)),
    ("+ minuscules", dict(lowercase=True, drop_punct_numbers=False, stopwords=False)),
    ("+ sans ponctuation / nombres", dict(lowercase=True, drop_punct_numbers=True, stopwords=False)),
    ("+ sans mots vides", dict(lowercase=True, drop_punct_numbers=True, stopwords=True)),
]
rows = []
for name, c in steps_cfg:
    toks = masked.map(lambda x: tp.preprocess_tokens(x, {**c, "normalize": False, "remove_leaks": False,
                                                          "remove_boilerplate": False, "mask_entities": False}))
    rows.append({"étape": name, "tokens / texte": round(toks.str.len().mean(), 1),
                 "vocabulaire": len(set(w for ts in toks for w in ts))})
pd.DataFrame(rows).set_index("étape")

# %%
print("Négations conservées malgré le retrait des mots vides :", sorted(tp.NEGATIONS))
print("Exemple :", tp.preprocess_tokens("The attacker can log in without authentication and is not detected."))

# %% [markdown]
# ## 7. Stemming vs lemmatisation
# - **Stemming (Porter)** : coupe la fin des mots par des règles → rapide, mais produit des racines qui ne sont pas de vrais mots.
# - **Lemmatisation (WordNet)** : ramène au mot du dictionnaire → plus lisible, un peu plus lent.
#
# Les identifiants et mots composés (`tcp_close`, `use-after-free`) ne sont jamais modifiés.

# %%
words = ["attackers", "allows", "allowed", "vulnerabilities", "authenticated", "authentication",
         "injection", "injected", "privileges", "escalation", "executing", "overflows", "dereferenced",
         "sanitization", "remotely", "crafted", "use-after-free", "tcp_close"]
pd.DataFrame({"mot": words, "stemming": tp.stem(words), "lemmatisation": tp.lemmatize(words)}).set_index("mot").T

# %% [markdown]
# ## 8. Pipelines comparés
# Chaque pipeline ajoute **une** étape au précédent, pour mesurer l'effet de chacune.

# %%
BASE = dict(normalize=False, remove_leaks=False, remove_boilerplate=False, mask_entities=False,
            tokenizer="sklearn_regex", lowercase=True, drop_punct_numbers=True, stopwords=False, morphology=None)
PIPELINES = {
    "P0 Brut": {},
    "P1 + Normalisation": dict(normalize=True),
    "P2 + Retrait des fuites": dict(normalize=True, remove_leaks=True),
    "P3 + Retrait du remplissage": dict(normalize=True, remove_leaks=True, remove_boilerplate=True),
    "P4 + Masquage + tokeniseur sécurité": dict(normalize=True, remove_leaks=True, remove_boilerplate=True,
                                                mask_entities=True, tokenizer="security_regex"),
    "P5 + Mots vides": dict(normalize=True, remove_leaks=True, remove_boilerplate=True, mask_entities=True,
                            tokenizer="security_regex", stopwords=True),
    "P6 + Stemming": dict(normalize=True, remove_leaks=True, remove_boilerplate=True, mask_entities=True,
                          tokenizer="security_regex", stopwords=True, morphology="stem"),
    "P7 + Lemmatisation": dict(normalize=True, remove_leaks=True, remove_boilerplate=True, mask_entities=True,
                               tokenizer="security_regex", stopwords=True, morphology="lemma"),
}
PIPELINES = {k: {**BASE, **v} for k, v in PIPELINES.items()}
pd.DataFrame(PIPELINES).T.replace({True: "✔", False: "", None: ""})

# %% [markdown]
# ## 9. Comparaison sur la validation
# Même modèle pour tous : TF-IDF (unigrammes + bigrammes) + régression logistique (classes équilibrées)
# pour le **Rating** et la **famille**, + régression Ridge pour le **score**.

# %%
def identity(x):
    return x

def evaluate(cfg):
    t0 = time.time()
    tok_tr = train["description"].map(lambda x: tp.preprocess_tokens(x, cfg))
    tok_va = val["description"].map(lambda x: tp.preprocess_tokens(x, cfg))
    prep_time = time.time() - t0
    vec = TfidfVectorizer(tokenizer=identity, preprocessor=identity, lowercase=False, token_pattern=None,
                          ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=100_000)
    Xtr, Xva = vec.fit_transform(tok_tr), vec.transform(tok_va)
    vocab_tr = set(w for ts in tok_tr for w in ts)
    va_words = [w for ts in tok_va for w in ts]
    res = {"vocabulaire": len(vocab_tr), "tokens / texte": round(tok_tr.str.len().mean(), 1),
           "% mots val inconnus": round(sum(w not in vocab_tr for w in va_words) / max(len(va_words), 1) * 100, 2),
           "temps prétraitement (s)": round(prep_time, 1)}
    for target, mask_fn in [("rating_cls", lambda d: d["rating_cls"].notna()),
                            ("vuln_family", lambda d: d["vuln_family"] != cl.FAMILY_UNKNOWN)]:
        mtr, mva = mask_fn(train).values, mask_fn(val).values
        clf = LogisticRegression(max_iter=3000, C=5, class_weight="balanced")
        clf.fit(Xtr[mtr], train.loc[mtr, target])
        pred = clf.predict(Xva[mva])
        res[f"F1 macro {target}"] = round(f1_score(val.loc[mva, target], pred, average="macro"), 4)
        res[f"accuracy {target}"] = round(accuracy_score(val.loc[mva, target], pred), 4)
    mtr, mva = train["cvss_score"].notna().values, val["cvss_score"].notna().values
    reg = Ridge(alpha=1.0).fit(Xtr[mtr], train.loc[mtr, "cvss_score"])
    res["MAE score"] = round(mean_absolute_error(val.loc[mva, "cvss_score"], reg.predict(Xva[mva]).clip(0, 10)), 4)
    return res

results = {}
for name, cfg in PIPELINES.items():
    results[name] = evaluate(cfg)
    print(f"{name:38s} F1 rating={results[name]['F1 macro rating_cls']:.4f}  "
          f"F1 famille={results[name]['F1 macro vuln_family']:.4f}  MAE={results[name]['MAE score']:.3f}")
res = pd.DataFrame(results).T
res

# %%
fig, axes = plt.subplots(2, 2, figsize=(16, 9))
names = [n.split(" ", 1)[0] for n in res.index]
colors = ["#d64541" if n in ("P0", "P1") else "#4c9be8" for n in names]
for ax, col, title in [(axes[0, 0], "F1 macro rating_cls", "F1 macro – Rating (↑)"),
                       (axes[0, 1], "F1 macro vuln_family", "F1 macro – Famille (↑)"),
                       (axes[1, 0], "MAE score", "Erreur absolue moyenne – Score (↓)"),
                       (axes[1, 1], "vocabulaire", "Taille du vocabulaire (↓)")]:
    vals = res[col].astype(float)
    ax.bar(names, vals, color=colors)
    lo, hi = vals.min(), vals.max()
    ax.set_ylim(lo - (hi - lo) * 0.6 if col != "vocabulaire" else 0, hi + (hi - lo) * 0.3)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:,.3f}" if v < 100 else f"{v:,.0f}", ha="center", va="bottom", fontsize=9)
    ax.set_title(title)
fig.suptitle("Comparaison des pipelines (rouge = texte contenant encore les fuites de la cible)", y=1.0)
plt.tight_layout(); plt.show()

# %% [markdown]
# ### Lecture
# - **P0 et P1 (en rouge)** contiennent encore les fuites. Ici l'effet est faible (moins de 4 % des textes,
#   et le tokeniseur scikit-learn ignore les chiffres isolés comme « 7 » de « 7.5 »), mais un modèle plus puissant
#   comme BERT lirait directement « Base Score 9.8 » ou « severity: High ». Ils ne sont donc **pas** éligibles.
# - De P2 à P7, chaque ligne montre l'effet **d'une seule** étape supplémentaire.
# - Les écarts entre P2 et P7 sont **petits** (environ 1 point de F1) : le prétraitement améliore surtout
#   la propreté et la taille du vocabulaire. Les gros gains viendront des représentations (étape 05).
# - On choisit automatiquement, parmi P2–P7, le pipeline avec la meilleure moyenne des deux F1 macro ;
#   à égalité (moins de 0,002 d'écart), on préfère le vocabulaire le plus petit.

# %%
eligible = res.loc[[n for n in res.index if not n.startswith(("P0", "P1"))]].copy()
eligible["F1 moyen"] = (eligible["F1 macro rating_cls"] + eligible["F1 macro vuln_family"]) / 2
best_f1 = eligible["F1 moyen"].max()
candidates = eligible[eligible["F1 moyen"] >= best_f1 - 0.002]
BEST = candidates["vocabulaire"].astype(float).idxmin()
print("Pipeline retenu :", BEST)
print(eligible[["F1 moyen", "F1 macro rating_cls", "F1 macro vuln_family", "MAE score", "vocabulaire"]]
      .sort_values("F1 moyen", ascending=False).to_string())

best_cfg = PIPELINES[BEST]
(OUT_DIR / "preprocessing_config.json").write_text(json.dumps({**best_cfg, "pipeline": BEST}, indent=2,
                                                              ensure_ascii=False), encoding="utf-8")
print("\nConfiguration sauvegardée :", OUT_DIR / "preprocessing_config.json")
best_cfg

# %% [markdown]
# ## 10. Application de la configuration retenue
# Deux colonnes de texte sont produites pour la suite :
# - `text_tfidf` : pipeline retenu ci-dessus → TF-IDF, Word2Vec, FastText (étape 05) ;
# - `text_bert` : nettoyage **léger** (normalisation + fuites + remplissage + URLs), casse et ponctuation
#   conservées → BERT a besoin du contexte complet et a son propre tokeniseur.

# %%
for s, df in splits.items():
    df = pd.concat([df, leaks[s]], axis=1)
    df["text_bert"] = df["description"].map(tp.clean_text_bert)
    df["text_tfidf"] = df["description"].map(lambda x: " ".join(tp.preprocess_tokens(x, best_cfg)))
    df.to_csv(OUT_DIR / f"{s}.csv", index=False)
    splits[s] = df
    print(f"{OUT_DIR / f'{s}.csv'} : {len(df):,} lignes | textes TF-IDF vides : {(df['text_tfidf'].str.len() == 0).sum()}")

# %%
row = splits["train"][splits["train"]["description"].str.contains("CVSS 3.1 Base Score")].iloc[0]
print("[BRUT      ]", row["description"][:600].replace("\n", " ")); print()
print("[text_bert ]", row["text_bert"][:600]); print()
print("[text_tfidf]", row["text_tfidf"][:600])

# %% [markdown]
# ## 11. Utilisation en production (étape 08)
# Une nouvelle vulnérabilité arrive : **la même fonction**, avec la configuration sauvegardée, prépare son texte.

# %%
nouvelle = ("In the Linux kernel, the following vulnerability has been resolved:\n\n"
            "net: fix use-after-free in tcp_close() when the socket is released twice. "
            "Local attackers can trigger memory corruption. CVSS 3.1 Base Score 7.8 (High). "
            "See https://example.org/advisory. Related to CVE-2026-12345.")
for k, v in tp.preprocess_description(nouvelle).items():
    print(f"{k:24s}: {v}")

# %% [markdown]
# ## Synthèse
# *(chiffres de l'exécution sur la validation)*
#
# | Étape | Effet observé |
# |---|---|
# | Normalisation | 582 textes avec guillemets / tirets typographiques, 1 534 avec sauts de ligne, 25 trames de pile → normalisés |
# | Fuites de la cible | Score CVSS exact dans 533 textes, sévérité éditeur dans 673 (qui ne correspond au rating NVD que dans 50 % des cas) → extraits puis retirés |
# | Remplissage | ~440 phrases types retirées (Linux, VulDB, OpenSSL) |
# | Masquage | 18 870 numéros de version, 3 246 chemins, 193 URLs remplacés par des marqueurs |
# | Tokenisation | `security_regex` garde `use-after-free` / `cross-site` entiers, alors que le tokeniseur scikit-learn les coupe |
# | Mots vides | -34 % de tokens par texte (60 → 40), négations conservées |
# | Stemming vs lemmatisation | Stemming : vocabulaire le plus petit (28 k contre 29 k), racines moins lisibles (`vulner`, `privileg`) |
#
# **Résultats (F1 macro, val) :** Rating 0,587 → 0,604, Famille ≈ 0,79 pour tous les pipelines, MAE score ≈ 0,97.
# Les écarts entre pipelines honnêtes restent faibles (environ 1 point).
#
# **Pipeline retenu :** P6 (normalisation + fuites + remplissage + masquage + tokeniseur sécurité + mots vides
# + stemming). Il est à égalité avec P5 en F1 moyen, avec un vocabulaire 14 % plus petit.
#
# **Sorties pour l'étape 05 :** `text_tfidf` (TF-IDF, Word2Vec, FastText) et `text_bert` (BERT).
