"""
Étape 03 – DATA CLEANING : nettoyage au niveau des LIGNES (enregistrements).

On ne touche PAS au contenu du texte ici (c'est l'étape 04, text_preprocessing.py).
On traite : labels manquants, doublons, enregistrements incohérents, normalisation des cibles.
"""
from __future__ import annotations

import html
import re
import unicodedata

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Sévérité : seuils CVSS officiels (validés pendant l'EDA : 100 % d'accord)
# ---------------------------------------------------------------------------
RATING_ORDER = ["Informative", "Low", "Medium", "High", "Critical"]
SEVERITY_TO_RATING = {"NONE": "Informative", "LOW": "Low", "MEDIUM": "Medium",
                      "HIGH": "High", "CRITICAL": "Critical"}


def score_to_rating(score) -> str | float:
    """Score CVSS (0-10) -> Rating. Informative est gérée par règle : score == 0."""
    if score is None or pd.isna(score):
        return np.nan
    if score == 0:
        return "Informative"
    if score < 4:
        return "Low"
    if score < 7:
        return "Medium"
    if score < 9:
        return "High"
    return "Critical"


# ---------------------------------------------------------------------------
# CWE et familles de vulnérabilités
# ---------------------------------------------------------------------------
NON_CWE = {"NVD-CWE-noinfo", "NVD-CWE-Other"}


def parse_cwe(value) -> list[str]:
    """'CWE-79|CWE-80' -> ['CWE-79', 'CWE-80'] ; NVD-CWE-noinfo / vide -> []"""
    if not isinstance(value, str) or not value.strip():
        return []
    return [c.strip() for c in value.split("|") if c.strip() and c.strip() not in NON_CWE]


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
FAMILY_UNKNOWN = "Inconnu (pas de CWE)"
FAMILY_OTHER = "Autre"


def family_of(cwes: list[str]) -> str:
    """Famille de la vulnérabilité = famille du premier CWE connu."""
    if not cwes:
        return FAMILY_UNKNOWN
    for c in cwes:
        if c in CWE_TO_FAMILY:
            return CWE_TO_FAMILY[c]
    return FAMILY_OTHER


# ---------------------------------------------------------------------------
# Doublons
# ---------------------------------------------------------------------------
def duplicate_key(text: str) -> str:
    """Clé de comparaison pour détecter les doublons : on ignore seulement les différences
    invisibles (entités HTML, Unicode, espaces, casse). Le texte lui-même n'est PAS modifié."""
    t = unicodedata.normalize("NFKC", html.unescape(str(text)))
    return re.sub(r"\s+", " ", t).strip().lower()


def _union_lists(series: pd.Series) -> list[str]:
    seen = []
    for lst in series:
        for c in lst:
            if c not in seen:
                seen.append(c)
    return seen


def _mode(series: pd.Series):
    s = series.dropna()
    return s.mode().iloc[0] if len(s) else np.nan


def merge_duplicates(df: pd.DataFrame, key_col: str = "dup_key") -> pd.DataFrame:
    """Une ligne par description.
    - score = médiane du groupe (règle validée) -> rating recalculé ;
    - CWE = union des CWE du groupe ;
    - tous les CVE du groupe sont gardés (cve_ids, n_duplicates)."""
    g = df.groupby(key_col, sort=False)
    out = g.agg(
        cve_id=("cve_id", "first"),
        cve_ids=("cve_id", lambda s: "|".join(s)),
        n_duplicates=("cve_id", "size"),
        description=("description", "first"),
        cvss_score=("cvss_score", "median"),
        cvss_version=("cvss_version", _mode),
        cwe_list=("cwe_list", _union_lists),
        vuln_status=("vuln_status", "first"),
        published_date=("published_date", "min"),
        last_modified=("last_modified", "max"),
    ).reset_index(drop=True)
    out["rating"] = out["cvss_score"].map(score_to_rating)
    out["n_cwe"] = out["cwe_list"].str.len()
    out["vuln_family"] = out["cwe_list"].apply(family_of)
    return out
