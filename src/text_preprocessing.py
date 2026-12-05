"""
Étape 04 – TEXT PREPROCESSING : transformation du CONTENU des descriptions.

Chaque opération est une étape séparée qu'on peut activer / désactiver, pour comparer
plusieurs pipelines (notebook 04_text_preprocessing.ipynb) :

    normalisation -> fuites de la cible -> phrases de remplissage -> masquage d'entités
    -> tokenisation -> minuscules -> ponctuation/nombres -> mots vides -> stemming / lemmatisation

En production, `preprocess_description()` applique la configuration retenue.
"""
from __future__ import annotations

import html
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# ===========================================================================
# 1. NORMALISATION (entités HTML, Unicode, espaces, bruit technique)
# ===========================================================================
UNICODE_MAP = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"',
    "–": "-", "—": "-", "−": "-",
    " ": " ", " ": " ", "​": "", "﻿": "",
    "…": "...",
})
RE_WS = re.compile(r"\s+")
# Trames de pile noyau ("vsnprintf+0x1f5/0x650") : du bruit pur
RE_STACK_FRAME = re.compile(r"\b[\w.]+\+0x[0-9a-f]+/0x[0-9a-f]+\b(?:\s*\[[\w-]+\])?", re.I)


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFKC", text).translate(UNICODE_MAP)


def normalize(text: str) -> str:
    """Décode les entités HTML, normalise l'Unicode, retire les trames de pile, réduit les espaces.
    Les balises <...> sont CONSERVÉES : ici ce sont des marqueurs (<TASK>) ou des exemples
    d'attaque (<script>) qui font partie du sens."""
    text = html.unescape(text if isinstance(text, str) else "")
    text = normalize_unicode(text)
    text = RE_STACK_FRAME.sub(" ", text)
    return RE_WS.sub(" ", text).strip()


# ===========================================================================
# 2. FUITES DE LA CIBLE (score / sévérité écrits dans le texte)
# ===========================================================================
SEV_WORDS = r"(critical|important|high|medium|moderate|low)"
RE_CVSS_VECTOR = re.compile(r"(?:CVSS\s*Vector\s*:?\s*)?\(?\s*CVSS:\d\.\d(?:/[A-Za-z]{1,3}:[A-Za-z])+\s*\)?\.?", re.I)
# Oracle "CVSS 3.1 Base Score 7.5 (…)" / VMware "a maximum CVSSv3 base score of 9.8"
RE_CVSS_SCORE = re.compile(r"(?:with a maximum\s+)?CVSS\s*(?:v?\d(?:\.\d)?)?\s*Base\s*Score(?:\s*of)?[:\s]*"
                           r"(\d{1,2}(?:\.\d)?)(?:\s*\([^)]*\))?\.?", re.I)
# Atlassian "…, with a CVSS Score of 7.7 and a CVSS Vector of …"
RE_CVSS_SCORE_OF = re.compile(r",?\s*with a CVSS\s*(?:v?\d\.\d\s*)?Score of (\d{1,2}(?:\.\d)?)"
                              r"(?:\s*and a CVSS Vector of)?,?", re.I)
# VMware/Broadcom "Broadcom has evaluated the severity of this issue to be in the Critical severity range"
RE_VENDOR_EVAL = re.compile(r"\b\w+ has evaluated the severity of (?:this|these|the) issues? to be in the\s*"
                            + SEV_WORDS + r"?\s*(?:severity\s*)?range\s*", re.I)
RE_VENDOR_SEVERITY = [
    re.compile(r"\(\s*[\w .-]*security severity\s*:\s*" + SEV_WORDS + r"\s*\)", re.I),   # Chromium
    re.compile(r"\bseverity\s*[:=]\s*" + SEV_WORDS + r"\b\.?", re.I),
    RE_VENDOR_EVAL,
]
RE_SEVERITY_ADJ = re.compile(r"\b" + SEV_WORDS + r"[-\s]+severity\b", re.I)          # "This High severity …"
SEV_NORMALIZE = {"Moderate": "Medium", "Important": "High"}


def extract_leaks(text: str) -> dict:
    """Score CVSS et sévérité 'éditeur' écrits dans le texte (NaN si absents)."""
    text = normalize(text)
    m = RE_CVSS_SCORE.search(text) or RE_CVSS_SCORE_OF.search(text)
    score = float(m.group(1)) if m else np.nan
    sev = np.nan
    for rx in RE_VENDOR_SEVERITY + [RE_SEVERITY_ADJ]:
        m = rx.search(text)
        if m and m.group(1):
            sev = SEV_NORMALIZE.get(m.group(1).capitalize(), m.group(1).capitalize())
            break
    return {"cvss_score_in_text": score, "vendor_severity_in_text": sev}


def remove_leaks(text: str) -> str:
    for rx in [RE_CVSS_VECTOR, RE_CVSS_SCORE, RE_CVSS_SCORE_OF, *RE_VENDOR_SEVERITY, RE_SEVERITY_ADJ]:
        text = rx.sub(" ", text)
    return RE_WS.sub(" ", text).strip()


# ===========================================================================
# 3. PHRASES DE REMPLISSAGE (gabarits d'éditeurs sans information)
# ===========================================================================
RE_BOILERPLATE = [re.compile(p, re.I | re.M) for p in [
    r"^\s*In the Linux kernel, the following vulnerability has been resolved:\s*",
    r"The vendor was contacted early[^.]*\.",
    r"The project was informed of the problem early[^.]*\.",
    r"The pull request to fix this issue awaits acceptance\.",
    r"^\s*Issue summary:\s*",
    r"\bImpact summary:\s*",
]]


def remove_boilerplate(text: str) -> str:
    for rx in RE_BOILERPLATE:
        text = rx.sub(" ", text)
    return RE_WS.sub(" ", text).strip()


# ===========================================================================
# 4. MASQUAGE D'ENTITÉS (éléments sans valeur sémantique -> marqueurs)
# ===========================================================================
RE_URL = re.compile(r"https?://\S+|www\.\S+", re.I)
RE_CVE = re.compile(r"\bCVE-\d{4}-\d{4,}\b", re.I)
RE_CWE = re.compile(r"\bCWE-\d+\b", re.I)
RE_PATH = re.compile(r"(?:(?<![\w])/(?:[\w.-]+/)*[\w.-]+)|(?:\b(?:[\w.-]+/)+[\w.-]+\.\w{1,5}\b)"
                     r"|(?:\b[A-Za-z]:\\(?:[\w .-]+\\)*[\w .-]+)")
RE_VERSION = re.compile(r"\bv?\d+(?:\.\d+)+(?:[-_.]?[a-z0-9]+)*\b", re.I)
RE_HEX = re.compile(r"\b0x[0-9a-f]+\b", re.I)


def mask_entities(text: str) -> str:
    text = RE_URL.sub(" urltoken ", text)
    text = RE_CVE.sub(" cvetoken ", text)
    text = RE_CWE.sub(" cwetoken ", text)
    text = RE_PATH.sub(" pathtoken ", text)
    text = RE_VERSION.sub(" versiontoken ", text)
    text = RE_HEX.sub(" hextoken ", text)
    return RE_WS.sub(" ", text).strip()


# ===========================================================================
# 5. TOKENISATION
# ===========================================================================
# "security" : garde ensemble les mots composés (use-after-free, cross-site), les identifiants
# de code (tcp_close, set_wzdgwMesh) et les CVE ; la ponctuation devient des tokens séparés.
RE_TOK_SECURITY = re.compile(r"CVE-\d{4}-\d+|[A-Za-z_]\w*(?:[-_.]\w+)*|\d+(?:\.\d+)*|[^\w\s]")
RE_TOK_SKLEARN = re.compile(r"(?u)\b\w\w+\b")

TOKENIZERS = {
    "whitespace": lambda t: t.split(),
    "sklearn_regex": lambda t: RE_TOK_SKLEARN.findall(t),
    "security_regex": lambda t: RE_TOK_SECURITY.findall(t),
}


def tokenize(text: str, method: str = "security_regex") -> list[str]:
    return TOKENIZERS[method](text)


# ===========================================================================
# 6. FILTRES ET MORPHOLOGIE
# ===========================================================================
NEGATIONS = {"no", "not", "nor", "without", "cannot", "never", "none"}   # utiles en sécurité
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS - NEGATIONS)
RE_WORDLIKE = re.compile(r"^[a-z_][a-z0-9_\-]*$", re.I)


def drop_punct_numbers(tokens: list[str]) -> list[str]:
    return [t for t in tokens if RE_WORDLIKE.match(t) and len(t) > 1]


def drop_stopwords(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t.lower() not in STOP_WORDS]


@lru_cache(maxsize=1)
def _get_stemmer():
    from nltk.stem import PorterStemmer
    return PorterStemmer()


@lru_cache(maxsize=None)
def _stem(token: str) -> str:
    if "_" in token or "-" in token:          # identifiants / mots composés : inchangés
        return token
    return _get_stemmer().stem(token)


@lru_cache(maxsize=None)
def _lemma(token: str) -> str:
    lem = _get_lemmatizer()
    if "_" in token or "-" in token:          # identifiants / mots composés : inchangés
        return token
    noun = lem.lemmatize(token, "n")          # attackers -> attacker
    return lem.lemmatize(noun, "v")           # allows -> allow, allowed -> allow


def _get_lemmatizer():
    if not hasattr(_get_lemmatizer, "lem"):
        import nltk
        from nltk.stem import WordNetLemmatizer
        try:
            nltk.data.find("corpora/wordnet")
        except LookupError:
            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)
        _get_lemmatizer.lem = WordNetLemmatizer()
    return _get_lemmatizer.lem


def stem(tokens: list[str]) -> list[str]:
    return [_stem(t) for t in tokens]


def lemmatize(tokens: list[str]) -> list[str]:
    return [_lemma(t) for t in tokens]


# ===========================================================================
# 7. PIPELINE CONFIGURABLE
# ===========================================================================
DEFAULT_CONFIG = {
    "normalize": True,
    "remove_leaks": True,
    "remove_boilerplate": True,
    "mask_entities": True,
    "tokenizer": "security_regex",
    "lowercase": True,
    "drop_punct_numbers": True,
    "stopwords": True,
    "morphology": None,          # None | "stem" | "lemma"
}


def preprocess_tokens(text: str, config: dict | None = None) -> list[str]:
    """Applique les étapes activées dans `config` et retourne la liste de tokens."""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    text = text if isinstance(text, str) else ""
    if cfg["normalize"]:
        text = normalize(text)
    if cfg["remove_leaks"]:
        text = remove_leaks(text)
    if cfg["remove_boilerplate"]:
        text = remove_boilerplate(text)
    if cfg["mask_entities"]:
        text = mask_entities(text)
    tokens = tokenize(text, cfg["tokenizer"])
    if cfg["lowercase"]:
        tokens = [t.lower() for t in tokens]
    if cfg["drop_punct_numbers"]:
        tokens = drop_punct_numbers(tokens)
    if cfg["stopwords"]:
        tokens = drop_stopwords(tokens)
    if cfg["morphology"] == "stem":
        tokens = stem(tokens)
    elif cfg["morphology"] == "lemma":
        tokens = lemmatize(tokens)
    return tokens


def clean_text_bert(text: str) -> str:
    """Version LÉGÈRE pour les modèles type BERT : normalisation + fuites + remplissage + URLs.
    Casse, ponctuation et mots vides conservés (BERT a besoin du contexte)."""
    text = remove_boilerplate(remove_leaks(normalize(text)))
    text = RE_URL.sub(" <URL> ", text)
    text = re.sub(r"\s+([.,](?:\s|$))", r"\1", RE_WS.sub(" ", text))
    return text.strip()


CONFIG_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "preprocessing_config.json"


def load_config() -> dict:
    """Configuration retenue par le notebook 04 (sinon DEFAULT_CONFIG)."""
    if CONFIG_PATH.exists():
        return {**DEFAULT_CONFIG, **json.loads(CONFIG_PATH.read_text(encoding="utf-8"))}
    return dict(DEFAULT_CONFIG)


def preprocess_description(text: str, config: dict | None = None) -> dict:
    """PRODUCTION : une description brute -> tout ce dont les modèles ont besoin."""
    raw = text if isinstance(text, str) else ""
    cfg = config or load_config()
    return {
        "text_bert": clean_text_bert(raw),
        "text_tfidf": " ".join(preprocess_tokens(raw, cfg)),
        "cve_ids_in_text": sorted({m.upper() for m in RE_CVE.findall(raw)}),
        **extract_leaks(raw),
    }
