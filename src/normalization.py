
import re
import pandas as pd
from unidecode import unidecode


# -------------------------------
# 1. REGEX PATTERNS
# -------------------------------

_DROP = re.compile(r"[.'’\"]")
_PUNCT = re.compile(r"[^\w\s]")
_WS = re.compile(r"\s+")


# -------------------------------
# 2. ABBREVIATION NORMALIZATION
# -------------------------------

ABBREVIATIONS = {
    # Legal and business terms
    "limited": "ltd",
    "private": "pvt",
    "incorporated": "inc",
    "corporation": "corp",

    # Company name abbreviations
    "intl": "international",
    "inds": "industries",
    "ind": "industries",
    "engg": "engineering",
    "bros": "brothers",
    "chem": "chemicals",
    "infra": "infrastructure",
    "elec": "electronics",
    "pharma": "pharmaceuticals",
    "ent": "enterprises",

    # Other legal abbreviations
    "pte": "pvt",
}


# -------------------------------
# 3. LEGAL FORM CLASSIFICATION
# -------------------------------

LEGAL_FAMILY = {
    "ltd": "limited",
    "pvt": "private_limited",
    "plc": "public_limited",
    "llc": "llc",
    "inc": "incorporated",
    "corp": "corporation",
    "gmbh": "gmbh",
    "sarl": "sarl",
    "bv": "bv",
    "nv": "nv",
    "sa": "sa",
    "ltda": "ltda",
    "kk": "kk",
    "ag": "ag",
    "fze": "fze",
}

LEGAL_TOKENS = set(LEGAL_FAMILY)


# -------------------------------
# 4. NAME NORMALIZATION
# -------------------------------

def split_name(name):
    """
    Normalize a company name.

    Returns:
        (core_name, legal_family)
    """

    if pd.isna(name):
        return "", ""

    # Convert Unicode and lowercase
    s = unidecode(str(name)).lower()

    # Handle special separators before punctuation
    s = s.replace("&", " and ")
    s = s.replace("/", " ")

    # Remove unnecessary punctuation
    s = _DROP.sub("", s)
    s = _PUNCT.sub(" ", s)

    # Normalize whitespace
    s = _WS.sub(" ", s).strip()

    # Split into tokens
    tokens = s.split()

    # Expand known abbreviations
    tokens = [
        ABBREVIATIONS.get(token, token)
        for token in tokens
    ]

    # Extract legal suffixes from the end only
    legal = []

    while tokens and tokens[-1] in LEGAL_TOKENS:
        legal.insert(0, tokens.pop())

    # Build core company name
    core_name = " ".join(tokens)

    # Preserve legal form separately
    legal_family = ""

    if legal:
        legal_family = LEGAL_FAMILY[legal[0]]

    return core_name, legal_family


# -------------------------------
# 5. CORE NAME ONLY
# -------------------------------

def normalize_name(name):
    """
    Return only the normalized company name.
    """

    core_name, _ = split_name(name)

    return core_name
