"""Deterministic rules applied before the model ("rules first, model second").

Rules are cheap, explainable and stable. The model is only used when no rule
applies. Keep every rule generic to French municipal vocabulary: a rule that
only fits the documents it was written on would inflate the score without
helping on new towns. Rules are tuned on the "dev" split of
spike/annotations.csv only; the "test" split measures how well they generalise.
"""

import re

ACCENTS = str.maketrans("àâäçéèêëîïôöùûüÿœÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŸŒ", "aaaceeeeiioouuuyoAAACEEEEIIOOUUUYO")


def normalise(text):
    """Lowercase, strip accents and fix the most common OCR confusions."""
    t = re.sub(r"(?<=[a-zà-ÿ])I(?=[a-zà-ÿ])", "l", text)   # "déIibéré" -> "délibéré"
    t = re.sub(r"\bI(?=['’][a-zà-ÿ])", "l", t)               # "I'unanimité" -> "l'unanimité"
    t = t.translate(ACCENTS).lower()
    t = re.sub(r"\bi([ae])\b", r"l\1", t)                    # "Ie" / "Ia" -> "le" / "la"
    return re.sub(r"\s+", " ", t)


# --- Header (title area) --------------------------------------------------

# "Après avoir délibéré" (without "en") and "Après avoir débattu" also occur.
HEADER_END = re.compile(r"\b(?:vu|considerant|le conseil|rapporteur|apres (?:en )?avoir)\b")


def header(text, max_chars=400):
    """The title area: from the reference number to the first 'Vu', 'Le Conseil'..."""
    t = normalise(text[:2000])
    m = HEADER_END.search(t, 8)
    return t[: m.start() if m else max_chars][:max_chars]


# --- Vote -----------------------------------------------------------------

UNANIMOUS = re.compile(r"unanimit")
MAJORITY = re.compile(r"majorit|voix (?:pour|contre)|\bpour ?: ?\d|\d ?abs(?:t)?entions?")
NOTED = re.compile(r"prend acte|donne acte|prend connaissance")
VOTE_SENTENCE = re.compile(r"apres (?:en )?avoir (?:delibere|debattu)[^.;]{0,300}|prend acte[^.;]{0,200}")
# Short reports have no "Après en avoir délibéré": the vote line stands alone.
VOTE_LINE = re.compile(r"(?:a la majorite|unanimite|\d{1,2} ?voix)[^.;]{0,300}")

N = r"(\d{1,2})"
# "33 voix pour", "pour : 33", plain "33 voix" (as long as it is not "voix contre"),
# or "2 pour" at the end of a line that starts with the votes against.
FOR = re.compile(N + r" ?voix(?! ?contre)(?: pour)?|\bpour ?: ?" + N + r"|(?<![\d,.])" + N + r" pour\b(?! ?cent)")
AGAINST = re.compile(N + r" ?(?:voix )?contre\b|\bcontre ?: ?" + N)
# "absention(s)" is a typo found in real reports.
ABSTAIN = re.compile(N + r" ?abs(?:t)?entions?\b|\babs(?:t)?entions? ?: ?" + N)
NOT_VOTING = re.compile(r"ne (?:prend|prennent) pas part")
CIVILITY = re.compile(r"\b(?:m\.|mme|mmes|monsieur|madame|messieurs)\s")


def _first_number(pattern, t):
    m = pattern.search(t)
    if not m:
        return None
    return int(next(g for g in m.groups() if g))


def vote_type_from_rules(text):
    """Return 'unanimous', 'majority', 'no_vote' or None when unsure.

    Explicit vote wording wins over "prend acte", which can appear elsewhere.
    """
    t = normalise(text)
    if UNANIMOUS.search(t):
        return "unanimous"
    if MAJORITY.search(t):
        return "majority"
    if NOTED.search(t):
        return "no_vote"
    return None


def count_not_voting(t):
    """Members not taking part: an explicit number, else the names listed right before the phrase.

    Names are counted by their civility ("M.", "Mme"...). Only the contiguous list
    is counted: walking back from the phrase, a civility belongs to the list as
    long as the gap to the next one is short (a first name and a surname, possibly
    double). A longer gap means we left the list ("Madame la Maire ou son
    representant a signer..." in the previous paragraph).
    """
    m = NOT_VOTING.search(t)
    if not m:
        return None
    before = t[max(0, m.start() - 400): m.start()]
    number = re.search(N + r" ?(?:elus?|conseillers?|membres?)\b[^.]{0,40}$", before)
    if number:
        return int(number.group(1))

    civilities = list(CIVILITY.finditer(before))
    count, next_start = 0, len(before)
    for c in reversed(civilities):
        gap = before[c.end(): next_start]
        if len(gap.split()) > 6:
            break
        # Inside a list, each name is followed by a comma or "et", except the
        # last one, which is followed by the phrase itself. "Trouillas M. David"
        # or "Eskinazi. Madame" means the earlier name belongs to another sentence.
        if count and not re.search(r"(?:,|\bet)\s*$", gap):
            break
        count += 1
        next_start = c.start()
    if count:
        return count
    return 1 if "ne prend pas part" in t[m.start(): m.end()] else None


def counts_from_rules(text):
    """Vote numbers read directly from the text. None means 'not written'."""
    t = normalise(text)
    return {
        "votes_for": _first_number(FOR, t),
        "votes_against": _first_number(AGAINST, t),
        "abstentions": _first_number(ABSTAIN, t),
        "not_voting": count_not_voting(t),
    }


def vote_quote_from_rules(text):
    t = normalise(text)
    m = VOTE_SENTENCE.search(t) or VOTE_LINE.search(t)
    return m.group(0).strip() if m else None


def result_from_vote(vote_type, votes_for, votes_against):
    """The result is computed, never chosen by the model."""
    if vote_type == "no_vote":
        return "noted"
    if vote_type == "unanimous":
        return "adopted"
    if vote_type == "majority":
        if votes_for is not None and votes_against is not None and votes_against > votes_for:
            return "rejected"
        return "adopted"
    return "unknown"


# --- Theme ----------------------------------------------------------------
# The model chooses the theme. A rule only overrides it for terms that leave no
# doubt: legal or technical names that always mean the same thing ("décision
# modificative", "repos dominical", "rapport social unique"...). Broad words
# such as "subvention" or "budget" are left to the model: a grant can be
# received or given, and "budget communal" appears in almost every text.
# Applied to the header only, checked in order, the first match wins.

THEME_RULES = [
    ("intercommunal", r"sipperec|sigeif|sifurep|sedif|siaap|syndicat (?:intercommunal|mixte)"),
    ("staff", r"(?:mise a jour|renfort) des effectifs|recrutement|regime indemnitaire|rapport social unique|"
              r"comite social territorial|heures supplementaires|indemnites horaires|temps de travail|"
              r"collaborateurs? de cabinet|\bcig\b|centre interdepartemental de gestion|sante au travail"),
    ("budget_finance", r"decision modificative|compte administratif|compte de gestion|budget primitif|"
                       r"affectation (?:definitive )?du resultat|non-valeur|garantie d.emprunt|amortissement"),
    ("social", r"\bccas\b|c\.c\.a\.s|centre communal d.action sociale"),
    ("health", r"vaccination|centres? (?:municipal )?de sante"),
    ("environment", r"geothermi|chaleur|photovoltai"),
    ("public_safety", r"video ?protection|videosurveillance"),
    ("economy_commerce", r"repos dominical"),
    ("international", r"cooperation decentralisee|jumelage"),
]
THEME_PATTERNS = [(theme, re.compile(p)) for theme, p in THEME_RULES]


def theme_from_rules(text):
    head = header(text)
    for theme, pattern in THEME_PATTERNS:
        if pattern.search(head):
            return theme
    return None


# --- Checks ---------------------------------------------------------------

def vote_total(counts):
    """Members counted in a majority vote: for + against + abstentions + not voting."""
    return sum(counts.get(k) or 0 for k in ("votes_for", "votes_against", "abstentions", "not_voting"))


def _digits_key(text):
    """Join digit groups ("2 033 393" -> "2033393") and use a comma as decimal mark.

    In the original text layer the letter O is sometimes read instead of a zero ("1O 000").
    """
    t = re.sub(r"(?<=\d)O|O(?=\d)", "0", text)
    # A thousands separator is followed by exactly 3 digits: "2 033 393", "24.000",
    # or a group pushed to the next line ("30\n000,00").
    t = re.sub(r"(?<![\d.,])(\d{1,3})[^\S\n]*\n\s*(?=\d{3}(?!\d))", r"\1", t)  # not "2026\n168 180"
    t = re.sub(r"(?<=\d)[   .](?=\d{3}(?!\d))", "", t)
    return re.sub(r"(?<=\d)\.(?=\d)", ",", t)  # any other dot is a decimal mark


def amounts(text):
    """Numbers of 3 digits or more in a text, as normalised strings ("40000", "34,7")."""
    found = []
    for n in re.findall(r"\d+(?:,\d+)?", _digits_key(text)):
        n = re.sub(r",?0+$", "", n) if "," in n else n  # "40000,00" -> "40000", "622,60" -> "622,6"
        if len(n.split(",")[0]) >= 3:
            found.append(n)
    return list(dict.fromkeys(found))


def appears_in(number, text):
    # Trailing decimal zeros in the source are ignored ("622,6" matches "622,60").
    tail = r"0*(?!\d)" if "," in number else r"(?:,0+)?(?!\d|,\d)"
    return re.search(rf"(?<![\d,]){re.escape(number)}{tail}", _digits_key(text)) is not None
