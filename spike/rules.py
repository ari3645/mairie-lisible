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

HEADER_END = re.compile(r"\b(?:vu|considerant|le conseil|rapporteur|apres en avoir)\b")


def header(text, max_chars=400):
    """The title area: from the reference number to the first 'Vu', 'Le Conseil'..."""
    t = normalise(text[:2000])
    m = HEADER_END.search(t, 8)
    return t[: m.start() if m else max_chars][:max_chars]


# --- Vote -----------------------------------------------------------------

UNANIMOUS = re.compile(r"unanimit")
MAJORITY = re.compile(r"majorit|voix pour|\bpour ?: ?\d")
NOTED = re.compile(r"prend acte|donne acte|prend connaissance")
VOTE_SENTENCE = re.compile(r"apres en avoir delibere[^.;]{0,300}|prend acte[^.;]{0,200}")

N = r"(\d{1,2})"
# "33 voix pour", "pour : 33", or plain "33 voix" (as long as it is not "voix contre")
FOR = re.compile(N + r" ?voix(?! ?contre)(?: pour)?|\bpour ?: ?" + N)
AGAINST = re.compile(N + r" ?(?:voix )?contre\b|\bcontre ?: ?" + N)
ABSTAIN = re.compile(N + r" ?abstentions?\b|\babstentions? ?: ?" + N)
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
    m = VOTE_SENTENCE.search(normalise(text))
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
# Applied to the header only (the full text cites unrelated bodies and earlier
# decisions). Checked in order; the first match wins. Sector rules come before
# procedure rules: a works contract for a stadium is "sport", not procurement.

THEME_RULES = [
    ("intercommunal", r"sipperec|sigeif|sifurep|sedif|siaap|syndicat (?:intercommunal|mixte)"),
    ("staff", r"effectifs|recrutement|personnel|agents?\b|emplois?\b|heures? supplementaires|"
              r"regime indemnitaire|temps de travail|remuneration|comite social|centre de gestion|\bcig\b"),
    ("health", r"vaccination|\bsante\b|\bars\b|centre de sante|prevention sanitaire"),
    ("environment", r"geothermi|chaleur|photovoltai|energie|eclairage public|dechets|"
                    r"vegetalisation|biodiversite|climat"),
    ("sport", r"\bstade|gymnase|piscine|sporti"),
    ("schools_youth", r"\becoles?\b|scolai|periscolaire|creches?|petite enfance|jeunesse|college"),
    ("budget_finance", r"budget|decision modificative|non-valeur|amortissement|emprunt|\btaxe|"
                       r"fonds de solidarite|garantie d.emprunt"),
    ("social", r"\bccas\b|centre communal d.action sociale|action sociale"),
    ("international", r"cooperation decentralisee|jumelage|international"),
    ("economy_commerce", r"repos dominical|commercants?|commerces?\b|marche forain|artisan"),
    ("associations", r"subvention|\bassociations?\b(?! des maires)|vie associative"),
    ("culture", r"mediatheque|conservatoire|theatre|cinema|musee|bibliotheque"),
    ("public_procurement", r"marches? a procedure|accords?-cadres?|appel d.offres|fournitures?"),
    ("municipal_property", r"cession|acquisition|retrocession|\bbail\b"),
    ("urban_planning", r"amenagement|urbanisme|\bplu\b|\bzac\b|perimetre d.etudes|expropriation|"
                       r"\bdup\b|permis de construire"),
    ("governance", r"conseil municipal|convocation|reglement interieur|\bvoeu|\bmotion|indemnites? des elus"),
]
THEME_PATTERNS = [(theme, re.compile(p)) for theme, p in THEME_RULES]


def theme_from_rules(text):
    head = header(text)
    for theme, pattern in THEME_PATTERNS:
        if pattern.search(head):
            return theme
    return None
