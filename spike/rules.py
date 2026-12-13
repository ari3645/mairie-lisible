"""Deterministic rules applied before the model ("rules first, model second").

Rules are cheap, explainable and stable. The model is only used when no rule
applies. Keep every rule generic to French municipal vocabulary: a rule that
only fits the test documents would inflate the score without helping on new
towns (always re-check on a held-out session).
"""

import re

# --- Vote type ------------------------------------------------------------

UNANIMOUS = re.compile(r"unanimit", re.I)
MAJORITY = re.compile(r"majorit|voix\s+pour|\bpour\s*:\s*\d", re.I)
NOTED = re.compile(r"prend\s+acte|donne\s+acte|communication\s+(?:au|du)\s+conseil", re.I)


def vote_type_from_rules(text):
    """Return 'unanimous', 'majority', 'no_vote' or None when unsure.

    Order matters: a deliberation voted by majority can still contain the
    words "prend acte" elsewhere, so explicit vote wording wins.
    """
    if UNANIMOUS.search(text):
        return "unanimous"
    if MAJORITY.search(text):
        return "majority"
    if NOTED.search(text):
        return "no_vote"
    return None


def result_from_vote(vote_type, votes_for, votes_against):
    """Derive the result in code instead of asking the model for a label."""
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
# Checked in order; the first match wins. Applied to the beginning of the
# deliberation (its title area), not to the whole text, which often cites
# unrelated earlier decisions.

THEME_RULES = [
    ("intercommunal", r"sipperec|sigeif|sifurep|sedif|siaap|syndicat intercommunal|"
                      r"etablissement public territorial|\bept\b|metropole du grand paris"),
    ("staff", r"tableau des effectifs|personnel communal|agents? (?:municipaux|recenseurs)|"
              r"heures supplementaires|remuneration des agents|regime indemnitaire|"
              r"temps de travail"),
    ("environment", r"geothermi|reseau de chaleur|energie|eclairage public|dechets|"
                    r"vegetalisation|biodiversite|climat"),
    ("social", r"\bccas\b|centre communal d.action sociale|solidarite|logement social"),
    ("schools_youth", r"\becoles?\b|scolaire|periscolaire|creche|petite enfance|jeunesse|cantine"),
    ("sport", r"\bstade\b|gymnase|piscine|sporti"),
    ("culture", r"mediatheque|conservatoire|theatre|cinema|musee|culturel"),
]
THEME_PATTERNS = [(theme, re.compile(p, re.I)) for theme, p in THEME_RULES]

ACCENTS = str.maketrans("àâäçéèêëîïôöùûüÿœ", "aaaceeeeiioouuuyo")


def theme_from_rules(text, head_chars=600):
    head = text[:head_chars].lower().translate(ACCENTS)
    for theme, pattern in THEME_PATTERNS:
        if pattern.search(head):
            return theme
    return None
