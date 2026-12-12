"""Chemins et réglages partagés par les scripts du test de faisabilité."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPIKE = ROOT / "spike"
DATA = ROOT / "data"
RAW = DATA / "raw"          # PDF téléchargés tels quels
OCR = DATA / "ocr"          # PDF avec une nouvelle couche OCR
TEXT = DATA / "text"        # texte extrait (original et OCR)
SEG = DATA / "segments"     # délibérations découpées (JSONL)
OUT = DATA / "out"          # prédictions de l'IA et rapport

for folder in (RAW, OCR, TEXT, SEG, OUT):
    folder.mkdir(parents=True, exist_ok=True)

# On s'identifie poliment auprès des sites des mairies.
USER_AGENT = "mairie-lisible/0.1 (+https://github.com/ari3645/mairie-lisible)"

# Séparateur de pages dans les fichiers texte (caractère "form feed").
PAGE_BREAK = "\f"

# Liste fermée des thèmes (voir le dossier de cadrage).
THEMES = [
    "budget_finances",
    "urbanisme",
    "ecoles_jeunesse",
    "voirie_mobilite",
    "environnement",
    "culture",
    "sport",
    "social",
    "securite",
    "personnel",
    "intercommunalite",
    "marches_publics",
    "patrimoine",
    "vie_associative",
    "autre",
]
