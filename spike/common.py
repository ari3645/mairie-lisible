"""Paths and settings shared by the feasibility-test scripts."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPIKE = ROOT / "spike"
DATA = ROOT / "data"
RAW = DATA / "raw"          # downloaded PDFs, untouched
OCR = DATA / "ocr"          # PDFs with a fresh OCR text layer
TEXT = DATA / "text"        # extracted text (original layer and fresh OCR)
SEG = DATA / "segments"     # deliberations split out of each document (JSONL)
OUT = DATA / "out"          # model predictions and evaluation report

for folder in (RAW, OCR, TEXT, SEG, OUT):
    folder.mkdir(parents=True, exist_ok=True)

# Identify ourselves politely to town hall websites.
USER_AGENT = "mairie-lisible/0.1 (+https://github.com/ari3645/mairie-lisible)"

# Page separator in text files (form feed character).
PAGE_BREAK = "\f"

# Closed list of themes (see the project scoping document).
THEMES = [
    "budget_finance",
    "urban_planning",
    "schools_youth",
    "roads_mobility",
    "environment",
    "culture",
    "sport",
    "social",
    "public_safety",
    "staff",
    "intercommunal",
    "public_procurement",
    "municipal_property",
    "associations",
    "governance",
    "health",
    "economy_commerce",
    "international",
    "other",
]
