"""Étape 2 : extraire le texte des PDF, avant et après une nouvelle OCR.

Pour chaque PDF de data/raw/ :
  1. texte "original" : la couche texte déjà présente dans le PDF (PyMuPDF) ;
  2. texte "ocr" : on refait la reconnaissance de caractères avec OCRmyPDF
     (Tesseract, langue française) et on récupère le texte produit.

Puis on compare la qualité des deux avec des indicateurs simples d'erreurs
typiques d'OCR (« Ie » au lieu de « le », « I » majuscule au milieu d'un mot…).
Résultat : data/out/qualite_texte.csv
"""

import csv
import re
import subprocess
import sys

import fitz  # PyMuPDF

from common import OCR, OUT, PAGE_BREAK, RAW, TEXT

# Motifs d'erreurs OCR fréquentes en français.
SUSPECTS = {
    "Ie/Ia isolés": re.compile(r"\bI[ea]\b"),
    "I dans un mot": re.compile(r"[a-zàâçéèêëîïôûùüÿœ]I[a-zàâçéèêëîïôûùüÿœ]"),
    "chiffre/lettre mêlés": re.compile(r"\b(?=\w*\d)(?=\w*[A-Za-z])\w{2,}\b"),
}
# Caractères "bizarres" : tout ce qui n'est ni lettre, ni chiffre, ni ponctuation courante.
BIZARRE = re.compile(r"[^\w\s.,;:!?'’\"«»()\[\]\-–—%€/°+&*@#]")


def text_with_pymupdf(pdf_path):
    with fitz.open(pdf_path) as doc:
        return PAGE_BREAK.join(page.get_text() for page in doc)


def text_with_ocrmypdf(pdf_path, doc_id):
    out_pdf = OCR / f"{doc_id}.pdf"
    sidecar = TEXT / f"{doc_id}.ocr.txt"
    if not sidecar.exists():
        cmd = [
            "ocrmypdf",
            "--force-ocr",        # on ignore la couche texte existante et on refait tout
            "-l", "fra",
            "--deskew",           # redresse les pages scannées de travers
            "--sidecar", str(sidecar),
            "-j", "4",
            str(pdf_path),
            str(out_pdf),
        ]
        print("  " + " ".join(cmd))
        subprocess.run(cmd, check=True)
    return sidecar.read_text(encoding="utf-8")


def quality(text):
    words = re.findall(r"\w+", text)
    n = max(len(words), 1)
    row = {"mots": len(words)}
    for name, pattern in SUSPECTS.items():
        row[name] = len(pattern.findall(text))
    row["caractères bizarres"] = len(BIZARRE.findall(text))
    total = sum(row[k] for k in SUSPECTS) + row["caractères bizarres"]
    row["anomalies pour 1000 mots"] = round(1000 * total / n, 1)
    return row


def main():
    pdfs = sorted(RAW.glob("*.pdf"))
    if not pdfs:
        print("Aucun PDF dans data/raw/ : lancer d'abord 01_download.py")
        sys.exit(1)

    rows = []
    for pdf in pdfs:
        doc_id = pdf.stem
        print(f"[texte] {doc_id}")

        original = text_with_pymupdf(pdf)
        (TEXT / f"{doc_id}.original.txt").write_text(original, encoding="utf-8")
        rows.append({"document": doc_id, "version": "original", **quality(original)})

        ocr = text_with_ocrmypdf(pdf, doc_id)
        rows.append({"document": doc_id, "version": "ocr", **quality(ocr)})

    with open(OUT / "qualite_texte.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\nQualité du texte (moins d'anomalies = mieux) :")
    for r in rows:
        print(f"  {r['document']:<22} {r['version']:<9} {r['mots']:>6} mots  "
              f"{r['anomalies pour 1000 mots']:>6} anomalies / 1000 mots")


if __name__ == "__main__":
    main()
