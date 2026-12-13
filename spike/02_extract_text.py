"""Step 2: extract text from the PDFs, before and after a fresh OCR pass.

For each PDF in data/raw/:
  1. "original" text: the text layer already embedded in the PDF (PyMuPDF);
  2. "ocr" text: OCR redone with OCRmyPDF (Tesseract, French language).

Both versions are then compared with simple indicators of typical French OCR
errors ("Ie" instead of "le", a capital "I" inside a lowercase word, etc.).
Output: data/out/text_quality.csv
"""

import csv
import re
import subprocess
import sys

import fitz  # PyMuPDF

from common import OCR, OUT, PAGE_BREAK, RAW, TEXT

# Patterns of frequent OCR errors in French text.
SUSPICIOUS = {
    "isolated Ie/Ia": re.compile(r"\bI[ea]\b"),
    "I inside word": re.compile(r"[a-zàâçéèêëîïôûùüÿœ]I[a-zàâçéèêëîïôûùüÿœ]"),
    "mixed digit/letter": re.compile(r"\b(?=\w*\d)(?=\w*[A-Za-z])\w{2,}\b"),
}
# "Odd" characters: anything that is not a letter, digit or common punctuation.
ODD = re.compile(r"[^\w\s.,;:!?'’\"«»()\[\]\-–—%€/°+&*@#]")


def text_with_pymupdf(pdf_path):
    with fitz.open(pdf_path) as doc:
        return PAGE_BREAK.join(page.get_text() for page in doc)


def text_with_ocrmypdf(pdf_path, doc_id):
    out_pdf = OCR / f"{doc_id}.pdf"
    sidecar = TEXT / f"{doc_id}.ocr.txt"
    if not sidecar.exists():
        cmd = [
            "ocrmypdf",
            "--force-ocr",        # ignore the existing text layer and redo everything
            "-l", "fra",
            "--deskew",           # straighten pages that were scanned at an angle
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
    row = {"words": len(words)}
    for name, pattern in SUSPICIOUS.items():
        row[name] = len(pattern.findall(text))
    row["odd characters"] = len(ODD.findall(text))
    total = sum(row[k] for k in SUSPICIOUS) + row["odd characters"]
    row["anomalies per 1000 words"] = round(1000 * total / n, 1)
    return row


def main():
    pdfs = sorted(RAW.glob("*.pdf"))
    if not pdfs:
        print("No PDF in data/raw/: run 01_download.py first")
        sys.exit(1)

    rows = []
    for pdf in pdfs:
        doc_id = pdf.stem
        print(f"[text] {doc_id}")

        original = text_with_pymupdf(pdf)
        (TEXT / f"{doc_id}.original.txt").write_text(original, encoding="utf-8")
        rows.append({"document": doc_id, "version": "original", **quality(original)})

        ocr = text_with_ocrmypdf(pdf, doc_id)
        rows.append({"document": doc_id, "version": "ocr", **quality(ocr)})

    with open(OUT / "text_quality.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\nText quality (fewer anomalies = better):")
    for r in rows:
        print(f"  {r['document']:<22} {r['version']:<9} {r['words']:>6} words  "
              f"{r['anomalies per 1000 words']:>6} anomalies / 1000 words")


if __name__ == "__main__":
    main()
