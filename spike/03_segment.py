"""Step 3: split each council report into individual deliberations.

Cachan numbers its deliberations "YY.S.N" (e.g. 26.7.12 = year 2026,
7th session of the year, 12th deliberation). We look for these references
in the text and cut at each new one.

Two versions of each document exist (step 2):
  - the fresh OCR text: clean reading order, used as the text we cut;
  - the original text layer of the PDF: its reading order is often wrong
    (lists moved into the middle of a deliberation, numbers placed after the
    text), but its digits are sometimes intact where the OCR dropped a dot.

So the references are collected from BOTH versions. A reference seen only in
the original is then looked for again in the OCR text in a looser form
("26.418" for 26.4.18), and only between its two neighbours, so that a
citation elsewhere in the text cannot be mistaken for it.

Safeguards:
  - keep only references from the document's year and from the most frequent
    session number (to ignore citations such as "Vu la délibération 12.3.36");
  - keep the first occurrence of each reference;
  - report numbers still missing at the end.

Usage: python spike/03_segment.py [--source ocr|original]
Output: data/segments/<document>.jsonl
"""

import argparse
import json
import re
from collections import Counter

from common import PAGE_BREAK, SEG, TEXT

# Tolerates spaces and commas introduced by OCR: "26 . 7 , 12"
REF = re.compile(r"(?<![\d.])(\d{2})\s?[.,]\s?(\d{1,2})\s?[.,]\s?(\d{1,3})(?![\d.,]\d)")


def page_of(text, pos):
    return text.count(PAGE_BREAK, 0, pos) + 1


def strict_refs(text, year2):
    """{number: position} of the well-formed references, and the session number."""
    matches = [m for m in REF.finditer(text) if m.group(1) == year2]
    if not matches:
        return {}, None
    session = Counter(m.group(2) for m in matches).most_common(1)[0][0]
    found = {}
    for m in matches:
        if m.group(2) == session:
            found.setdefault(int(m.group(3)), m.start())
    return found, session


def loose_search(text, year2, session, number, lo, hi):
    """Find a damaged reference such as "26.418" or "26 4.18" between positions lo and hi."""
    pattern = re.compile(
        rf"(?<![\d.]){year2}\s?[.,]?\s?{session}\s?[.,]?\s?{number}(?![\d.,]\d)"
    )
    m = pattern.search(text, lo, hi)
    return m.start() if m else None


def segment(text, year2, other_text=""):
    found, session = strict_refs(text, year2)
    other, other_session = strict_refs(other_text, year2) if other_text else ({}, None)
    session = session or other_session
    if not session:
        return [], [], []

    # Numbers seen in either version: these deliberations should exist.
    expected = set(found) | (set(other) if other_session == session else set())
    recovered = []
    for n in sorted(expected - set(found)):
        before = [p for k, p in found.items() if k < n]
        after = [p for k, p in found.items() if k > n]
        lo = max(before) if before else 0
        hi = min(after) if after else len(text)
        pos = loose_search(text, year2, session, n, lo, hi)
        if pos is not None:
            found[n] = pos
            recovered.append(n)

    starts = sorted((pos, n) for n, pos in found.items())
    segments = []
    for i, (pos, n) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        segments.append({
            "ref": f"{year2}.{session}.{n}",
            "start_page": page_of(text, pos),
            "text": text[pos:end].strip(),
        })

    numbers = sorted(found)
    gaps = [n for n in range(numbers[0], numbers[-1] + 1) if n not in found]
    return segments, gaps, recovered


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["ocr", "original"], default="ocr",
                        help="version of the text that is cut (the other one only helps find references)")
    args = parser.parse_args()
    other_source = "original" if args.source == "ocr" else "ocr"

    files = sorted(TEXT.glob(f"*.{args.source}.txt"))
    if not files:
        print("No text found: run 02_extract_text.py first")
        raise SystemExit(1)

    for f in files:
        doc_id = f.name.split(".")[0]
        year2 = doc_id.split("-")[1][2:]  # "cachan-2026-11-26" -> "26"
        text = f.read_text(encoding="utf-8")
        other_path = TEXT / f"{doc_id}.{other_source}.txt"
        other_text = other_path.read_text(encoding="utf-8") if other_path.exists() else ""
        segments, gaps, recovered = segment(text, year2, other_text)

        out = SEG / f"{doc_id}.jsonl"
        with open(out, "w", encoding="utf-8") as fh:
            for s in segments:
                fh.write(json.dumps({"document": doc_id, **s}, ensure_ascii=False) + "\n")

        msg = f"[segment] {doc_id}: {len(segments)} deliberation(s)"
        if recovered:
            msg += f"  recovered damaged numbers: {recovered}"
        if gaps:
            msg += f"  WARNING missing numbers: {gaps}"
        print(msg)


if __name__ == "__main__":
    main()
