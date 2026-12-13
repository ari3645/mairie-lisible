"""Step 3: split each council report into individual deliberations.

Cachan numbers its deliberations "YY.S.N" (e.g. 26.7.12 = year 2026,
7th session of the year, 12th deliberation). We look for these references
in the text and cut at each new one.

Safeguards:
  - keep only references from the document's year and from the most frequent
    session number (to ignore citations such as "Vu la délibération 12.3.36");
  - keep the first occurrence of each reference;
  - report gaps in the numbering (often a number damaged by OCR).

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


def segment(text, year2):
    matches = [m for m in REF.finditer(text) if m.group(1) == year2]
    if not matches:
        return [], []

    session = Counter(m.group(2) for m in matches).most_common(1)[0][0]
    seen, starts = set(), []
    for m in matches:
        if m.group(2) != session:
            continue
        ref = f"{m.group(1)}.{m.group(2)}.{int(m.group(3))}"
        if ref in seen:
            continue
        seen.add(ref)
        starts.append((m.start(), ref, int(m.group(3))))

    starts.sort()
    segments = []
    for i, (pos, ref, _) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        segments.append({
            "ref": ref,
            "start_page": page_of(text, pos),
            "text": text[pos:end].strip(),
        })

    numbers = sorted(n for _, _, n in starts)
    gaps = [n for n in range(numbers[0], numbers[-1] + 1) if n not in set(numbers)]
    return segments, gaps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["ocr", "original"], default="ocr")
    args = parser.parse_args()

    files = sorted(TEXT.glob(f"*.{args.source}.txt"))
    if not files:
        print("No text found: run 02_extract_text.py first")
        raise SystemExit(1)

    for f in files:
        doc_id = f.name.split(".")[0]
        year2 = doc_id.split("-")[1][2:]  # "cachan-2026-11-26" -> "26"
        text = f.read_text(encoding="utf-8")
        segments, gaps = segment(text, year2)

        out = SEG / f"{doc_id}.jsonl"
        with open(out, "w", encoding="utf-8") as fh:
            for s in segments:
                fh.write(json.dumps({"document": doc_id, **s}, ensure_ascii=False) + "\n")

        msg = f"[segment] {doc_id}: {len(segments)} deliberation(s)"
        if gaps:
            msg += f"  WARNING missing numbers: {gaps}"
        print(msg)


if __name__ == "__main__":
    main()
