"""Step 4: have the model extract structured data from each deliberation.

Model: Qwen3-4B-Instruct-2507, 4-bit quantized (GGUF), run on CPU with
llama.cpp. Output is constrained by a JSON schema: the model cannot produce
anything other than valid JSON.

By default, only the deliberations listed in spike/annotations.csv are
processed (the ones we can evaluate).

Optional environment variables:
  MODEL_REPO  (default: unsloth/Qwen3-4B-Instruct-2507-GGUF)
  MODEL_FILE  (default: *Q4_K_M.gguf)

Usage: python spike/04_llm_extract.py [--all] [--limit N]
Output: data/out/predictions.jsonl
"""

import argparse
import csv
import json
import os
import time
from typing import Literal, Optional

from llama_cpp import Llama
from pydantic import BaseModel, Field, ValidationError
from rapidfuzz import fuzz

from common import OUT, SEG, SPIKE, THEMES

MAX_CHARS = 12000  # longer texts are truncated (rare for a single deliberation)

Theme = Literal[tuple(THEMES)]  # type: ignore[valid-type]


class Deliberation(BaseModel):
    title: str = Field(description="Subject of the deliberation, one line, in French")
    theme: Theme
    result: Literal["adopted", "rejected", "noted", "unknown"]
    unanimous: bool
    votes_for: Optional[int] = Field(description="Number of votes for, null if not stated")
    votes_against: Optional[int] = Field(description="Number of votes against, null if not stated")
    abstentions: Optional[int] = Field(description="Number of abstentions, null if not stated")
    not_voting: Optional[int] = Field(description="Members not taking part in the vote, null if not stated")
    summary_fr: str = Field(description="Summary in plain French, 2 sentences maximum")
    vote_quote: str = Field(description="Sentence copied word for word from the text that states the vote result")


SYSTEM = f"""You extract information from deliberations of French municipal councils.
Rules:
- Answer only from the provided text. Never invent anything.
- If a number is not written in the text, use null.
- "à l'unanimité" means unanimous = true. "à la majorité" means unanimous = false.
- "prend acte" without a vote means result = "noted".
- The text comes from OCR and may contain errors ("Ie" for "le", "déIibéré"). Correct them mentally.
- theme: pick exactly one of {", ".join(THEMES)}.
- title and summary_fr must be written in French, in plain language.
- vote_quote: copy exactly the sentence of the text that states the vote."""


def load_targets(use_all):
    segments = []
    for f in sorted(SEG.glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            segments.append(json.loads(line))
    if use_all:
        return segments
    with open(SPIKE / "annotations.csv", encoding="utf-8") as fh:
        wanted = {row["ref"] for row in csv.DictReader(fh)}
    targets = [s for s in segments if s["ref"] in wanted]
    missing = wanted - {s["ref"] for s in targets}
    if missing:
        print(f"WARNING annotated references not found after segmentation: {sorted(missing)}")
    return targets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="process every segmented deliberation")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    targets = load_targets(args.all)
    if args.limit:
        targets = targets[: args.limit]
    print(f"{len(targets)} deliberation(s) to process")

    t0 = time.time()
    llm = Llama.from_pretrained(
        repo_id=os.environ.get("MODEL_REPO", "unsloth/Qwen3-4B-Instruct-2507-GGUF"),
        filename=os.environ.get("MODEL_FILE", "*Q4_K_M.gguf"),
        n_ctx=8192,
        n_threads=os.cpu_count(),
        verbose=False,
    )
    print(f"Model loaded in {time.time() - t0:.0f} s")

    schema = Deliberation.model_json_schema()
    out_path = OUT / "predictions.jsonl"
    with open(out_path, "w", encoding="utf-8") as out:
        for i, seg in enumerate(targets, 1):
            text = seg["text"][:MAX_CHARS]
            start = time.time()
            response = llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"Deliberation {seg['ref']}:\n\n{text}"},
                ],
                response_format={"type": "json_object", "schema": schema},
                temperature=0,
                max_tokens=700,
            )
            seconds = round(time.time() - start, 1)
            raw = response["choices"][0]["message"]["content"]

            record = {"document": seg["document"], "ref": seg["ref"], "seconds": seconds}
            try:
                data = Deliberation.model_validate_json(raw).model_dump()
                # Does the quoted sentence really exist in the source text?
                score = fuzz.partial_ratio(data["vote_quote"].lower(), text.lower())
                record.update(data, quote_found=score >= 90, quote_score=score, valid=True)
            except ValidationError as e:
                record.update(valid=False, error=str(e)[:500], raw=raw[:1000])

            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{i}/{len(targets)}] {seg['ref']}: {seconds} s, valid={record['valid']}")

    print(f"Done in {time.time() - t0:.0f} s -> {out_path}")


if __name__ == "__main__":
    main()
