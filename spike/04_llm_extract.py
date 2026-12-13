"""Step 4: extract structured data from each deliberation.

Rules first, model second (see spike/rules.py):
  - vote type, vote numbers and the vote sentence are read by rules from the text;
  - the result (adopted / rejected / noted) is always computed in code;
  - the model writes what only a model can: the title and the plain-French
    summary, and chooses the theme. A theme rule only overrides it for terms that
    leave no doubt (see rules.py). Its vote numbers are only used as a fallback
    when the rules find nothing.

Model: Qwen3-4B-Instruct-2507, 4-bit quantized (GGUF), run on CPU with
llama.cpp. Output is constrained by a JSON schema.

Themes: one main theme plus up to two secondary themes.

Checks. A deliberation is flagged needs_review (on the website: "to be checked") when:
  - a theme rule and the model disagree;
  - the vote sentence is not found in the text;
  - the vote total (for + against + abstentions + not voting) differs from the
    usual total of the session (a missed number, or a member arriving late);
  - a number of 3 digits or more in the title or summary is not in the source
    text, or is only in one of the two versions of the text (OCR / original).

By default, only the "test" deliberations of spike/annotations.csv are run
through the model (the "dev" ones serve as examples), which keeps runs short.

Optional environment variables:
  MODEL_REPO  (default: unsloth/Qwen3-4B-Instruct-2507-GGUF)
  MODEL_FILE  (default: *Q4_K_M.gguf)

Usage: python spike/04_llm_extract.py [--split test|dev|annotated|all] [--limit N]
Output: data/out/predictions.jsonl
"""

import argparse
import csv
import json
import os
import time
from collections import Counter
from typing import Literal, Optional

from llama_cpp import Llama
from pydantic import BaseModel, Field, ValidationError
from rapidfuzz import fuzz, process

from common import OUT, SEG, SPIKE, TEXT, THEMES
from rules import (
    NOT_VOTING,
    amounts,
    appears_in,
    counts_from_rules,
    header,
    normalise,
    result_from_vote,
    theme_from_rules,
    vote_quote_from_rules,
    vote_total,
    vote_type_from_rules,
)

# The beginning of a deliberation holds the title, the context and the decision;
# the long tail is mostly "Vu..." references. Less text read = faster on CPU.
MAX_CHARS = 5000

Theme = Literal[tuple(THEMES)]  # type: ignore[valid-type]


class Deliberation(BaseModel):
    title: str = Field(description="Subject of the deliberation, one line, in French")
    summary_fr: str = Field(description="What was decided and why it matters to residents, in plain French, 2 to 3 sentences")
    theme: Theme = Field(description="Main theme")
    secondary_themes: list[Theme] = Field(max_length=2, description="0 to 2 other themes the deliberation clearly also concerns")
    vote_type: Literal["unanimous", "majority", "no_vote"]
    votes_for: Optional[int] = Field(description="Number of votes for, null if not written")
    votes_against: Optional[int] = Field(description="Number of votes against, null if not written")
    abstentions: Optional[int] = Field(description="Number of abstentions, null if not written")
    not_voting: Optional[int] = Field(description="Members who do not take part in the vote ('ne prennent pas part'), null if none")


THEME_GUIDE = """  budget_finance: budget, budget amendments, taxes, loans, accounts
  urban_planning: town planning, development projects, land use, building permits
  schools_youth: schools, canteens, nurseries, youth services
  roads_mobility: streets, parking, traffic, public transport, cycling
  environment: energy, heating networks, green spaces, waste, climate
  culture: libraries, theatres, museums, events, heritage
  sport: sports facilities and clubs
  social: social services (CCAS), housing aid, seniors, solidarity
  public_safety: municipal police, CCTV, crime prevention
  staff: municipal employees, jobs, pay, working time, the "rapport social unique" (annual HR report)
  intercommunal: reports and decisions of intercommunal bodies and syndicates
  public_procurement: generic supplies and services contracts with no specific sector
  municipal_property: buying, selling or renting municipal buildings and land
  associations: grants and agreements with non-profit associations, community life
  governance: how the council works, councillors, motions and wishes ("voeux"), internal rules
  health: health centres, vaccination, prevention, medical services
  economy_commerce: shops, markets, Sunday trading, local businesses
  international: decentralised cooperation, twinning, international solidarity
  other: anything that fits none of the above"""

SYSTEM = f"""You extract information from deliberations of French municipal councils.
Rules:
- Answer only from the provided text. Never invent anything.
- The text comes from OCR and may contain errors ("Ie" for "le", "déIibéré"). Correct them mentally.
- title and summary_fr must be written in French, in plain language a resident understands.
- "prend acte" means the council formally takes note of a report, without voting. Write
  "Le conseil prend acte du rapport...", never "prise de conscience".
- Write amounts exactly as in the text, in digits ("2 033 393 €"), never in words.
- "budget communal" is the town's own budget: never write "budget communautaire".
- vote_type: "unanimous" if the text says "à l'unanimité"; "majority" if it gives numbers of votes
  or says "à la majorité"; "no_vote" only if the council merely "prend acte" without any vote.
- Vote numbers: copy them only if they are written; otherwise null. Members who "ne prennent pas
  part au vote" are not_voting, never abstentions.
- theme: the main theme. secondary_themes: up to two other themes that the decision itself also
  concerns. Usual pairs:
    a grant or agreement with a club or association -> the field it works in + associations;
    a request for funding from the State, the Region or another body -> what is funded + budget_finance;
    a supplies, services or works contract -> what it is for + public_procurement (or the reverse);
    a loan guarantee for a building project -> budget_finance + urban_planning;
    buying, selling or reclassifying land within a development project -> municipal_property + urban_planning.
  Leave secondary_themes empty when nothing else is clearly concerned. Use "associations" only for a
  grant or an agreement with a non-profit association, not because an association is mentioned.
  Follow the similar examples given below when they apply.
- Pick themes from this list. Choose the area of public life residents care about, not
  the administrative procedure. A grant is classified by who receives it, a works contract by what
  is built.
{THEME_GUIDE}"""


N_EXAMPLES = 5


def load_examples(segments):
    """Annotated deliberations of the dev split, usable as theme examples.

    Never the test split: showing test answers to the model would make the
    test score meaningless.
    """
    with open(SPIKE / "annotations.csv", encoding="utf-8") as fh:
        dev = {row["ref"]: row for row in csv.DictReader(fh) if row["split"] == "dev"}
    examples = []
    for seg in segments:
        if seg["ref"] in dev:
            first_line = seg["text"][:300].split("\n\n")[0].replace("\n", " ").strip()
            row = dev[seg["ref"]]
            secondary = [t for t in row.get("secondary_themes", "").split("|") if t]
            examples.append({"ref": seg["ref"], "key": header(seg["text"]), "line": first_line,
                             "theme": row["theme"], "secondary": secondary})
    return examples


def similar_examples(seg, examples, k=N_EXAMPLES):
    """The k annotated examples whose title is closest to this deliberation's title."""
    pool = [e for e in examples if e["ref"] != seg["ref"]]  # never its own answer
    if not pool:
        return []
    matches = process.extract(header(seg["text"]), [e["key"] for e in pool], scorer=fuzz.token_set_ratio, limit=k)
    return [pool[index] for _, _, index in matches]


def load_segments():
    segments = []
    for f in sorted(SEG.glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            segments.append(json.loads(line))
    return segments


def load_targets(segments, split):
    if split == "all":
        return segments
    with open(SPIKE / "annotations.csv", encoding="utf-8") as fh:
        wanted = {row["ref"] for row in csv.DictReader(fh) if split == "annotated" or row["split"] == split}
    targets = [s for s in segments if s["ref"] in wanted]
    missing = wanted - {s["ref"] for s in targets}
    if missing:
        print(f"WARNING annotated references not found after segmentation: {sorted(missing)}")
    return targets


def combine(model, text, session_total=None, original_text=""):
    """Merge rule results and model output; record where each field came from."""
    rule_vote = vote_type_from_rules(text)
    rule_counts = counts_from_rules(text)
    rule_theme = theme_from_rules(text)
    quote = vote_quote_from_rules(text)

    vote_type = rule_vote or model["vote_type"]
    out = {
        "title": model["title"],
        "summary_fr": model["summary_fr"],
        "vote_type": vote_type,
        "vote_source": "rule" if rule_vote else "model",
        "theme": rule_theme or model["theme"],
        "theme_source": "rule" if rule_theme else "model",
        "model_theme": model["theme"],
    }
    main = out["theme"]
    secondary = [t for t in [model["theme"], *model["secondary_themes"]] if t != main]
    out["secondary_themes"] = list(dict.fromkeys(secondary))[:2]

    reasons = []
    if rule_theme and rule_theme != model["theme"]:
        reasons.append("theme: rule and model disagree")

    keys = ("votes_for", "votes_against", "abstentions")
    if vote_type == "majority":
        # When the rules found the vote line, trust them (None = not written).
        # Only fall back to the model when the rules found no number at all.
        found = any(rule_counts[k] is not None for k in keys)
        for k in keys:
            out[k] = rule_counts[k] if found else model[k]
        out["counts_source"] = "rule" if found else "model"
    else:
        # Unanimous or no vote: there are no for / against / abstention numbers.
        for k in keys:
            out[k] = None
        out["counts_source"] = "rule"
    if vote_type == "no_vote" or not NOT_VOTING.search(normalise(text)):
        out["not_voting"] = None
    elif rule_counts["not_voting"] is not None:
        out["not_voting"] = rule_counts["not_voting"]
    else:
        out["not_voting"] = model["not_voting"]

    out["unanimous"] = vote_type == "unanimous"
    out["result"] = result_from_vote(vote_type, out["votes_for"], out["votes_against"])

    # Guard against made-up content: the vote sentence must exist in the text.
    out["vote_quote"] = quote
    out["quote_found"] = quote is not None and fuzz.partial_ratio(quote, normalise(text)) >= 90
    if not out["quote_found"]:
        reasons.append("vote sentence not found")

    # The vote total should match the other votes of the same session.
    if vote_type == "majority" and session_total:
        total = vote_total(out)
        if total != session_total:
            reasons.append(f"vote total {total} differs from the session's usual {session_total}")

    # Numbers written by the model must come from the source, in both versions.
    for n in amounts(out["title"] + " " + out["summary_fr"]):
        if not appears_in(n, text):
            reasons.append(f"number {n} not in the source text")
        elif original_text and not appears_in(n, original_text):
            reasons.append(f"number {n} differs between the OCR and the original text")

    out["needs_review"] = bool(reasons)
    out["review_reasons"] = reasons
    return out


def session_totals(segments):
    """Usual vote total of each session: the most frequent for + against + abstentions + not voting."""
    totals = {}
    for seg in segments:
        if vote_type_from_rules(seg["text"]) == "majority":
            totals.setdefault(seg["document"], []).append(vote_total(counts_from_rules(seg["text"])))
    return {doc: Counter(values).most_common(1)[0][0] for doc, values in totals.items()}


def original_texts(documents):
    texts = {}
    for doc in documents:
        path = TEXT / f"{doc}.original.txt"
        texts[doc] = path.read_text(encoding="utf-8") if path.exists() else ""
    return texts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["test", "dev", "annotated", "all"], default="test",
                        help="which deliberations to run through the model (default: test)")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    segments = load_segments()
    targets = load_targets(segments, args.split)
    examples = load_examples(segments)
    totals = session_totals(segments)
    originals = original_texts({s["document"] for s in targets})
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
            text = seg["text"]
            shots = similar_examples(seg, examples)
            hint = ""
            if shots:
                hint = "Similar deliberations already classified by a human (main theme, then secondary themes):\n"
                hint += "\n".join(
                    f'- "{e["line"][:160]}" -> {e["theme"]}'
                    + (f' + {", ".join(e["secondary"])}' if e["secondary"] else " (no secondary theme)")
                    for e in shots
                ) + "\n\n"
            start = time.time()
            response = llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"{hint}Deliberation {seg['ref']}:\n\n{text[:MAX_CHARS]}"},
                ],
                response_format={"type": "json_object", "schema": schema},
                temperature=0,
                max_tokens=600,
            )
            seconds = round(time.time() - start, 1)
            raw = response["choices"][0]["message"]["content"]

            record = {"document": seg["document"], "ref": seg["ref"], "seconds": seconds}
            try:
                model = Deliberation.model_validate_json(raw).model_dump()
                record.update(combine(model, text, totals.get(seg["document"]), originals[seg["document"]]), valid=True)
            except ValidationError as e:
                record.update(valid=False, error=str(e)[:500], raw=raw[:1000])

            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{i}/{len(targets)}] {seg['ref']}: {seconds} s, valid={record['valid']}")

    print(f"Done in {time.time() - t0:.0f} s -> {out_path}")


if __name__ == "__main__":
    main()
