"""Step 5: compare the model's answers with the hand-made annotations.

Metrics:
  - correct vote: result + unanimity + numbers for / against / abstentions;
  - correct theme;
  - vote quote found in the source text (guard against made-up content);
  - processing time per deliberation.

Quality gates from the scoping document: votes >= 98 %, themes >= 85 %.
Output: data/out/report.md (also shown in the GitHub Actions run summary).
"""

import csv
import json
import os
import statistics

from common import OUT, SPIKE

VOTE_GATE = 0.98
THEME_GATE = 0.85


def as_int(value):
    if value in (None, ""):
        return None
    return int(value)


def zero_if_none(value):
    return 0 if value is None else value


def vote_ok(gold, pred):
    if pred.get("result") != gold["result"]:
        return False
    if gold["result"] == "noted":
        return True
    if gold["unanimous"]:
        return bool(pred.get("unanimous")) and not zero_if_none(pred.get("votes_against")) and not zero_if_none(pred.get("abstentions"))
    return (
        not pred.get("unanimous")
        and pred.get("votes_for") == gold["votes_for"]
        and zero_if_none(pred.get("votes_against")) == zero_if_none(gold["votes_against"])
        and zero_if_none(pred.get("abstentions")) == zero_if_none(gold["abstentions"])
    )


def main():
    with open(SPIKE / "annotations.csv", encoding="utf-8") as fh:
        gold = {}
        for row in csv.DictReader(fh):
            gold[row["ref"]] = {
                **row,
                "unanimous": row["unanimous"].strip().lower() == "yes",
                "votes_for": as_int(row["votes_for"]),
                "votes_against": as_int(row["votes_against"]),
                "abstentions": as_int(row["abstentions"]),
            }

    preds = {}
    path = OUT / "predictions.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            p = json.loads(line)
            preds[p["ref"]] = p

    lines, n_vote, n_theme, n_quote, n_valid, secs = [], 0, 0, 0, 0, []
    for ref, g in gold.items():
        p = preds.get(ref)
        if p is None:
            lines.append(f"| {ref} | missing | | | |")
            continue
        secs.append(p["seconds"])
        if not p.get("valid"):
            lines.append(f"| {ref} | invalid JSON | | | {p['seconds']} |")
            continue
        n_valid += 1
        v, t, q = vote_ok(g, p), p["theme"] == g["theme"], bool(p.get("quote_found"))
        n_vote += v
        n_theme += t
        n_quote += q
        detail = f"{p['result']}, unanimous={p['unanimous']}, {p.get('votes_for')}/{p.get('votes_against')}/{p.get('abstentions')}"
        lines.append(
            f"| {ref} | {'✅' if v else '❌'} {detail} | {'✅' if t else '❌'} {p['theme']} [{p.get('theme_source', '?')}] (expected: {g['theme']}) "
            f"| {'✅' if q else '❌'} | {p['seconds']} |"
        )

    total = len(gold)
    pv, pt = n_vote / total, n_theme / total
    unverified = sum(1 for g in gold.values() if g.get("verified", "").strip().lower() != "yes")

    report = [
        "# Feasibility test: results",
        "",
        f"- Deliberations evaluated: {total} (processed by the model: {len(preds)}, valid JSON: {n_valid})",
        f"- **Correct votes: {pv:.0%}** (gate: {VOTE_GATE:.0%}) {'✅' if pv >= VOTE_GATE else '❌'}",
        f"- **Correct themes: {pt:.0%}** (gate: {THEME_GATE:.0%}) {'✅' if pt >= THEME_GATE else '❌'}",
        f"- Vote quotes found in the source text: {n_quote}/{total}",
    ]
    if secs:
        report.append(f"- Time per deliberation: median {statistics.median(secs):.0f} s, max {max(secs):.0f} s")
    if unverified:
        report.append(f"- WARNING: {unverified} annotation(s) not yet checked by hand (column `verified`)")
    report += [
        "",
        "| Ref. | Vote (result, unanimity, for/against/abst.) | Theme | Quote | Seconds |",
        "| --- | --- | --- | --- | --- |",
        *lines,
    ]

    text = "\n".join(report) + "\n"
    (OUT / "report.md").write_text(text, encoding="utf-8")
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
